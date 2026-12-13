#include "deberta_layers.h"
#include "ggml_utils.h"
#include <algorithm>
#include <cmath>

bool deberta_load_hparams(FILE* f, deberta_hparams& hparams) {
    if (!f) {
        fprintf(stderr, "%s: failed to open file\n", __func__);
        return false;
    }

    int magic;
    if (fread(&magic, sizeof(int), 1, f) != 1 || magic != 0x67676d6c) {
        fprintf(stderr, "%s: invalid magic\n", __func__);
        return false;
    }

    size_t n_read = 0;
    n_read += fread(&hparams.vocab_size,              sizeof(int),   1, f);
    n_read += fread(&hparams.max_position_embeddings, sizeof(int),   1, f);
    n_read += fread(&hparams.hidden_size,             sizeof(int),   1, f);
    n_read += fread(&hparams.intermediate_size,       sizeof(int),   1, f);
    n_read += fread(&hparams.num_attention_heads,     sizeof(int),   1, f);
    n_read += fread(&hparams.num_hidden_layers,       sizeof(int),   1, f);
    n_read += fread(&hparams.position_buckets,        sizeof(int),   1, f);
    n_read += fread(&hparams.max_relative_positions,  sizeof(int),   1, f);
    n_read += fread(&hparams.ftype,                   sizeof(int),   1, f);
    n_read += fread(&hparams.embedding_size,          sizeof(int),   1, f);
    n_read += fread(&hparams.type_vocab_size,         sizeof(int),   1, f);
    n_read += fread(&hparams.position_biased_input,   sizeof(int),   1, f);
    n_read += fread(&hparams.layer_norm_eps,          sizeof(float), 1, f);
    n_read += fread(&hparams.pos_att_flags,           sizeof(int),   1, f);
    if (n_read != DEBERTA_HEADER_SIZE - 1) {
        fprintf(stderr, "%s: truncated header\n", __func__);
        return false;
    }

    // as HF DebertaV2Encoder / OmniDebertaEncoder
    if (hparams.max_relative_positions < 1) {
        hparams.max_relative_positions = hparams.max_position_embeddings;
    }
    if (hparams.num_attention_heads < 1 || hparams.hidden_size % hparams.num_attention_heads != 0) {
        fprintf(stderr, "%s: hidden_size %d is not a multiple of num_attention_heads %d\n",
                __func__, hparams.hidden_size, hparams.num_attention_heads);
        return false;
    }

    fseek(f, 0, SEEK_SET); // move file pointer to the beginning of file
    return true;
}

std::vector<int32_t> deberta_rel_pos_indices(int seq_len, const deberta_hparams& hparams, bool p2c) {
    std::vector<int32_t> idx(2 * seq_len - 1);
    for (int r = 0; r < 2 * seq_len - 1; r++)
        idx[r] = deberta_rel_pos_index(p2c ? r - (seq_len - 1) : (seq_len - 1) - r, hparams);
    return idx;
}

int32_t deberta_rel_pos_index(int rel_pos, const deberta_hparams& hparams) {
    const int att_span = deberta_att_span(hparams);
    const int32_t bucket = hparams.position_buckets > 0
        ? log_bucket_pos(rel_pos, hparams.position_buckets, hparams.max_relative_positions)
        : rel_pos;
    return std::clamp(bucket + att_span, 0, 2 * att_span - 1);
}

// relative shift: out[j, i, h, b] = src[j - i + seq - 1, i, h, b]; src [2 * seq - 1, seq, heads, batch] over the rows of
// deberta_rel_pos_indices; returns a view [seq, seq, heads, batch]
static ggml_tensor* deberta_shift_rel_pos(ggml_context* ctx, ggml_tensor* src) {
    const int64_t seq = src->ne[1];
    return ggml_view_4d(ctx, src, seq, seq, src->ne[2], src->ne[3],
                        src->nb[1] - src->nb[0], src->nb[2], src->nb[3], (seq - 1) * src->nb[0]);
}

// HF torch.gather along the positions: out[j, i, h, b] = src[idx[j, i(, b)], i, h, b], as ggml_get_rows of the position
// rows of every query i; src [n_pos, seq, heads, batch], idx [seq, seq] (shared by the batch) or [seq, seq, batch];
// returns a view [seq, seq, heads, batch]
static ggml_tensor* deberta_gather_rel_pos(ggml_context* ctx, ggml_tensor* src, ggml_tensor* idx) {
    const int64_t n_pos = src->ne[0];
    const int64_t seq = src->ne[1];
    const int64_t n_heads = src->ne[2];
    const int64_t batch_size = src->ne[3];

    // batch 1 takes the other branch: ggml_cont splits the threads over ne[1] of its source, here the batch (one thread)
    if (idx->ne[2] == 1 && batch_size > 1) {
        ggml_tensor* rows = ggml_cont(ctx, ggml_permute(ctx, src, 2, 3, 0, 1)); // [heads, batch, n_pos, seq]
        rows = ggml_reshape_3d(ctx, rows, n_heads * batch_size, n_pos, seq);
        ggml_tensor* out = ggml_get_rows(ctx, rows, idx); // [heads * batch, seq, seq]
        out = ggml_reshape_4d(ctx, out, n_heads, batch_size, seq, seq);
        return ggml_permute(ctx, out, 2, 3, 0, 1);
    }
    ggml_tensor* rows = ggml_cont(ctx, ggml_permute(ctx, src, 1, 2, 0, 3)); // [heads, n_pos, seq, batch]
    ggml_tensor* out = ggml_get_rows(ctx, rows, idx); // [heads, seq, seq, batch]
    return ggml_permute(ctx, out, 2, 0, 1, 3);
}

ggml_tensor* deberta_build_batch_attention(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* x, // [hidden, seq, batch]
    ggml_tensor* attn_masks, // [seq, batch]
    deberta_attn_tensors& T,
    ggml_tensor* rel_emb,  
    ggml_tensor* c2p_idx,
    ggml_tensor* p2c_idx,
    int n_heads,
    int head_dim,
    int seq,
    int att_span
) {
    int batch_size = x->ne[2];
    const int hidden = n_heads * head_dim;
    const int scale_factor = 1 + (int)(params.use_c2p) + (int)(params.use_p2c);
    const float scale = sqrtf((float)(head_dim * scale_factor));
    // c2c
    // [hid_dim, seq, batch]
    ggml_tensor* Q = ggml_mul_mat(cctx, T.q_w, x);
    Q = ggml_add(cctx, Q, T.q_b);
    
    ggml_tensor* K = ggml_mul_mat(cctx, T.k_w, x);
    K = ggml_add(cctx, K, T.k_b);
    
    ggml_tensor* V = ggml_mul_mat(cctx, T.v_w, x);
    V = ggml_add(cctx, V, T.v_b);

    Q = ggml_reshape_4d(cctx, Q, head_dim, n_heads, seq, batch_size);
    K = ggml_reshape_4d(cctx, K, head_dim, n_heads, seq, batch_size);
    V = ggml_reshape_4d(cctx, V, head_dim, n_heads, seq, batch_size); // [head_dim, n_heads, seq, batch]

    Q = ggml_scale(cctx, Q, 1.0f / scale);

    Q = ggml_cont(cctx, ggml_permute(cctx, Q, 0, 2, 1, 3)); // [head_dim, seq, n_heads, batch]
    K = ggml_cont(cctx, ggml_permute(cctx, K, 0, 2, 1, 3));
    V = ggml_cont(cctx, ggml_permute(cctx, V, 1, 2, 0, 3)); // [n_heads, head_dim, seq, batch]

    ggml_tensor* scores = ggml_mul_mat(cctx, K, Q);

    // HF rel_embeddings[0 : 2 * att_span]
    const int n_pos = 2 * att_span;
    ggml_tensor* rel_slice = ggml_view_2d(cctx, rel_emb, rel_emb->ne[0], n_pos, rel_emb->nb[1], 0);
    
    // c2p
    if (params.use_c2p) {
        // [2 * seq - 1] indices: the rows of every relative position, then a shift; [seq, seq(, batch)]: a gather
        const bool shift = c2p_idx->ne[1] == 1;
        ggml_tensor* key_rows = shift ? ggml_get_rows(cctx, rel_slice, c2p_idx) : rel_slice;
        ggml_tensor* pos_key = nullptr;
        if (params.center_pos_key) {
            //the bias cancels
            ggml_tensor* rel_mean = ggml_mean(cctx, ggml_cont(cctx, ggml_transpose(cctx, rel_slice))); // [1, hidden]
            rel_mean = ggml_reshape_2d(cctx, rel_mean, rel_slice->ne[0], 1);
            pos_key = ggml_mul_mat(cctx, T.k_w, ggml_sub(cctx, key_rows, rel_mean));
        } else {
            pos_key = ggml_mul_mat(cctx, T.k_w, key_rows);
            pos_key = ggml_add(cctx, pos_key, T.k_b);
        }

        pos_key = ggml_reshape_3d(cctx, pos_key, head_dim, n_heads, key_rows->ne[1]);
        pos_key = ggml_cont(cctx, ggml_permute(cctx, pos_key, 0, 2, 1, 3)); // [head_dim, rows, n_heads]

        ggml_tensor* c2p_raw = ggml_mul_mat(cctx, pos_key, Q);
        ggml_tensor* c2p = shift ? deberta_shift_rel_pos(cctx, c2p_raw)
                                 : ggml_cont(cctx, deberta_gather_rel_pos(cctx, c2p_raw, c2p_idx));
        scores = ggml_add(cctx, scores, c2p);
    }

    // p2c 
    if (params.use_p2c) {
        ggml_tensor* query_rows = ggml_get_rows(cctx, rel_slice, p2c_idx);
        ggml_tensor* pos_query = ggml_mul_mat(cctx, T.q_w, query_rows);
        pos_query = ggml_add(cctx, pos_query, T.q_b);

        pos_query = ggml_reshape_3d(cctx, pos_query, head_dim, n_heads, query_rows->ne[1]);
        pos_query = ggml_cont(cctx, ggml_permute(cctx, pos_query, 0, 2, 1, 3)); 
        pos_query = ggml_scale(cctx, pos_query, 1.0f / scale);

        ggml_tensor* p2c_raw = ggml_mul_mat(cctx, pos_query, K);
        ggml_tensor* p2c = ggml_permute(cctx, deberta_shift_rel_pos(cctx, p2c_raw), 1, 0, 2, 3);

        scores = ggml_add(cctx, scores, p2c); // [seq_q, seq_k, n_heads, batch]
    }

    attn_masks = ggml_reshape_4d(cctx, attn_masks, seq, 1, 1, batch_size);

    scores = ggml_add(cctx, scores, attn_masks);
    scores = ggml_soft_max(cctx, scores);

    ggml_tensor* ctx_layer = ggml_mul_mat(cctx, V, scores);
    ctx_layer = ggml_cont(cctx, ggml_permute(cctx, ctx_layer, 0, 2, 1, 3)); // [head_dim, n_heads, seq, batch]
    ctx_layer = ggml_reshape_3d(cctx, ctx_layer, hidden, seq, batch_size);

    ggml_tensor* attn_out = ggml_mul_mat(cctx, T.out_w, ctx_layer);
    attn_out = ggml_add(cctx, attn_out, T.out_b);

    attn_out = ggml_add(cctx, attn_out, x);
    attn_out = ggml_norm(cctx, attn_out, params.layer_norm_eps);
    attn_out = ggml_add(cctx, ggml_mul(cctx, attn_out, T.ln_w), T.ln_b);

    return attn_out;
}

ggml_tensor* deberta_build_batch_ffn(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* x, // [hidden, seq, batchh]
    deberta_inter_ffn_tensors& T
) {
    ggml_tensor* inter = ggml_mul_mat(cctx, T.inter_w, x);
    inter = ggml_add(cctx, inter, T.inter_b);

    inter = ggml_unary(cctx, inter, GGML_UNARY_OP_GELU_ERF);

    ggml_tensor* out = ggml_mul_mat(cctx, T.out_w, inter);
    out = ggml_add(cctx, out, T.out_b);
    out = ggml_add(cctx, out, x);
    out = ggml_norm(cctx, out, params.layer_norm_eps);
    out = ggml_add(cctx, ggml_mul(cctx, out, T.ln_w), T.ln_b); 
    return out;
}
