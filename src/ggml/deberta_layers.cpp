#include "deberta_layers.h"
#include "ggml_utils.h"
#include <algorithm>
#include <cmath>

// the kernel of ggml_soft_max (ggml/src/ggml-cpu/vec.h, a private header; ggml is linked statically):
// y = exp(x - max), returns the sum of y; y may be x
extern "C" double ggml_vec_soft_max_f32(const int n, float* y, const float* x, float max);

bool deberta_check_hparams(deberta_hparams& hparams, std::string& error) {
    // as HF DebertaV2Encoder / OmniDebertaEncoder
    if (hparams.max_relative_positions < 1) {
        hparams.max_relative_positions = hparams.max_position_embeddings;
    }
    if (hparams.num_attention_heads < 1 || hparams.hidden_size % hparams.num_attention_heads != 0) {
        error = string_format("hidden_size %d is not a multiple of num_attention_heads %d",
                              hparams.hidden_size, hparams.num_attention_heads);
        return false;
    }
    if (hparams.num_hidden_layers < 1) {
        error = string_format("num_hidden_layers %d is not positive", hparams.num_hidden_layers);
        return false;
    }
    // as OmniDebertaEncoder: the attention span is position_buckets
    if (hparams.position_buckets < 1) {
        error = "position_buckets < 1 is not supported";
        return false;
    }
    return true;
}

std::vector<int32_t> deberta_rel_pos_indices(int seq_len, const deberta_hparams& hparams, bool p2c) {
    std::vector<int32_t> idx(deberta_rel_pos_rows(seq_len));
    for (int r = 0; r < 2 * seq_len - 1; r++)
        idx[r] = deberta_rel_pos_index(p2c ? r - (seq_len - 1) : (seq_len - 1) - r, hparams);
    std::fill(idx.begin() + 2 * seq_len - 1, idx.end(), idx[2 * seq_len - 2]);
    return idx;
}

int32_t deberta_rel_pos_index(int rel_pos, const deberta_hparams& hparams) {
    const int att_span = deberta_att_span(hparams);
    const int32_t bucket = hparams.position_buckets > 0
        ? log_bucket_pos(rel_pos, hparams.position_buckets, hparams.max_relative_positions)
        : rel_pos;
    return std::clamp(bucket + att_span, 0, 2 * att_span - 1);
}

// relative shift: out[j, i, h, b] = src[j - i + seq - 1, i, h, b]; src [deberta_rel_pos_rows, seq, heads, batch] over the
// rows of deberta_rel_pos_indices (reads rows 0 to 2 * seq - 2 only); returns a view [seq, seq, heads, batch]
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

// attention probabilities on the CPU backend, in place of the scores:
// scores[j, i, h, b] = softmax over j of (scores[j, i, h, b] + src[k, i, h, b] + mask[j, b]), row by row, so that a row
// stays in the L1 cache; k = idx[j - i + seq - 1] for the indices of the token order (idx [>= 2 * seq - 1], the relative
// shift over any rows of src), else k = idx[j, i(, b)] (deberta_gather_rel_pos).
// The same operations in the same order as ggml_add + ggml_soft_max: bit-exact with them
static void deberta_gather_softmax_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)userdata;
    const ggml_tensor* src = dst->src[1];  // [rows, seq, heads, batch]
    const ggml_tensor* idx = dst->src[2];  // I32
    const ggml_tensor* mask = dst->src[3]; // [seq, batch] (0 / -INF), nullptr: no padding
    const int64_t seq = dst->ne[0];
    const int64_t n_heads = dst->ne[2];
    const bool order = idx->ne[1] == 1;

    // the rows (query, head, batch) split over the threads
    const int64_t n_rows = seq * n_heads * dst->ne[3];
    const int64_t per_thread = (n_rows + nth - 1) / nth;
    const int64_t first = per_thread * ith;
    const int64_t last = std::min(first + per_thread, n_rows);
    for (int64_t r = first; r < last; r++) {
        const int64_t i = r % seq;
        const int64_t h = (r / seq) % n_heads;
        const int64_t b = r / (seq * n_heads);
        const float* p = (const float*)((const char*)src->data + i * src->nb[1] + h * src->nb[2] + b * src->nb[3]);
        float* d = (float*)((char*)dst->data + i * dst->nb[1] + h * dst->nb[2] + b * dst->nb[3]);
        const int32_t* k = order
            ? (const int32_t*)idx->data + (seq - 1 - i)
            : (const int32_t*)((const char*)idx->data + i * idx->nb[1] + (idx->ne[2] > 1 ? b * idx->nb[2] : 0));
        for (int64_t j = 0; j < seq; j++)
            d[j] += p[k[j]];
        if (mask) {
            const float* m = (const float*)((const char*)mask->data + b * mask->nb[1]);
            for (int64_t j = 0; j < seq; j++)
                d[j] += m[j];
        }

        // 8 running maxima: the compiler vectorizes them, unlike a single one
        float lanes[8];
        std::fill(lanes, lanes + 8, -INFINITY);
        int64_t j = 0;
        for (; j + 8 <= seq; j += 8)
            for (int l = 0; l < 8; l++)
                lanes[l] = d[j + l] > lanes[l] ? d[j + l] : lanes[l];
        float max = *std::max_element(lanes, lanes + 8);
        for (; j < seq; j++)
            max = std::max(max, d[j]);

        const float norm = (float)(1.0 / ggml_vec_soft_max_f32((int)seq, d, d, max));
        for (j = 0; j < seq; j++)
            d[j] *= norm;
    }
}

// overwrites scores
static ggml_tensor* deberta_gather_softmax(ggml_context* ctx, ggml_tensor* scores, ggml_tensor* src, ggml_tensor* idx, ggml_tensor* mask) {
    ggml_tensor* args[] = { src, idx, mask };
    return ggml_custom_inplace(ctx, scores, args, mask ? 3 : 2, deberta_gather_softmax_op, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* deberta_build_pos_key(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* rel_emb,
    ggml_tensor* k_w,
    ggml_tensor* k_b,
    int att_span
) {
    // HF rel_embeddings[0 : 2 * att_span]
    ggml_tensor* rel_slice = ggml_view_2d(cctx, rel_emb, rel_emb->ne[0], 2 * att_span, rel_emb->nb[1], 0);
    if (params.center_pos_key) {
        // the key bias cancels out after centering
        ggml_tensor* rel_mean = ggml_mean(cctx, ggml_cont(cctx, ggml_transpose(cctx, rel_slice))); // [1, hidden]
        rel_mean = ggml_reshape_2d(cctx, rel_mean, rel_slice->ne[0], 1);
        return ggml_mul_mat(cctx, k_w, ggml_sub(cctx, rel_slice, rel_mean));
    }
    return ggml_add(cctx, ggml_mul_mat(cctx, k_w, rel_slice), k_b);
}

ggml_tensor* deberta_build_batch_attention(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* x, // [hidden, seq, batch]
    ggml_tensor* attn_masks, // [seq, batch] (0 / -INF), nullptr: no padding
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

    ggml_tensor* cpu_c2p = nullptr; // added by deberta_gather_softmax
    if (params.use_c2p) {
        // T.pos_key: the keys of all the relative positions (deberta_build_pos_key, computed once at load);
        // [deberta_rel_pos_rows] indices of the token order: the rows of every relative position, then a shift, or
        // (cpu_gather) the rows the sequence takes, gathered; [seq, seq(, batch)]: a gather of all the rows
        GGML_ASSERT(T.pos_key);
        const bool order = c2p_idx->ne[1] == 1;
        const bool compact = order && params.cpu_gather;
        const bool shift = order && !params.cpu_gather;
        ggml_tensor* pos_key = T.pos_key;
        if (compact)
            pos_key = ggml_view_2d(cctx, T.pos_key, T.pos_key->ne[0], params.c2p_rows, T.pos_key->nb[1],
                                   params.c2p_first * T.pos_key->nb[1]);
        else if (shift)
            pos_key = ggml_get_rows(cctx, T.pos_key, c2p_idx);

        pos_key = ggml_reshape_3d(cctx, pos_key, head_dim, n_heads, pos_key->ne[1]);
        pos_key = ggml_cont(cctx, ggml_permute(cctx, pos_key, 0, 2, 1, 3)); // [head_dim, rows, n_heads]

        ggml_tensor* c2p_raw = ggml_mul_mat(cctx, pos_key, Q);
        if (params.cpu_gather)
            cpu_c2p = c2p_raw;
        else if (shift)
            scores = ggml_add(cctx, scores, deberta_shift_rel_pos(cctx, c2p_raw));
        else
            scores = ggml_add(cctx, scores, ggml_cont(cctx, deberta_gather_rel_pos(cctx, c2p_raw, c2p_idx)));
    }

    if (params.use_p2c) {
        // HF rel_embeddings[0 : 2 * att_span]
        ggml_tensor* rel_slice = ggml_view_2d(cctx, rel_emb, rel_emb->ne[0], 2 * att_span, rel_emb->nb[1], 0);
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

    if (cpu_c2p) {
        scores = deberta_gather_softmax(cctx, scores, cpu_c2p, c2p_idx, attn_masks);
    } else {
        if (attn_masks) {
            attn_masks = ggml_reshape_4d(cctx, attn_masks, seq, 1, 1, batch_size);
            scores = ggml_add(cctx, scores, attn_masks);
        }
        scores = ggml_soft_max(cctx, scores);
    }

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
    ggml_tensor* x, // [hidden, seq, batch]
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
