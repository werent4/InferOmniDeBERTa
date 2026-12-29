#pragma once
#include <cstdio>
#include <string>
#include <vector>
#include "ggml.h"
#include "ggml-backend.h"

// DeBERTa-v2 parts of the OmniDeBERTa backbone (omni_deberta.cpp)

// the settings of config.json the DeBERTa layers take (deberta_check_hparams); the OmniDeBERTa ones (stems, experts,
// 2-D positions) are omni::Encoder's
struct deberta_hparams {
    int max_position_embeddings;
    int hidden_size;
    int num_attention_heads;
    int num_hidden_layers;
    int position_buckets;       // > 0: log buckets, the attention span; <= 0: no buckets, the span is max_relative_positions
    int max_relative_positions; // max_position of the log buckets; < 1 in config.json -> max_position_embeddings (as HF)
    float layer_norm_eps;
    int pos_att_flags;          // c2p = 1, p2c = 2
};

inline bool deberta_use_c2p(const deberta_hparams& h) { return h.pos_att_flags & 1; }
inline bool deberta_use_p2c(const deberta_hparams& h) { return h.pos_att_flags & 2; }

// HF pos_ebd_size: the attention span, rel_embeddings has 2 * span rows
inline int deberta_att_span(const deberta_hparams& h) { return h.position_buckets > 0 ? h.position_buckets : h.max_relative_positions; }

// the HF defaults of the settings (max_relative_positions) and their checks; false: error says why
bool deberta_check_hparams(deberta_hparams& hparams, std::string& error);

// HF build_relative_position + the c2p clamp: gather index of the relative position rel_pos (query - key) in
// [0, 2 * span); p2c takes the index of -rel_pos
int32_t deberta_rel_pos_index(int rel_pos, const deberta_hparams& hparams);

// rows of deberta_rel_pos_indices: 2 * seq - 1 rounded up to a multiple of 4
inline int deberta_rel_pos_rows(int seq_len) { return (2 * seq_len - 1 + 3) / 4 * 4; }

// indices of the relative positions of the token order, [deberta_rel_pos_rows]: row r < 2 * seq - 1 holds c2p rel_pos
// seq - 1 - r, p2c r - (seq - 1); the padding rows repeat the last index and the relative shift never reads them
std::vector<int32_t> deberta_rel_pos_indices(int seq_len, const deberta_hparams& hparams, bool p2c);

struct deberta_layer_params {
    float layer_norm_eps;
    bool use_c2p;
    bool use_p2c;
    bool center_pos_key = false;
    // c2p of the token order over the rows [c2p_first, c2p_first + c2p_rows) of rel_emb only, gathered by
    // deberta_gather_add (c2p_idx: the deberta_rel_pos_indices minus c2p_first); 0: the rows of every relative
    // position, then the relative shift
    int c2p_first = 0;
    int c2p_rows = 0;
    // the gathers run on the CPU backend: deberta_gather_add (one pass) instead of ggml_get_rows + ggml_cont + ggml_add
    bool cpu_gather = false;
};

struct deberta_attn_tensors {
    ggml_tensor *q_w, *q_b;
    ggml_tensor *k_w, *k_b;
    ggml_tensor *v_w, *v_b;
    ggml_tensor *out_w, *out_b;
    ggml_tensor *ln_w, *ln_b;
    ggml_tensor *pos_key = nullptr; // c2p: deberta_build_pos_key of the layer [hidden, 2 * att_span]
};

struct deberta_inter_ffn_tensors {
    ggml_tensor *inter_w, *inter_b;
    ggml_tensor *out_w, *out_b;
    ggml_tensor *ln_w, *ln_b;
};

// HF c2p keys of all the relative positions, key_proj(rel_embeddings[0 : 2 * att_span]) [hidden, 2 * att_span]:
// centered (center_pos_key: the key bias cancels out) or + the key bias; they depend on the weights only, so
// omni::Encoder computes them once at load (deberta_attn_tensors::pos_key)
ggml_tensor* deberta_build_pos_key(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* rel_emb, // normalized relative embeddings [hidden, >= 2 * att_span]
    ggml_tensor* k_w,
    ggml_tensor* k_b,
    int att_span
);

// disentangled self-attention + output dense, residual, LayerNorm;
// rel_emb: normalized relative embeddings [hidden, >= 2 * att_span] (p2c); c2p_idx / p2c_idx: I32 graph inputs,
// [deberta_rel_pos_rows] (deberta_rel_pos_indices); c2p_idx may also be the gather indices of every query
// [seq, seq(, batch)]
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
);

// intermediate (GELU) + output dense, residual, LayerNorm
ggml_tensor* deberta_build_batch_ffn(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* x, // [hidden, seq, batch]
    deberta_inter_ffn_tensors& T
);
