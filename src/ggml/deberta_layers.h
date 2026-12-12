#pragma once
#include <cstdio>
#include <vector>
#include "ggml.h"
#include "ggml-backend.h"

// DeBERTa-v2 parts of the OmniDeBERTa backbone (omni_deberta.cpp)

#define DEBERTA_HEADER_SIZE 15 // magic + hparams of ggml-encoder_model-*.bin

// ggml-encoder_model-*.bin header (scripts/deberta-to-ggml.py, omni-deberta-to-ggml.py, gliclass-instruct-to-ggml.py);
// the other settings of a model come from its config.json
struct deberta_hparams {
    int vocab_size;
    int max_position_embeddings;
    int hidden_size;
    int intermediate_size;
    int num_attention_heads;
    int num_hidden_layers;
    int position_buckets;       // > 0: log buckets, the attention span; <= 0: no buckets, the span is max_relative_positions
    int max_relative_positions; // max_position of the log buckets; < 1 in the file -> max_position_embeddings (as HF)
    int ftype;

    int embedding_size;        // word embeddings width
    int type_vocab_size;
    int position_biased_input;
    float layer_norm_eps;
    int pos_att_flags;         // c2p = 1, p2c = 2
};

inline bool deberta_use_c2p(const deberta_hparams& h) { return h.pos_att_flags & 1; }
inline bool deberta_use_p2c(const deberta_hparams& h) { return h.pos_att_flags & 2; }

// HF pos_ebd_size: the attention span, rel_embeddings has 2 * span rows
inline int deberta_att_span(const deberta_hparams& h) { return h.position_buckets > 0 ? h.position_buckets : h.max_relative_positions; }

// file type (as llama.cpp) -> ggml type of the converted matrices
static ggml_type deberta_ftype_to_ggml_type(int ftype) {
    switch (ftype) {
        case 0: return GGML_TYPE_F32;
        case 1: return GGML_TYPE_F16;
        case 7: return GGML_TYPE_Q8_0;
        default: return GGML_TYPE_COUNT; // invalid
    }
}

bool deberta_load_hparams(FILE* f, deberta_hparams& hparams);

// HF build_relative_position + the c2p clamp: gather index of the relative position rel_pos (query - key) in
// [0, 2 * span); p2c takes the index of -rel_pos
int32_t deberta_rel_pos_index(int rel_pos, const deberta_hparams& hparams);

// indices of the relative positions of the token order, [2 * seq - 1]: row r holds c2p rel_pos seq - 1 - r,
// p2c r - (seq - 1)
std::vector<int32_t> deberta_rel_pos_indices(int seq_len, const deberta_hparams& hparams, bool p2c);

// settings the layer blocks need from the backbone
struct deberta_layer_params {
    float layer_norm_eps;
    bool use_c2p;
    bool use_p2c;
    bool center_pos_key = false;
};

struct deberta_attn_tensors {
    ggml_tensor *q_w, *q_b;
    ggml_tensor *k_w, *k_b;
    ggml_tensor *v_w, *v_b;
    ggml_tensor *out_w, *out_b;
    ggml_tensor *ln_w, *ln_b;
};

struct deberta_inter_ffn_tensors {
    ggml_tensor *inter_w, *inter_b;
    ggml_tensor *out_w, *out_b;
    ggml_tensor *ln_w, *ln_b;
};

// disentangled self-attention + output dense, residual, LayerNorm;
// rel_emb: normalized relative embeddings [hidden, >= 2 * att_span]; c2p_idx / p2c_idx: I32 graph inputs,
// [2 * seq - 1] (deberta_rel_pos_indices); c2p_idx may also be the gather indices of every query [seq, seq(, batch)]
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
);

// intermediate (GELU) + output dense, residual, LayerNorm
ggml_tensor* deberta_build_batch_ffn(
    ggml_context* cctx,
    const deberta_layer_params& params,
    ggml_tensor* x, // [hidden, seq, batch]
    deberta_inter_ffn_tensors& T
);
