#pragma once
#include <string>
#include <map>
#include <vector>
#include <cstdio>
#include "ggml.h"
#include "ggml-backend.h"
#include "deberta_layers.h"

#define OMNI_DEBERTA_MAX_NODES 8192

// header of ggml-encoder_model-*.bin: deberta_hparams (scripts/omni-deberta-to-ggml.py);
// the OmniDeBERTa specific settings (stems, experts, 2-D positions) come from Config (config.json)

// tensors of ggml-encoder_model-*.bin when the model is built for all modalities:
// embeddings: text 5 + image_stem 5 + audio_stem 9; encoder: rel_embeddings + LayerNorm 3;
// per layer: attention 10 + 3 modal experts x 6 (intermediate + output)
inline size_t omni_deberta_max_tensors(const deberta_hparams& h) { return 19 + 3 + 28 * (size_t)h.num_hidden_layers; }

// HF modality ids (modeling_omni_deberta TEXT / IMAGE / AUDIO): rows of embeddings.modality_embeddings and indices
// of the feed-forward experts, fixed by the checkpoint;
enum omni_deberta_modality : int32_t {
    OMNI_DEBERTA_TEXT  = 0,
    OMNI_DEBERTA_IMAGE = 1,
    OMNI_DEBERTA_AUDIO = 2,
};

#define OMNI_DEBERTA_N_EXPERTS 3 // text, image, audio

// feed-forward expert of every token, grouped for the layers (HF OmniDebertaExpertRouting);
// built on CPU from the batch, used by every layer
struct omni_deberta_routing {
    std::vector<int32_t> order;   // flattened token indices (t + b * seq), sorted by expert (stable)
    std::vector<int32_t> inverse; // where every token sits in order
    int counts[OMNI_DEBERTA_N_EXPERTS] = {0, 0, 0}; // tokens per expert

    // all tokens go to one expert: no reordering needed
    int single_expert() const {
        for (int e = 0; e < OMNI_DEBERTA_N_EXPERTS; e++)
            if (counts[e] == (int)order.size()) return e;
        return -1;
    }
};

struct omni_deberta_model {
    ggml_context* ctx = NULL;
    ggml_type wtype;
    std::map<std::string, struct ggml_tensor*> tensors;
    deberta_hparams hparams;
    std::vector<std::string> skip; // the tensors whose name holds one of these are not loaded (modalities left out)

    ggml_backend_buffer_t buffer_w = NULL;
};

struct omni_deberta_ctx {
    omni_deberta_model model;

    bool positions_2d = false; // the batch has images: the layers of relative_2d_layers take omni_c2p_idx_2d
    std::vector<int> relative_2d_layers; // 1-based

    const omni_deberta_routing* routing = NULL; // expert groups of the batch (shapes of the expert views)

    int n_images = 0;


    int n_clips = 0;
    int n_frames = 0; // mel frames of the longest clip
    int n_mel_bins = 0;
    int n_audio_tokens = 0; // of all clips
};

bool omni_deberta_create_weights_tensors(FILE* f, omni_deberta_model* model);

bool omni_deberta_load_weights_tensors(FILE* f, omni_deberta_model* model);

// batch
// graph inputs filled by omni::Encoder::setInputs:
//   "input_ids" I32 [seq, batch], "attention_masks" F32 [seq, batch] (0 / -INF): created by omni::Encoder::build
//   "omni_modality_ids" I32 [seq * batch], "omni_token_mask" F32 [1, seq, batch] (0 / 1)
//   "omni_c2p_idx", "omni_p2c_idx" I32 [2 * seq - 1]: the relative position indices of the token order
//       (deberta_rel_pos_indices), each only with its attention term
//   "omni_c2p_idx_2d" I32 [seq, seq, batch]: only with positions_2d; the c2p indices of the 2-D positions of the patches
//   "omni_expert_order", "omni_expert_inverse" I32 [seq * batch]: only when the tokens go to several experts
//   "omni_patches" F32 [channels * patch^2, grid^2, n_images]: only with images; the values of every patch
//       in (row, column, channel) order, patches row-major (HF OmniDebertaImageStem)
//   "omni_audio_features" F32 [n_mel_bins, n_frames, 1, n_clips]: only with clips; log-mel frames, 0 after the
//       real frames of a clip
//   "omni_audio_mask" F32 [1, 1, frames after conv1, n_clips]: only with clips; 1 for the real frames (HF mask[:, ::2])
//   "omni_audio_token_index" I32 [n_audio_tokens]: only with clips; the row of every real audio token in the
//       stem output [tokens of a clip * n_clips]
//   "omni_embed_index" I32 [seq * batch]: only with images or clips; the row of every token in
//       [token embeddings (seq * batch); patches (n_images * grid^2); audio tokens (n_audio_tokens)] (HF masked_scatter)
// returns last_hidden_state [hidden, seq, batch]

ggml_tensor* omni_deberta_build_graph_in_ctx(
    ggml_context* ctx,
    const omni_deberta_ctx* octx,
    ggml_tensor* input_ids,
    ggml_tensor* attn_mask,
    int batch_size,
    int seq_len
);