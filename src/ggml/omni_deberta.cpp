#include "omni_deberta.h"
#include "ggml_utils.h"
#include <cstdio>
#include <cstring>
#include <algorithm>

#include "ggml-cpu.h"

// tensors the text path needs; image / audio stems and experts are checked when the graph uses them
bool omni_deberta_check_tensors(const omni_deberta_model* model, std::string& error) {
    std::vector<std::string> required = {
        "embeddings.word_embeddings.weight",
        "embeddings.embed_proj.weight",
        "embeddings.LayerNorm.weight",
        "embeddings.LayerNorm.bias",
        "embeddings.modality_embeddings.weight",
        "encoder.rel_embeddings.weight",
        "encoder.LayerNorm.weight",
        "encoder.LayerNorm.bias",
    };
    const char* layer_tensors[] = {
        "attention.self.query_proj.weight", "attention.self.query_proj.bias",
        "attention.self.key_proj.weight", "attention.self.key_proj.bias",
        "attention.self.value_proj.weight", "attention.self.value_proj.bias",
        "attention.output.dense.weight", "attention.output.dense.bias",
        "attention.output.LayerNorm.weight", "attention.output.LayerNorm.bias",
        "intermediate.dense.weight", "intermediate.dense.bias",
        "output.dense.weight", "output.dense.bias",
        "output.LayerNorm.weight", "output.LayerNorm.bias",
    };
    for (int il = 0; il < model->hparams.num_hidden_layers; il++)
        for (const char* name : layer_tensors)
            required.push_back("encoder.layer." + std::to_string(il) + "." + name);

    std::string first;
    size_t n_missing = 0;
    for (const auto& name : required) {
        if (model->tensors.find(name) != model->tensors.end()) continue;
        if (n_missing++ == 0) first = name;
    }
    if (n_missing > 0) {
        error = string_format("tensor '%s' is missing in model file (%zu missing)", first.c_str(), n_missing);
        return false;
    }
    return true;
}

static ggml_tensor* omni_deberta_layer_norm(ggml_context* cctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    x = ggml_norm(cctx, x, eps);
    return ggml_add(cctx, ggml_mul(cctx, x, w), b);
}

// HF OmniDebertaImageStem: patch_proj of every patch + row and column embeddings -> LayerNorm
static ggml_tensor* omni_deberta_build_image_stem(
    ggml_context* cctx,
    const omni_deberta_ctx* octx,
    ggml_tensor* patches // [channels * patch^2, grid^2, n_images]
) {
    const auto& tensors = octx->model.tensors;
    const auto& hparams = octx->model.hparams;
    ggml_tensor* row_emb = tensors.at("embeddings.image_stem.row_embeddings.weight");       // [hidden, grid]
    ggml_tensor* column_emb = tensors.at("embeddings.image_stem.column_embeddings.weight"); // [hidden, grid]
    const int64_t hidden = row_emb->ne[0];
    const int64_t grid = row_emb->ne[1];

    ggml_tensor* x = ggml_mul_mat(cctx, tensors.at("embeddings.image_stem.patch_proj.weight"), patches); // [hidden, grid^2, n_images]

    // the patch at (row, column), index row * grid + column: row_embeddings[row] + column_embeddings[column]
    ggml_tensor* position = ggml_repeat_4d(cctx, ggml_reshape_3d(cctx, column_emb, hidden, grid, 1), hidden, grid, grid, 1);
    position = ggml_add(cctx, position, ggml_reshape_3d(cctx, row_emb, hidden, 1, grid)); // [hidden, column, row]
    x = ggml_add(cctx, x, ggml_reshape_2d(cctx, position, hidden, grid * grid));

    return omni_deberta_layer_norm(cctx, x,
        tensors.at("embeddings.image_stem.layer_norm.weight"), tensors.at("embeddings.image_stem.layer_norm.bias"), hparams.layer_norm_eps);
}

// 3x3 convolution, stride 2, padding 1, no bias: x [W, H, IC, N] -> [OC, OW, OH, N] (channels first).
// im2col in F32: ggml_conv_2d makes it F16 for a F32 kernel, which would round the log-mel features
static ggml_tensor* omni_deberta_conv2d_s2(ggml_context* cctx, ggml_tensor* kernel /* [KW, KH, IC, OC] */, ggml_tensor* x) {
    ggml_tensor* columns = ggml_im2col(cctx, kernel, x, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32); // [IC * KH * KW, OW, OH, N]
    ggml_tensor* y = ggml_mul_mat(cctx,
        ggml_reshape_2d(cctx, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]),
        ggml_reshape_2d(cctx, columns, columns->ne[0], columns->ne[1] * columns->ne[2] * columns->ne[3])); // [OC, OW * OH * N]
    return ggml_reshape_4d(cctx, y, kernel->ne[3], columns->ne[1], columns->ne[2], columns->ne[3]);
}

// HF OmniDebertaAudioStem: conv1 -> LayerNorm (channels) -> ReLU -> frame mask -> conv2 -> LayerNorm -> ReLU
// -> proj of the (mel, channel) values of every token -> LayerNorm; the real tokens of every clip, in order
static ggml_tensor* omni_deberta_build_audio_stem(
    ggml_context* cctx,
    const omni_deberta_ctx* octx,
    ggml_tensor* features,   // [n_mel_bins, n_frames, 1, n_clips]
    ggml_tensor* frame_mask, // [1, 1, frames after conv1, n_clips]
    ggml_tensor* token_index // [n_audio_tokens]
) {
    const auto& tensors = octx->model.tensors;
    const auto& hparams = octx->model.hparams;
    const float eps = hparams.layer_norm_eps;

    // the frames are the height, the mel bins the width of a one-channel image
    ggml_tensor* x = omni_deberta_conv2d_s2(cctx, tensors.at("embeddings.audio_stem.conv1.weight"), features); // [C1, mel / 2, F1, clips]
    x = ggml_relu(cctx, omni_deberta_layer_norm(cctx, x,
        tensors.at("embeddings.audio_stem.norm1.weight"), tensors.at("embeddings.audio_stem.norm1.bias"), eps));
    x = ggml_mul(cctx, x, frame_mask);
    x = ggml_cont(cctx, ggml_permute(cctx, x, 2, 0, 1, 3)); // [mel / 2, F1, C1, clips]

    x = omni_deberta_conv2d_s2(cctx, tensors.at("embeddings.audio_stem.conv2.weight"), x); // [C2, mel / 4, F2, clips]
    x = ggml_relu(cctx, omni_deberta_layer_norm(cctx, x,
        tensors.at("embeddings.audio_stem.norm2.weight"), tensors.at("embeddings.audio_stem.norm2.bias"), eps));

    // HF flatten(2) of (clips, F2, mel / 4, C2): the channel is the fastest index, as here
    x = ggml_reshape_3d(cctx, x, x->ne[0] * x->ne[1], x->ne[2], x->ne[3]); // [C2 * mel / 4, F2, clips]
    x = ggml_mul_mat(cctx, tensors.at("embeddings.audio_stem.proj.weight"), x); // [hidden, F2, clips]
    x = omni_deberta_layer_norm(cctx, x,
        tensors.at("embeddings.audio_stem.layer_norm.weight"), tensors.at("embeddings.audio_stem.layer_norm.bias"), eps);

    x = ggml_reshape_2d(cctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    return ggml_get_rows(cctx, x, token_index); // [hidden, n_audio_tokens]
}

// HF OmniDebertaEmbeddings: word_embeddings -> embed_proj -> LayerNorm -> image patches and audio tokens replace their
// placeholders -> + modality_embeddings -> * attention_mask
static ggml_tensor* omni_deberta_build_batch_embeddings(
    ggml_context* cctx,
    const omni_deberta_ctx* octx,
    ggml_tensor* input_ids,         // [seq, batch]
    ggml_tensor* modality_ids,      // [seq * batch]
    ggml_tensor* token_mask,        // [1, seq, batch]
    ggml_tensor* patches,           // [channels * patch^2, grid^2, n_images], NULL without images
    ggml_tensor* audio_features,    // [n_mel_bins, n_frames, 1, n_clips], NULL without clips
    ggml_tensor* audio_mask,        // [1, 1, frames after conv1, n_clips], NULL without clips
    ggml_tensor* audio_token_index, // [n_audio_tokens], NULL without clips
    ggml_tensor* embed_index,       // [seq * batch], NULL without images and clips
    int batch_size,
    int seq_len
) {
    const auto& tensors = octx->model.tensors;
    const auto& hparams = octx->model.hparams;

    input_ids = ggml_reshape_1d(cctx, input_ids, seq_len * batch_size);
    ggml_tensor* x = ggml_get_rows(cctx, tensors.at("embeddings.word_embeddings.weight"), input_ids); // [embedding_size, seq * batch]
    x = ggml_mul_mat(cctx, tensors.at("embeddings.embed_proj.weight"), x); // [hidden, seq * batch]
    x = omni_deberta_layer_norm(cctx, x,
        tensors.at("embeddings.LayerNorm.weight"), tensors.at("embeddings.LayerNorm.bias"), hparams.layer_norm_eps);

    // HF masked_scatter: the rows of the image / audio placeholders take the patches / audio tokens, in reading order
    if (embed_index) {
        ggml_tensor* source = x; // [token embeddings; patches; audio tokens]
        if (patches) {
            ggml_tensor* image_tokens = omni_deberta_build_image_stem(cctx, octx, patches);
            image_tokens = ggml_reshape_2d(cctx, image_tokens, hparams.hidden_size, image_tokens->ne[1] * image_tokens->ne[2]);
            source = ggml_concat(cctx, source, image_tokens, 1);
        }
        if (audio_features) {
            ggml_tensor* audio_tokens = omni_deberta_build_audio_stem(cctx, octx, audio_features, audio_mask, audio_token_index);
            source = ggml_concat(cctx, source, audio_tokens, 1);
        }
        x = ggml_get_rows(cctx, source, embed_index); // [hidden, seq * batch]
    }

    x = ggml_add(cctx, x, ggml_get_rows(cctx, tensors.at("embeddings.modality_embeddings.weight"), modality_ids));
    x = ggml_reshape_3d(cctx, x, hparams.hidden_size, seq_len, batch_size);
    return ggml_mul(cctx, x, token_mask);
}

// intermediate + output of one expert in layer il: text "", image "image_", audio "audio_"
static deberta_inter_ffn_tensors omni_deberta_expert_tensors(const omni_deberta_model& model, int il, int expert) {
    static const char* expert_prefix[OMNI_DEBERTA_N_EXPERTS] = { "", "image_", "audio_" };
    const std::string prefix = "encoder.layer." + std::to_string(il) + "." + expert_prefix[expert];
    return {
        /*.inter_w =*/ model.tensors.at(prefix + "intermediate.dense.weight"),
        /*.inter_b =*/ model.tensors.at(prefix + "intermediate.dense.bias"),
        /*.out_w   =*/ model.tensors.at(prefix + "output.dense.weight"),
        /*.out_b   =*/ model.tensors.at(prefix + "output.dense.bias"),
        /*.ln_w    =*/ model.tensors.at(prefix + "output.LayerNorm.weight"),
        /*.ln_b    =*/ model.tensors.at(prefix + "output.LayerNorm.bias"),
    };
}

// HF OmniDebertaLayer feed-forward: tokens grouped by expert (order), every group through its expert,
// back to the token order (inverse)
static ggml_tensor* omni_deberta_build_batch_experts(
    ggml_context* cctx,
    const omni_deberta_ctx* octx,
    const deberta_layer_params& params,
    ggml_tensor* x,       // [hidden, seq, batch]
    ggml_tensor* order,   // [seq * batch], NULL with a single expert
    ggml_tensor* inverse, // [seq * batch], NULL with a single expert
    int il
) {
    const omni_deberta_routing& routing = *octx->routing;
    const int single = routing.single_expert();
    if (single >= 0) {
        deberta_inter_ffn_tensors T = omni_deberta_expert_tensors(octx->model, il, single);
        return deberta_build_batch_ffn(cctx, params, x, T);
    }

    const int64_t hidden = x->ne[0];
    ggml_tensor* grouped = ggml_get_rows(cctx, ggml_reshape_2d(cctx, x, hidden, x->ne[1] * x->ne[2]), order); // [hidden, seq * batch]

    ggml_tensor* out = nullptr;
    int64_t offset = 0;
    for (int e = 0; e < OMNI_DEBERTA_N_EXPERTS; e++) {
        const int count = routing.counts[e];
        if (count == 0) continue;

        ggml_tensor* group = ggml_view_2d(cctx, grouped, hidden, count, grouped->nb[1], offset * grouped->nb[1]);
        deberta_inter_ffn_tensors T = omni_deberta_expert_tensors(octx->model, il, e);
        group = deberta_build_batch_ffn(cctx, params, group, T);
        out = out ? ggml_concat(cctx, out, group, 1) : group;
        offset += count;
    }

    out = ggml_get_rows(cctx, out, inverse);
    return ggml_reshape_3d(cctx, out, hidden, x->ne[1], x->ne[2]);
}

// relative embeddings: encoder.LayerNorm (norm_rel_ebd = layer_norm)
static ggml_tensor* omni_deberta_rel_embeddings(ggml_context* ctx, const omni_deberta_model* model) {
    const auto& tensors = model->tensors;
    return omni_deberta_layer_norm(ctx, tensors.at("encoder.rel_embeddings.weight"),
        tensors.at("encoder.LayerNorm.weight"), tensors.at("encoder.LayerNorm.bias"), model->hparams.layer_norm_eps);
}

static deberta_layer_params omni_deberta_layer_params(const deberta_hparams& hparams) {
    deberta_layer_params layer_params = {
        /*.layer_norm_eps =*/ hparams.layer_norm_eps,
        /*.use_c2p        =*/ deberta_use_c2p(hparams),
        /*.use_p2c        =*/ deberta_use_p2c(hparams),
        /*.center_pos_key =*/ true,
    };
    return layer_params;
}

std::vector<ggml_tensor*> omni_deberta_build_pos_keys(ggml_context* ctx, const omni_deberta_model* model) {
    const auto& hparams = model->hparams;
    const deberta_layer_params layer_params = omni_deberta_layer_params(hparams);
    std::vector<ggml_tensor*> keys;
    if (!layer_params.use_c2p) return keys;

    ggml_tensor* rel_emb = omni_deberta_rel_embeddings(ctx, model);
    for (int il = 0; il < hparams.num_hidden_layers; il++) {
        const std::string prefix = "encoder.layer." + std::to_string(il) + ".";
        keys.push_back(deberta_build_pos_key(ctx, layer_params, rel_emb,
            model->tensors.at(prefix + "attention.self.key_proj.weight"),
            model->tensors.at(prefix + "attention.self.key_proj.bias"),
            deberta_att_span(hparams)));
    }
    return keys;
}

ggml_tensor* omni_deberta_build_graph_in_ctx(
    ggml_context* ctx,
    const omni_deberta_ctx* octx,
    ggml_tensor* input_ids,
    ggml_tensor* attn_mask,
    int batch_size,
    int seq_len
) {
    const auto& hparams = octx->model.hparams;
    const auto& tensors = octx->model.tensors;
    const int n_heads = hparams.num_attention_heads;
    const int head_dim = hparams.hidden_size / n_heads;
    const int att_span = deberta_att_span(hparams);
    const int n_tokens = seq_len * batch_size;

    // inputs (filled in setInputs)
    ggml_tensor* modality_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(modality_ids, "omni_modality_ids");
    ggml_set_input(modality_ids);

    ggml_tensor* token_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, seq_len, batch_size);
    ggml_set_name(token_mask, "omni_token_mask");
    ggml_set_input(token_mask);

    ggml_tensor* c2p_idx = nullptr;
    ggml_tensor* c2p_idx_2d = nullptr;
    if (deberta_use_c2p(hparams)) {
        c2p_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, deberta_rel_pos_rows(seq_len));
        ggml_set_name(c2p_idx, "omni_c2p_idx");
        ggml_set_input(c2p_idx);

        if (octx->positions_2d) {
            c2p_idx_2d = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, seq_len, seq_len, batch_size);
            ggml_set_name(c2p_idx_2d, "omni_c2p_idx_2d");
            ggml_set_input(c2p_idx_2d);
        }
    }

    ggml_tensor* p2c_idx = nullptr;
    if (deberta_use_p2c(hparams)) {
        p2c_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, deberta_rel_pos_rows(seq_len));
        ggml_set_name(p2c_idx, "omni_p2c_idx");
        ggml_set_input(p2c_idx);
    }

    ggml_tensor* expert_order = nullptr;
    ggml_tensor* expert_inverse = nullptr;
    if (octx->routing->single_expert() < 0) {
        expert_order = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(expert_order, "omni_expert_order");
        ggml_set_input(expert_order);

        expert_inverse = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(expert_inverse, "omni_expert_inverse");
        ggml_set_input(expert_inverse);
    }

    ggml_tensor* patches = nullptr;
    ggml_tensor* embed_index = nullptr;
    if (octx->n_images > 0) {
        const int64_t patch_dim = tensors.at("embeddings.image_stem.patch_proj.weight")->ne[0];  // channels * patch^2
        const int64_t grid = tensors.at("embeddings.image_stem.row_embeddings.weight")->ne[1];
        patches = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, patch_dim, grid * grid, octx->n_images);
        ggml_set_name(patches, "omni_patches");
        ggml_set_input(patches);
    }

    ggml_tensor* audio_features = nullptr;
    ggml_tensor* audio_mask = nullptr;
    ggml_tensor* audio_token_index = nullptr;
    if (octx->n_clips > 0) {
        audio_features = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, octx->n_mel_bins, octx->n_frames, 1, octx->n_clips);
        ggml_set_name(audio_features, "omni_audio_features");
        ggml_set_input(audio_features);

        const int frames_conv1 = (octx->n_frames - 1) / 2 + 1; // HF mask[:, ::2]
        audio_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, frames_conv1, octx->n_clips);
        ggml_set_name(audio_mask, "omni_audio_mask");
        ggml_set_input(audio_mask);

        audio_token_index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, octx->n_audio_tokens);
        ggml_set_name(audio_token_index, "omni_audio_token_index");
        ggml_set_input(audio_token_index);
    }

    if (patches || audio_features) {
        embed_index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(embed_index, "omni_embed_index");
        ggml_set_input(embed_index);
    }

    ggml_tensor* x = omni_deberta_build_batch_embeddings(ctx, octx, input_ids, modality_ids, token_mask,
        patches, audio_features, audio_mask, audio_token_index, embed_index, batch_size, seq_len);

    ggml_tensor* rel_emb = omni_deberta_rel_embeddings(ctx, &octx->model);

    deberta_layer_params layer_params = omni_deberta_layer_params(hparams);
    layer_params.c2p_first = octx->c2p_first;
    layer_params.c2p_rows = octx->c2p_rows;
    layer_params.cpu_gather = octx->cpu_gather;

    for (int il = 0; il < hparams.num_hidden_layers; il++) {
        const std::string prefix = "encoder.layer." + std::to_string(il) + ".";
        deberta_attn_tensors attn_tensors = {
            /*.q_w   =*/ tensors.at(prefix + "attention.self.query_proj.weight"),
            /*.q_b   =*/ tensors.at(prefix + "attention.self.query_proj.bias"),
            /*.k_w   =*/ tensors.at(prefix + "attention.self.key_proj.weight"),
            /*.k_b   =*/ tensors.at(prefix + "attention.self.key_proj.bias"),
            /*.v_w   =*/ tensors.at(prefix + "attention.self.value_proj.weight"),
            /*.v_b   =*/ tensors.at(prefix + "attention.self.value_proj.bias"),
            /*.out_w =*/ tensors.at(prefix + "attention.output.dense.weight"),
            /*.out_b =*/ tensors.at(prefix + "attention.output.dense.bias"),
            /*.ln_w  =*/ tensors.at(prefix + "attention.output.LayerNorm.weight"),
            /*.ln_b  =*/ tensors.at(prefix + "attention.output.LayerNorm.bias"),
        };
        // computed at load: omni_deberta_build_pos_keys
        if (layer_params.use_c2p)
            attn_tensors.pos_key = tensors.at(prefix + "attention.self.pos_key");

        // HF OmniDebertaEncoder: with images, the layers of relative_2d_layers take the 2-D positions
        const bool grid_layer = c2p_idx_2d && std::find(octx->relative_2d_layers.begin(), octx->relative_2d_layers.end(), il + 1) != octx->relative_2d_layers.end();
        x = deberta_build_batch_attention(
            ctx,
            layer_params,
            x,
            attn_mask,
            attn_tensors,
            rel_emb,
            grid_layer ? c2p_idx_2d : c2p_idx,
            p2c_idx,
            n_heads,
            head_dim,
            seq_len,
            att_span
        );

        x = omni_deberta_build_batch_experts(ctx, octx, layer_params, x, expert_order, expert_inverse, il);
    }
    return ggml_named_output(ctx, x, "last_hidden_state");
}
