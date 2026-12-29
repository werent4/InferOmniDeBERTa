#include "encoder.h"
#include "ggml_utils.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <stdexcept>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#include "ggml-cpu.h"
#include "ggml-alloc.h"

namespace omni {

Encoder::Encoder(
    const std::map<std::string, ggml_tensor*>& tensors,
    const deberta_hparams& hparams,
    int image_token_id,
    int audio_token_id,
    bool modal_experts,
    const std::vector<int>& expert_routed_token_ids,
    int image_size,
    int patch_size,
    int num_channels,
    const std::vector<int>& relative_2d_layers,
    int relative_2d_stride,
    int num_mel_bins,
    const std::vector<Modality>& modalities
)
    : m_imageTokenId(image_token_id)
    , m_audioTokenId(audio_token_id)
    , m_modalExperts(modal_experts)
    , m_expertRoutedTokenIds(expert_routed_token_ids)
    , m_imageSize(image_size)
    , m_patchSize(patch_size)
    , m_numChannels(num_channels)
    , m_relative2dLayers(relative_2d_layers)
    , m_relative2dStride(relative_2d_stride)
    , m_numMelBins(num_mel_bins)
{
    if (!m_relative2dLayers.empty() && m_relative2dStride < m_imageSize / m_patchSize)
        throw std::invalid_argument("Encoder: relative_2d_stride " + std::to_string(m_relative2dStride)
            + " is less than the number of patch columns " + std::to_string(m_imageSize / m_patchSize));

    m_model.tensors = tensors;
    m_model.hparams = hparams;
    std::string error;
    if (!deberta_check_hparams(m_model.hparams, error) || !omni_deberta_check_tensors(&m_model, error))
        throw std::runtime_error("Encoder: " + error);

    for (Modality modality : modalities) {
        if (modality == Modality::TEXT) continue;
        if (m_model.tensors.find("embeddings." + to_string(modality) + "_stem.layer_norm.weight") == m_model.tensors.end())
            throw std::runtime_error("Encoder: the model file has no " + to_string(modality) + " stem");
    }
}

Encoder::~Encoder() {
    if (m_posKeyBuffer) ggml_backend_buffer_free(m_posKeyBuffer);
    if (m_posKeyCtx) ggml_free(m_posKeyCtx);
}

void Encoder::precomputePosKeys(ggml_backend_sched_t sched, ggml_backend_t backend) {
    if (m_posKeyCtx) throw std::logic_error("Encoder: the c2p keys are computed already");

    const size_t buf_size = ggml_tensor_overhead() * OMNI_DEBERTA_MAX_NODES
                          + ggml_graph_overhead_custom(OMNI_DEBERTA_MAX_NODES, false);
    std::vector<uint8_t> buf(buf_size);
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ buf.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context* ctx = ggml_init(params);
    if (!ctx) throw std::runtime_error("Encoder: failed to init the context of the c2p keys");

    const std::vector<ggml_tensor*> keys = omni_deberta_build_pos_keys(ctx, &m_model);
    if (keys.empty()) {
        ggml_free(ctx);
        return;
    }
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, OMNI_DEBERTA_MAX_NODES, false);
    for (ggml_tensor* key : keys) {
        ggml_set_output(key);
        ggml_build_forward_expand(gf, key);
    }

    // one tensor per layer, in a buffer of the backend of the weights
    struct ggml_init_params key_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * keys.size(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    m_posKeyCtx = ggml_init(key_params);
    std::vector<ggml_tensor*> stored;
    for (size_t il = 0; il < keys.size(); il++) {
        stored.push_back(ggml_dup_tensor(m_posKeyCtx, keys[il]));
        ggml_set_name(stored.back(), ("encoder.layer." + std::to_string(il) + ".attention.self.pos_key").c_str());
    }
    m_posKeyBuffer = ggml_backend_alloc_ctx_tensors(m_posKeyCtx, backend);

    std::string error;
    if (!m_posKeyBuffer) {
        error = "failed to allocate the c2p keys";
    } else if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        error = "failed to allocate the graph of the c2p keys";
    } else if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        error = "failed to compute the c2p keys";
    } else {
        for (size_t il = 0; il < keys.size(); il++)
            ggml_backend_tensor_copy(keys[il], stored[il]);
    }
    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
    if (!error.empty()) throw std::runtime_error("Encoder: " + error);

    for (ggml_tensor* key : stored)
        m_model.tensors[ggml_get_name(key)] = key;
}

std::vector<std::string> Encoder::skippedTensors(const std::vector<Modality>& modalities) {
    std::vector<std::string> skip;
    for (Modality modality : { Modality::IMAGE, Modality::AUDIO }) {
        if (std::find(modalities.begin(), modalities.end(), modality) != modalities.end()) continue;
        const std::string name = to_string(modality);
        skip.push_back("embeddings." + name + "_stem.");
        skip.push_back("." + name + "_intermediate.");
        skip.push_back("." + name + "_output.");
    }
    return skip;
}

std::vector<std::string> Encoder::gatheredTensors() {
    return { "embeddings.word_embeddings.weight", "embeddings.modality_embeddings.weight" };
}

void Encoder::precomputeIndices(int seq_len) {
    if (m_cached_seq == seq_len) return;

    m_c2pIdx = deberta_rel_pos_indices(seq_len, m_model.hparams, false);
    // on the CPU backend c2p takes only the rows the relative positions of the sequence fall in (one range: the log
    // buckets past position_buckets / 2 make it shorter than 2 * seq - 1), a multiple of 4 for the matmul kernels
    m_c2pFirst = 0;
    m_c2pRows = 0;
    if (m_cpuGather) {
        const int n_pos = 2 * deberta_att_span(m_model.hparams);
        const auto used = std::minmax_element(m_c2pIdx.begin(), m_c2pIdx.begin() + 2 * seq_len - 1);
        const int lowest = *used.first;
        const int rows = std::min((*used.second - lowest + 1 + 3) / 4 * 4, n_pos);
        if (rows < deberta_rel_pos_rows(seq_len)) {
            m_c2pFirst = std::min(lowest, n_pos - rows);
            m_c2pRows = rows;
            for (int32_t& index : m_c2pIdx)
                index -= m_c2pFirst;
        }
    }
    m_p2cIdx.clear();
    if (deberta_use_p2c(m_model.hparams))
        m_p2cIdx = deberta_rel_pos_indices(seq_len, m_model.hparams, true);

    m_cached_seq = seq_len;
}

void Encoder::computeGridIndices(int seq_len, int batch_size) {
    m_c2pIdx2d.clear();
    // as OmniDebertaModel.forward: 2-D positions only for a batch with images
    if (m_nImages == 0 || m_relative2dLayers.empty()) return;
    if (deberta_use_p2c(m_model.hparams))
        throw std::runtime_error("Encoder: 2-D relative positions with p2c are not supported");

    const int grid = m_imageSize / m_patchSize;
    const int extra = m_relative2dStride - grid;
    m_c2pIdx2d.resize((size_t)seq_len * seq_len * batch_size);

    // |positions[i] - positions[j]| < seq_len + |extra| * (grid - 1) * (images + 1): the index of every difference, once
    const int max_position = seq_len + std::abs(extra) * (grid - 1) * (m_nImages + 1);
    std::vector<int32_t> rel_index(2 * max_position - 1);
    for (int rel = -(max_position - 1); rel < max_position; rel++)
        rel_index[rel + max_position - 1] = deberta_rel_pos_index(rel, m_model.hparams);

    std::vector<int> positions(seq_len);
    for (int b = 0; b < batch_size; b++) {
        // HF get_positions_2d: the patch at (row, column) of an image sits at first + row * stride + column,
        // whatever follows an image continues after its last patch
        int patches_before = 0;
        for (int t = 0; t < seq_len; t++) {
            const bool is_patch = m_modalityIds[t + b * seq_len] == OMNI_DEBERTA_IMAGE;
            const int finished = patches_before / (grid * grid);
            const int row = is_patch ? (patches_before % (grid * grid)) / grid : 0;
            positions[t] = t + extra * ((grid - 1) * finished + row);
            if (is_patch) patches_before++;
        }

        int32_t* ptr = m_c2pIdx2d.data() + (size_t)b * seq_len * seq_len;
        for (int i = 0; i < seq_len; i++)
            for (int j = 0; j < seq_len; j++)
                ptr[j + i * seq_len] = rel_index[positions[i] - positions[j] + max_position - 1];
    }
}

void Encoder::prepare(const InferInput& input) {
    // HF modality ids, not the omni::Modality enum
    const int text = OMNI_DEBERTA_TEXT;
    const int image = OMNI_DEBERTA_IMAGE;
    const int audio = OMNI_DEBERTA_AUDIO;

    if (input.input_ids.empty() || input.attention_mask.size() != input.input_ids.size())
        throw std::runtime_error("Encoder: input_ids and attention_mask must have the same, non-zero batch size");
    const int batch_size = input.input_ids.size();
    const int seq_len = input.input_ids[0].size();

    const int n_tokens = seq_len * batch_size;
    m_modalityIds.assign(n_tokens, text);
    m_tokenMask.assign(n_tokens, 0.0f);
    m_padded = false;
    std::vector<int> expert_ids(n_tokens, text);

    for (int b = 0; b < batch_size; b++) {
        const auto& ids = input.input_ids[b];
        const auto& mask = input.attention_mask[b];
        if ((int)ids.size() != seq_len || (int)mask.size() != seq_len)
            throw std::runtime_error("Encoder: the sequences of the batch must be padded to the same length");

        // HF get_modality_ids
        bool has_image = false, has_audio = false;
        for (int t = 0; t < seq_len; t++) {
            const int i = t + b * seq_len;
            if (ids[t] == m_imageTokenId) { m_modalityIds[i] = image; has_image = true; }
            else if (ids[t] == m_audioTokenId) { m_modalityIds[i] = audio; has_audio = true; }
            m_tokenMask[i] = mask[t] == 1 ? 1.0f : 0.0f;
            if (mask[t] != 1) m_padded = true;
        }

        // HF get_expert_routing: the routed special tokens go to the medium of their sequence
        const int medium = has_image ? image : (has_audio ? audio : text);
        for (int t = 0; t < seq_len; t++) {
            const int i = t + b * seq_len;
            if (!m_modalExperts) continue; // one feed-forward block: everything goes to the text expert
            const bool routed = m_modalityIds[i] == text &&
                std::find(m_expertRoutedTokenIds.begin(), m_expertRoutedTokenIds.end(), ids[t]) != m_expertRoutedTokenIds.end();
            expert_ids[i] = routed ? medium : m_modalityIds[i];
        }
    }

    // tokens sorted by expert (stable, as torch.argsort(stable=True)) and back
    m_routing.order.resize(n_tokens);
    std::iota(m_routing.order.begin(), m_routing.order.end(), 0);
    std::stable_sort(m_routing.order.begin(), m_routing.order.end(),
        [&](int32_t a, int32_t b) { return expert_ids[a] < expert_ids[b]; });
    m_routing.inverse.resize(n_tokens);
    for (int k = 0; k < n_tokens; k++)
        m_routing.inverse[m_routing.order[k]] = k;
    std::fill(std::begin(m_routing.counts), std::end(m_routing.counts), 0);
    for (int e : expert_ids)
        m_routing.counts[e]++;

    // a model built without a modality has no expert for it
    for (int e = 0; e < OMNI_DEBERTA_N_EXPERTS; e++) {
        if (m_routing.counts[e] == 0) continue;
        static const char* expert_tensor[OMNI_DEBERTA_N_EXPERTS] = {
            "encoder.layer.0.intermediate.dense.weight",
            "encoder.layer.0.image_intermediate.dense.weight",
            "encoder.layer.0.audio_intermediate.dense.weight",
        };
        static const char* expert_name[OMNI_DEBERTA_N_EXPERTS] = { "text", "image", "audio" };
        if (m_model.tensors.find(expert_tensor[e]) == m_model.tensors.end())
            throw std::runtime_error(std::string("Encoder: the model is built without the ") + expert_name[e] + " expert");
    }

    // HF masked_scatter: the k-th image placeholder (in reading order) takes the k-th patch of the images
    const size_t image_values = (size_t)m_numChannels * m_imageSize * m_imageSize;
    if (input.pixel_values.size() % image_values != 0)
        throw std::runtime_error("Encoder: pixel_values is not a whole number of "
            + std::to_string(m_numChannels) + "x" + std::to_string(m_imageSize) + "x" + std::to_string(m_imageSize) + " images");
    m_nImages = input.pixel_values.size() / image_values;
    const int grid = m_imageSize / m_patchSize;
    const int n_patches = m_nImages * grid * grid;
    if (m_nImages > 0) {
        if (m_model.tensors.find("embeddings.image_stem.patch_proj.weight") == m_model.tensors.end())
            throw std::runtime_error("Encoder: the model is built without the image modality");

        const int n_placeholders = std::count(m_modalityIds.begin(), m_modalityIds.end(), image);
        if (n_placeholders != n_patches)
            throw std::runtime_error("Encoder: got " + std::to_string(n_patches) + " image patches for "
                + std::to_string(n_placeholders) + " image placeholder tokens");
    }

    // HF OmniDebertaAudioStem: the real audio tokens of the clips, in order, fill the audio placeholders
    m_nClips = input.num_frames.size();
    m_nFrames = 0;
    m_audioMask.clear();
    m_audioTokenIndex.clear();
    if (m_nClips == 0 && !input.input_features.empty())
        throw std::runtime_error("Encoder: input_features without num_frames");
    if (m_nClips > 0) {
        if (m_model.tensors.find("embeddings.audio_stem.proj.weight") == m_model.tensors.end())
            throw std::runtime_error("Encoder: the model is built without the audio modality");
        const size_t clip_row = (size_t)m_nClips * m_numMelBins;
        if (input.input_features.empty() || input.input_features.size() % clip_row != 0)
            throw std::runtime_error("Encoder: input_features is not " + std::to_string(m_nClips)
                + " clips of " + std::to_string(m_numMelBins) + " mel bins");
        m_nFrames = input.input_features.size() / clip_row;

        // frames after conv1 (HF mask[:, ::2]) and tokens of a clip of n_frames frames after conv2
        const int frames_conv1 = (m_nFrames - 1) / 2 + 1;
        const int clip_tokens = (frames_conv1 - 1) / 2 + 1;
        m_audioMask.assign((size_t)m_nClips * frames_conv1, 0.0f);
        for (int c = 0; c < m_nClips; c++) {
            const int real = input.num_frames[c];
            if (real < 0 || real > m_nFrames)
                throw std::runtime_error("Encoder: clip " + std::to_string(c) + " has " + std::to_string(real)
                    + " real frames of " + std::to_string(m_nFrames));
            for (int k = 0; k < frames_conv1; k++)
                m_audioMask[(size_t)c * frames_conv1 + k] = 2 * k < real ? 1.0f : 0.0f;
            // HF OmniDebertaAudioStem.num_tokens
            const int tokens = real > 0 ? ((real - 1) / 2) / 2 + 1 : 0;
            for (int t = 0; t < tokens; t++)
                m_audioTokenIndex.push_back(c * clip_tokens + t);
        }

        const int n_placeholders = std::count(m_modalityIds.begin(), m_modalityIds.end(), audio);
        if (n_placeholders != (int)m_audioTokenIndex.size())
            throw std::runtime_error("Encoder: got " + std::to_string(m_audioTokenIndex.size()) + " audio tokens for "
                + std::to_string(n_placeholders) + " audio placeholder tokens");
    }

    // HF masked_scatter: the row of every token in [token embeddings; patches; audio tokens]
    m_embedIndex.clear();
    if (m_nImages > 0 || m_nClips > 0) {
        m_embedIndex.resize(n_tokens);
        int patch = 0, audio_token = 0;
        for (int i = 0; i < n_tokens; i++) {
            if (m_modalityIds[i] == image) m_embedIndex[i] = n_tokens + patch++;
            else if (m_modalityIds[i] == audio) m_embedIndex[i] = n_tokens + n_patches + audio_token++;
            else m_embedIndex[i] = i;
        }
    }

    precomputeIndices(seq_len);
    computeGridIndices(seq_len, batch_size);
}

void Encoder::setInputs(ggml_cgraph* gf, const InferInput& input) {
    const int seq_len    = input.input_ids[0].size();
    const int batch_size = input.input_ids.size();

    ggml_tensor* input_ids_t = ggml_graph_get_tensor(gf, "input_ids");
    for (int b = 0; b < batch_size; b++)
        ggml_backend_tensor_set(input_ids_t, input.input_ids[b].data(),
                                b * seq_len * sizeof(int32_t),
                                seq_len * sizeof(int32_t));

    ggml_tensor* mask_t = ggml_graph_get_tensor(gf, "attention_masks");
    if (mask_t) {
        std::vector<float> row(seq_len);
        for (int b = 0; b < batch_size; b++) {
            for (int j = 0; j < seq_len; j++)
                row[j] = input.attention_mask[b][j] == 1 ? 0.0f : -INFINITY;
            ggml_backend_tensor_set(mask_t, row.data(),
                                    b * seq_len * sizeof(float),
                                    seq_len * sizeof(float));
        }
    }

    ggml_tensor* modality_t = ggml_graph_get_tensor(gf, "omni_modality_ids");
    ggml_backend_tensor_set(modality_t, m_modalityIds.data(), 0, m_modalityIds.size() * sizeof(int32_t));

    ggml_tensor* token_mask_t = ggml_graph_get_tensor(gf, "omni_token_mask");
    ggml_backend_tensor_set(token_mask_t, m_tokenMask.data(), 0, m_tokenMask.size() * sizeof(float));

    ggml_tensor* c2p_t = ggml_graph_get_tensor(gf, "omni_c2p_idx");
    if (c2p_t)
        ggml_backend_tensor_set(c2p_t, m_c2pIdx.data(), 0, m_c2pIdx.size() * sizeof(int32_t));

    ggml_tensor* p2c_t = ggml_graph_get_tensor(gf, "omni_p2c_idx");
    if (p2c_t)
        ggml_backend_tensor_set(p2c_t, m_p2cIdx.data(), 0, m_p2cIdx.size() * sizeof(int32_t));

    ggml_tensor* c2p_2d_t = ggml_graph_get_tensor(gf, "omni_c2p_idx_2d");
    if (c2p_2d_t)
        ggml_backend_tensor_set(c2p_2d_t, m_c2pIdx2d.data(), 0, m_c2pIdx2d.size() * sizeof(int32_t));

    ggml_tensor* order_t = ggml_graph_get_tensor(gf, "omni_expert_order");
    if (order_t)
        ggml_backend_tensor_set(order_t, m_routing.order.data(), 0, m_routing.order.size() * sizeof(int32_t));

    ggml_tensor* inverse_t = ggml_graph_get_tensor(gf, "omni_expert_inverse");
    if (inverse_t)
        ggml_backend_tensor_set(inverse_t, m_routing.inverse.data(), 0, m_routing.inverse.size() * sizeof(int32_t));

    if (m_nImages > 0) {
        std::vector<float> patches = patchify(input.pixel_values);
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "omni_patches"), patches.data(), 0, patches.size() * sizeof(float));
    }

    if (m_nClips > 0) {
        // HF input_features * mask: the frames after the real ones of a clip are 0, whatever the padding value
        std::vector<float> features(input.input_features);
        for (int c = 0; c < m_nClips; c++) {
            const size_t first_padded = ((size_t)c * m_nFrames + input.num_frames[c]) * m_numMelBins;
            std::fill(features.begin() + first_padded, features.begin() + (size_t)(c + 1) * m_nFrames * m_numMelBins, 0.0f);
        }
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "omni_audio_features"), features.data(), 0, features.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "omni_audio_mask"), m_audioMask.data(), 0, m_audioMask.size() * sizeof(float));

        ggml_tensor* token_index_t = ggml_graph_get_tensor(gf, "omni_audio_token_index");
        ggml_backend_tensor_set(token_index_t, m_audioTokenIndex.data(), 0, m_audioTokenIndex.size() * sizeof(int32_t));
    }

    if (!m_embedIndex.empty()) {
        ggml_tensor* embed_index_t = ggml_graph_get_tensor(gf, "omni_embed_index");
        ggml_backend_tensor_set(embed_index_t, m_embedIndex.data(), 0, m_embedIndex.size() * sizeof(int32_t));
    }
}

std::vector<float> Encoder::patchify(const std::vector<float>& pixel_values) const {
    // (images, channels, grid, patch, grid, patch) -> (images, grid, grid, patch, patch, channels)
    const int grid = m_imageSize / m_patchSize;
    const int p = m_patchSize;
    const int channels = m_numChannels;
    const size_t plane = (size_t)m_imageSize * m_imageSize;

    std::vector<float> patches(pixel_values.size());
    size_t k = 0;
    for (int img = 0; img < m_nImages; img++) {
        const float* image = pixel_values.data() + (size_t)img * channels * plane;
        for (int row = 0; row < grid; row++)
            for (int column = 0; column < grid; column++)
                for (int py = 0; py < p; py++)
                    for (int px = 0; px < p; px++)
                        for (int c = 0; c < channels; c++)
                            patches[k++] = image[c * plane + (size_t)(row * p + py) * m_imageSize + column * p + px];
    }
    return patches;
}

ggml_tensor* Encoder::build(ggml_context* ctx, int seq_len, int batch_size) {
    // the expert groups and the image / audio stems shape the graph: prepared for this batch in prepare()
    if ((int)m_modalityIds.size() != seq_len * batch_size || m_cached_seq != seq_len)
        throw std::runtime_error("Encoder: prepare() was not called for this batch");

    ggml_tensor* input_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, seq_len, batch_size);
    ggml_set_name(input_ids, "input_ids");
    ggml_set_input(input_ids);

    // without padding the mask is all 0: the graph skips it
    ggml_tensor* attn_mask = nullptr;
    if (m_padded) {
        attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, batch_size);
        ggml_set_name(attn_mask, "attention_masks");
        ggml_set_input(attn_mask);
    }

    omni_deberta_ctx tmp_ctx;
    tmp_ctx.model = m_model;
    tmp_ctx.routing = &m_routing;
    tmp_ctx.n_images = m_nImages;
    tmp_ctx.positions_2d = !m_c2pIdx2d.empty();
    tmp_ctx.n_clips = m_nClips;
    tmp_ctx.n_frames = m_nFrames;
    tmp_ctx.n_mel_bins = m_numMelBins;
    tmp_ctx.n_audio_tokens = m_audioTokenIndex.size();
    tmp_ctx.relative_2d_layers = m_relative2dLayers;
    tmp_ctx.c2p_first = m_c2pFirst;
    tmp_ctx.c2p_rows = m_c2pRows;
    tmp_ctx.cpu_gather = m_cpuGather;

    ggml_tensor* out = omni_deberta_build_graph_in_ctx(ctx, &tmp_ctx, input_ids, attn_mask, batch_size, seq_len);
    if (!out)
        throw std::runtime_error("Encoder: failed to build graph");
    return out;
}

} // namespace omni
