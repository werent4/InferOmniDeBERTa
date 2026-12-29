#pragma once
#include "omni_deberta.h"
#include "types.h"
#include <map>
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaModel: embeddings (+ image / audio stems), the encoder layers with the modal experts
class Encoder {
public:
    // tensors: those of the GGUF file (omni::Weights), with the stems and experts of the modalities
    Encoder(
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
    );
    ~Encoder();

    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // as HF _keys_to_ignore_on_load_unexpected: the tensors of the stems and experts of the modalities the model is
    // not built for (Weights::createTensors skip)
    static std::vector<std::string> skippedTensors(const std::vector<Modality>& modalities);
    // the embeddings the graph reads by ggml_get_rows, not as the weights of mul_mat (Weights::createTensors gathered)
    static std::vector<std::string> gatheredTensors();

    // modality ids, token mask, expert routing, media placeholder rows and 2-D indices of the batch
    // (host side, uploaded in setInputs)
    void prepare(const InferInput& input);

    // the graph inputs ("input_ids", "attention_masks", omni_*) of the batch -> last_hidden_state [hidden, seq, batch]
    ggml_tensor* build(ggml_context* ctx, int seq_len, int batch_size);

    void setInputs(ggml_cgraph* gf, const InferInput& input);

    // the ops other than the matmuls run on the CPU backend (Device CPU, BLAS): c2p and the softmax of the
    // attention are one custom op, and c2p of the token order takes the rows of the relative positions of the sequence
    // only
    void setCpuGather(bool cpu_gather) { m_cpuGather = cpu_gather; m_cached_seq = 0; }

    // the c2p keys of the relative positions of every layer (omni_deberta_build_pos_keys): they depend on the weights
    // only, computed once by sched with the kernels of the forward pass and kept in a buffer of backend
    void precomputePosKeys(ggml_backend_sched_t sched, ggml_backend_t backend);
    size_t maxNodes() const { return OMNI_DEBERTA_MAX_NODES; }

    // the decoder of the LM head (tied to the word embeddings)
    ggml_tensor* wordEmbeddings() const { return m_model.tensors.at("embeddings.word_embeddings.weight"); }

private:
    void precomputeIndices(int seq_len);
    // c2p gather indices of the 2-D positions of every sequence (HF get_positions_2d), from m_modalityIds
    void computeGridIndices(int seq_len, int batch_size);
    // pixel_values [n_images, channels, height, width] -> the values of every patch in (row, column, channel) order
    std::vector<float> patchify(const std::vector<float>& pixel_values) const;

    int m_imageTokenId;
    int m_audioTokenId;
    bool m_modalExperts;
    std::vector<int> m_expertRoutedTokenIds;
    int m_imageSize;
    int m_patchSize;
    int m_numChannels;
    std::vector<int> m_relative2dLayers;
    int m_relative2dStride;
    int m_numMelBins;
    omni_deberta_model m_model;
    ggml_context* m_posKeyCtx = nullptr; // the c2p keys of precomputePosKeys, in m_model.tensors
    ggml_backend_buffer_t m_posKeyBuffer = nullptr;

    // relative position indices [deberta_rel_pos_rows], cached per seq_len
    std::vector<int32_t> m_c2pIdx;
    std::vector<int32_t> m_p2cIdx; // only with p2c
    int m_cached_seq = 0;
    bool m_cpuGather = false;
    int m_c2pFirst = 0; // m_cpuGather: m_c2pIdx are from row m_c2pFirst of rel_embeddings
    int m_c2pRows = 0;

    // the batch the graph is built for
    std::vector<int32_t> m_modalityIds; // [seq * batch]
    std::vector<float> m_tokenMask;     // [seq * batch]
    bool m_padded = false;              // a token of the batch is padding: the graph adds the attention mask
    omni_deberta_routing m_routing;
    int m_nImages = 0;
    int m_nClips = 0;
    int m_nFrames = 0;                       // mel frames of the longest clip
    std::vector<float> m_audioMask;          // [n_clips * frames after conv1], 1 for the real frames
    std::vector<int32_t> m_audioTokenIndex;  // the real audio tokens in the stem output [clip tokens * n_clips]
    std::vector<int32_t> m_embedIndex;       // [seq * batch], only with media: row in [token embeddings; patches; audio tokens]
    std::vector<int32_t> m_c2pIdx2d;         // [seq * seq * batch], only with images and relative_2d_layers
};

} // namespace omni
