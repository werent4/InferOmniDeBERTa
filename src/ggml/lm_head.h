#pragma once
#include "types.h"
#include "weights.h"
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaLMHead at the [MASK] tokens of the batch: dense -> GELU -> LayerNorm -> word_embeddings^T + bias
// -> "mask_logits" [vocab, masks], the masks in reading order (sequence by sequence)
class LMHead {
public:
    // word_embeddings: the decoder, a weight of the encoder (Encoder::wordEmbeddings)
    LMHead(const std::string& path, ggml_tensor* word_embeddings, int mask_token_id, float layer_norm_eps);
    ~LMHead();

    void allocateAndLoad(ggml_backend_t backend);
    // false: the batch has no [MASK] token (nor lm_head_positions)
    bool prepare(const InferInput& input);
    void build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs);
    void setInputs(ggml_cgraph* gf);
    size_t maxNodes() const { return 32; }

private:
    std::string m_path;
    ggml_tensor* m_wordEmbeddings;
    int m_maskTokenId;
    float m_layerNormEps;
    ggml_weights_file m_weights;

    std::vector<int32_t> m_rows; // the [MASK] tokens of the batch in [seq * batch]
};

} // namespace omni
