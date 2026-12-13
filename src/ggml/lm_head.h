#pragma once
#include "types.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <map>
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaLMHead at the [MASK] tokens of the batch: dense -> GELU -> LayerNorm -> word_embeddings^T + bias
// -> "mask_logits" [vocab, masks], the masks in reading order (sequence by sequence)
class LMHead {
public:
    // word_embeddings: the decoder, a weight of the encoder (Encoder::wordEmbeddings)
    LMHead(const std::map<std::string, ggml_tensor*>& tensors, ggml_tensor* word_embeddings, int mask_token_id, float layer_norm_eps);

    // false: the batch has no [MASK] token (nor lm_head_positions)
    bool prepare(const InferInput& input);
    void build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs);
    void setInputs(ggml_cgraph* gf);
    size_t maxNodes() const { return 32; }

private:
    std::map<std::string, ggml_tensor*> m_tensors; // of the GGUF file (omni::Weights)
    ggml_tensor* m_wordEmbeddings;
    int m_maskTokenId;
    float m_layerNormEps;

    std::vector<int32_t> m_rows; // the [MASK] tokens of the batch in [seq * batch]
};

} // namespace omni
