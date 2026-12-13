#pragma once
#include "types.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <map>
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaModel.pooler (embed task): the state of the first [EMBED] (embed_token_pooling) or of [CLS]
// -> Linear -> L2 normalize -> "pooler_output" [hidden, batch]
class EmbedHead {
public:
    EmbedHead(const std::map<std::string, ggml_tensor*>& tensors, bool token_pooling, int embed_token_id);

    // false: the batch does not take this head
    bool prepare(const InferInput& input);
    void build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs);
    void setInputs(ggml_cgraph* gf);
    size_t maxNodes() const { return 32; }

private:
    std::map<std::string, ggml_tensor*> m_tensors; // of the GGUF file (omni::Weights)
    bool m_tokenPooling;
    int m_embedTokenId;

    std::vector<int32_t> m_rows; // token pooling: the pooled row of every sequence in [seq * batch]
};

} // namespace omni
