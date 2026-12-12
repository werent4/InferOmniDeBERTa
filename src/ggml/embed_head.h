#pragma once
#include "types.h"
#include "weights.h"
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaModel.pooler (embed task): the state of the first [EMBED] (embed_token_pooling) or of [CLS]
// -> Linear -> L2 normalize -> "pooler_output" [hidden, batch]
class EmbedHead {
public:
    EmbedHead(const std::string& path, bool token_pooling, int embed_token_id);
    ~EmbedHead();

    void allocateAndLoad(ggml_backend_t backend);
    // false: the batch does not take this head
    bool prepare(const InferInput& input);
    void build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs);
    void setInputs(ggml_cgraph* gf);
    size_t maxNodes() const { return 32; }

private:
    std::string m_path;
    bool m_tokenPooling;
    int m_embedTokenId;
    ggml_weights_file m_weights;

    std::vector<int32_t> m_rows; // token pooling: the pooled row of every sequence in [seq * batch]
};

} // namespace omni
