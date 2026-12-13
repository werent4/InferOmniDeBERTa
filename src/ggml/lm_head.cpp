#include "lm_head.h"
#include "ggml_utils.h"
#include <stdexcept>

namespace omni {

LMHead::LMHead(const std::string& path, ggml_tensor* word_embeddings, int mask_token_id, float layer_norm_eps)
    : m_path(path)
    , m_wordEmbeddings(word_embeddings)
    , m_maskTokenId(mask_token_id)
    , m_layerNormEps(layer_norm_eps)
{
    std::string error;
    if (!ggml_weights_file_create(path, m_weights, error))
        throw std::runtime_error("LMHead: failed to read " + path + ": " + error);
    for (const char* name : { "lm_head.dense.weight", "lm_head.dense.bias", "lm_head.LayerNorm.weight", "lm_head.LayerNorm.bias", "lm_head.bias" }) {
        if (m_weights.tensors.find(name) == m_weights.tensors.end())
            throw std::runtime_error(std::string("LMHead: ") + path + " has no " + name);
    }
}

LMHead::~LMHead() {
    ggml_weights_file_free(m_weights);
}

void LMHead::allocateAndLoad(ggml_backend_t backend) {
    std::string error;
    if (!ggml_weights_file_load(m_path, m_weights, backend, error))
        throw std::runtime_error("LMHead: failed to load " + m_path + ": " + error);
}

bool LMHead::prepare(const InferInput& input) {
    m_rows.clear();
    for (size_t b = 0; b < input.input_ids.size(); b++) {
        const auto& ids = input.input_ids[b];
        if (!input.lm_head_positions.empty()) {
            for (int t : input.lm_head_positions[b]) m_rows.push_back((int32_t)(b * ids.size() + t));
            continue;
        }
        for (size_t t = 0; t < ids.size(); t++)
            if (ids[t] == m_maskTokenId) m_rows.push_back((int32_t)(b * ids.size() + t));
    }
    return !m_rows.empty();
}

void LMHead::build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs) {
    const auto& t = m_weights.tensors; // hidden: [hidden, seq, batch]

    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, m_rows.size());
    ggml_set_name(rows, "lm_head_mask_rows");
    ggml_set_input(rows);

    ggml_tensor* src = ggml_is_contiguous(hidden) ? hidden : ggml_cont(ctx, hidden);
    ggml_tensor* x = ggml_get_rows(ctx, ggml_reshape_2d(ctx, src, hidden->ne[0], hidden->ne[1] * hidden->ne[2]), rows); // [hidden, masks]

    x = ggml_add(ctx, ggml_mul_mat(ctx, t.at("lm_head.dense.weight"), x), t.at("lm_head.dense.bias")); // [embedding_size, masks]
    x = ggml_unary(ctx, x, GGML_UNARY_OP_GELU_ERF);
    x = ggml_norm(ctx, x, m_layerNormEps);
    x = ggml_add(ctx, ggml_mul(ctx, x, t.at("lm_head.LayerNorm.weight")), t.at("lm_head.LayerNorm.bias"));
    x = ggml_add(ctx, ggml_mul_mat(ctx, m_wordEmbeddings, x), t.at("lm_head.bias")); // [vocab, masks]

    outputs.push_back(ggml_named_output(ctx, x, "mask_logits"));
}

void LMHead::setInputs(ggml_cgraph* gf) {
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "lm_head_mask_rows"), m_rows.data(), 0, m_rows.size() * sizeof(int32_t));
}

} // namespace omni
