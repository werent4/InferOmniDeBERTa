#include "embed_head.h"
#include "ggml_utils.h"
#include <algorithm>
#include <stdexcept>

namespace omni {

EmbedHead::EmbedHead(const std::string& path, bool token_pooling, int embed_token_id)
    : m_path(path)
    , m_tokenPooling(token_pooling)
    , m_embedTokenId(embed_token_id)
{
    if (m_tokenPooling && m_embedTokenId < 0)
        throw std::invalid_argument("EmbedHead: token pooling needs a token id");
    std::string error;
    if (!ggml_weights_file_create(path, m_weights, error))
        throw std::runtime_error("EmbedHead: failed to read " + path + ": " + error);
    for (const char* name : { "pooler.weight", "pooler.bias" }) {
        if (m_weights.tensors.find(name) == m_weights.tensors.end())
            throw std::runtime_error(std::string("EmbedHead: ") + path + " has no " + name);
    }
}

EmbedHead::~EmbedHead() {
    ggml_weights_file_free(m_weights);
}

void EmbedHead::allocateAndLoad(ggml_backend_t backend) {
    std::string error;
    if (!ggml_weights_file_load(m_path, m_weights, backend, error))
        throw std::runtime_error("EmbedHead: failed to load " + m_path + ": " + error);
}

bool EmbedHead::prepare(const InferInput& input) {
    if (input.task != Task::EMBED) return false;
    if (!m_tokenPooling) return true;

    // as torch (input_ids == token).int().argmax(1): the first occurrence, 0 without one
    m_rows.resize(input.input_ids.size());
    for (size_t b = 0; b < input.input_ids.size(); b++) {
        const auto& ids = input.input_ids[b];
        auto it = std::find(ids.begin(), ids.end(), m_embedTokenId);
        m_rows[b] = (int32_t)(b * ids.size() + (it != ids.end() ? it - ids.begin() : 0));
    }
    return true;
}

void EmbedHead::build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs) {
    const int hidden_size = hidden->ne[0];
    const int seq_len = hidden->ne[1];
    const int batch_size = hidden->ne[2];

    ggml_tensor* pooled = nullptr;
    if (m_tokenPooling) {
        ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch_size);
        ggml_set_name(rows, "pooler_token_rows");
        ggml_set_input(rows);

        ggml_tensor* src = ggml_is_contiguous(hidden) ? hidden : ggml_cont(ctx, hidden);
        ggml_tensor* flat = ggml_reshape_2d(ctx, src, hidden_size, seq_len * batch_size);
        pooled = ggml_get_rows(ctx, flat, rows); // [hidden, batch]
    } else {
        // the first token
        pooled = ggml_view_2d(ctx, hidden, hidden_size, batch_size, hidden->nb[2], 0);
        pooled = ggml_cont(ctx, pooled); // [hidden, batch]
    }

    ggml_tensor* x = ggml_mul_mat(ctx, m_weights.tensors.at("pooler.weight"), pooled);
    x = ggml_add(ctx, x, m_weights.tensors.at("pooler.bias"));
    x = ggml_l2_norm(ctx, x, 1e-12f); // F.normalize

    outputs.push_back(ggml_named_output(ctx, x, "pooler_output"));
}

void EmbedHead::setInputs(ggml_cgraph* gf) {
    if (!m_tokenPooling) return;
    ggml_tensor* rows = ggml_graph_get_tensor(gf, "pooler_token_rows");
    ggml_backend_tensor_set(rows, m_rows.data(), 0, m_rows.size() * sizeof(int32_t));
}

} // namespace omni
