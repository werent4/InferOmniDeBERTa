#include "segment_head.h"
#include "ggml_utils.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>

namespace omni {

SegmentHead::SegmentHead(
    const std::string& path,
    int segment_token_id,
    int image_token_id,
    int image_size,
    int patch_size,
    int head_dim,
    bool box_head,
    float layer_norm_eps
)
    : m_path(path)
    , m_segmentTokenId(segment_token_id)
    , m_imageTokenId(image_token_id)
    , m_patchSize(patch_size)
    , m_grid(image_size / patch_size)
    , m_headDim(head_dim)
    , m_boxHead(box_head)
    , m_layerNormEps(layer_norm_eps)
{
    std::string error;
    if (!ggml_weights_file_create(path, m_weights, error))
        throw std::runtime_error("SegmentHead: failed to read " + path + ": " + error);

    std::vector<std::string> prefixes;
    if (m_headDim > 0) prefixes = { "segment_query.", "segment_key." };
    if (m_boxHead) prefixes.push_back("segment_box.");
    for (const auto& prefix : prefixes) {
        for (const char* name : { "layer_norm.weight", "layer_norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias" }) {
            if (m_weights.tensors.find(prefix + name) == m_weights.tensors.end())
                throw std::runtime_error("SegmentHead: " + path + " has no " + prefix + name);
        }
    }

    // row-major patches
    m_centers.resize(4 * m_grid * m_grid);
    for (int p = 0; p < m_grid * m_grid; p++) {
        const float x = (p % m_grid + 0.5f) * m_patchSize;
        const float y = (p / m_grid + 0.5f) * m_patchSize;
        m_centers[4 * p + 0] = x;
        m_centers[4 * p + 1] = y;
        m_centers[4 * p + 2] = x;
        m_centers[4 * p + 3] = y;
    }
}

SegmentHead::~SegmentHead() {
    ggml_weights_file_free(m_weights);
}

void SegmentHead::allocateAndLoad(ggml_backend_t backend) {
    std::string error;
    if (!ggml_weights_file_load(m_path, m_weights, backend, error))
        throw std::runtime_error("SegmentHead: failed to load " + m_path + ": " + error);
}

bool SegmentHead::prepare(const InferInput& input) {
    if (input.task != Task::SEGMENT) return false;

    const int batch_size = input.input_ids.size();
    const int n_patches = m_grid * m_grid;
    m_queryRows.resize(batch_size);
    m_patchRows.clear();
    m_patchRows.reserve((size_t)n_patches * batch_size);
    for (int b = 0; b < batch_size; b++) {
        const auto& ids = input.input_ids[b];
        const int seq_len = ids.size();
        // as torch (input_ids == segment_token_id).int().argmax(1): the first occurrence, 0 without one
        auto it = std::find(ids.begin(), ids.end(), m_segmentTokenId);
        m_queryRows[b] = b * seq_len + (it != ids.end() ? (int)(it - ids.begin()) : 0);

        int patches = 0;
        for (int t = 0; t < seq_len; t++) {
            if (ids[t] != m_imageTokenId) continue;
            m_patchRows.push_back(b * seq_len + t);
            patches++;
        }
        if (patches != n_patches)
            throw std::runtime_error("SegmentHead: every sequence must hold exactly one image for referring segmentation, "
                "sequence " + std::to_string(b) + " has " + std::to_string(patches) + " image patches");
    }
    return true;
}

ggml_tensor* SegmentHead::mlp(ggml_context* ctx, ggml_tensor* x, const std::string& prefix) const {
    const auto& t = m_weights.tensors;
    x = ggml_norm(ctx, x, m_layerNormEps);
    x = ggml_add(ctx, ggml_mul(ctx, x, t.at(prefix + "layer_norm.weight")), t.at(prefix + "layer_norm.bias"));
    x = ggml_add(ctx, ggml_mul_mat(ctx, t.at(prefix + "fc1.weight"), x), t.at(prefix + "fc1.bias"));
    x = ggml_unary(ctx, x, GGML_UNARY_OP_GELU_ERF);
    return ggml_add(ctx, ggml_mul_mat(ctx, t.at(prefix + "fc2.weight"), x), t.at(prefix + "fc2.bias"));
}

void SegmentHead::build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs) {
    // hidden: [hidden, seq, batch]
    const int64_t hidden_size = hidden->ne[0];
    const int64_t batch_size = hidden->ne[2];
    const int64_t n_patches = (int64_t)m_grid * m_grid;

    ggml_tensor* query_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch_size);
    ggml_set_name(query_rows, "segment_query_rows");
    ggml_set_input(query_rows);
    ggml_tensor* patch_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_patches * batch_size);
    ggml_set_name(patch_rows, "segment_patch_rows");
    ggml_set_input(patch_rows);

    ggml_tensor* src = ggml_is_contiguous(hidden) ? hidden : ggml_cont(ctx, hidden);
    ggml_tensor* flat = ggml_reshape_2d(ctx, src, hidden_size, hidden->ne[1] * batch_size);
    ggml_tensor* query = ggml_get_rows(ctx, flat, query_rows);   // [hidden, batch]
    ggml_tensor* patches = ggml_get_rows(ctx, flat, patch_rows); // [hidden, patches * batch]

    // patches . query / sqrt(width of the query)
    ggml_tensor* q = m_headDim > 0 ? mlp(ctx, query, "segment_query.") : query;
    ggml_tensor* k = m_headDim > 0 ? mlp(ctx, patches, "segment_key.") : patches;
    const int64_t width = q->ne[0];
    k = ggml_reshape_3d(ctx, k, width, n_patches, batch_size);
    q = ggml_reshape_3d(ctx, q, width, 1, batch_size);
    ggml_tensor* logits = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / std::sqrt((float)width)); // [patches, 1, batch]
    logits = ggml_reshape_2d(ctx, logits, n_patches, batch_size);

    outputs.push_back(ggml_named_output(ctx, logits, "logits"));

    // HF get_segment_boxes: distances to the box sides exp(head + log 2) * patch, from the patch center
    if (m_boxHead) {
        ggml_tensor* centers = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n_patches);
        ggml_set_name(centers, "segment_centers");
        ggml_set_input(centers);
        ggml_tensor* signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_set_name(signs, "segment_signs");
        ggml_set_input(signs);

        ggml_tensor* distance = mlp(ctx, patches, "segment_box.");                           // [4, patches * batch]
        distance = ggml_scale(ctx, ggml_exp(ctx, ggml_scale_bias(ctx, distance, 1.0f, std::log(2.0f))), (float)m_patchSize);
        distance = ggml_reshape_3d(ctx, distance, 4, n_patches, batch_size);
        ggml_tensor* boxes = ggml_add(ctx, ggml_mul(ctx, distance, signs), centers);          // (x0, y0, x1, y1)
        outputs.push_back(ggml_named_output(ctx, boxes, "pred_boxes"));
    }
}

void SegmentHead::setInputs(ggml_cgraph* gf) {
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "segment_query_rows"), m_queryRows.data(), 0, m_queryRows.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "segment_patch_rows"), m_patchRows.data(), 0, m_patchRows.size() * sizeof(int32_t));
    if (m_boxHead) {
        static const float signs[4] = { -1.0f, -1.0f, 1.0f, 1.0f };
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "segment_centers"), m_centers.data(), 0, m_centers.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "segment_signs"), signs, 0, sizeof(signs));
    }
}

} // namespace omni
