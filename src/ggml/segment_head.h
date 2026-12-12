#pragma once
#include "types.h"
#include "weights.h"
#include <string>
#include <vector>

namespace omni {

// HF OmniDebertaForImageSegmentation: [SEGMENT] query . image patches -> "logits" [patches, batch];
// with the box head "pred_boxes" [4, patches, batch]
class SegmentHead {
public:
    SegmentHead(
        const std::string& path,
        int segment_token_id,
        int image_token_id,
        int image_size,
        int patch_size,
        int head_dim,
        bool box_head,
        float layer_norm_eps
    );
    ~SegmentHead();

    void allocateAndLoad(ggml_backend_t backend);
    // false: the batch does not take this head
    bool prepare(const InferInput& input);
    void build(ggml_context* ctx, ggml_tensor* hidden, std::vector<ggml_tensor*>& outputs);
    void setInputs(ggml_cgraph* gf);
    size_t maxNodes() const { return 96; }

private:
    // LayerNorm -> fc1 -> GELU -> fc2
    ggml_tensor* mlp(ggml_context* ctx, ggml_tensor* x, const std::string& prefix) const;

    std::string m_path;
    int m_segmentTokenId;
    int m_imageTokenId;
    int m_patchSize;
    int m_grid;
    int m_headDim;
    bool m_boxHead;
    float m_layerNormEps;
    ggml_weights_file m_weights;

    // the batch the graph is built for
    std::vector<int32_t> m_queryRows;  // [batch]: the first [SEGMENT] of every sequence in [seq * batch]
    std::vector<int32_t> m_patchRows;  // [grid^2 * batch]: the patches of every sequence in [seq * batch]
    std::vector<float> m_centers;      // [4, grid^2]: (x, y, x, y) of the center of every patch in pixels
};

} // namespace omni
