#pragma once
#include "types.h"
#include "weights.h"
#include "encoder.h"
#include "embed_head.h"
#include "segment_head.h"
#include "lm_head.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <memory>

namespace omni {

// the ggml side of the model: the backends (CPU + CUDA / Metal / BLAS), the weights of the encoder and the heads, and one
// forward pass per batch: encoder -> the heads the batch takes (embed for EMBED, segment for SEGMENT, LM whenever the
// batch has [MASK] tokens)
class Runtime {
public:
    Runtime(
        Device device,
        int n_threads, // CPU threads, 0: the ggml default
        std::unique_ptr<Weights> weights, // the tensors of the encoder and the heads, loaded on the backend here
        std::unique_ptr<Encoder> encoder,
        std::unique_ptr<EmbedHead> embed_head,
        std::unique_ptr<SegmentHead> segment_head, // nullptr: the checkpoint has no segmentation head
        std::unique_ptr<LMHead> lm_head            // nullptr: the checkpoint has no LM head
    );
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    // the outputs the graph marked with ggml_named_output: last_hidden_state + those of the heads
    Outputs infer(const InferInput& input);

    bool hasSegmentHead() const { return m_segmentHead != nullptr; }
    bool hasLMHead() const { return m_lmHead != nullptr; }

private:
    void initBackend(Device device, int n_threads);

    ggml_backend_t m_backend = nullptr;
    ggml_backend_t m_cpuBackend = nullptr;
    ggml_backend_sched_t m_sched = nullptr;
    size_t m_maxNodes = 0; // graph size: the sum over the encoder and the heads

    std::unique_ptr<Weights> m_weights;
    std::unique_ptr<Encoder> m_encoder;
    std::unique_ptr<EmbedHead> m_embedHead;
    std::unique_ptr<SegmentHead> m_segmentHead;
    std::unique_ptr<LMHead> m_lmHead;
};

} // namespace omni
