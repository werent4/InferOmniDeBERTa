#include "runtime.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_BLAS
#include "ggml-blas.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#include <stdexcept>
#include <vector>

namespace omni {

Runtime::Runtime(
    Device device,
    int n_threads,
    std::unique_ptr<Weights> weights,
    std::unique_ptr<Encoder> encoder,
    std::unique_ptr<EmbedHead> embed_head,
    std::unique_ptr<SegmentHead> segment_head,
    std::unique_ptr<LMHead> lm_head
)
    : m_weights(std::move(weights))
    , m_encoder(std::move(encoder))
    , m_embedHead(std::move(embed_head))
    , m_segmentHead(std::move(segment_head))
    , m_lmHead(std::move(lm_head))
{
    if (!m_weights || !m_encoder || !m_embedHead)
        throw std::invalid_argument("Runtime: the weights, the encoder and the embed head are required");

    initBackend(device, n_threads);
    m_weights->load(m_backend);
    m_encoder->setCpuGather(device == Device::CPU || device == Device::BLAS);

    m_maxNodes = m_encoder->maxNodes() + m_embedHead->maxNodes();
    if (m_segmentHead) m_maxNodes += m_segmentHead->maxNodes();
    if (m_lmHead) m_maxNodes += m_lmHead->maxNodes();

    // the main backend first: the CPU backend takes the ops the main one does not support
    ggml_backend_t backends[] = { m_backend, m_cpuBackend };
    const int n_backends = m_backend == m_cpuBackend ? 1 : 2;
    m_sched = ggml_backend_sched_new(backends, NULL, n_backends, m_maxNodes, false, false);
    if (!m_sched)
        throw std::runtime_error("Runtime: failed to init backend sched");

    m_encoder->precomputePosKeys(m_sched, m_backend);
}

Runtime::~Runtime() {
    // the weights live in a buffer of the backend
    m_encoder.reset();
    m_embedHead.reset();
    m_segmentHead.reset();
    m_lmHead.reset();
    m_weights.reset();

    if (m_sched) ggml_backend_sched_free(m_sched);
    if (m_backend && m_backend != m_cpuBackend) ggml_backend_free(m_backend);
    if (m_cpuBackend) ggml_backend_free(m_cpuBackend);
}

void Runtime::initBackend(Device device, int n_threads) {
    m_cpuBackend = ggml_backend_cpu_init();
    if (!m_cpuBackend)
        throw std::runtime_error("Runtime: failed to init CPU backend");
    if (n_threads > 0)
        ggml_backend_cpu_set_n_threads(m_cpuBackend, n_threads);

    m_backend = m_cpuBackend;

    if (device == Device::CUDA) {
#ifdef GGML_USE_CUDA
        ggml_backend_t cuda = ggml_backend_cuda_init(0);
        if (!cuda)
            throw std::runtime_error("Runtime: failed to init CUDA backend");
        m_backend = cuda;
#else
        throw std::invalid_argument("Runtime: Device::CUDA needs ggml built with GGML_CUDA=ON");
#endif
    }

    if (device == Device::METAL) {
#ifdef GGML_USE_METAL
        ggml_backend_t metal = ggml_backend_metal_init();
        if (!metal)
            throw std::runtime_error("Runtime: failed to init Metal backend");
        m_backend = metal;
#else
        throw std::invalid_argument("Runtime: Device::METAL needs ggml built with GGML_METAL=ON");
#endif
    }

    // BLAS: the main backend takes the large matrix multiplications, the CPU backend the other ops
    if (device == Device::BLAS) {
#ifdef GGML_USE_BLAS
        ggml_backend_t blas = ggml_backend_blas_init();
        if (!blas)
            throw std::runtime_error("Runtime: failed to init BLAS backend");
        if (n_threads > 0)
            ggml_backend_blas_set_n_threads(blas, n_threads);
        m_backend = blas;
#else
        throw std::invalid_argument("Runtime: Device::BLAS needs ggml built with GGML_BLAS=ON");
#endif
    }
}

Outputs Runtime::infer(const InferInput& input) {
    if (input.input_ids.empty())
        throw std::invalid_argument("Runtime: empty batch");
    const int batch_size = input.input_ids.size();
    const int seq_len = input.input_ids[0].size();

    m_encoder->prepare(input);
    const bool embed = m_embedHead->prepare(input);
    const bool segment = m_segmentHead && m_segmentHead->prepare(input);
    const bool lm = m_lmHead && m_lmHead->prepare(input);

    const size_t buf_size = ggml_tensor_overhead() * m_maxNodes + ggml_graph_overhead_custom(m_maxNodes, false);
    std::vector<uint8_t> buf(buf_size);
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ buf.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context* ctx = ggml_init(params);
    if (!ctx) throw std::runtime_error("Runtime: failed to init context");

    std::vector<ggml_tensor*> graph_outputs;
    ggml_tensor* hidden = m_encoder->build(ctx, seq_len, batch_size);
    graph_outputs.push_back(hidden);
    if (embed) m_embedHead->build(ctx, hidden, graph_outputs);
    if (segment) m_segmentHead->build(ctx, hidden, graph_outputs);
    if (lm) m_lmHead->build(ctx, hidden, graph_outputs);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, m_maxNodes, false);
    for (ggml_tensor* tensor : graph_outputs)
        ggml_build_forward_expand(gf, tensor);

    std::string error;
    if (!ggml_backend_sched_alloc_graph(m_sched, gf)) {
        error = "failed to allocate the graph";
    } else {
        m_encoder->setInputs(gf, input);
        if (embed) m_embedHead->setInputs(gf);
        if (segment) m_segmentHead->setInputs(gf);
        if (lm) m_lmHead->setInputs(gf);

        if (ggml_backend_sched_graph_compute(m_sched, gf) != GGML_STATUS_SUCCESS)
            error = "failed to compute the graph";
    }

    // the tensors marked with ggml_named_output
    Outputs results;
    for (int i = 0; i < ggml_graph_n_nodes(gf) && error.empty(); i++) {
        ggml_tensor* node = ggml_graph_node(gf, i);
        if (!(node->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;

        const std::string name = ggml_get_name(node);
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
            error = "output " + name + " is not a contiguous F32 tensor";
        } else if (results.tensors.count(name)) {
            error = "two outputs named " + name;
        } else {
            Tensor& out = results.tensors[name];
            out.shape = { node->ne[3], node->ne[2], node->ne[1], node->ne[0] };
            out.data.resize(ggml_nelements(node));
            ggml_backend_tensor_get(node, out.data.data(), 0, ggml_nbytes(node));
        }
    }

    ggml_backend_sched_reset(m_sched);
    ggml_free(ctx);
    if (!error.empty()) throw std::runtime_error("Runtime: " + error);
    if (results.tensors.empty()) throw std::runtime_error("Runtime: the graph has no outputs");
    return results;
}

} // namespace omni
