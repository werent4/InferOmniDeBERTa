#include "weights.h"
#include "log.h"
#include <cstdio>
#include <stdexcept>

namespace omni {

namespace {

// tensor types the converter writes
bool supportedType(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
}

bool skipped(const std::vector<std::string>& skip, const std::string& name) {
    for (const auto& part : skip)
        if (name.find(part) != std::string::npos) return true;
    return false;
}

int seekTo(FILE* f, size_t offset) {
#ifdef _WIN32
    return _fseeki64(f, (__int64)offset, SEEK_SET);
#else
    return fseek(f, (long)offset, SEEK_SET);
#endif
}

// the extra buffer types of the CPU device (CPU_REPACK, ...): weights repacked for its mul_mat kernels; none on the
// other devices
std::vector<ggml_backend_buffer_type_t> extraBufferTypes(ggml_backend_dev_t dev) {
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) return bufts;
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (!get_extra_bufts) return bufts;
    for (ggml_backend_buffer_type_t* buft = get_extra_bufts(dev); *buft; buft++)
        bufts.push_back(*buft);
    return bufts;
}

// the device runs a mul_mat whose weights are the tensor in a buffer of the type (as llama.cpp weight_buft_supported)
bool supportsMulMat(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, const ggml_tensor* tensor) {
    if (ggml_n_dims(tensor) != 2) return false;

    struct ggml_init_params params = {
        /*.mem_size   =*/ 3 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context* ctx = ggml_init(params);
    if (!ctx)
        throw std::runtime_error("Weights: failed to init the ggml context");
    ggml_tensor* weights = ggml_dup_tensor(ctx, tensor);
    ggml_tensor* op = ggml_mul_mat(ctx, weights, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tensor->ne[0], 1));

    // a buffer of the type without memory: supports_op reads only its type
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    weights->buffer = buffer;
    const bool supported = ggml_backend_dev_supports_op(dev, op);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return supported;
}

} // namespace

Weights::Weights(const std::string& path) : m_path(path) {
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &m_meta,
    };
    m_gguf = gguf_init_from_file(path.c_str(), params);
    if (!m_gguf)
        throw std::runtime_error("Weights: failed to read " + path + " as a GGUF file");
}

Weights::~Weights() {
    if (m_buffer) ggml_backend_buffer_free(m_buffer);
    if (m_repackBuffer) ggml_backend_buffer_free(m_repackBuffer);
    if (m_ctx) ggml_free(m_ctx);
    if (m_meta) ggml_free(m_meta);
    if (m_gguf) gguf_free(m_gguf);
}

int64_t Weights::keyId(const std::string& key, gguf_type type) const {
    if (!m_gguf)
        throw std::logic_error("Weights: the metadata of " + m_path + " is freed once the tensors are loaded");
    const int64_t id = gguf_find_key(m_gguf, key.c_str());
    if (id < 0)
        throw std::runtime_error("Weights: " + m_path + " has no " + key + ", convert the model again with scripts/convert.py");
    if (gguf_get_kv_type(m_gguf, id) != type)
        throw std::runtime_error("Weights: " + key + " of " + m_path + " has the wrong type");
    return id;
}

bool Weights::has(const std::string& key) const {
    if (!m_gguf)
        throw std::logic_error("Weights: the metadata of " + m_path + " is freed once the tensors are loaded");
    return gguf_find_key(m_gguf, key.c_str()) >= 0;
}

std::string Weights::getString(const std::string& key) const {
    return gguf_get_val_str(m_gguf, keyId(key, GGUF_TYPE_STRING));
}

uint32_t Weights::getUint32(const std::string& key) const {
    return gguf_get_val_u32(m_gguf, keyId(key, GGUF_TYPE_UINT32));
}

std::vector<int32_t> Weights::getInt32Array(const std::string& key) const {
    const int64_t id = keyId(key, GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(m_gguf, id) != GGUF_TYPE_INT32)
        throw std::runtime_error("Weights: " + key + " of " + m_path + " is not an int32 array");
    const int32_t* data = static_cast<const int32_t*>(gguf_get_arr_data(m_gguf, id));
    return std::vector<int32_t>(data, data + gguf_get_arr_n(m_gguf, id));
}

void Weights::createTensors(const std::vector<std::string>& skip, const std::vector<std::string>& gathered) {
    m_gathered = gathered;
    const int64_t n_tensors = gguf_get_n_tensors(m_gguf);
    struct ggml_init_params params = {
        /*.mem_size   =*/ (n_tensors + 1) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    m_ctx = ggml_init(params);
    if (!m_ctx)
        throw std::runtime_error("Weights: failed to init the ggml context");

    for (int64_t i = 0; i < n_tensors; i++) {
        const std::string name = gguf_get_tensor_name(m_gguf, i);
        if (skipped(skip, name)) continue;

        const ggml_tensor* meta = ggml_get_tensor(m_meta, name.c_str());
        if (!supportedType(meta->type))
            throw std::runtime_error("Weights: tensor '" + name + "' of " + m_path + " has the unsupported type "
                + ggml_type_name(meta->type));
        ggml_tensor* tensor = ggml_dup_tensor(m_ctx, meta);
        ggml_set_name(tensor, name.c_str());
        m_tensors[name] = tensor;
    }
}

void Weights::load(ggml_backend_t backend) {
    // the CPU: the weights of mul_mat the first extra buffer type takes go to a buffer of that type, repacked by
    // ggml_backend_tensor_set; the rest, which ggml_backend_alloc_ctx_tensors finds without data, to the default buffer
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    std::vector<ggml_tensor*> repacked;
    for (ggml_backend_buffer_type_t buft : extraBufferTypes(dev)) {
        for (const auto& [name, tensor] : m_tensors)
            if (!skipped(m_gathered, name) && supportsMulMat(dev, buft, tensor)) repacked.push_back(tensor);
        if (repacked.empty()) continue;

        m_repackBuffer = ggml_backend_buft_alloc_buffer_n(buft, repacked.data(), (int)repacked.size());
        if (!m_repackBuffer)
            throw std::runtime_error("Weights: failed to allocate the tensors of " + m_path + " in "
                + ggml_backend_buft_name(buft));
        break;
    }

    m_buffer = ggml_backend_alloc_ctx_tensors(m_ctx, backend);
    if (!m_buffer)
        throw std::runtime_error("Weights: failed to allocate the tensors of " + m_path + " on " + ggml_backend_name(backend));

    FILE* f = fopen(m_path.c_str(), "rb");
    if (!f) throw std::runtime_error("Weights: failed to open " + m_path);

    const size_t data_offset = gguf_get_data_offset(m_gguf);
    std::vector<char> read_buf;
    std::string error;
    for (const auto& [name, tensor] : m_tensors) {
        const int64_t id = gguf_find_tensor(m_gguf, name.c_str());
        const size_t nbytes = ggml_nbytes(tensor);
        if (seekTo(f, data_offset + gguf_get_tensor_offset(m_gguf, id)) != 0) {
            error = "truncated data of tensor '" + name + "'";
            break;
        }
        // host memory (CPU): read straight into the tensor; the repack buffer is not host, its set_tensor repacks
        const bool is_host = ggml_backend_buffer_is_host(tensor->buffer);
        void* dst = tensor->data;
        if (!is_host) {
            read_buf.resize(nbytes);
            dst = read_buf.data();
        }
        if (fread(dst, 1, nbytes, f) != nbytes) {
            error = "truncated data of tensor '" + name + "'";
            break;
        }
        if (!is_host) ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
    }
    fclose(f);
    if (!error.empty())
        throw std::runtime_error("Weights: failed to load " + m_path + ": " + error);

    logMessage(LogLevel::INFO, "Weights: loaded %zu tensors (%.1f MB) on %s\n", m_tensors.size(),
               ggml_backend_buffer_get_size(m_buffer) / (1024.0 * 1024.0), ggml_backend_name(backend));
    if (m_repackBuffer)
        logMessage(LogLevel::INFO, "Weights: %zu of them repacked (%.1f MB, %s)\n", repacked.size(),
                   ggml_backend_buffer_get_size(m_repackBuffer) / (1024.0 * 1024.0),
                   ggml_backend_buffer_name(m_repackBuffer));

    // the configs and the tokenizer are already read: free the metadata
    gguf_free(m_gguf);
    m_gguf = nullptr;
    ggml_free(m_meta);
    m_meta = nullptr;
}

} // namespace omni
