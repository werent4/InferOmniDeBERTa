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

void Weights::createTensors(const std::vector<std::string>& skip) {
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
    m_buffer = ggml_backend_alloc_ctx_tensors(m_ctx, backend);
    if (!m_buffer)
        throw std::runtime_error("Weights: failed to allocate the tensors of " + m_path + " on " + ggml_backend_name(backend));

    FILE* f = fopen(m_path.c_str(), "rb");
    if (!f) throw std::runtime_error("Weights: failed to open " + m_path);

    const bool is_host = ggml_backend_buffer_is_host(m_buffer);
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
        // host memory (CPU): read straight into the tensor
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

    // the configs and the tokenizer are already read: free the metadata
    gguf_free(m_gguf);
    m_gguf = nullptr;
    ggml_free(m_meta);
    m_meta = nullptr;
}

} // namespace omni
