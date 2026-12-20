#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

namespace omni {

// a GGUF file of scripts/convert.py: its metadata, then the tensors of the model (createTensors, without data until
// load); load frees the metadata
class Weights {
public:
    explicit Weights(const std::string& path);
    ~Weights();

    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    const std::string& path() const { return m_path; }

    // the metadata, before load
    bool has(const std::string& key) const;
    std::string getString(const std::string& key) const;
    uint32_t getUint32(const std::string& key) const;
    std::vector<int32_t> getInt32Array(const std::string& key) const;

    // the tensors of the model, without data; the tensors whose name holds one of skip are left out; the tensors whose
    // name holds one of gathered are read by other ops than mul_mat (ggml_get_rows): load does not repack them
    void createTensors(const std::vector<std::string>& skip, const std::vector<std::string>& gathered);
    const std::map<std::string, ggml_tensor*>& tensors() const { return m_tensors; }

    // allocates the tensors on the backend and reads their data; on the CPU the weights of mul_mat its kernels take
    // repacked (ggml CPU_REPACK) go to a buffer of their own
    void load(ggml_backend_t backend);

private:
    // the id of the key, which has the type
    int64_t keyId(const std::string& key, gguf_type type) const;

    std::string m_path;
    gguf_context* m_gguf = nullptr;
    ggml_context* m_meta = nullptr; // every tensor of the file, without data
    ggml_context* m_ctx = nullptr;  // the tensors of the model
    ggml_backend_buffer_t m_buffer = nullptr;
    ggml_backend_buffer_t m_repackBuffer = nullptr; // the repacked weights of mul_mat (CPU)
    std::map<std::string, ggml_tensor*> m_tensors;
    std::vector<std::string> m_gathered;
};

} // namespace omni
