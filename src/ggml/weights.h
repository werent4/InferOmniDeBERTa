#pragma once
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "ggml.h"
#include "ggml-backend.h"

// weights files of the converters: a header (magic [+ hparams]), then tensor records:
// n_dims, name_len, ggml type, dims (ne[0] first), name, data

// false: error says why (the callers throw it with the path)

// creates the tensors of the records after header_size bytes, without data;
// the tensors whose name holds one of skip are left out
bool ggml_weights_create_tensors(
    FILE* f,
    long header_size,
    ggml_context* ctx,
    std::map<std::string, ggml_tensor*>& tensors,
    const std::vector<std::string>& skip,
    size_t max_tensors,
    std::string& error
);

// reads the data of the records after header_size bytes into the tensors (allocated in buffer)
bool ggml_weights_load_tensors(
    FILE* f,
    long header_size,
    std::map<std::string, ggml_tensor*>& tensors,
    ggml_backend_buffer_t buffer,
    const std::vector<std::string>& skip,
    std::string& error
);

// a weights file with the magic only as header (e.g. the heads: ggml-<pooler|lm_head|segment_head>-*.bin)
struct ggml_weights_file {
    ggml_context* ctx = NULL;
    std::map<std::string, ggml_tensor*> tensors;
    ggml_backend_buffer_t buffer_w = NULL;
};

// the tensors of the file, without data
bool ggml_weights_file_create(const std::string& path, ggml_weights_file& weights, std::string& error);

// allocates the tensors on the backend and reads their data
bool ggml_weights_file_load(const std::string& path, ggml_weights_file& weights, ggml_backend_t backend, std::string& error);

void ggml_weights_file_free(ggml_weights_file& weights);
