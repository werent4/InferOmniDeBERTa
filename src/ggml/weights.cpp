#include "weights.h"
#include "ggml_utils.h"
#include <cstdio>
#include <cstring>

// tensor types the converters write
static bool ggml_weights_supported_type(int type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
}

struct ggml_weights_record {
    int n_dims;
    int type;
    int64_t ne[4];
    std::string name;
};

// returns 1 on a record, 0 at the end of the file, -1 on a broken record
static int ggml_weights_read_record(FILE* f, ggml_weights_record& rec) {
    int name_len;
    if (fread(&rec.n_dims, sizeof(int), 1, f) != 1) return feof(f) ? 0 : -1;
    if (fread(&name_len, sizeof(int), 1, f) != 1) return -1;
    if (fread(&rec.type, sizeof(int), 1, f) != 1) return -1;
    if (rec.n_dims < 1 || rec.n_dims > 4 || name_len <= 0) return -1;

    for (int i = 0; i < 4; i++) rec.ne[i] = 1;
    for (int i = 0; i < rec.n_dims; i++) {
        int dim;
        if (fread(&dim, sizeof(int), 1, f) != 1 || dim <= 0) return -1;
        rec.ne[i] = dim;
    }

    rec.name.assign(name_len, '\0');
    if (fread(rec.name.data(), sizeof(char), name_len, f) != (size_t)name_len) return -1;
    return 1;
}

// bytes of the record data: rows of ne[0] values (q8_0 packs blocks of 32 values)
static size_t ggml_weights_record_nbytes(const ggml_weights_record& rec) {
    return ggml_row_size((ggml_type)rec.type, rec.ne[0]) * rec.ne[1] * rec.ne[2] * rec.ne[3];
}

// skips the data of the record; false past the end of the file, where fseek itself does not fail
static bool ggml_weights_skip_data(FILE* f, const ggml_weights_record& rec, long file_size) {
    return fseek(f, ggml_weights_record_nbytes(rec), SEEK_CUR) == 0 && ftell(f) <= file_size;
}

static bool ggml_weights_skipped(const std::vector<std::string>& skip, const std::string& name) {
    for (const auto& part : skip)
        if (name.find(part) != std::string::npos) return true;
    return false;
}

bool ggml_weights_create_tensors(
    FILE* f,
    long offset,
    ggml_context* ctx,
    std::map<std::string, ggml_tensor*>& tensors,
    const std::vector<std::string>& skip,
    size_t max_tensors,
    std::string& error
) {
    fseek(f, 0, SEEK_END);
    const long file_size = ftell(f);
    fseek(f, offset, SEEK_SET);
    ggml_weights_record rec;
    int status;
    while ((status = ggml_weights_read_record(f, rec)) == 1) {
        if (ggml_weights_skipped(skip, rec.name)) {
            if (!ggml_weights_skip_data(f, rec, file_size)) {
                error = string_format("truncated data of tensor '%s'", rec.name.c_str());
                return false;
            }
            continue;
        }
        if (!ggml_weights_supported_type(rec.type)) {
            error = string_format("tensor '%s' has unsupported type %d", rec.name.c_str(), rec.type);
            return false;
        }
        if (rec.ne[0] % ggml_blck_size((ggml_type)rec.type) != 0) {
            error = string_format("tensor '%s' row of %lld is not a multiple of the %s block",
                                  rec.name.c_str(), (long long)rec.ne[0], ggml_type_name((ggml_type)rec.type));
            return false;
        }
        if (tensors.find(rec.name) != tensors.end()) {
            error = string_format("duplicated tensor '%s' in model file", rec.name.c_str());
            return false;
        }
        if (tensors.size() == max_tensors) {
            error = string_format("more than %zu tensors in model file", max_tensors);
            return false;
        }

        ggml_tensor* tensor = ggml_new_tensor(ctx, (ggml_type)rec.type, rec.n_dims, rec.ne);
        if (!tensor) {
            error = string_format("failed to allocate tensor '%s'", rec.name.c_str());
            return false;
        }
        ggml_set_name(tensor, rec.name.c_str());
        tensors[rec.name] = tensor;

        if (!ggml_weights_skip_data(f, rec, file_size)) {
            error = string_format("truncated data of tensor '%s'", rec.name.c_str());
            return false;
        }
    }
    if (status < 0) {
        error = string_format("broken tensor record after %zu tensors", tensors.size());
        return false;
    }

    fseek(f, 0, SEEK_SET);
    return true;
}

bool ggml_weights_load_tensors(
    FILE* f,
    long offset,
    std::map<std::string, ggml_tensor*>& tensors,
    ggml_backend_buffer_t buffer,
    const std::vector<std::string>& skip,
    std::string& error
) {
    const bool is_host = ggml_backend_buffer_is_host(buffer);
    std::vector<char> read_buf;
    size_t n_loaded = 0;

    fseek(f, offset, SEEK_SET);
    ggml_weights_record rec;
    int status;
    while ((status = ggml_weights_read_record(f, rec)) == 1) {
        if (ggml_weights_skipped(skip, rec.name)) {
            if (fseek(f, ggml_weights_record_nbytes(rec), SEEK_CUR) != 0) {
                error = string_format("failed to skip data of tensor '%s'", rec.name.c_str());
                return false;
            }
            continue;
        }
        auto it = tensors.find(rec.name);
        if (it == tensors.end()) {
            error = string_format("unknown tensor '%s' in model file", rec.name.c_str());
            return false;
        }
        ggml_tensor* tensor = it->second;

        if (tensor->type != rec.type) {
            error = string_format("tensor '%s' has wrong type in model file: got %s, expected %s",
                                  rec.name.c_str(), ggml_type_name((ggml_type)rec.type), ggml_type_name(tensor->type));
            return false;
        }
        if (tensor->ne[0] != rec.ne[0] || tensor->ne[1] != rec.ne[1] || tensor->ne[2] != rec.ne[2] || tensor->ne[3] != rec.ne[3]) {
            error = string_format("tensor '%s' has wrong shape in model file: got [%lld, %lld, %lld, %lld], expected [%lld, %lld, %lld, %lld]",
                                  rec.name.c_str(),
                                  (long long)rec.ne[0], (long long)rec.ne[1], (long long)rec.ne[2], (long long)rec.ne[3],
                                  (long long)tensor->ne[0], (long long)tensor->ne[1], (long long)tensor->ne[2], (long long)tensor->ne[3]);
            return false;
        }

        const size_t nbytes = ggml_weights_record_nbytes(rec);
        if (nbytes != ggml_nbytes(tensor)) {
            error = string_format("tensor '%s' has wrong size in model file: got %zu, expected %zu",
                                  rec.name.c_str(), nbytes, ggml_nbytes(tensor));
            return false;
        }

        if (is_host) {
            // host memory (CPU, Metal): read straight into the tensor
            if (fread(tensor->data, 1, nbytes, f) != nbytes) {
                error = string_format("truncated data of tensor '%s'", rec.name.c_str());
                return false;
            }
        } else {
            read_buf.resize(nbytes);
            if (fread(read_buf.data(), 1, nbytes, f) != nbytes) {
                error = string_format("truncated data of tensor '%s'", rec.name.c_str());
                return false;
            }
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }
        n_loaded++;
    }
    if (status < 0) {
        error = string_format("broken tensor record after %zu tensors", n_loaded);
        return false;
    }
    if (n_loaded != tensors.size()) {
        error = string_format("loaded %zu of %zu tensors", n_loaded, tensors.size());
        return false;
    }

    fseek(f, 0, SEEK_SET);
    return true;
}

bool ggml_weights_file_create(const std::string& path, ggml_weights_file& weights, std::string& error) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        error = "failed to open the file";
        return false;
    }
    int magic;
    if (fread(&magic, sizeof(int), 1, f) != 1 || magic != 0x67676d6c) {
        error = "invalid magic, not a weights file of scripts/convert.py";
        fclose(f);
        return false;
    }

    // count the records to size the context
    size_t n_tensors = 0;
    ggml_weights_record rec;
    while (ggml_weights_read_record(f, rec) == 1 && fseek(f, ggml_weights_record_nbytes(rec), SEEK_CUR) == 0)
        n_tensors++;

    struct ggml_init_params params = {
        .mem_size   = (n_tensors + 1) * ggml_tensor_overhead(),
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    weights.ctx = ggml_init(params);
    if (!weights.ctx) {
        error = "failed to init the ggml context";
        fclose(f);
        return false;
    }
    const bool ok = ggml_weights_create_tensors(f, sizeof(int), weights.ctx, weights.tensors, {}, n_tensors, error);
    fclose(f);
    return ok;
}

bool ggml_weights_file_load(const std::string& path, ggml_weights_file& weights, ggml_backend_t backend, std::string& error) {
    weights.buffer_w = ggml_backend_alloc_ctx_tensors(weights.ctx, backend);
    if (!weights.buffer_w) {
        error = string_format("failed to allocate the tensors on %s", ggml_backend_name(backend));
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        error = "failed to open the file";
        return false;
    }
    const bool ok = ggml_weights_load_tensors(f, sizeof(int), weights.tensors, weights.buffer_w, {}, error);
    fclose(f);
    return ok;
}

void ggml_weights_file_free(ggml_weights_file& weights) {
    if (weights.buffer_w) ggml_backend_buffer_free(weights.buffer_w);
    if (weights.ctx) ggml_free(weights.ctx);
    weights = ggml_weights_file();
}
