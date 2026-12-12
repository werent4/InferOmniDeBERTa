#include "weights.h"
#include <cstdio>
#include <cstring>

// tensor types the converters write
static bool ggml_weights_supported_type(int type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0;
}

// tensor record header: n_dims, name_len, ggml type, dims (ne[0] first), name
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
    size_t max_tensors
) {
    fseek(f, offset, SEEK_SET);
    ggml_weights_record rec;
    int status;
    while ((status = ggml_weights_read_record(f, rec)) == 1) {
        if (ggml_weights_skipped(skip, rec.name)) {
            if (fseek(f, ggml_weights_record_nbytes(rec), SEEK_CUR) != 0) {
                fprintf(stderr, "%s: failed to skip data of tensor '%s'\n", __func__, rec.name.c_str());
                return false;
            }
            continue;
        }
        if (!ggml_weights_supported_type(rec.type)) {
            fprintf(stderr, "%s: tensor '%s' has unsupported type %d\n", __func__, rec.name.c_str(), rec.type);
            return false;
        }
        if (rec.ne[0] % ggml_blck_size((ggml_type)rec.type) != 0) {
            fprintf(stderr, "%s: tensor '%s' row of %lld is not a multiple of the %s block\n",
                    __func__, rec.name.c_str(), (long long)rec.ne[0], ggml_type_name((ggml_type)rec.type));
            return false;
        }
        if (tensors.find(rec.name) != tensors.end()) {
            fprintf(stderr, "%s: duplicated tensor '%s' in model file\n", __func__, rec.name.c_str());
            return false;
        }
        if (tensors.size() == max_tensors) {
            fprintf(stderr, "%s: more than %zu tensors in model file\n", __func__, max_tensors);
            return false;
        }

        ggml_tensor* tensor = ggml_new_tensor(ctx, (ggml_type)rec.type, rec.n_dims, rec.ne);
        if (!tensor) {
            fprintf(stderr, "%s: failed to allocate tensor '%s'\n", __func__, rec.name.c_str());
            return false;
        }
        ggml_set_name(tensor, rec.name.c_str());
        tensors[rec.name] = tensor;

        if (fseek(f, ggml_weights_record_nbytes(rec), SEEK_CUR) != 0) {
            fprintf(stderr, "%s: failed to skip data of tensor '%s'\n", __func__, rec.name.c_str());
            return false;
        }
    }
    if (status < 0) {
        fprintf(stderr, "%s: broken tensor record after %zu tensors\n", __func__, tensors.size());
        return false;
    }

    fseek(f, 0, SEEK_SET); // reset file pointer to the beginning
    return true;
}

bool ggml_weights_load_tensors(
    FILE* f,
    long offset,
    std::map<std::string, ggml_tensor*>& tensors,
    ggml_backend_buffer_t buffer,
    const std::vector<std::string>& skip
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
                fprintf(stderr, "%s: failed to skip data of tensor '%s'\n", __func__, rec.name.c_str());
                return false;
            }
            continue;
        }
        auto it = tensors.find(rec.name);
        if (it == tensors.end()) {
            fprintf(stderr, "%s: unknown tensor '%s' in model file\n", __func__, rec.name.c_str());
            return false;
        }
        ggml_tensor* tensor = it->second;

        if (tensor->type != rec.type) {
            fprintf(stderr, "%s: tensor '%s' has wrong type in model file: got %s, expected %s\n",
                    __func__, rec.name.c_str(), ggml_type_name((ggml_type)rec.type), ggml_type_name(tensor->type));
            return false;
        }
        if (tensor->ne[0] != rec.ne[0] || tensor->ne[1] != rec.ne[1] || tensor->ne[2] != rec.ne[2] || tensor->ne[3] != rec.ne[3]) {
            fprintf(stderr, "%s: tensor '%s' has wrong shape in model file: got [%lld, %lld, %lld, %lld], expected [%lld, %lld, %lld, %lld]\n",
                    __func__, rec.name.c_str(),
                    (long long)rec.ne[0], (long long)rec.ne[1], (long long)rec.ne[2], (long long)rec.ne[3],
                    (long long)tensor->ne[0], (long long)tensor->ne[1], (long long)tensor->ne[2], (long long)tensor->ne[3]);
            return false;
        }

        const size_t nbytes = ggml_weights_record_nbytes(rec);
        if (nbytes != ggml_nbytes(tensor)) {
            fprintf(stderr, "%s: tensor '%s' has wrong size in model file: got %zu, expected %zu\n",
                    __func__, rec.name.c_str(), nbytes, ggml_nbytes(tensor));
            return false;
        }

        if (is_host) {
            // for some backends such as CPU and Metal, the tensor data is in system memory and we can read directly into it
            if (fread(tensor->data, 1, nbytes, f) != nbytes) {
                fprintf(stderr, "%s: truncated data of tensor '%s'\n", __func__, rec.name.c_str());
                return false;
            }
        } else {
            // read into a temporary buffer first, then copy to device memory
            read_buf.resize(nbytes);
            if (fread(read_buf.data(), 1, nbytes, f) != nbytes) {
                fprintf(stderr, "%s: truncated data of tensor '%s'\n", __func__, rec.name.c_str());
                return false;
            }
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }
        n_loaded++;
    }
    if (status < 0) {
        fprintf(stderr, "%s: broken tensor record after %zu tensors\n", __func__, n_loaded);
        return false;
    }
    if (n_loaded != tensors.size()) {
        fprintf(stderr, "%s: loaded %zu of %zu tensors\n", __func__, n_loaded, tensors.size());
        return false;
    }

    fseek(f, 0, SEEK_SET); // reset file pointer to the beginning
    return true;
}

bool ggml_weights_file_create(const std::string& path, ggml_weights_file& weights) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "%s: failed to open %s\n", __func__, path.c_str());
        return false;
    }
    int magic;
    if (fread(&magic, sizeof(int), 1, f) != 1 || magic != 0x67676d6c) {
        fprintf(stderr, "%s: invalid magic in %s\n", __func__, path.c_str());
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
    const bool ok = weights.ctx && ggml_weights_create_tensors(f, sizeof(int), weights.ctx, weights.tensors, {}, n_tensors);
    fclose(f);
    return ok;
}

bool ggml_weights_file_load(const std::string& path, ggml_weights_file& weights, ggml_backend_t backend) {
    weights.buffer_w = ggml_backend_alloc_ctx_tensors(weights.ctx, backend);
    if (!weights.buffer_w) {
        fprintf(stderr, "%s: failed to allocate the tensors of %s\n", __func__, path.c_str());
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "%s: failed to open %s\n", __func__, path.c_str());
        return false;
    }
    const bool ok = ggml_weights_load_tensors(f, sizeof(int), weights.tensors, weights.buffer_w, {});
    fclose(f);
    return ok;
}

void ggml_weights_file_free(ggml_weights_file& weights) {
    if (weights.buffer_w) ggml_backend_buffer_free(weights.buffer_w);
    if (weights.ctx) ggml_free(weights.ctx);
    weights = ggml_weights_file();
}
