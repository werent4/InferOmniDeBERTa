#pragma once
#include <cstring>
#include <cmath>
#include <algorithm>
#include "ggml.h"

#define DPRINT_3d(name, a, b) \
    fprintf(stderr, "[%s:%d] %s: a=[%lld,%lld,%lld] b=[%lld,%lld,%lld]\n", \
        __func__, __LINE__, name, \
        (a)->ne[0],(a)->ne[1],(a)->ne[2], \
        (b)->ne[0],(b)->ne[1],(b)->ne[2])

#define DPRINT_4d(name, a, b) \
    fprintf(stderr, "[%s:%d] %s: a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld]\n", \
        __func__, __LINE__, name, \
        (a)->ne[0],(a)->ne[1],(a)->ne[2],(a)->ne[3], \
        (b)->ne[0],(b)->ne[1],(b)->ne[2],(b)->ne[3])

// a graph output, returned by the inference backend under its name; a view is copied first:
// the allocator frees the source of a view after its last consumer, output flag or not
static ggml_tensor* ggml_named_output(ggml_context* ctx, ggml_tensor* t, const char* name) {
    if (t->view_src) t = ggml_cont(ctx, t);
    ggml_set_name(t, name);
    ggml_set_output(t);
    return t;
}

static int32_t log_bucket_pos(int32_t rel_pos, int bucket_size, int max_position) {
    int mid = bucket_size / 2;
    if (rel_pos > -mid && rel_pos < mid)
        return rel_pos;

    int sign = (rel_pos > 0) ? 1 : -1;
    double abs_pos = (double)std::abs(rel_pos);
    double log_pos = std::ceil(
        std::log(abs_pos / mid) /
        std::log((double)(max_position - 1) / mid) *
        (double)(mid - 1)
    ) + mid;
    return (int32_t)(sign * log_pos);
}
