#include "fill-concat-set-rows.cuh"
#include "convert.cuh"

#include <cstring>

static constexpr int FILL_CONCAT_SET_ROWS_BLOCK = 256;

// row r of the concat (columns [0, na) from a, the rest c, or the other way around when !a_first) into row idx[r] of dst
template <typename dst_t>
static __global__ void fill_concat_set_rows(const float * __restrict__ a, const int64_t * __restrict__ idx,
                                            dst_t * __restrict__ dst, const int n, const int na, const int64_t s_a,
                                            const int64_t s_dst, const float c, const bool a_first) {
    const int r = blockIdx.y;
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) {
        return;
    }
    const int ja = a_first ? j : j - (n - na);
    const float v = ja >= 0 && ja < na ? a[r*s_a + ja] : c;
    dst[idx[r]*s_dst + j] = ggml_cuda_cast<dst_t>(v);
}

static bool fcs_is_view_like(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_NONE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static int fcs_next(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && fcs_is_view_like(cgraph->nodes[j])) {
        ++j;
    }
    return j;
}

static const ggml_tensor * fcs_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// every node after i reading t (directly or through views) is a view or the node `consumer`, and no view of t is an output
static bool fcs_only_reader(const ggml_cgraph * cgraph, int i, const ggml_tensor * t, const ggml_tensor * consumer) {
    for (int n = i + 1; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * u = cgraph->nodes[n];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = u->src[s];
            while (x != nullptr && x != t && x->view_src != nullptr) {
                x = x->view_src;
            }
            if (x != t) {
                continue;
            }
            if (fcs_is_view_like(u) ? (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 : u != consumer) {
                return false;
            }
        }
    }
    return true;
}

int ggml_cuda_try_fill_concat_set_rows(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_FILL_CONCAT_SET_ROWS_FUSION") != nullptr;
    const ggml_tensor * f = cgraph->nodes[i];
    if (disabled || f->op != GGML_OP_FILL || f->type != GGML_TYPE_F32 || !ggml_is_contiguous(f) ||
        (f->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int jc = fcs_next(cgraph, i + 1);
    if (jc >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * cc = cgraph->nodes[jc];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || (cc->src[0] != f && cc->src[1] != f) ||
        cc->src[0] == cc->src[1] || cc->type != GGML_TYPE_F32 || !ggml_is_contiguous(cc) || (cc->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const bool a_first = cc->src[1] == f;
    const ggml_tensor * a = a_first ? cc->src[0] : cc->src[1];
    const int64_t n_rows = cc->ne[1];
    if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || a->nb[1] % sizeof(float) != 0 ||
        a->ne[1] != n_rows || f->ne[1] != n_rows || a->ne[2] != 1 || a->ne[3] != 1 || f->ne[2] != 1 || f->ne[3] != 1 ||
        cc->ne[2] != 1 || cc->ne[3] != 1 || cc->ne[0] != a->ne[0] + f->ne[0]) {
        return 0;
    }

    const int js = fcs_next(cgraph, jc + 1);
    if (js >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sr   = cgraph->nodes[js];
    const ggml_tensor * vals = sr->src[0];
    const ggml_tensor * idx  = sr->src[1];
    if (sr->op != GGML_OP_SET_ROWS || (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) ||
        vals->data != cc->data || fcs_root(vals) != cc || vals->type != GGML_TYPE_F32 || !ggml_is_contiguous(vals) ||
        vals->ne[0] != cc->ne[0] || vals->ne[1] != n_rows || vals->ne[2] != 1 || vals->ne[3] != 1 ||
        idx->type != GGML_TYPE_I64 || !ggml_is_contiguous(idx) || ggml_nelements(idx) != n_rows ||
        sr->ne[0] != cc->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1 || sr->nb[0] != ggml_type_size(sr->type) ||
        sr->nb[1] % ggml_type_size(sr->type) != 0) {
        return 0;
    }
    // the kernel reads a while it writes the rows of sr
    if (fcs_root(a) == fcs_root(sr)) {
        return 0;
    }
    if (!fcs_only_reader(cgraph, i, f, cc) || !fcs_only_reader(cgraph, jc, cc, sr)) {
        return 0;
    }

    float c;
    memcpy(&c, f->op_params, sizeof(float));
    const int     n     = (int) cc->ne[0];
    const int     na    = (int) a->ne[0];
    const int64_t s_a   = a->nb[1] / sizeof(float);
    const int64_t s_dst = sr->nb[1] / ggml_type_size(sr->type);
    const dim3 grid((n + FILL_CONCAT_SET_ROWS_BLOCK - 1) / FILL_CONCAT_SET_ROWS_BLOCK, (unsigned) n_rows, 1);
    cudaStream_t stream = ctx.stream();
    if (sr->type == GGML_TYPE_F16) {
        fill_concat_set_rows<half><<<grid, FILL_CONCAT_SET_ROWS_BLOCK, 0, stream>>>(
            (const float *) a->data, (const int64_t *) idx->data, (half *) sr->data, n, na, s_a, s_dst, c, a_first);
    } else {
        fill_concat_set_rows<float><<<grid, FILL_CONCAT_SET_ROWS_BLOCK, 0, stream>>>(
            (const float *) a->data, (const int64_t *) idx->data, (float *) sr->data, n, na, s_a, s_dst, c, a_first);
    }
    CUDA_CHECK(cudaGetLastError());
    return js - i;
}
