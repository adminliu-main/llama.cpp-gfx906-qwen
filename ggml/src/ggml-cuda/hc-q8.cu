#include "hc-q8.cuh"
#include "rms-norm-q8.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "graph.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>

static constexpr int HC_Q8_STREAMS    = 4;
static constexpr int HC_Q8_MAX_TOKENS = 8; // RMS_NORM_Q8_1_MAX_ROWS: the q8_1 cache rows of the following matmuls

static bool ggml_cuda_hc_fusion_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_HC_FUSION") != nullptr;
    return disabled;
}

// the fusions for 2..8 tokens (MTP verification, parallel sequences)
static bool ggml_cuda_hc_fusion_mt_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_HC_FUSION_MT") != nullptr;
    return disabled;
}

// one block per stream (blockIdx.x) and token (blockIdx.y), one float4 of the row per thread; same order as
// dsv4_hc_post_f32 and rms_norm_mul_q8_1_f32. res_out may alias residual: a thread reads its own float4 of residual
// before it writes res_out.
template <int block_size>
static __global__ void hc_post_rms_norm_q8_1_f32(const float * __restrict__ x, const float * residual,
                                                 const float * __restrict__ inject, const float * __restrict__ w,
                                                 float * res_out, float * __restrict__ norm_out,
                                                 block_q8_1 * __restrict__ dst_q,
                                                 const int64_t s_inject, const int64_t s_res, const int64_t s_res_out,
                                                 const int64_t s_w, const float post_scale, const float post_bias,
                                                 const int ncols, const float eps, const int64_t s_x_t,
                                                 const int64_t s_inject_t, const int64_t s_res_t, const int64_t s_res_out_t) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = block_size / warp_size;

    const int row = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    x        += tok*s_x_t;
    inject   += tok*s_inject_t;
    residual += tok*s_res_t;
    res_out  += tok*s_res_out_t;
    const int64_t nrow = (int64_t) tok*gridDim.x + row; // row of norm_out / dst_q

    const float p = post_scale * (1.0f / (1.0f + expf(-inject[row*s_inject]))) + post_bias;

    const float4 xv = ((const float4 *) x)[tid];
    const float4 rv = ((const float4 *) (residual + row*s_res))[tid];
    float4 v;
    v.x = xv.x * p; v.x += rv.x;
    v.y = xv.y * p; v.y += rv.y;
    v.z = xv.z * p; v.z += rv.z;
    v.w = xv.w * p; v.w += rv.w;
    ((float4 *) (res_out + row*s_res_out))[tid] = v;

    float tmp = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = warp_reduce_sum<warp_size>(tmp);
    if constexpr (nwarps > 1) {
        __shared__ float s_sum[nwarps];
        if (tid % warp_size == 0) {
            s_sum[tid / warp_size] = tmp;
        }
        __syncthreads();
        tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < nwarps; ++i) {
            tmp += s_sum[i];
        }
    }
    const float scale = rsqrtf(tmp / ncols + eps);

    const float4 m = ((const float4 *) (w + row*s_w))[tid];
    const float4 r = make_float4(scale*v.x*m.x, scale*v.y*m.y, scale*v.z*m.z, scale*v.w*m.w);
    ((float4 *) (norm_out + nrow*ncols))[tid] = r;
    if (dst_q != nullptr) {
        store_q8_1_x4(dst_q, nrow*ncols + 4*tid, r);
    }
}

static __global__ void hc_q8_copy_f32x4(const float4 * __restrict__ src, float4 * __restrict__ dst, const int64_t n4) {
    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n4) {
        dst[k] = src[k];
    }
}

int ggml_cuda_try_hc_post_rms_norm_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * sig = cgraph->nodes[i];
    if (ggml_cuda_hc_fusion_disabled() || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * scl  = cgraph->nodes[i + 1];
    ggml_tensor *       post = cgraph->nodes[i + 2];
    if (scl->op != GGML_OP_SCALE || scl->src[0] != sig || post->op != GGML_OP_DSV4_HC_POST || post->src[2] != scl ||
        post->src[3] != nullptr || !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        return 0;
    }
    int j = i + 3;
    const ggml_tensor * xin = post;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == xin) {
        xin = cgraph->nodes[j++];
    }
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * norm = cgraph->nodes[j];
    ggml_tensor *       mul  = cgraph->nodes[j + 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != xin || mul->op != GGML_OP_MUL ||
        (mul->src[0] != norm && mul->src[1] != norm) || !ggml_node_has_n_uses(cgraph, j, 1)) {
        return 0;
    }
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * inject   = sig->src[0];
    const ggml_tensor * w        = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    const int64_t ncols = x->ne[0];
    const int64_t hc    = residual->ne[1];
    const int64_t ntok  = x->ne[1]; // tokens (GGML_CUDA_DISABLE_HC_FUSION_MT: only 1)
    if (hc != HC_Q8_STREAMS || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        inject->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        post->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 ||
        ntok < 1 || ntok > HC_Q8_MAX_TOKENS || (ntok > 1 && ggml_cuda_hc_fusion_mt_disabled()) || x->nb[1] % 16 != 0 ||
        residual->ne[0] != ncols || residual->ne[2] != ntok || residual->ne[3] != 1 || residual->nb[0] != sizeof(float) ||
        residual->nb[1] % 16 != 0 || residual->nb[2] % 16 != 0 || inject->ne[0] != hc || inject->ne[1] != ntok ||
        inject->ne[2] != 1 || inject->ne[3] != 1 ||
        !ggml_is_contiguous(post) || !ggml_are_same_shape(post, residual) ||
        norm->ne[0] != ncols || ggml_nrows(norm) != hc*ntok || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, norm) ||
        !ggml_is_contiguous(w) || w->ne[0] != ncols || (ggml_nrows(w) != 1 && (ggml_nrows(w) != hc || w->ne[1] != hc)) ||
        ((uintptr_t) x->data) % 16 != 0 || ((uintptr_t) residual->data) % 16 != 0 || ((uintptr_t) post->data) % 16 != 0 ||
        ((uintptr_t) mul->data) % 16 != 0 || ((uintptr_t) w->data) % 16 != 0) {
        return 0;
    }
    const int block_size = (int) (ncols / 4);
    if (ncols % 4 != 0 || (block_size != 256 && block_size != 512 && block_size != 1024)) {
        return 0;
    }

    // x, residual and inject are often dead after hc_post, so the allocator may give their memory to the outputs; blocks
    // of other streams / tokens may still read them then. Only an output exactly in place of residual is safe.
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    auto unsafe = [&](const ggml_tensor * out) {
        return overlap(out, x) || overlap(out, inject) || overlap(out, w) ||
            (overlap(out, residual) && (out->data != residual->data || !ggml_is_contiguous(residual)));
    };
    const bool post_scratch = unsafe(post) || !ggml_is_contiguous(post);
    const bool norm_scratch = unsafe(mul) || overlap(mul, post);
    ggml_cuda_pool_alloc<float> post_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float> norm_tmp(ctx.pool());
    if (post_scratch) {
        post_tmp.alloc(ggml_nelements(post));
    }
    if (norm_scratch) {
        norm_tmp.alloc(ggml_nelements(mul));
    }

    void * q = nullptr;
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, j + 1, mul);
    if (y != nullptr) {
        q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    float post_scale;
    float post_bias;
    memcpy(&post_scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&post_bias,  (const float *) scl->op_params + 1, sizeof(float));

    const float * xd = (const float *) x->data;
    const float * rd = (const float *) residual->data;
    const float * id = (const float *) inject->data;
    const float * wd = (const float *) w->data;
    float * pd = post_scratch ? post_tmp.get() : (float *) post->data;
    float * nd = norm_scratch ? norm_tmp.get() : (float *) mul->data;
    block_q8_1 * qd = (block_q8_1 *) q;
    const int64_t s_inject  = inject->nb[0] / sizeof(float);
    const int64_t s_res     = residual->nb[1] / sizeof(float);
    const int64_t s_res_out = post->nb[1] / sizeof(float);
    const int64_t s_w       = ggml_nrows(w) == 1 ? 0 : w->nb[1] / sizeof(float);
    const int64_t s_x_t        = x->nb[1] / sizeof(float);
    const int64_t s_inject_t   = inject->nb[1] / sizeof(float);
    const int64_t s_res_t      = residual->nb[2] / sizeof(float);
    const int64_t s_res_out_t  = post->nb[2] / sizeof(float);
    const dim3 grid((unsigned) hc, (unsigned) ntok);
    cudaStream_t stream = ctx.stream();
    switch (block_size) {
        case  256: hc_post_rms_norm_q8_1_f32< 256><<<grid,  256, 0, stream>>>(xd, rd, id, wd, pd, nd, qd, s_inject, s_res, s_res_out, s_w, post_scale, post_bias, ncols, eps, s_x_t, s_inject_t, s_res_t, s_res_out_t); break;
        case  512: hc_post_rms_norm_q8_1_f32< 512><<<grid,  512, 0, stream>>>(xd, rd, id, wd, pd, nd, qd, s_inject, s_res, s_res_out, s_w, post_scale, post_bias, ncols, eps, s_x_t, s_inject_t, s_res_t, s_res_out_t); break;
        case 1024: hc_post_rms_norm_q8_1_f32<1024><<<grid, 1024, 0, stream>>>(xd, rd, id, wd, pd, nd, qd, s_inject, s_res, s_res_out, s_w, post_scale, post_bias, ncols, eps, s_x_t, s_inject_t, s_res_t, s_res_out_t); break;
        default: GGML_ABORT("unexpected block size %d", block_size);
    }
    CUDA_CHECK(cudaGetLastError());
    if (post_scratch) {
        const int64_t n4 = ggml_nelements(post) / 4;
        hc_q8_copy_f32x4<<<(n4 + 255) / 256, 256, 0, stream>>>((const float4 *) pd, (float4 *) post->data, n4);
        CUDA_CHECK(cudaGetLastError());
    }
    if (norm_scratch) {
        const int64_t n4 = ggml_nelements(mul) / 4;
        hc_q8_copy_f32x4<<<(n4 + 255) / 256, 256, 0, stream>>>((const float4 *) nd, (float4 *) mul->data, n4);
        CUDA_CHECK(cudaGetLastError());
    }
    return j + 1 - i;
}

// GGML_CUDA_HC_POST_MMQ (default on, 0 = off): the prefill fusion below
static bool ggml_cuda_hc_post_mmq_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_POST_MMQ");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

int ggml_cuda_try_hc_post_rms_norm_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * sig = cgraph->nodes[i];
    if (ggml_cuda_hc_fusion_disabled() || !ggml_cuda_hc_post_mmq_enabled() || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || i + 5 >= cgraph->n_nodes ||
        !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * scl  = cgraph->nodes[i + 1];
    ggml_tensor *       post = cgraph->nodes[i + 2];
    if (scl->op != GGML_OP_SCALE || scl->src[0] != sig || post->op != GGML_OP_DSV4_HC_POST || post->src[2] != scl ||
        post->src[3] != nullptr || !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        return 0;
    }
    // reshapes are views (no kernel), so any of them in between can be skipped
    auto skip_reshapes = [&](int n) {
        while (n < cgraph->n_nodes && cgraph->nodes[n]->op == GGML_OP_RESHAPE) {
            ++n;
        }
        return n;
    };
    // t is base or a chain of reshapes of base
    auto reshape_of = [](const ggml_tensor * t, const ggml_tensor * base) {
        while (t != base && t->op == GGML_OP_RESHAPE) {
            t = t->src[0];
        }
        return t == base;
    };
    const int j = skip_reshapes(i + 3);
    if (j + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * norm = cgraph->nodes[j];
    ggml_tensor *       mul  = cgraph->nodes[j + 1];
    if (norm->op != GGML_OP_RMS_NORM || !reshape_of(norm->src[0], post) || mul->op != GGML_OP_MUL ||
        (mul->src[0] != norm && mul->src[1] != norm) || !ggml_node_has_n_uses(cgraph, j, 1)) {
        return 0;
    }
    const int k = skip_reshapes(j + 2);
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[k];
    if (mm->op != GGML_OP_MUL_MAT || !reshape_of(mm->src[1], mul)) {
        return 0;
    }
    const ggml_tensor * yin = mm->src[1];
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * inject   = sig->src[0];
    const ggml_tensor * w        = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * wd       = mm->src[0];

    const int64_t ncols = x->ne[0];
    const int64_t hc    = residual->ne[1];
    const int64_t ntok  = x->ne[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // the conditions under which ggml_cuda_mul_mat would run mm on mul_mat_q with an F32 src1
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(wd->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(wd) != ggml_backend_buffer_get_alloc_size(wd->buffer, wd) && wd->view_src;
    if (hc != HC_Q8_STREAMS || ntok < 256 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        inject->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        post->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[1] % 16 != 0 ||
        residual->ne[0] != ncols || residual->ne[2] != ntok || residual->ne[3] != 1 || residual->nb[0] != sizeof(float) ||
        residual->nb[1] % 16 != 0 || residual->nb[2] % 16 != 0 || inject->ne[0] != hc || inject->ne[1] != ntok ||
        inject->ne[2] != 1 || inject->ne[3] != 1 ||
        !ggml_is_contiguous(post) || !ggml_are_same_shape(post, residual) ||
        norm->ne[0] != ncols || ggml_nrows(norm) != hc*ntok || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, norm) ||
        !ggml_is_contiguous(w) || w->ne[0] != ncols || (ggml_nrows(w) != 1 && (ggml_nrows(w) != hc || w->ne[1] != hc)) ||
        ((uintptr_t) x->data) % 16 != 0 || ((uintptr_t) residual->data) % 16 != 0 || ((uintptr_t) post->data) % 16 != 0 ||
        ((uintptr_t) mul->data) % 16 != 0 || ((uintptr_t) w->data) % 16 != 0 ||
        // mm: the hc down projection of the normed streams, one column per token
        !ggml_is_quantized(wd->type) || bad_padding_clear || mm->type != GGML_TYPE_F32 || ggml_get_src_scale(mm, 0) != nullptr ||
        ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD || yin->ne[0] != hc*ncols || yin->ne[1] != ntok ||
        yin->ne[2] != 1 || yin->ne[3] != 1 || !ggml_is_contiguous(yin) || wd->ne[0] != hc*ncols || wd->ne[2] != 1 || wd->ne[3] != 1 ||
        !ggml_cuda_should_use_mmq(wd->type, cc, ntok, /*n_experts =*/ 0)) {
        return 0;
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    float post_scale;
    float post_bias;
    memcpy(&post_scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&post_bias,  (const float *) scl->op_params + 1, sizeof(float));

    // x and residual are often dead after hc_post, so the allocator may give their memory to the outputs: with blocks of
    // different tokens running at the same time that is only safe for an output in place of residual (same layout)
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (const ggml_tensor * out : {(const ggml_tensor *) mul, (const ggml_tensor *) post}) {
        if (overlap(out, x) || overlap(out, inject) || overlap(out, w) ||
            (overlap(out, residual) && (out->data != residual->data || !ggml_is_contiguous(residual)))) {
            return 0;
        }
    }
    if (overlap(mul, post)) {
        return 0;
    }

    ggml_cuda_pool_alloc<char> q(ctx.pool(), ggml_cuda_mul_mat_q_src1_size(hc*ncols, ntok));
    if (!hc_post_rms_norm_mmq_q8_1_cuda((const float *) x->data, (const float *) residual->data, (const float *) inject->data,
            (const float *) w->data, (float *) post->data, (float *) mul->data, q.get(), wd->type,
            x->nb[1] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
            post->nb[1] / sizeof(float), post->nb[2] / sizeof(float), inject->nb[0] / sizeof(float), inject->nb[1] / sizeof(float),
            ggml_nrows(w) == 1 ? 0 : w->nb[1] / sizeof(float), post_scale, post_bias, (int) ncols, (int) hc, (int) ntok, eps,
            ctx.stream())) {
        return 0;
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_mul_mat_q(ctx, wd, yin, nullptr, mm, nullptr, q.get());
    return k - i;
}

static constexpr int HC_Q8_UP_K    = 256; // columns of the hc up projection
static constexpr int HC_Q8_UP_COLS = 32;  // embedding columns per block (one q8_1 block of the mixed output)

template <ggml_type type>
struct hc_q8_vec_dot;

#define HC_Q8_VEC_DOT(T, f, v) template <> struct hc_q8_vec_dot<T> { \
    static constexpr int vdr = v; \
    static __device__ __forceinline__ float dot(const void * vx, const block_q8_1 * y, const int & kbx, const int & kqs) { return f(vx, y, kbx, kqs); } };
HC_Q8_VEC_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, VDR_Q4_K_Q8_1_MMVQ)
HC_Q8_VEC_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, VDR_Q5_K_Q8_1_MMVQ)
HC_Q8_VEC_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, VDR_Q6_K_Q8_1_MMVQ)
HC_Q8_VEC_DOT(GGML_TYPE_Q8_0, vec_dot_q8_0_q8_1, VDR_Q8_0_Q8_1_MMVQ)
#undef HC_Q8_VEC_DOT

// gate[s*n_embd + c] = W_up[s*n_embd + c] . silu(lo) for the 32 columns c of this block and every stream s, then
// dst[c] = scale * sum_s xn[s][c] * sigmoid(gate[s][c]) in the order of dsv4_hc_pre_f32
template <ggml_type type, int block_size>
static __global__ void __launch_bounds__(block_size, 1024/block_size)
hc_silu_up_pre_q8_1_f32(const void * __restrict__ vw, const float * __restrict__ lo, const float * __restrict__ xn,
                        float * __restrict__ dst, block_q8_1 * __restrict__ dst_q, const int64_t stride_row_w,
                        const int64_t s_xn, const int n_embd, const float scale,
                        const int64_t s_lo_t, const int64_t s_xn_t, const int64_t s_dst_t) {
    constexpr int K     = HC_Q8_UP_K;
    constexpr int cols  = HC_Q8_UP_COLS;
    constexpr int qk    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr   = hc_q8_vec_dot<type>::vdr;
    constexpr int lanes = (K/qk) * (qi/vdr); // threads per row
    constexpr int rows  = HC_Q8_STREAMS * cols;
    constexpr int rows_per_iter = block_size / lanes;
    static_assert(block_size >= K && block_size % lanes == 0 && rows % rows_per_iter == 0, "bad block size");
    static_assert(lanes <= ggml_cuda_get_physical_warp_size() && (lanes & (lanes - 1)) == 0, "bad lanes per row");

    __shared__ float      s_lo[K];
    __shared__ block_q8_1 s_q[K/QK8_1];
    __shared__ float      s_gate[rows];
    __shared__ float      s_mix[cols];

    // token blockIdx.y
    lo  += blockIdx.y*s_lo_t;
    xn  += blockIdx.y*s_xn_t;
    dst += blockIdx.y*s_dst_t;
    if (dst_q != nullptr) {
        dst_q += blockIdx.y*(s_dst_t/QK8_1);
    }
    const int tid = threadIdx.x;
    if (tid < K) {
        s_lo[tid] = ggml_cuda_op_silu_single(lo[tid]);
    }
    __syncthreads();
    if (tid < K/4) {
        store_q8_1_x4(s_q, 4*tid, ((const float4 *) s_lo)[tid]);
    }
    __syncthreads();

    const int c0   = blockIdx.x * cols;
    const int lane = tid % lanes;
    const int kbx  = lane / (qi/vdr);
    const int kqs  = vdr * (lane % (qi/vdr));
    const int kby  = kbx * (qk/QK8_1);
    // all dot products first so that the weight loads of every row are in flight together
    constexpr int iters = rows / rows_per_iter;
    float t[iters];
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int r = it*rows_per_iter + tid / lanes;
        const int64_t row = (int64_t) (r / cols) * n_embd + c0 + r % cols;
        t[it] = hc_q8_vec_dot<type>::dot(vw, &s_q[kby], row*stride_row_w + kbx, kqs);
    }
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const float sum = warp_reduce_sum<lanes>(t[it]);
        if (lane == 0) {
            s_gate[it*rows_per_iter + tid / lanes] = sum;
        }
    }
    __syncthreads();

    if (tid < cols) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC_Q8_STREAMS; ++s) {
            const float xv = xn[s*s_xn + c0 + tid];
            const float wv = 1.0f / (1.0f + expf(-s_gate[s*cols + tid]));
            sum += xv * wv;
        }
        const float m = scale * sum;
        dst[c0 + tid] = m;
        s_mix[tid] = m;
    }
    if (dst_q != nullptr) {
        __syncthreads();
        if (tid < cols/4) {
            store_q8_1_x4(dst_q, c0 + 4*tid, ((const float4 *) s_mix)[tid]);
        }
    }
}

int ggml_cuda_try_hc_silu_up_pre_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * act = cgraph->nodes[i];
    if (ggml_cuda_hc_fusion_disabled() || act->op != GGML_OP_UNARY || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU ||
        i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != act || !ggml_node_has_n_uses(cgraph, i, 1) ||
        !ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        return 0;
    }
    int j = i + 2;
    const ggml_tensor * gin = mm;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == gin &&
           ggml_node_get_use_count(cgraph, j) == 1) {
        gin = cgraph->nodes[j++];
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * pre = cgraph->nodes[j];
    if (pre->op != GGML_OP_DSV4_HC_PRE || pre->src[1] != gin || ggml_get_op_params_i32(pre, 1) == 0) {
        return 0;
    }
    const ggml_tensor * lo = act->src[0];
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * xn = pre->src[0];
    const ggml_type type = w->type;
    const int64_t n_embd = xn->ne[0];
    const int64_t ntok   = lo->ne[1];
    if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0) ||
        ntok < 1 || ntok > HC_Q8_MAX_TOKENS || (ntok > 1 && ggml_cuda_hc_fusion_mt_disabled()) ||
        lo->type != GGML_TYPE_F32 || lo->nb[0] != sizeof(float) || lo->ne[0] != HC_Q8_UP_K || ggml_nrows(lo) != ntok ||
        lo->ne[2] != 1 || lo->ne[3] != 1 || lo->nb[1] % 16 != 0 ||
        ggml_get_src_scale(mm, 0) != nullptr || !ggml_is_matrix(w) || w->ne[0] != HC_Q8_UP_K ||
        w->ne[1] != HC_Q8_STREAMS*n_embd || w->nb[0] != ggml_type_size(type) ||
        (w->nb[1] / ggml_type_size(type)) * ggml_type_size(type) != w->nb[1] ||
        mm->type != GGML_TYPE_F32 || ggml_nrows(mm) != ntok ||
        gin->ne[0] != n_embd || gin->ne[1] != HC_Q8_STREAMS || ggml_nrows(gin) != HC_Q8_STREAMS*ntok ||
        xn->type != GGML_TYPE_F32 || xn->ne[1] != HC_Q8_STREAMS || xn->ne[2] != ntok || xn->ne[3] != 1 ||
        xn->nb[0] != sizeof(float) || pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre) ||
        pre->ne[0] != n_embd || ggml_nrows(pre) != ntok || n_embd % HC_Q8_UP_COLS != 0 ||
        ((uintptr_t) lo->data) % 16 != 0) {
        return 0;
    }
    {
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        if (overlap(pre, lo) || overlap(pre, xn) || overlap(pre, w)) {
            return 0;
        }
    }

    void * q = nullptr;
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, j, pre);
    if (y != nullptr) {
        q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    }

    const float scale = ggml_get_op_params_f32(pre, 0);
    const int64_t stride_row_w = w->nb[1] / ggml_type_size(type);
    const int64_t s_xn = xn->nb[1] / sizeof(float);
    const dim3 grid((unsigned) (n_embd / HC_Q8_UP_COLS), (unsigned) ntok);
    const int64_t s_lo_t  = lo->nb[1] / sizeof(float);
    const int64_t s_xn_t  = xn->nb[2] / sizeof(float);
    const int64_t s_dst_t = pre->nb[1] / sizeof(float);
    const void * wd = w->data;
    const float * ld = (const float *) lo->data;
    const float * xd = (const float *) xn->data;
    float * dd = (float *) pre->data;
    block_q8_1 * qd = (block_q8_1 *) q;
    cudaStream_t stream = ctx.stream();
    // threads per block (GGML_CUDA_HC_UP_BS: 1024, 512 or 256): n_embd/32 blocks, smaller ones fit 2 or 4 per CU
    static const int bs_env = getenv("GGML_CUDA_HC_UP_BS") ? atoi(getenv("GGML_CUDA_HC_UP_BS")) : 1024;
    const auto go = [&](auto bs_tag) {
        constexpr int bs = decltype(bs_tag)::value;
        switch (type) {
            case GGML_TYPE_Q4_K: hc_silu_up_pre_q8_1_f32<GGML_TYPE_Q4_K, bs><<<grid, bs, 0, stream>>>(wd, ld, xd, dd, qd, stride_row_w, s_xn, (int) n_embd, scale, s_lo_t, s_xn_t, s_dst_t); break;
            case GGML_TYPE_Q5_K: hc_silu_up_pre_q8_1_f32<GGML_TYPE_Q5_K, bs><<<grid, bs, 0, stream>>>(wd, ld, xd, dd, qd, stride_row_w, s_xn, (int) n_embd, scale, s_lo_t, s_xn_t, s_dst_t); break;
            case GGML_TYPE_Q6_K: hc_silu_up_pre_q8_1_f32<GGML_TYPE_Q6_K, bs><<<grid, bs, 0, stream>>>(wd, ld, xd, dd, qd, stride_row_w, s_xn, (int) n_embd, scale, s_lo_t, s_xn_t, s_dst_t); break;
            case GGML_TYPE_Q8_0: hc_silu_up_pre_q8_1_f32<GGML_TYPE_Q8_0, bs><<<grid, bs, 0, stream>>>(wd, ld, xd, dd, qd, stride_row_w, s_xn, (int) n_embd, scale, s_lo_t, s_xn_t, s_dst_t); break;
            default: GGML_ABORT("unexpected type");
        }
    };
    switch (bs_env) {
        case 256: go(std::integral_constant<int, 256>{}); break;
        case 512: go(std::integral_constant<int, 512>{}); break;
        default:  go(std::integral_constant<int, 1024>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return j - i;
}
