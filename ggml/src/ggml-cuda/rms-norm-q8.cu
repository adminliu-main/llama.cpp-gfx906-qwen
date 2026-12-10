#include "rms-norm-q8.cuh"
#include "mmvq.cuh"
#include "unary.cuh"

#include <cstdint>

#define RMS_NORM_Q8_1_MAX_ROWS 8

// one block per row, one float4 per thread; 8 consecutive threads hold one q8_1 block of 32 values
template <int block_size>
static __global__ void rms_norm_mul_q8_1_f32(const float * __restrict__ x, const float * __restrict__ mul,
                                             float * __restrict__ dst, block_q8_1 * __restrict__ dst_q,
                                             const int64_t stride_row, const int ncols, const float eps) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = block_size / warp_size;
    static_assert(warp_size % 8 == 0, "a q8_1 block must not cross warps");

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float4 xv = ((const float4 *) (x + row*stride_row))[tid];
    float tmp = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    tmp = warp_reduce_sum<warp_size>(tmp);
    if constexpr (nwarps > 1) {
        __shared__ float s_sum[nwarps];
        if (tid % warp_size == 0) {
            s_sum[tid / warp_size] = tmp;
        }
        __syncthreads();
        tmp = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            tmp += s_sum[w];
        }
    }
    const float scale = rsqrtf(tmp / ncols + eps);

    // same order as rms_norm_f32 with do_multiply
    const float4 m = ((const float4 *) mul)[tid];
    const float4 r = make_float4(scale*xv.x*m.x, scale*xv.y*m.y, scale*xv.z*m.z, scale*xv.w*m.w);
    ((float4 *) (dst + (int64_t) row*ncols))[tid] = r;
    store_q8_1_x4(dst_q, (int64_t) row*ncols + 4*tid, r);
}

// src1 of a later quantized matmul of t that goes to mul_mat_vec_q and whose q8_1 rows are the 32-value blocks of t
// in memory order, or nullptr
const ggml_tensor * ggml_cuda_find_mmvq_src1(const ggml_cgraph * cgraph, int i, const ggml_tensor * t) {
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ggml_tensor * y = n->src[1];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && y != nullptr && y->data == t->data &&
            ggml_is_quantized(n->src[0]->type) && y->type == GGML_TYPE_F32 && ggml_nelements(y) == ggml_nelements(t) &&
            ggml_is_contiguous(y) && y->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_nrows(y) <= RMS_NORM_Q8_1_MAX_ROWS) {
            return y;
        }
    }
    return nullptr;
}

bool ggml_cuda_try_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_RMS_NORM_Q8_1") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor *       mul  = cgraph->nodes[i + 1];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    if (x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        x->ne[2] != 1 || x->ne[3] != 1 || nrows > RMS_NORM_Q8_1_MAX_ROWS || ncols % MATRIX_ROW_PADDING != 0 ||
        ncols/4 > 1024 || x->nb[1] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0 ||
        !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, x) || ((uintptr_t) mul->data) % 16 != 0 ||
        !ggml_is_contiguous(w) || w->ne[0] != ncols || ggml_nrows(w) != 1 || ((uintptr_t) w->data) % 16 != 0) {
        return false;
    }
    // the output may alias x exactly (a block reads its row before it writes it), but must not overlap anything else
    {
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        if (overlap(mul, w) || (overlap(mul, x) && (x->data != mul->data || x->nb[1] != mul->nb[1]))) {
            return false;
        }
    }
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i + 1, mul);
    if (y == nullptr) {
        return false;
    }
    void * q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    if (q == nullptr) {
        return false;
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const int block_size = (int) (ncols / 4);
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;
    float * dd = (float *) mul->data;
    block_q8_1 * qd = (block_q8_1 *) q;
    const int64_t s1 = x->nb[1] / sizeof(float);
    switch (block_size) {
        case  128: rms_norm_mul_q8_1_f32< 128><<<nrows,  128, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  256: rms_norm_mul_q8_1_f32< 256><<<nrows,  256, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  384: rms_norm_mul_q8_1_f32< 384><<<nrows,  384, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  512: rms_norm_mul_q8_1_f32< 512><<<nrows,  512, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  640: rms_norm_mul_q8_1_f32< 640><<<nrows,  640, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  768: rms_norm_mul_q8_1_f32< 768><<<nrows,  768, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case  896: rms_norm_mul_q8_1_f32< 896><<<nrows,  896, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        case 1024: rms_norm_mul_q8_1_f32<1024><<<nrows, 1024, 0, ctx.stream()>>>(xd, wd, dd, qd, s1, ncols, eps); break;
        default: GGML_ABORT("unexpected block size %d", block_size);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// shared expert tail + rms_norm * weight + q8_1, one block per row, one float4 of the row per thread.
// The gate dot product uses the first 256 threads in the same order as shexp_gate_f32<256>, the norm the same order as
// rms_norm_mul_q8_1_f32, so the results match the separate kernels bit for bit.
// out and norm_out may alias the row inputs exactly: all of x is read before the first barrier and a thread reads its
// own float4 of shexp/moe_out/residual before it writes out/norm_out.
template <int block_size>
static __global__ void shexp_gate_rms_norm_q8_1_f32(const float * __restrict__ x, const float * __restrict__ w_gate,
                                                    const float * shexp, const float * moe_out, const float * residual,
                                                    float * out, const float * __restrict__ w_norm, float * norm_out,
                                                    block_q8_1 * __restrict__ dst_q,
                                                    const int64_t s1_x, const int64_t s1_shexp, const int64_t s1_moe,
                                                    const int64_t s1_res, const int64_t s1_out, const float eps,
                                                    const float * __restrict__ experts, // moe_out from these if not null
                                                    const float * __restrict__ expert_scale,
                                                    const float * __restrict__ weights, const int n_used) {
    constexpr int warp_size    = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps       = block_size / warp_size;
    constexpr int gate_threads = 256;
    constexpr int gate_warps   = gate_threads / warp_size;
    constexpr int ncols4       = block_size;
    static_assert(block_size >= gate_threads, "the gate dot product needs 256 threads");

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    __shared__ float s_gate[nwarps];
    __shared__ float s_norm[nwarps];

    // the row inputs first, so that their loads overlap the gate dot product
    const float4 s = ((const float4 *) (shexp    + row*s1_shexp))[tid];
    const float4 r = ((const float4 *) (residual + row*s1_res))[tid];
    const float4 m = experts != nullptr ? shexp_moe_sum4(experts, expert_scale, weights, 4*ncols4, n_used, row, tid) :
                                          ((const float4 *) (moe_out + row*s1_moe))[tid];

    float sum = 0.0f;
    if (tid < gate_threads) {
        const float4 * x4 = (const float4 *) (x + row*s1_x);
        const float4 * w4 = (const float4 *) w_gate;
        for (int i = tid; i < ncols4; i += gate_threads) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            sum += xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w;
        }
    }
    sum = warp_reduce_sum<warp_size>(sum);
    if (lane == 0) {
        s_gate[warp] = sum;
    }
    __syncthreads();
    sum = lane < gate_warps ? s_gate[lane] : 0.0f;
    sum = warp_reduce_sum<warp_size>(sum);
    const float g = 1.0f / (1.0f + expf(-sum));

    const float4 o = make_float4((m.x + s.x*g) + r.x, (m.y + s.y*g) + r.y, (m.z + s.z*g) + r.z, (m.w + s.w*g) + r.w);
    ((float4 *) (out + row*s1_out))[tid] = o;

    float tmp = o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w;
    tmp = warp_reduce_sum<warp_size>(tmp);
    if (lane == 0) {
        s_norm[warp] = tmp;
    }
    __syncthreads();
    tmp = 0.0f;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        tmp += s_norm[w];
    }
    const int ncols = 4*ncols4;
    const float scale = rsqrtf(tmp / ncols + eps);

    const float4 wn = ((const float4 *) w_norm)[tid];
    const float4 v  = make_float4(scale*o.x*wn.x, scale*o.y*wn.y, scale*o.z*wn.z, scale*o.w*wn.w);
    ((float4 *) (norm_out + (int64_t) row*ncols))[tid] = v;
    store_q8_1_x4(dst_q, (int64_t) row*ncols + 4*tid, v);
}

bool ggml_cuda_try_shexp_gate_rms_norm_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                            const ggml_tensor * x, const ggml_tensor * w_gate, const ggml_tensor * shexp,
                                            const ggml_tensor * moe_out, const ggml_tensor * residual, ggml_tensor * out,
                                            const ggml_cuda_shexp_moe_src * moe) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_RMS_NORM_Q8_1") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_SHEXP_NORM_FUSION") != nullptr;
    if (disabled || i + 1 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor *       mul  = cgraph->nodes[i + 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != out || mul->op != GGML_OP_MUL ||
        (mul->src[0] != norm && mul->src[1] != norm)) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    // the shapes, types and alignment of x, shexp, moe_out, residual and out were checked by the shexp_gate fusion
    const int64_t ncols = out->ne[0];
    const int64_t nrows = out->ne[1];
    const int block_size = (int) (ncols / 4);
    if (nrows > RMS_NORM_Q8_1_MAX_ROWS || ncols % MATRIX_ROW_PADDING != 0 ||
        (block_size != 256 && block_size != 512 && block_size != 1024) ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, out) ||
        ((uintptr_t) mul->data) % 16 != 0 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != ncols || ggml_nrows(w) != 1 || ((uintptr_t) w->data) % 16 != 0) {
        return false;
    }

    // norm_out may alias a row input exactly, but must not overlap the weights or out
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(mul, w_gate) || overlap(mul, w) || overlap(mul, out) || overlap(out, w)) {
        return false;
    }
    for (const ggml_tensor * t : { x, shexp, moe_out, residual }) {
        if (overlap(mul, t) && (t->data != mul->data || t->nb[1] != mul->nb[1])) {
            return false;
        }
    }
    if (moe != nullptr && !ggml_cuda_shexp_moe_src_ok(*moe, moe_out, { out, mul })) {
        return false;
    }

    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i + 1, mul);
    if (y == nullptr) {
        return false;
    }
    void * q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    if (q == nullptr) {
        return false;
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const int64_t fs = sizeof(float);
    const float * xd  = (const float *) x->data;
    const float * wgd = (const float *) w_gate->data;
    const float * shd = (const float *) shexp->data;
    const float * mod = (const float *) moe_out->data;
    const float * red = (const float *) residual->data;
    float       * od  = (float *) out->data;
    const float * wd  = (const float *) w->data;
    float       * nd  = (float *) mul->data;
    block_q8_1  * qd  = (block_q8_1 *) q;
    const int64_t s_x = x->nb[1]/fs, s_sh = shexp->nb[1]/fs, s_mo = moe_out->nb[1]/fs, s_re = residual->nb[1]/fs,
                  s_o = out->nb[1]/fs;
    const float * ed  = moe ? (const float *) moe->experts->data : nullptr;
    const float * esd = moe && moe->expert_scale ? (const float *) moe->expert_scale->data : nullptr;
    const float * ewd = moe ? (const float *) moe->weights->data : nullptr;
    const int  n_used = moe ? (int) moe->experts->ne[1] : 0;
    switch (block_size) {
        case  256: shexp_gate_rms_norm_q8_1_f32< 256><<<nrows,  256, 0, ctx.stream()>>>(
                       xd, wgd, shd, mod, red, od, wd, nd, qd, s_x, s_sh, s_mo, s_re, s_o, eps, ed, esd, ewd, n_used); break;
        case  512: shexp_gate_rms_norm_q8_1_f32< 512><<<nrows,  512, 0, ctx.stream()>>>(
                       xd, wgd, shd, mod, red, od, wd, nd, qd, s_x, s_sh, s_mo, s_re, s_o, eps, ed, esd, ewd, n_used); break;
        case 1024: shexp_gate_rms_norm_q8_1_f32<1024><<<nrows, 1024, 0, ctx.stream()>>>(
                       xd, wgd, shd, mod, red, od, wd, nd, qd, s_x, s_sh, s_mo, s_re, s_o, eps, ed, esd, ewd, n_used); break;
        default: GGML_ABORT("unexpected block size %d", block_size);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// dst = op(x)*g with rows of n values (strides sx, sg), one float4 per thread
template <int op>
static __global__ void unary_mul_q8_1_f32(const float * x, const float * g, float * dst, block_q8_1 * __restrict__ dst_q,
                                          const int64_t k, const int n, const int64_t sx, const int64_t sg) {
    const int64_t i0 = 4*((int64_t) blockDim.x*blockIdx.x + threadIdx.x);
    if (i0 >= k) {
        return; // k is a multiple of 32: whole q8_1 blocks drop out
    }
    const int64_t row = i0 / n;
    const int64_t col = i0 % n;
    const float * xr = x + row*sx + col;
    const float * gr = g + row*sg + col;

    float v[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const float a = op == 0 ? ggml_cuda_op_silu_single(xr[l]) : 1.0f / (1.0f + expf(-xr[l]));
        v[l] = a * gr[l];
    }
    const float4 r = make_float4(v[0], v[1], v[2], v[3]);
    *((float4 *) (dst + i0)) = r;
    store_q8_1_x4(dst_q, i0, r);
}

bool ggml_cuda_try_unary_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_RMS_NORM_Q8_1") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * unary = cgraph->nodes[i];
    ggml_tensor *       mul   = cgraph->nodes[i + 1];
    const ggml_tensor * x     = unary->src[0];
    const ggml_tensor * g     = mul->src[0] == unary ? mul->src[1] : mul->src[0];

    const ggml_unary_op uop = ggml_get_unary_op(unary);
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const int64_t n = x->ne[0];
    const int64_t k = ggml_nelements(mul);
    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, g) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous_1(x) || !ggml_is_contiguous_1(g) || x->nb[0] != sizeof(float) ||
        g->nb[0] != sizeof(float) || n % 4 != 0 || x->nb[1] % 4 != 0 || g->nb[1] % 4 != 0 || ((uintptr_t) mul->data) % 16 != 0) {
        return false;
    }
    // the dst rows must hold whole q8_1 blocks of the matmul input; dst may not overlap the inputs except exactly
    const char * d0 = (const char *) mul->data;
    const char * d1 = d0 + ggml_nbytes(mul);
    for (const ggml_tensor * s : { x, g }) {
        const char * s0 = (const char *) s->data;
        if (s0 != d0 && s0 < d1 && d0 < s0 + ggml_nbytes(s)) {
            return false;
        }
        if (s0 == d0 && s->nb[1] != mul->nb[1]) {
            return false;
        }
    }
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i + 1, mul);
    if (y == nullptr) {
        return false;
    }
    void * q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    if (q == nullptr) {
        return false;
    }

    const int block_size = 256;
    const int64_t nblocks = (k/4 + block_size - 1) / block_size;
    const int64_t sx = x->nb[1] / sizeof(float);
    const int64_t sg = g->nb[1] / sizeof(float);
    if (uop == GGML_UNARY_OP_SILU) {
        unary_mul_q8_1_f32<0><<<nblocks, block_size, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data,
            (float *) mul->data, (block_q8_1 *) q, k, (int) n, sx, sg);
    } else {
        unary_mul_q8_1_f32<1><<<nblocks, block_size, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data,
            (float *) mul->data, (block_q8_1 *) q, k, (int) n, sx, sg);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// rms_norm(x) * w * silu(z) (op 0) or * sigmoid(z) (op 1, Qwen4) over rows of 128 values, 32 threads per row with a
// float4 each, 8 rows per block. Same summation order as rms_norm_f32<float, 32, 1, true, true> and the same products
// as unary_mul_q8_1_f32<op>. dst may alias x or z exactly: a thread reads its own float4 of x and z before it writes it.
// Without q8 (no matrix-vector product reads dst, e.g. prefill) only the f32 dst.
template <int op, bool q8>
static __global__ void rms_norm_silu_mul_q8_1_f32(const float * x, const float * __restrict__ w, const float * z,
                                                  float * dst, block_q8_1 * __restrict__ dst_q, const int nrows,
                                                  const int ne1, const int64_t sx1, const int64_t sx2,
                                                  const int64_t sz1, const int64_t sz2, const float eps) {
    const int row  = blockIdx.x*8 + threadIdx.x/32;
    const int lane = threadIdx.x % 32;
    if (row >= nrows) {
        return; // whole rows drop out
    }
    const int i1 = row % ne1;
    const int i2 = row / ne1;

    const float4 xv = ((const float4 *) (x + i1*sx1 + i2*sx2))[lane];
    const float4 zv = ((const float4 *) (z + i1*sz1 + i2*sz2))[lane];
    float tmp = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(tmp / 128 + eps);

    const float4 wv = ((const float4 *) w)[lane];
    float4 r = make_float4(scale*xv.x, scale*xv.y, scale*xv.z, scale*xv.w);
    r.x *= wv.x;
    r.y *= wv.y;
    r.z *= wv.z;
    r.w *= wv.w;
    const auto act = [](const float a) { return op == 0 ? ggml_cuda_op_silu_single(a) : 1.0f / (1.0f + expf(-a)); };
    const float4 v = make_float4(act(zv.x) * r.x, act(zv.y) * r.y, act(zv.z) * r.z, act(zv.w) * r.w);
    ((float4 *) (dst + (int64_t) row*128))[lane] = v;
    if constexpr (q8) {
        store_q8_1_x4(dst_q, (int64_t) row*128 + 4*lane, v);
    }
}

bool ggml_cuda_try_rms_norm_silu_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                         const ggml_tensor * norm, const ggml_tensor * mul) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * u   = cgraph->nodes[i];
    ggml_tensor *       out = cgraph->nodes[i + 1];
    const ggml_tensor * x   = norm->src[0];
    const ggml_tensor * w   = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * z   = u->src[0];

    const auto rows_ok = [x](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, x) && t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 &&
               t->nb[2] % 16 == 0 && ((uintptr_t) t->data) % 16 == 0;
    };
    if (u->op != GGML_OP_UNARY || (ggml_get_unary_op(u) != GGML_UNARY_OP_SILU && ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID) ||
        x->ne[0] != 128 || x->ne[3] != 1 || !rows_ok(x) || !rows_ok(z) || !ggml_are_same_shape(mul, x) ||
        out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, x) ||
        ((uintptr_t) out->data) % 16 != 0 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != 128 ||
        ggml_nrows(w) != 1 || ((uintptr_t) w->data) % 16 != 0) {
        return false;
    }
    // out may alias x or z exactly, but must not overlap anything else
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(out, w)) {
        return false;
    }
    for (const ggml_tensor * t : { x, z }) {
        if (overlap(out, t) && (t->data != out->data || t->nb[1] != out->nb[1] || t->nb[2] != out->nb[2])) {
            return false;
        }
    }
    // no q8_1 copy wanted (prefill) or none to be had: the f32 result alone, GGML_CUDA_GATED_NORM_F32=0 switches this off
    static const bool f32_disabled = []() {
        const char * e = getenv("GGML_CUDA_GATED_NORM_F32");
        return e != nullptr && atoi(e) == 0;
    }();
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i + 1, out);
    void * q = y != nullptr ? ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream()) : nullptr;
    if (q == nullptr && f32_disabled) {
        return false;
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int nrows = (int) ggml_nrows(x);
    const int64_t fs = sizeof(float);
    const bool silu = ggml_get_unary_op(u) == GGML_UNARY_OP_SILU;
    const auto kernel = q != nullptr ? (silu ? rms_norm_silu_mul_q8_1_f32<0, true>  : rms_norm_silu_mul_q8_1_f32<1, true>)
                                     : (silu ? rms_norm_silu_mul_q8_1_f32<0, false> : rms_norm_silu_mul_q8_1_f32<1, false>);
    kernel<<<(nrows + 7)/8, 256, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) out->data, (block_q8_1 *) q,
        nrows, (int) x->ne[1], x->nb[1]/fs, x->nb[2]/fs, z->nb[1]/fs, z->nb[2]/fs, eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_try_cont_unary_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_RMS_NORM_Q8_1") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_CONT_GATE_FUSION") != nullptr;
    if (disabled || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    static constexpr ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int out_idx = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out_idx, 1)) {
        return false;
    }
    const ggml_tensor * cont  = cgraph->nodes[i];
    const ggml_tensor * unary = cgraph->nodes[i + 1];
    ggml_tensor *       mul   = cgraph->nodes[i + 2];
    const ggml_tensor * v     = cont->src[0];
    if (unary->src[0] != cont || (mul->src[0] != unary && mul->src[1] != unary)) {
        return false;
    }
    const ggml_tensor * g = mul->src[0] == unary ? mul->src[1] : mul->src[0];

    const ggml_unary_op uop = ggml_get_unary_op(unary);
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    // the view: rows of n contiguous values, evenly strided over dims 1..3
    const int64_t n = v->ne[0];
    const int64_t k = ggml_nelements(mul);
    if (v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float) || n % 4 != 0 || v->nb[1] % sizeof(float) != 0 ||
        v->nb[2] != v->ne[1]*v->nb[1] || v->nb[3] != v->ne[2]*v->nb[2] || ggml_nelements(v) != k ||
        unary->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(g) || ggml_nelements(g) != k || !ggml_is_contiguous(mul) || ((uintptr_t) mul->data) % 16 != 0) {
        return false;
    }
    // dst may alias g exactly (same layout, both contiguous), but must not overlap the view
    const char * d0 = (const char *) mul->data;
    const char * d1 = d0 + ggml_nbytes(mul);
    const char * v0 = (const char *) v->data;
    const char * g0 = (const char *) g->data;
    if ((v0 < d1 && d0 < v0 + ggml_nbytes(v)) || (g0 != d0 && g0 < d1 && d0 < g0 + ggml_nbytes(g))) {
        return false;
    }
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i + 2, mul);
    if (y == nullptr) {
        return false;
    }
    void * q = ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
    if (q == nullptr) {
        return false;
    }

    const int block_size = 256;
    const int64_t nblocks = (k/4 + block_size - 1) / block_size;
    const int64_t sx = v->nb[1] / sizeof(float);
    const int64_t sg = n;
    if (uop == GGML_UNARY_OP_SILU) {
        unary_mul_q8_1_f32<0><<<nblocks, block_size, 0, ctx.stream()>>>((const float *) v->data, (const float *) g->data,
            (float *) mul->data, (block_q8_1 *) q, k, (int) n, sx, sg);
    } else {
        unary_mul_q8_1_f32<1><<<nblocks, block_size, 0, ctx.stream()>>>((const float *) v->data, (const float *) g->data,
            (float *) mul->data, (block_q8_1 *) q, k, (int) n, sx, sg);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void * ggml_cuda_try_glu_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GLU_Q8_1") != nullptr;
    if (disabled) {
        return nullptr;
    }

    const ggml_tensor * glu = cgraph->nodes[i];
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || glu->ne[0] % MATRIX_ROW_PADDING != 0) {
        return nullptr;
    }
    const ggml_tensor * y = ggml_cuda_find_mmvq_src1(cgraph, i, glu);
    if (y == nullptr || ggml_cuda_q8_1_counters(ctx, ctx.stream()) == nullptr) {
        return nullptr;
    }
    return ggml_cuda_q8_1_cache_claim(ctx, y, ctx.stream());
}
