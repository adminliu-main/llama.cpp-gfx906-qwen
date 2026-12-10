#include "shexp-gate.cuh"

#include <cstdint>
#include <initializer_list>

static constexpr int SHEXP_GATE_BLOCK_SIZE = 256;

// Blocks (token, split): every block of a token computes the same gate dot product, then the element-wise tail over
// its slice of the row (one block per token if dst overlaps x: a block must read all of x before any block writes).
template <int block_size>
static __global__ void shexp_gate_f32(const float * __restrict__ x,
                                      const float * __restrict__ w_gate,
                                      const float *              shexp,    // dst may alias these three exactly
                                      const float *              moe_out,
                                      const float *              residual, // nullptr: no residual add
                                      float *                    dst,
                                      const int                  ncols4,
                                      const int64_t              s1_x,
                                      const int64_t              s1_shexp,
                                      const int64_t              s1_moe,
                                      const int64_t              s1_res,
                                      const int64_t              s1_dst,
                                      const float * __restrict__ experts, // moe_out from the expert outputs if not null
                                      const float * __restrict__ expert_scale,
                                      const float * __restrict__ weights,
                                      const int                  n_used) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = block_size / warp_size;

    const int t = blockIdx.x;

    const float4 * x4 = (const float4 *) (x + t*s1_x);
    const float4 * w4 = (const float4 *) w_gate;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < ncols4; i += block_size) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        sum += xv.x*wv.x + xv.y*wv.y + xv.z*wv.z + xv.w*wv.w;
    }

    sum = warp_reduce_sum<warp_size>(sum);
    if constexpr (nwarps > 1) {
        __shared__ float s_sum[nwarps];
        const int warp = threadIdx.x / warp_size;
        const int lane = threadIdx.x % warp_size;
        if (lane == 0) {
            s_sum[warp] = sum;
        }
        __syncthreads();
        sum = lane < nwarps ? s_sum[lane] : 0.0f;
        sum = warp_reduce_sum<warp_size>(sum);
    }
    const float g = 1.0f / (1.0f + expf(-sum));

    const float4 * sh4 = (const float4 *) (shexp    + t*s1_shexp);
    const float4 * mo4 = (const float4 *) (moe_out  + t*s1_moe);
    const float4 * re4 = (const float4 *) (residual + t*s1_res);
    float4       * d4  = (float4       *) (dst      + t*s1_dst);
    const int per = (ncols4 + gridDim.y - 1) / gridDim.y;
    const int i1  = min(ncols4, (int) (blockIdx.y + 1)*per);
    for (int i = blockIdx.y*per + threadIdx.x; i < i1; i += block_size) {
        const float4 s = sh4[i];
        const float4 m = experts != nullptr ? shexp_moe_sum4(experts, expert_scale, weights, 4*ncols4, n_used, t, i) : mo4[i];
        // same rounding order as the unfused graph: (moe_out + shexp*g) + residual
        float4 o = make_float4(m.x + s.x*g, m.y + s.y*g, m.z + s.z*g, m.w + s.w*g);
        if (residual != nullptr) {
            const float4 r = re4[i];
            o = make_float4(o.x + r.x, o.y + r.y, o.z + r.z, o.w + r.w);
        }
        d4[i] = o;
    }
}

bool ggml_cuda_shexp_moe_src_ok(const ggml_cuda_shexp_moe_src & moe, const ggml_tensor * moe_out,
                                std::initializer_list<const ggml_tensor *> outputs) {
    const ggml_tensor * e = moe.experts;
    const ggml_tensor * s = moe.expert_scale;
    const ggml_tensor * w = moe.weights;
    const int64_t n_used = e->ne[1];
    if (e->type != GGML_TYPE_F32 || !ggml_is_contiguous(e) || e->ne[0] != moe_out->ne[0] || e->ne[2] != moe_out->ne[1] ||
        e->ne[3] != 1 || ((uintptr_t) e->data) % 16 != 0 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        ggml_nelements(w) != n_used*e->ne[2] || (s != nullptr && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
        ggml_nelements(s) != n_used*e->ne[2]))) {
        return false;
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (const ggml_tensor * o : outputs) {
        if (overlap(o, e) || overlap(o, w) || (s != nullptr && overlap(o, s))) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_shexp_gate_supported(const ggml_tensor * x, const ggml_tensor * w_gate) {
    const auto aligned16 = [](const void * p) { return ((uintptr_t) p) % 16 == 0; };
    return x->type == GGML_TYPE_F32 && w_gate->type == GGML_TYPE_F32 &&
           x->ne[0] % 4 == 0 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && aligned16(x->data) &&
           x->ne[1] <= GGML_CUDA_SHEXP_GATE_MAX_TOKENS && x->ne[2] == 1 && x->ne[3] == 1 &&
           w_gate->ne[0] == x->ne[0] && ggml_nrows(w_gate) == 1 && ggml_is_contiguous(w_gate) && aligned16(w_gate->data);
}

void ggml_cuda_op_shexp_gate(ggml_backend_cuda_context & ctx,
                             const ggml_tensor *         x,
                             const ggml_tensor *         w_gate,
                             const ggml_tensor *         shexp,
                             const ggml_tensor *         moe_out,
                             const ggml_tensor *         residual,
                             ggml_tensor *               dst,
                             const ggml_cuda_shexp_moe_src * moe) {
    const int64_t n_embd   = x->ne[0];
    const int     n_tokens = (int) x->ne[1];
    for (const ggml_tensor * t : { shexp, moe_out, residual, (const ggml_tensor *) dst }) {
        if (t == nullptr) {
            continue;
        }
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[0] == n_embd && t->ne[1] == n_tokens);
        GGML_ASSERT(t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 && ((uintptr_t) t->data) % 16 == 0);
    }

    // split the row over several blocks per token (GGML_CUDA_SHEXP_GATE_SPLIT, default 8; 1 = one block per token)
    static const int max_split = getenv("GGML_CUDA_SHEXP_GATE_SPLIT") ? std::max(1, atoi(getenv("GGML_CUDA_SHEXP_GATE_SPLIT"))) : 8;
    const char * x0 = (const char *) x->data;
    const char * d0 = (const char *) dst->data;
    const bool dst_over_x = d0 < x0 + ggml_nbytes(x) && x0 < d0 + ggml_nbytes(dst);
    const int nsplit = dst_over_x ? 1 : (int) std::max<int64_t>(1, std::min<int64_t>(max_split, n_embd / 4 / 64));

    const int64_t fs = sizeof(float);
    shexp_gate_f32<SHEXP_GATE_BLOCK_SIZE><<<dim3(n_tokens, nsplit), SHEXP_GATE_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) w_gate->data, (const float *) shexp->data,
        (const float *) moe_out->data, residual ? (const float *) residual->data : nullptr, (float *) dst->data,
        (int) (n_embd / 4), x->nb[1]/fs, shexp->nb[1]/fs, moe_out->nb[1]/fs, residual ? residual->nb[1]/fs : 0, dst->nb[1]/fs,
        moe ? (const float *) moe->experts->data : nullptr,
        moe && moe->expert_scale ? (const float *) moe->expert_scale->data : nullptr,
        moe ? (const float *) moe->weights->data : nullptr, moe ? (int) moe->experts->ne[1] : 0);
    CUDA_CHECK(cudaGetLastError());
}
