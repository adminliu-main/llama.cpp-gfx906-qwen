#pragma once

#include "common.cuh"

// Small batches only (token generation, MTP drafts); prefill keeps the mul_mat path.
#define GGML_CUDA_GDN_GATE_MAX_TOKENS 8

// Gated DeltaNet gate inputs (qwen35, qwen35moe; qwen4exp with q8_0: Q8_0 rows of the concatenated beta/alpha weights),
// as one kernel:
//   gate = softplus(x . w_alpha + dt) * a
//   beta = sigmoid(x . w_beta)
// the gate inputs of head h, token t with block_size threads: both dot products over the shared input, then the tail
template <int block_size, bool q8_0 = false>
static __device__ __forceinline__ void gdn_gate_block(const float * __restrict__ x,
                                                      const char * __restrict__  w_alpha,
                                                      const char * __restrict__  w_beta,
                                                      const float * __restrict__ dt,
                                                      const float * __restrict__ a,
                                                      float * __restrict__       gate,
                                                      float * __restrict__       beta,
                                                      const int                  ncols4,
                                                      const int64_t              nb1_x,
                                                      const int64_t              nb1_alpha,
                                                      const int64_t              nb1_beta,
                                                      const int                  h,
                                                      const int                  t,
                                                      const int                  n_heads) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = block_size / warp_size;

    const float4 * x4 = (const float4 *) ((const char *) x + t*nb1_x);

    float sum_a = 0.0f;
    float sum_b = 0.0f;
    if constexpr (q8_0) {
        // one thread per 16 value half of a 32 value block, the f32 input unquantized
        const block_q8_0 * qa = (const block_q8_0 *) (w_alpha + h*nb1_alpha);
        const block_q8_0 * qb = (const block_q8_0 *) (w_beta  + h*nb1_beta);
        for (int i = threadIdx.x; i < ncols4/4; i += block_size) {
            const int ib = i / 2;
            const int j0 = 16*(i % 2);
            float da = 0.0f;
            float db = 0.0f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float4 xv = x4[8*ib + j0/4 + l];
                const int8_t * a8 = qa[ib].qs + j0 + 4*l;
                const int8_t * b8 = qb[ib].qs + j0 + 4*l;
                da += xv.x*a8[0] + xv.y*a8[1] + xv.z*a8[2] + xv.w*a8[3];
                db += xv.x*b8[0] + xv.y*b8[1] + xv.z*b8[2] + xv.w*b8[3];
            }
            sum_a += da*__half2float(qa[ib].d);
            sum_b += db*__half2float(qb[ib].d);
        }
    } else {
        const float4 * a4 = (const float4 *) (w_alpha + h*nb1_alpha);
        const float4 * b4 = (const float4 *) (w_beta  + h*nb1_beta);
        for (int i = threadIdx.x; i < ncols4; i += block_size) {
            const float4 xv = x4[i];
            const float4 av = a4[i];
            const float4 bv = b4[i];
            sum_a += xv.x*av.x + xv.y*av.y + xv.z*av.z + xv.w*av.w;
            sum_b += xv.x*bv.x + xv.y*bv.y + xv.z*bv.z + xv.w*bv.w;
        }
    }

    sum_a = warp_reduce_sum<warp_size>(sum_a);
    sum_b = warp_reduce_sum<warp_size>(sum_b);

    if constexpr (nwarps > 1) {
        __shared__ float s_a[nwarps];
        __shared__ float s_b[nwarps];
        const int warp = threadIdx.x / warp_size;
        const int lane = threadIdx.x % warp_size;
        if (lane == 0) {
            s_a[warp] = sum_a;
            s_b[warp] = sum_b;
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
        sum_a = lane < nwarps ? s_a[lane] : 0.0f;
        sum_b = lane < nwarps ? s_b[lane] : 0.0f;
        sum_a = warp_reduce_sum<warp_size>(sum_a);
        sum_b = warp_reduce_sum<warp_size>(sum_b);
    }

    if (threadIdx.x == 0) {
        const float z = sum_a + dt[h];
        gate[t*n_heads + h] = (z > 20.0f ? z : log1pf(expf(z))) * a[h];   // same softplus as op_softplus
        beta[t*n_heads + h] = 1.0f / (1.0f + expf(-sum_b));
    }
}

struct ggml_cuda_gdn_gate_args {
    const ggml_tensor * x;
    const ggml_tensor * w_alpha;
    const ggml_tensor * w_beta;
    const ggml_tensor * dt;
    const ggml_tensor * a;
    ggml_tensor *       gate;
    ggml_tensor *       beta;
    int64_t             n_heads;
    int64_t             alpha_offs = 0; // bytes into w_alpha / w_beta of the first row (the halves of one Q8_0 tensor)
    int64_t             beta_offs  = 0;
    bool                q8_0       = false;
};

bool ggml_cuda_gdn_gate_supported(const ggml_tensor * x, const ggml_tensor * w_alpha, const ggml_tensor * w_beta);
// x . rows of w (Q8_0)
bool ggml_cuda_gdn_gate_q8_0_supported(const ggml_tensor * x, const ggml_tensor * w);

void ggml_cuda_op_gdn_gate(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_gate_args & g);
