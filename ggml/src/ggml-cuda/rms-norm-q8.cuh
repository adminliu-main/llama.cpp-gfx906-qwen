#pragma once

#include "common.cuh"
#include "shexp-gate.cuh"

// the q8_1 quants of the 4 values at flat index i0 (a multiple of 4), same as quantize_q8_1;
// the 8 consecutive lanes of a q8_1 block must all call this
static __device__ __forceinline__ void store_q8_1_x4(block_q8_1 * dst_q, const int64_t i0, const float4 r) {
    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(r.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(r.w / d);
    const int sum = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

    block_q8_1 * b = dst_q + i0 / QK8_1;
    char4 qv;
    qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
    *((char4 *) (b->qs + i0 % QK8_1)) = qv;
    if (i0 % QK8_1 == 0) {
        b->ds = make_half2(d, d * sum);
    }
}

// src1 of a later quantized matmul of t that goes to mul_mat_vec_q and whose q8_1 rows are the 32-value blocks of t
// in memory order, or nullptr
const ggml_tensor * ggml_cuda_find_mmvq_src1(const ggml_cgraph * cgraph, int i, const ggml_tensor * t);


// rms_norm -> mul for a few rows whose output is the input of a later mul_mat_vec_q: the kernel also writes the q8_1
// copy of the output into the q8_1 cache, so the matmul skips its quantize_q8_1. Returns false if not applicable.
bool ggml_cuda_try_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// same for silu(x)*g / sigmoid(x)*g (UNARY + MUL)
bool ggml_cuda_try_unary_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// rms_norm(x) * w (norm, mul) whose only reader is silu(z) * norm at nodes i, i + 1 (the gated norm of the Gated DeltaNet
// output) feeding a later mul_mat_vec_q: one kernel for the norm, the gate and the q8_1 copy. Rows of 128 values only.
bool ggml_cuda_try_rms_norm_silu_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                         const ggml_tensor * norm, const ggml_tensor * mul);

// cont(view) -> silu/sigmoid -> mul at node i feeding a later mul_mat_vec_q (the gate of gated attention is a strided view
// of the q projection): the unary + mul + q8_1 kernel reads the view directly. Returns false if not applicable.
bool ggml_cuda_try_cont_unary_mul_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// the gate/up matmul + GLU at node i (the GLU) whose output is the input of a later mul_mat_vec_q: the q8_1 cache slot
// the fused mul_mat_vec_q writes the q8_1 copy of its output into (ggml_cuda_mm_fusion_args_host::dst_q8_1), or nullptr
void * ggml_cuda_try_glu_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// the shared expert tail out = (moe_out + shexp*sigmoid(x . w_gate)) + residual (see shexp-gate.cuh) whose output feeds
// rms_norm -> mul at node i (the next layer's attn_norm) that feeds a later mul_mat_vec_q: one kernel writes out, the
// norm output and its q8_1 copy. Returns false if not applicable.
bool ggml_cuda_try_shexp_gate_rms_norm_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                            const ggml_tensor * x, const ggml_tensor * w_gate, const ggml_tensor * shexp,
                                            const ggml_tensor * moe_out, const ggml_tensor * residual, ggml_tensor * out,
                                            const ggml_cuda_shexp_moe_src * moe = nullptr);
