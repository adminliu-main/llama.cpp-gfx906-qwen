#pragma once

#include "common.cuh"

#include <initializer_list>

// Small batches only (token generation, MTP drafts).
#define GGML_CUDA_SHEXP_GATE_MAX_TOKENS 8

// Gated shared expert tail of the qwen35moe / qwen3next FFN, as one kernel:
//   out = moe_out + shexp * sigmoid(x . w_gate) + residual
bool ggml_cuda_shexp_gate_supported(const ggml_tensor * x, const ggml_tensor * w_gate);

// moe_out given as the unreduced routed expert outputs (a deferred MoE weighted reduction):
//   moe_out = sum_e (experts[e] * expert_scale[e]) * weights[e]
struct ggml_cuda_shexp_moe_src {
    const ggml_tensor * experts      = nullptr; // [n_embd, n_expert_used, n_tokens], contiguous
    const ggml_tensor * expert_scale = nullptr; // [1, n_expert_used, n_tokens] or nullptr
    const ggml_tensor * weights      = nullptr; // [1, n_expert_used, n_tokens]
};

// whether the shexp kernels can read moe_out of the tail with output dst from moe (shapes, alignment, no overlap with
// the outputs)
bool ggml_cuda_shexp_moe_src_ok(const ggml_cuda_shexp_moe_src & moe, const ggml_tensor * moe_out,
                                std::initializer_list<const ggml_tensor *> outputs);

// the 4 values of moe_out at float4 index i4 of a token, in the order of moe_weighted_reduction_f32
static __device__ __forceinline__ float4 shexp_moe_sum4(const float * experts, const float * expert_scale,
                                                        const float * weights, const int64_t n_embd, const int n_used,
                                                        const int token, const int i4) {
    const int64_t first = (int64_t) token*n_used;
    float4 sum;
    {
        const float  s = expert_scale != nullptr ? expert_scale[first] : 1.0f;
        const float  w = weights[first];
        const float4 e = ((const float4 *) (experts + first*n_embd))[i4];
        sum = make_float4((e.x*s)*w, (e.y*s)*w, (e.z*s)*w, (e.w*s)*w);
    }
#pragma unroll 8
    for (int k = 1; k < n_used; ++k) {
        const float  s = expert_scale != nullptr ? expert_scale[first + k] : 1.0f;
        const float  w = weights[first + k];
        const float4 e = ((const float4 *) (experts + (first + k)*n_embd))[i4];
        sum.x += (e.x*s)*w;
        sum.y += (e.y*s)*w;
        sum.z += (e.z*s)*w;
        sum.w += (e.w*s)*w;
    }
    return sum;
}

void ggml_cuda_op_shexp_gate(ggml_backend_cuda_context & ctx,
                             const ggml_tensor *         x,
                             const ggml_tensor *         w_gate,
                             const ggml_tensor *         shexp,
                             const ggml_tensor *         moe_out,
                             const ggml_tensor *         residual,
                             ggml_tensor *               dst,
                             const ggml_cuda_shexp_moe_src * moe = nullptr);
