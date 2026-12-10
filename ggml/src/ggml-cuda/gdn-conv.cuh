#pragma once

#include "common.cuh"
#include "gdn-gate.cuh"

// Small batches (token generation, MTP drafts) keep the window in registers. Longer ones (prefill) take
// ggml_cuda_gdn_conv_long_ok: the concat deferred, head size 128, one thread per 4 channels walking a chunk of tokens.
#define GGML_CUDA_GDN_CONV_MAX_TOKENS 8
#define GGML_CUDA_GDN_CONV_MAX_K      8

// Gated DeltaNet short conv and the q/k l2 norms (qwen35, qwen35moe, qwen3next), as one kernel:
//   y = silu(ssm_conv(conv_input, w))
//   q = rms_norm(view_q(y)) * s_q + b_q,  k = rms_norm(view_k(y)) * s_k + b_k
struct ggml_cuda_gdn_conv_args {
    const ggml_tensor * conv_input; // [K - 1 + T, C, S]
    const ggml_tensor * w;          // [K, C]
    ggml_tensor *       y;          // [C, T, S]
    ggml_tensor *       q;          // [D, H_q, T, S]
    ggml_tensor *       k;          // [D, H_k, T, S]
    int64_t             q_off;      // first channel of q in y
    int64_t             k_off;      // first channel of k in y
    float               eps_q, s_q, b_q;
    float               eps_k, s_k, b_k;
    // conv_input = concat(past, cur^T) not computed (ggml_cuda_try_defer_gdn_concat): the kernel reads the window from past
    // and cur and stores its last K - 1 columns into cell, which may alias past
    const ggml_tensor * past = nullptr; // [K - 1, C, S]
    const ggml_tensor * cur  = nullptr; // [C, T, S], rows contiguous, the row of token t of sequence s at (s*T + t)*nb[1]
    ggml_tensor *       cell = nullptr; // [(K - 1)*C, S], rows contiguous
};

// more than GGML_CUDA_GDN_CONV_MAX_TOKENS tokens: only with past/cur/cell (the deferred concat), when this is true
// (GGML_CUDA_GDN_CONV_LONG=0 switches it off, the graph then runs the concat, the conv and the norms as they are)
bool ggml_cuda_gdn_conv_long_ok(const ggml_cuda_gdn_conv_args & args);

// g: also compute the gdn_gate of the same layer in the same launch (extra blocks after the conv blocks)
void ggml_cuda_op_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_args & args,
                           const ggml_cuda_gdn_gate_args * g = nullptr);
