#pragma once

#include "common.cuh"

// Hyper-connection fusions of qwen4exp decode (one token), each writing the q8_1 copy of its output for the next
// mul_mat_vec_q through the q8_1 cache. Both return the number of nodes to skip after node i, or 0 if not applicable.
// GGML_CUDA_DISABLE_HC_FUSION turns both off.

// sigmoid(inject) -> scale -> dsv4_hc_post (identity comb) [-> reshape] -> rms_norm -> mul at node i (the sigmoid):
// one kernel writes the new residual streams, the normed streams and their q8_1 copy (the input of hc down_inject)
int ggml_cuda_try_hc_post_rms_norm_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// prefill (>= 256 tokens): the same chain followed by [reshape ->] mul_mat (the hc down projection) on mul_mat_q: one kernel
// also writes the block_q8_1_mmq src1 of the mul_mat, which then skips its quantization. GGML_CUDA_HC_POST_MMQ=0 turns it off.
int ggml_cuda_try_hc_post_rms_norm_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// silu(lo) -> mul_mat(hc up, 256 columns) [-> reshape] -> dsv4_hc_pre (gated) at node i (the silu): one kernel
// quantizes silu(lo) in shared memory, computes the gate rows of 32 embedding columns of every stream and mixes them,
// writing the mixed vector and its q8_1 copy (the input of the block's projections)
int ggml_cuda_try_hc_silu_up_pre_q8_1(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
