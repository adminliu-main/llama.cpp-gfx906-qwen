#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "mmvq-gcn.cuh"

#include <cmath>
#include <initializer_list>
#include <type_traits>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

#if defined(GGML_USE_HIP)
// Wave-wide argmax of the per-lane candidates (sel, val, expert) for a 64-lane wave; the result is uniform.
// Equal selection values go to the lowest expert id, like the shuffle reduction below.
static __device__ __forceinline__ void topk_moe_argmax_wave64(float & val, float & sel, int & expert) {
    const float best = ggml_hip_wave64_max(sel);
    uint64_t    tie  = __ballot(sel == best);
    int lane = __builtin_ctzll(tie);
    int e    = __builtin_amdgcn_readlane(expert, lane);
    for (tie &= tie - 1; tie != 0; tie &= tie - 1) {
        const int l  = __builtin_ctzll(tie);
        const int el = __builtin_amdgcn_readlane(expert, l);
        if (el < e) {
            e    = el;
            lane = l;
        }
    }
    val    = ggml_hip_readlane(val, lane);
    sel    = best;
    expert = e;
}
#endif // defined(GGML_USE_HIP)

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
// one row, computed by one warp (lane = threadIdx.x); block_sync: all rows of the block wait for each other after reading
// their logits (weights and ids may alias them)
template <int n_experts, bool has_bias, bool block_sync = true>
static __device__ __forceinline__ void topk_moe_row(const float *         logits,
                                                    float *               weights,
                                                    int32_t *             ids,
                                                    float *               bias,
                                                    const int             n_expert_used,
                                                    const float           clamp_val,
                                                    const float           scale_val,
                                                    const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    if constexpr (block_sync) {
        __syncthreads();
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#if defined(GGML_USE_HIP)
            if constexpr (warp_size == 64) {
                topk_moe_argmax_wave64(max_val, max_val_s, max_expert);
            } else
#endif // defined(GGML_USE_HIP)
            {
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#if defined(GGML_USE_HIP)
            if constexpr (warp_size == 64) {
                float max_val_s = max_val;
                topk_moe_argmax_wave64(max_val, max_val_s, max_expert);
            } else
#endif // defined(GGML_USE_HIP)
            {
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    topk_moe_row<n_experts, has_bias>(logits, weights, ids, bias, n_expert_used, clamp_val, scale_val, config);
}

// The f32 router matrix x vector of one token (logits = W x, one block of 128 threads per expert row, the same summation
// order as mul_mat_vec_f<float, float, 1, 128>) and the top-k of topk_moe_cuda in one launch: each block writes its
// logit, the last block to finish (counted in *counter, which is zero between kernels) runs topk_moe_row on all of them.
// With sh_type != GGML_TYPE_COUNT the blocks after the first n_experts compute the shared expert gate/up/GLU, 2 rows per
// wave: both are short and latency bound, together they overlap (and the top-k of the last router block is hidden).
#define ROUTER_TOPK_BLOCK 128
template <int n_experts, ggml_type sh_type = GGML_TYPE_COUNT>
__launch_bounds__(ROUTER_TOPK_BLOCK, 1)
static __global__ void router_topk_moe_cuda(const float *         router_w,
                                            const float *         x,
                                            float *               logits,
                                            float *               weights,
                                            int32_t *             ids,
                                            unsigned int *        counter,
                                            const int             ncols2,
                                            const int             stride_row,
                                            const int             n_expert_used,
                                            const float           clamp_val,
                                            const float           scale_val,
                                            const topk_moe_config config,
                                            const ggml_cuda_router_shexp sh) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(ROUTER_TOPK_BLOCK > warp_size && ROUTER_TOPK_BLOCK <= warp_size*warp_size, "two-level reduction");

    if constexpr (sh_type != GGML_TYPE_COUNT) {
#if defined(GGML_USE_HIP)
        static_assert(ROUTER_TOPK_BLOCK == 128, "2 waves per shared expert block");
        if (blockIdx.x >= n_experts) {
            const int row0 = 4*(blockIdx.x - n_experts) + 2*(threadIdx.x / 64);
            mmvq_gcn_glu_2rows<sh_type>(sh.up, sh.gate, (const block_q8_1 *) sh.y, sh.stride_row, row0, sh.nrows,
                                        sh.glu_op, sh.glu_limit, sh.dst, sh.dst_q8_1, sh.q8_1_counters);
            return;
        }
#else
        NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP)
    } else {
        GGML_UNUSED(sh);
    }

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float buf_iw[warp_size];
    __shared__ float logits_s[n_experts];
    __shared__ int   last;

    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    const float2 * x2 = (const float2 *) (router_w + int64_t(row)*stride_row);
    const float2 * y2 = (const float2 *) x;

    float sumf = 0.0f;
    // several loads before the first wait, in the order of the plain loop (see mul_mat_vec_f)
    constexpr int unroll = 4;
    int col2 = tid;
    for (; col2 + (unroll - 1)*ROUTER_TOPK_BLOCK < ncols2; col2 += unroll*ROUTER_TOPK_BLOCK) {
        float2 tmpx[unroll];
        float2 tmpy[unroll];
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            tmpx[u] = x2[col2 + u*ROUTER_TOPK_BLOCK];
            tmpy[u] = y2[col2 + u*ROUTER_TOPK_BLOCK];
        }
#pragma unroll
        for (int u = 0; u < unroll; ++u) {
            ggml_cuda_mad(sumf, tmpx[u].x, tmpy[u].x);
            ggml_cuda_mad(sumf, tmpx[u].y, tmpy[u].y);
        }
    }
    for (; col2 < ncols2; col2 += ROUTER_TOPK_BLOCK) {
        const float2 tmpx = x2[col2];
        const float2 tmpy = y2[col2];
        ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
        ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
    }

    sumf = warp_reduce_sum<warp_size, true>(sumf);
    if (tid % warp_size == 0) {
        buf_iw[tid/warp_size] = sumf;
    }
    __syncthreads();
    if (tid < warp_size) {
        sumf = buf_iw[tid];
        sumf = warp_reduce_sum<warp_size, true>(sumf);
    }
    if (tid == 0) {
        logits[row] = sumf;
        __threadfence();
        last = atomicAdd(counter, 1u) == n_experts - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }

    __threadfence();
    // written by other blocks: volatile loads bypass the non-coherent L1
    const volatile float * lv = logits;
    for (int e = tid; e < n_experts; e += ROUTER_TOPK_BLOCK) {
        logits_s[e] = lv[e];
    }
    __syncthreads();
    if (tid >= warp_size) {
        return;
    }
    topk_moe_row<n_experts, false, false>(logits_s, weights, ids, nullptr, n_expert_used, clamp_val, scale_val, config);
    if (tid == 0) {
        *counter = 0;
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router_w,
                                  const ggml_tensor *             x,
                                  ggml_tensor *                   logits,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args,
                                  unsigned int *                  counter,
                                  const ggml_cuda_router_shexp *  shexp) {
    GGML_ASSERT(router_w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(args.softmax && !args.prob_bias && !args.delayed_softmax && args.n_groups == 0);
    GGML_ASSERT(ggml_nrows(x) == 1 && x->ne[0] == router_w->ne[0] && x->ne[0] % 2 == 0);
    GGML_ASSERT(ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 64);

    const int n_experts     = logits->ne[0];
    const int n_expert_used = weights->ne[1];

    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = false;
    config.use_sqrt_softplus = false;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = false;
    config.n_groups          = 0;
    config.n_group_used      = 0;
    config.norm_bias         = norm_bias;

    const float scale_val  = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    const int   ncols2     = x->ne[0] / 2;
    const int   stride_row = router_w->nb[1] / sizeof(float);

    const auto launch = [&](auto kernel, const int nblocks_sh) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            dim3(n_experts + nblocks_sh, 1, 1), dim3(ROUTER_TOPK_BLOCK, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) router_w->data, (const float *) x->data, (float *) logits->data, (float *) weights->data,
            (int32_t *) ids->data, counter, ncols2, stride_row, n_expert_used, clamp_val, scale_val, config,
            shexp ? *shexp : ggml_cuda_router_shexp{});
    };
    if (shexp == nullptr) {
        switch (n_experts) {
            case 128: launch(router_topk_moe_cuda<128>, 0); break;
            case 256: launch(router_topk_moe_cuda<256>, 0); break;
            default:
                GGML_ABORT("router_topk_moe: unsupported expert count %d", n_experts);
        }
        return;
    }
#if defined(GGML_USE_HIP)
    GGML_ASSERT(shexp->nrows % QK8_1 == 0);
    const int nblocks_sh = shexp->nrows / 4;
    const auto launch_sh = [&](auto n_experts_c) {
        constexpr int ne = decltype(n_experts_c)::value;
        switch (shexp->type) {
            case GGML_TYPE_Q4_K: launch(router_topk_moe_cuda<ne, GGML_TYPE_Q4_K>, nblocks_sh); break;
            case GGML_TYPE_Q6_K: launch(router_topk_moe_cuda<ne, GGML_TYPE_Q6_K>, nblocks_sh); break;
            case GGML_TYPE_Q8_0: launch(router_topk_moe_cuda<ne, GGML_TYPE_Q8_0>, nblocks_sh); break;
            default:
                GGML_ABORT("router_topk_moe: unsupported shared expert type %s", ggml_type_name(shexp->type));
        }
    };
    switch (n_experts) {
        case 128: launch_sh(std::integral_constant<int, 128>{}); break;
        case 256: launch_sh(std::integral_constant<int, 256>{}); break;
        default:
            GGML_ABORT("router_topk_moe: unsupported expert count %d", n_experts);
    }
#else
    GGML_ABORT("router_topk_moe: shared expert only on GCN");
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
