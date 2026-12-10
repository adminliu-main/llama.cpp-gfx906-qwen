#include "common.cuh"
#include "mmq.cuh"
#include "mmq-gcn-kq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>
#include <tuple>
#include <string>
#include <vector>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
static ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();

    ggml_prec prec = prec_env;
    if (prec == GGML_PREC_UNDEFINED) {
        prec = prec_requested;
    }

    // Q4 only for the FP4 types on Blackwell
    GGML_ASSERT(prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4);
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr, const int J_limit = 128) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    // GGML_CUDA_MMQ_MAX_J limits the tile width, e.g. 64 for A/B tests of the 128-column tiles.
    static const int J_max = [] {
        const char * e = getenv("GGML_CUDA_MMQ_MAX_J");
        return e ? std::max(8, std::min(128, atoi(e))) : 128;
    }();

    for (int J = 8; J <= std::min(J_max, J_limit) && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

static bool ggml_cuda_mmq_ids_reuse_enabled() {
    // the buffers are reused in stream order, so not with the concurrent streams of GGML_CUDA_GRAPH_OPT
    static const bool enabled = getenv("GGML_CUDA_DISABLE_MMQ_IDS_REUSE") == nullptr && getenv("GGML_CUDA_GRAPH_OPT") == nullptr;
    return enabled;
}

// GGML_CUDA_MMQ_TAIL (default on, 0 turns it off; -DGGML_CUDA_NO_MMQ_TAIL compiles it out): a dense matmul with a multiple
// of 128 rows plus a few (Qwen4 hc down + inject, 256 + 4) runs the full 128-row tiles in MMQ and the last rows here, from
// the same q8_1 activations and the last rows dequantized to f32, instead of one more row of tiles that is mostly padding.
#ifndef GGML_CUDA_NO_MMQ_TAIL
static constexpr int MMQ_TAIL_MAX_ROWS = 8;
#ifndef GGML_MMQ_TAIL_NGROUPS
#define GGML_MMQ_TAIL_NGROUPS 8 // warps per block, each one every NGROUPS-th block of 128 values
#endif
#ifndef GGML_MMQ_TAIL_MINB
#define GGML_MMQ_TAIL_MINB 1
#endif
static constexpr int MMQ_TAIL_NGROUPS  = GGML_MMQ_TAIL_NGROUPS;
#ifndef GGML_MMQ_TAIL_TPT
#define GGML_MMQ_TAIL_TPT 2 // tokens per thread: each weight value read from cache is used this many times
#endif
#ifndef GGML_MMQ_TAIL_KSPLIT
#define GGML_MMQ_TAIL_KSPLIT 8 // blocks along K (blockIdx.y), summed by mul_mat_q_tail_rows_sum
#endif

// the dequantized rows as int8 with one scale per 16 values (exact for Q6_K's 16-value sub-blocks up to rounding)
static __global__ void mul_mat_q_tail_rows_prep(const float * __restrict__ w, int8_t * __restrict__ wq, float * __restrict__ ws,
        const int64_t ngroups) {
    const int64_t g = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (g >= ngroups) {
        return;
    }
    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = w[g*16 + i];
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f/d : 0.0f;
    int q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[i] |= ((int) roundf(v[4*i + k]*id) & 0xFF) << (8*k);
        }
    }
    *(int4 *) (wq + g*16) = make_int4(q[0], q[1], q[2], q[3]);
    ws[g] = d;
}

// part: partial sums [gridDim.y][R][ne11]. A warp has warp_size/4 token slots x 4 quarters of a q8_1 block of 128 values.
template <int R, int TPT, mmq_q8_1_ds_layout ds_layout>
static __global__ void __launch_bounds__(MMQ_TAIL_NGROUPS*ggml_cuda_get_physical_warp_size(), GGML_MMQ_TAIL_MINB) mul_mat_q_tail_rows(
        const int8_t * __restrict__ wq, const float * __restrict__ ws, const block_q8_1_mmq * __restrict__ y,
        float * __restrict__ part, const int ne00, const int ne11) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int TOKW = warp_size / 4;
    constexpr int TOKB = TOKW*TPT;

    const int lane = threadIdx.x % warp_size;
    const int grp  = threadIdx.x / warp_size;
    const int tok  = lane % TOKW;
    const int sub  = lane / TOKW;
    const int t0   = blockIdx.x*TOKB + tok;
    const int nkb  = ne00 / (4*QK8_1);

    float acc[TPT][R];
#pragma unroll
    for (int u = 0; u < TPT; ++u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[u][r] = 0.0f;
        }
    }

    for (int kb = blockIdx.y*MMQ_TAIL_NGROUPS + grp; kb < nkb; kb += gridDim.y*MMQ_TAIL_NGROUPS) {
        float d[TPT];
        int   q[TPT][8];
#pragma unroll
        for (int u = 0; u < TPT; ++u) {
            const int t = t0 + u*TOKW;
            const block_q8_1_mmq * b = y + (int64_t) kb*ne11 + min(t, ne11 - 1);
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                d[u] = b->d4[sub];
            } else if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                d[u] = __low2float(b->ds4[sub]);
            } else {
                d[u] = __half2float(b->d2s6[sub/2]);
            }
            d[u] = t < ne11 ? d[u] : 0.0f;
            const int4 qa = ((const int4 *) (b->qs + sub*QK8_1))[0];
            const int4 qb = ((const int4 *) (b->qs + sub*QK8_1))[1];
            q[u][0] = qa.x; q[u][1] = qa.y; q[u][2] = qa.z; q[u][3] = qa.w;
            q[u][4] = qb.x; q[u][5] = qb.y; q[u][6] = qb.z; q[u][7] = qb.w;
        }
        const int k0 = kb*(4*QK8_1) + sub*QK8_1;

        float sr[TPT][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int4   wa = ((const int4 *) (wq + (int64_t) r*ne00 + k0))[0];
            const int4   wb = ((const int4 *) (wq + (int64_t) r*ne00 + k0))[1];
            const float2 sc = *(const float2 *) (ws + ((int64_t) r*ne00 + k0)/16);
#pragma unroll
            for (int u = 0; u < TPT; ++u) {
                int s0 = 0;
                s0 = ggml_cuda_dp4a(q[u][0], wa.x, s0);
                s0 = ggml_cuda_dp4a(q[u][1], wa.y, s0);
                s0 = ggml_cuda_dp4a(q[u][2], wa.z, s0);
                s0 = ggml_cuda_dp4a(q[u][3], wa.w, s0);
                int s1 = 0;
                s1 = ggml_cuda_dp4a(q[u][4], wb.x, s1);
                s1 = ggml_cuda_dp4a(q[u][5], wb.y, s1);
                s1 = ggml_cuda_dp4a(q[u][6], wb.z, s1);
                s1 = ggml_cuda_dp4a(q[u][7], wb.w, s1);
                sr[u][r] = (float) s0*sc.x + (float) s1*sc.y;
            }
        }
#pragma unroll
        for (int u = 0; u < TPT; ++u) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[u][r] += d[u]*sr[u][r];
            }
        }
    }

    // fixed-order sums: the 4 quarters with shuffles, then the warps in shared memory
    __shared__ float part_s[MMQ_TAIL_NGROUPS][R][TOKB];
#pragma unroll
    for (int u = 0; u < TPT; ++u) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[u][r];
            v += ggml_cuda_shfl_xor(v, TOKW,   warp_size);
            v += ggml_cuda_shfl_xor(v, 2*TOKW, warp_size);
            if (sub == 0) {
                part_s[grp][r][tok + u*TOKW] = v;
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < R*TOKB; i += blockDim.x) {
        const int r  = i / TOKB;
        const int tt = i % TOKB;
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < MMQ_TAIL_NGROUPS; ++g) {
            sum += part_s[g][r][tt];
        }
        const int t = blockIdx.x*TOKB + tt;
        if (t < ne11) {
            part[((int64_t) blockIdx.y*R + r)*ne11 + t] = sum;
        }
    }
}

static __global__ void mul_mat_q_tail_rows_sum(const float * __restrict__ part, float * __restrict__ dst, const int R,
        const int ne11, const int64_t s1, const int nsplit) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x; // r*ne11 + t
    if (i >= R*ne11) {
        return;
    }
    const int r = i / ne11;
    const int t = i % ne11;
    float sum = 0.0f;
    for (int k = 0; k < nsplit; ++k) {
        sum += part[((int64_t) k*R + r)*ne11 + t];
    }
    dst[(int64_t) t*s1 + r] = sum;
}

template <mmq_q8_1_ds_layout ds_layout>
static void mul_mat_q_tail_rows_cuda(ggml_backend_cuda_context & ctx, const float * w, const block_q8_1_mmq * y, float * dst,
        const int nrows, const int ne00, const int ne11, const int64_t s1, cudaStream_t stream) {
    const int64_t ngroups = (int64_t) nrows*ne00/16;
    ggml_cuda_pool_alloc<int8_t> wq(ctx.pool(), (size_t) nrows*ne00);
    ggml_cuda_pool_alloc<float>  ws(ctx.pool(), ngroups);
    mul_mat_q_tail_rows_prep<<<(ngroups + 255) / 256, 256, 0, stream>>>(w, wq.get(), ws.get(), ngroups);

    constexpr int TPT    = GGML_MMQ_TAIL_TPT;
    const int     nsplit = GGML_MMQ_TAIL_KSPLIT;
    const int warp_size  = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int tokb       = warp_size/4*TPT;

    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) nsplit*nrows*ne11);
    const dim3 grid((ne11 + tokb - 1) / tokb, nsplit);
    const dim3 block(MMQ_TAIL_NGROUPS*warp_size);
    switch (nrows) {
        case 1: mul_mat_q_tail_rows<1, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 2: mul_mat_q_tail_rows<2, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 3: mul_mat_q_tail_rows<3, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 4: mul_mat_q_tail_rows<4, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 5: mul_mat_q_tail_rows<5, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 6: mul_mat_q_tail_rows<6, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 7: mul_mat_q_tail_rows<7, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        case 8: mul_mat_q_tail_rows<8, TPT, ds_layout><<<grid, block, 0, stream>>>(wq.get(), ws.get(), y, part.get(), ne00, ne11); break;
        default: GGML_ABORT("fatal error");
    }
    const int nsum = nrows*ne11;
    mul_mat_q_tail_rows_sum<<<(nsum + 255) / 256, 256, 0, stream>>>(part.get(), dst, nrows, ne11, s1, nsplit);
}

// number of rows for mul_mat_q_tail_rows, 0 if the matmul does not qualify
static int64_t ggml_cuda_mmq_tail_nrows(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_MMQ_TAIL");
        return e == nullptr || atoi(e) != 0;
    }();
    const int64_t ntail = src0->ne[1] % 128;
    if (!enabled || ids || fusion || ntail == 0 || ntail > MMQ_TAIL_MAX_ROWS || src0->ne[1] < 128 ||
            src0->ne[0] % (4*QK8_1) != 0 || src1->ne[1] < 64 || src1->ne[1] > INT_MAX ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_MXFP4 ||
            ggml_get_to_fp32_cuda(src0->type) == nullptr) {
        return 0;
    }
    return ntail;
}
#endif // GGML_CUDA_NO_MMQ_TAIL

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const void * src1_q8_1_pre) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    // src1_q8_1_pre: src1 already quantized by the caller (block_q8_1_mmq in the layout of src0->type, one matrix, padded as
    // ggml_cuda_mul_mat_q_src1_size), dense q8_1 path only
    GGML_ASSERT(src1_q8_1_pre == nullptr || (ids == nullptr && fusion == nullptr && src1->ne[2]*src1->ne[3] == 1));
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

#ifndef GGML_CUDA_NO_MMQ_TAIL
    const int64_t ntail = ggml_cuda_mmq_tail_nrows(src0, src1, ids, fusion);
#else
    const int64_t ntail = 0;
#endif // GGML_CUDA_NO_MMQ_TAIL
    const int64_t ne01_mmq = ne01 - ntail; // rows for MMQ, the rest in mul_mat_q_tail_rows
    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01_mmq);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
        }

        // GCN: the 128-column tiles are only faster for long rows, measured on gfx906 with 512 tokens.
        // GGML_CUDA_MMQ_SHORTK_J128 (default on, 0 = off): short rows keep them when 128x128 tiles still give 4 per CU,
        // e.g. Qwen4 hc up (10240 x 256, Q6_K) at 1024 tokens 464 -> 415 us; Q4_K 2048 x 512 at 512 tokens stays at 64.
        static const bool shortk_j128 = [] {
            const char * e = getenv("GGML_CUDA_MMQ_SHORTK_J128");
            return e == nullptr || atoi(e) != 0;
        }();
        const bool many_tiles = shortk_j128 && (ne01/128)*((ne11 + 127)/128) >= 4*ggml_cuda_info().devices[id].nsm;
        int J_limit = 128;
        if (GGML_CUDA_CC_IS_GCN(cc) && !ids && ((ne00 < 2048 && !many_tiles) || (src0->type == GGML_TYPE_Q4_K && ne01 >= 8192))) {
            J_limit = 64;
        }
        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best, J_limit);

        // GGML_CUDA_MMQ_IDS_J: tile width of MUL_MAT_ID. The tokens per expert spread around the average, so a tile as wide
        // as the average often needs a second, nearly empty one: on gfx906 (Q4_K/Q6_K, 256 experts, 8 used) 40 columns
        // are 9-25% faster than the default from 32 tokens per expert on (ubatch >= 1024) with uniform routing, but end to end
        // on Qwen4 only 48 columns at ubatch 2048 win (see GGML_CUDA_MMQ_IDS_J48 below).
        // Either one width for all types ("40") or per type ("q4_K:40,q5_K:32,q6_K:40").
        static const std::vector<std::pair<std::string, int>> J_ids_tab = [] {
            std::vector<std::pair<std::string, int>> tab;
            const char * e = getenv("GGML_CUDA_MMQ_IDS_J");
            std::string str = e ? e : "";
            size_t pos = 0;
            while (pos < str.size()) {
                size_t end = str.find(',', pos);
                if (end == std::string::npos) {
                    end = str.size();
                }
                const std::string item = str.substr(pos, end - pos);
                const size_t colon = item.find(':');
                if (colon == std::string::npos) {
                    tab.emplace_back("*", atoi(item.c_str()));
                } else {
                    tab.emplace_back(item.substr(0, colon), atoi(item.c_str() + colon + 1));
                }
                pos = end + 1;
            }
            return tab;
        }();
        int J_ids = 0;
        for (const auto & it : J_ids_tab) {
            if (it.first == "*" || it.first == ggml_type_name(src0->type)) {
                J_ids = it.second;
            }
        }
        // GGML_CUDA_MMQ_IDS_J48 (default on, 0 = off): on GCN use 48 instead of 64 columns for MUL_MAT_ID, e.g. Qwen4 at
        // ubatch 2048 (64 tokens per expert on average) pp2048 1600 -> 1668 t/s; per type widths measured no better.
        static const bool ids_j48 = [] {
            const char * e = getenv("GGML_CUDA_MMQ_IDS_J48");
            return e == nullptr || atoi(e) != 0;
        }();
        if (ids && J_ids <= 0 && ids_j48 && GGML_CUDA_CC_IS_GCN(cc) && J_best == 64) {
            J_ids = 48;
        }
        if (ids && J_ids > 0) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J_ids, fallback, cc, prec_src1);
            if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                J_best        = config.J;
                nthreads_best = config.nthreads;
            }
        }
    }
#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    // GCN: MUL_MAT_ID of Q4_K / Q5_K experts with mul_mat_gcn_kq, its tiles are GCN_KQ_IDS_TJ columns wide
    const bool gcn_kq_ids = ids && !fusion && !use_native_fp4 && ne13 == 1 &&
        ggml_cuda_gcn_kq_ids_supported(src0->type, cc, ne01, ne00, (ne12*ids->ne[0] + ne02 - 1)/ne02);
    if (gcn_kq_ids) {
        J_best        = GCN_KQ_IDS_TJ;
        nthreads_best = GCN_KQ_IDS_NT;
    }
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        if (src1_q8_1_pre == nullptr) {
            src1_q8_1.alloc(nbytes_src1_q8_1);
        } else {
            GGML_ASSERT(!use_native_fp4 && ggml_cuda_mul_mat_q_src1_size(ne10, ne11) >= nbytes_src1_q8_1);
        }
        char * src1_q8_1_d = src1_q8_1_pre ? (char *) src1_q8_1_pre : src1_q8_1.get();
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (src1_q8_1_pre == nullptr) {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1_d, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_d, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01_mmq, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
        if (!fusion && !use_native_fp4 && ne12*ne13 == 1 && ggml_cuda_gcn_kq_supported(src0->type, cc, ne01_mmq, ne11, ne00)) {
            ggml_cuda_gcn_kq(ctx.pool(), src0->type, src0_d, (const block_q8_1_mmq *) src1_q8_1_d, dst_d, ne01_mmq, ne11, ne00, src0->nb[1], s1, stream);
        } else
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
#ifndef GGML_CUDA_NO_MMQ_TAIL
        if (ntail > 0) {
            ggml_cuda_pool_alloc<float> w_tail(ctx.pool(), ntail*ne00);
            ggml_get_to_fp32_cuda(src0->type)(src0_d + ne01_mmq*nb01, w_tail.get(), ntail*ne00, stream);
            const block_q8_1_mmq * y_q = (const block_q8_1_mmq *) src1_q8_1_d;
            float * dst_tail = dst_d + ne01_mmq;
            switch (mmq_get_q8_1_ds_layout(src0->type)) {
                case MMQ_Q8_1_DS_LAYOUT_D4:
                    mul_mat_q_tail_rows_cuda<MMQ_Q8_1_DS_LAYOUT_D4>(ctx, w_tail.get(), y_q, dst_tail, ntail, ne00, ne11, s1, stream);
                    break;
                case MMQ_Q8_1_DS_LAYOUT_DS4:
                    mul_mat_q_tail_rows_cuda<MMQ_Q8_1_DS_LAYOUT_DS4>(ctx, w_tail.get(), y_q, dst_tail, ntail, ne00, ne11, s1, stream);
                    break;
                case MMQ_Q8_1_DS_LAYOUT_D2S6:
                    mul_mat_q_tail_rows_cuda<MMQ_Q8_1_DS_LAYOUT_D2S6>(ctx, w_tail.get(), y_q, dst_tail, ntail, ne00, ne11, s1, stream);
                    break;
                default:
                    GGML_ABORT("fatal error");
            }
            CUDA_CHECK(cudaGetLastError());
        }
#endif // GGML_CUDA_NO_MMQ_TAIL
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    const size_t nbytes_ids_dst   = (ne_get_rows + J_best-1) * sizeof(int32_t); // Needs to be padded for unconditional memory access.
    const size_t nbytes_tile_spec = ntj * sizeof(ggml_cuda_mm_id_tile_spec);

    // The gate and up experts of an FFN read the same input with the same ids: the second one reuses the gathered q8_1
    // input and the tile maps of the first, see ggml_backend_cuda_context::mmq_ids_cache.
    auto & rc = ctx.mmq_ids_cache;
    const int64_t key[8] = { ne10, ne11, ne12, n_expert_used, ne02, J_best, (int64_t) nb11, (int64_t) nb12 ^ ((int64_t) ids->nb[1] << 32) };
    bool reuse = false;
    bool keep  = false;
    if (ggml_cuda_mmq_ids_reuse_enabled() && ctx.curr_stream_no == 0 && !use_native_fp4) {
        if (rc.src1 == src1->data && rc.ids == ids->data && rc.src0_type == src0->type && rc.src1_type == src1->type &&
                memcmp(rc.key, key, sizeof(key)) == 0) {
            reuse = true;
        } else {
            rc.src1 = nullptr;
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
            keep = true;
            for (auto [buf, cap, size] : { std::make_tuple(&rc.buf_q, &rc.cap_q, nbytes_src1_q8_1),
                                           std::make_tuple(&rc.buf_dst, &rc.cap_dst, nbytes_ids_dst),
                                           std::make_tuple(&rc.buf_tiles, &rc.cap_tiles, nbytes_tile_spec) }) {
                if (*cap >= size) {
                    continue;
                }
                if (status != cudaStreamCaptureStatusNone) {
                    keep = false; // allocate outside of a stream capture only
                    break;
                }
                if (*buf != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(*buf));
                }
                CUDA_CHECK(cudaMalloc(buf, size));
                *cap = size;
            }
        }
    }

    ggml_cuda_pool_alloc<int32_t> ids_dst_pool(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_pool(ctx.pool());
    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    int32_t                   * ids_dst_d   = reuse || keep ? (int32_t *) rc.buf_dst : ids_dst_pool.alloc(ne_get_rows + J_best-1);
    ggml_cuda_mm_id_tile_spec * tile_spec_d = reuse || keep ? (ggml_cuda_mm_id_tile_spec *) rc.buf_tiles : tile_spec_pool.alloc(ntj);
    char                      * src1_q8_1_d = reuse || keep ? (char *) rc.buf_q : src1_q8_1_pool.alloc(nbytes_src1_q8_1);

    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (!reuse) {
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
        {
            GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
            const int si1  = ids->nb[1] / ggml_element_size(ids);
            const int sis1 = nb12 / nb11;

            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst_d, tile_spec_d,
                ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_d, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_d, src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_d, src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());

        if (keep) {
            rc.src1      = src1->data;
            rc.ids       = ids->data;
            rc.src1_size = ggml_nbytes(src1);
            rc.ids_size  = ggml_nbytes(ids);
            rc.src0_type = src0->type;
            rc.src1_type = src1->type;
            memcpy(rc.key, key, sizeof(key));
        }
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_d, ids_dst_d, tile_spec_d, dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    if (gcn_kq_ids) {
        ggml_cuda_gcn_kq_ids(src0->type, src0_d, (const block_q8_1_mmq *) src1_q8_1_d, ids_dst_d, tile_spec_d, dst_d,
            ne01, ne_get_rows, ne00, ntj, src0->nb[1], src0->nb[2], s1, stream);
        return;
    }
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

size_t ggml_cuda_mul_mat_q_src1_size(const int64_t K, const int64_t ncols) {
    // at most 128 columns of padding, rounded up to the 1024 threads of the largest tile
    return ncols*GGML_PAD(K, MATRIX_ROW_PADDING)*sizeof(block_q8_1)/QK8_1 + GGML_PAD(128*sizeof(block_q8_1_mmq), 1024*sizeof(int));
}

static bool ggml_cuda_mmq_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_mul_mat_q_hc_pre_supported(const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, const ggml_tensor * pre) {
#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int64_t n_embd = xn->ne[0];
    const int64_t ntok   = lo->ne[1];
    return ggml_cuda_gcn_kq_hc_pre_enabled() && GGML_CUDA_CC_IS_GCN(cc) &&
        ggml_cuda_gcn_kq_supported(w->type, cc, w->ne[1], ntok, w->ne[0]) && w->ne[0] <= INT_MAX/2 &&
        ggml_is_matrix(w) && w->nb[0] == ggml_type_size(w->type) && w->ne[1] == GCN_KQ_HC*n_embd && n_embd % 32 == 0 &&
        lo->type == GGML_TYPE_F32 && lo->nb[0] == sizeof(float) && lo->ne[0] == w->ne[0] && lo->ne[2] == 1 && lo->ne[3] == 1 &&
        xn->type == GGML_TYPE_F32 && xn->nb[0] == sizeof(float) && xn->ne[1] == GCN_KQ_HC && xn->ne[2] == ntok && xn->ne[3] == 1 &&
        pre->type == GGML_TYPE_F32 && pre->nb[0] == sizeof(float) && pre->ne[0] == n_embd && pre->ne[1] == ntok &&
        pre->ne[2] == 1 && pre->ne[3] == 1 && ggml_get_op_params_i32(pre, 1) != 0 &&
        !ggml_cuda_mmq_overlap(pre, xn) && !ggml_cuda_mmq_overlap(pre, w);
#else
    GGML_UNUSED_VARS(w, lo, xn, pre);
    return false;
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
}

void ggml_cuda_mul_mat_q_hc_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * pre) {
#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
    cudaStream_t stream = ctx.stream();
    const int64_t K           = w->ne[0];
    const int64_t ntok        = lo->ne[1];
    const int64_t n_embd      = xn->ne[0];
    const int64_t ne10_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    const int64_t s11         = lo->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<char> q(ctx.pool(), ntok*ne10_padded*sizeof(block_q8_1)/QK8_1);
    quantize_mmq_q8_1_cuda(lo->data, lo->type, nullptr, q.get(), w->type, K, s11, ntok*s11, ntok*s11, ne10_padded, ntok, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());

    const gcn_kq_hc_args hc = { (const float *) xn->data, (int64_t) (xn->nb[1] / sizeof(float)), (int64_t) (xn->nb[2] / sizeof(float)),
        (int) n_embd, ggml_get_op_params_f32(pre, 0) };
    ggml_cuda_gcn_kq_hc_pre(w->type, (const char *) w->data, (const block_q8_1_mmq *) q.get(), (float *) pre->data, n_embd, ntok, K,
        w->nb[1], pre->nb[1] / sizeof(float), hc, stream);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w, lo, xn, pre);
    GGML_ABORT("fatal error");
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
