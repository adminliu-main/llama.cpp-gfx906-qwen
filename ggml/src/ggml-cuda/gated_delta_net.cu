#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    // The inputs of token t + 1 are loaded while token t is computed (the loads would otherwise wait for the
    // attention output store of the previous token, which may alias them).
    float k_nxt[rows_per_lane];
    float q_nxt[rows_per_lane];
    float v_nxt    = 0.0f;
    float g_nxt    = 0.0f;
    float beta_nxt = 0.0f;
    auto load_token = [&](const int t) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_nxt[r] = k_t[i];
            q_nxt[r] = q_t[i];
        }
        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        v_nxt    = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col];
        beta_nxt = beta[gb_offset];
        g_nxt    = KDA ? 0.0f : g[gb_offset];
    };
    if (n_tokens > 0) {
        load_token(0);
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = beta_nxt;
        const float v_val    = v_nxt;
        const float g_raw    = g_nxt;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_nxt[r];
            q_reg[r] = q_nxt[r];
        }
        if (t + 1 < n_tokens) {
            load_token(t + 1);
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_raw);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_val - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_val - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GDN_CHUNK_F32)
#define GGML_GDN_CHUNK_F32 1
// Chunked gated delta rule for prefill on GCN (no MFMA, so plain fp32 FMA), same math as gated-delta-net-mma.cu.
// Per chunk of C tokens with in-chunk log-decay prefix pf and S0 the state at the chunk start:
//   L = beta * strict_tril(K K^T * exp(pf_t - pf_s)), P = tril(Q K^T * exp(pf_t - pf_s)), T = (I + L)^-1
//   X   = T diag(beta) (V - exp(pf) * K S0)
//   out = exp(pf) * Q S0 + P X
//   S   = exp(pf_last) * S0 + K^T (X * exp(pf_last - pf))
// Everything that does not depend on S0 (T diag(beta), P T diag(beta), the decays) comes from a chunk-parallel prep
// kernel, so the sequential kernel has no dependency chains: per chunk Q S0, K S0, two 16x16 mat-vecs, the state update.
#define GDN_CF_D 128
#define GDN_CF_C 16
#define GDN_CF_V 32
#define GDN_CF_QS (GDN_CF_D + GDN_CF_D/4 + 4) // q/k row stride in LDS: element d at d + (d/16)*4, rows 4 banks apart
#define GDN_CF_MS (GDN_CF_C + 4)              // T / M row stride in LDS
// per chunk record: T diag(beta) [C][C], P T diag(beta) [C][C], exp(pf) [C], exp(pf_last - pf) [C], exp(pf_last)
#define GDN_CF_REC_T    0
#define GDN_CF_REC_M    (GDN_CF_C*GDN_CF_C)
#define GDN_CF_REC_EPF  (2*GDN_CF_C*GDN_CF_C)
#define GDN_CF_REC_DEC  (2*GDN_CF_C*GDN_CF_C + GDN_CF_C)
#define GDN_CF_REC_LAST (2*GDN_CF_C*GDN_CF_C + 2*GDN_CF_C)
#define GDN_CF_REC      (2*GDN_CF_C*GDN_CF_C + 3*GDN_CF_C)
// pins a value in a register at this point: the compiler otherwise sinks the FMAs to their uses and keeps all LDS loads live
#define GDN_CF_PIN(x) asm volatile("" : "+v"(x))
// keeps LDS loads from being hoisted across it (they would all be issued early and spill registers)
#define GDN_CF_FENCE() asm volatile("" ::: "memory")

static __device__ __forceinline__ int gdn_cf_pad(const int d) {
    return d + (d/16)*4;
}

// bit select: a plain ?: on two array elements is turned into a select of the index, i.e. dynamic register indexing
static __device__ __forceinline__ float gdn_cf_sel(const int mask, const float a, const float b) {
    return __int_as_float((__float_as_int(a) & mask) | (__float_as_int(b) & ~mask));
}

// xor shuffle within 32 lanes (ds_swizzle bitmask mode), no index VGPR / mask checks
template <int m>
static __device__ __forceinline__ float gdn_cf_xor(const float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (m << 10) | 0x1F));
}

// value of row group src (lane bits [4:2]) of the same column (src must fold to a constant: the pattern is an immediate)
static __device__ __forceinline__ float gdn_cf_bcast_rg(const float x, const int src) {
    const int xi = __float_as_int(x);
    int r;
    switch (src) {
        case 0:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (0 << 7)); break;
        case 1:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (1 << 7)); break;
        case 2:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (2 << 7)); break;
        case 3:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (3 << 7)); break;
        case 4:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (4 << 7)); break;
        case 5:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (5 << 7)); break;
        case 6:  r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (6 << 7)); break;
        default: r = __builtin_amdgcn_ds_swizzle(xi, 0x03 | (7 << 7)); break;
    }
    return __int_as_float(r);
}

// DPP quad broadcast folded into the FMA (the compiler does not fold v_mov_dpp into v_fmac). The DPP sources come
// straight from LDS loads; s_nop 4 covers the VALU-write -> DPP-read and EXEC-write -> DPP hazards anyway.
// acc += sum over the 16 rows of the quad: v holds rows 4*cq .. 4*cq + 3 of this lane
static __device__ __forceinline__ float gdn_cf_dotq(const float4 v, const float * S) {
    float acc = 0.0f;
    asm("s_nop 4\n\t"
        "v_fmac_f32_dpp %0, %1, %5 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %2, %6 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %3, %7 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %4, %8 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %1, %9 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %2, %10 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %3, %11 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %4, %12 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %1, %13 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %2, %14 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %3, %15 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %4, %16 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %1, %17 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %2, %18 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %3, %19 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %0, %4, %20 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        : "+v"(acc)
        : "v"(v.x), "v"(v.y), "v"(v.z), "v"(v.w),
          "v"(S[0]), "v"(S[1]), "v"(S[2]),  "v"(S[3]),  "v"(S[4]),  "v"(S[5]),  "v"(S[6]),  "v"(S[7]),
          "v"(S[8]), "v"(S[9]), "v"(S[10]), "v"(S[11]), "v"(S[12]), "v"(S[13]), "v"(S[14]), "v"(S[15]));
    return acc;
}

// S[row] += v[row]*x for the 16 rows of the quad
static __device__ __forceinline__ void gdn_cf_axpyq(const float4 v, const float x, float * S) {
    asm("s_nop 4\n\t"
        "v_fmac_f32_dpp %0, %16, %20 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %1, %17, %20 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %2, %18, %20 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %3, %19, %20 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %4, %16, %20 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %5, %17, %20 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %6, %18, %20 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %7, %19, %20 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %8, %16, %20 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %9, %17, %20 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %10, %18, %20 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %11, %19, %20 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %12, %16, %20 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %13, %17, %20 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %14, %18, %20 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %15, %19, %20 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        : "+v"(S[0]), "+v"(S[1]), "+v"(S[2]),  "+v"(S[3]),  "+v"(S[4]),  "+v"(S[5]),  "+v"(S[6]),  "+v"(S[7]),
          "+v"(S[8]), "+v"(S[9]), "+v"(S[10]), "+v"(S[11]), "+v"(S[12]), "+v"(S[13]), "+v"(S[14]), "+v"(S[15])
        : "v"(v.x), "v"(v.y), "v"(v.z), "v"(v.w), "v"(x));
}

// lanes l and l ^ m swap halves of a[0 .. 2n): the lane with bit m set keeps (and sums) the upper n values
template <int m, int n>
static __device__ __forceinline__ void gdn_cf_reduce_scatter(float * a, const int lane) {
    const int hi = (lane & m) ? -1 : 0;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const float recv = gdn_cf_xor<m>(gdn_cf_sel(hi, a[i], a[i + n]));
        a[i] = gdn_cf_sel(hi, a[i + n], a[i]) + recv;
    }
}

// stage q (scaled) and k of tokens t0 .. t0 + valid - 1 (zero above) into LDS, 256 threads
static __device__ __forceinline__ void gdn_cf_stage_qk(
        float (*sq)[GDN_CF_QS], float (*sk)[GDN_CF_QS], const float * q_s, const float * k_s, const int64_t sq2,
        const int64_t t0, const int valid, const bool qk_vec, const float scale, const int tid) {
#pragma unroll
    for (int e = tid; e < GDN_CF_C*GDN_CF_D/4; e += 256) {
        const int t = e / (GDN_CF_D/4);
        const int d = (e % (GDN_CF_D/4))*4;
        float4 qq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < valid) {
            const int64_t off = (t0 + t)*sq2 + d;
            if (qk_vec) {
                qq = *((const float4 *) (q_s + off));
                kk = *((const float4 *) (k_s + off));
            } else {
                qq = make_float4(q_s[off], q_s[off + 1], q_s[off + 2], q_s[off + 3]);
                kk = make_float4(k_s[off], k_s[off + 1], k_s[off + 2], k_s[off + 3]);
            }
        }
        qq.x *= scale; qq.y *= scale; qq.z *= scale; qq.w *= scale;
        *((float4 *) &sq[t][gdn_cf_pad(d)]) = qq;
        *((float4 *) &sk[t][gdn_cf_pad(d)]) = kk;
    }
}

// one block per (head, chunk, sequence); heads vary fastest so concurrent blocks read contiguous memory
// (chunk-major order reads 512 B pieces at a stride of H*512 B: all on the same memory channel, ~15x slower)
__global__ void __launch_bounds__(256) gated_delta_net_chunk_prep_f32(
        const float * __restrict__ q, const float * __restrict__ k,
        const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ rec,
        const int64_t H, const int64_t n_tokens, const int64_t n_chunks,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic, const float scale) {
    constexpr int C = GDN_CF_C;

    __shared__ __align__(16) float sq[C][GDN_CF_QS];
    __shared__ __align__(16) float sk[C][GDN_CF_QS];
    __shared__ float sL[C][C + 1];
    __shared__ float sP[C][C + 1];
    __shared__ float spf[C];
    __shared__ float sbeta[C];

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = w*64 + lane;

    const int h        = blockIdx.x;
    const int64_t c    = blockIdx.y;
    const int sequence = blockIdx.z;

    const uint32_t iq1 = fastmodulo(h, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_s = q + iq3*sq3 + iq1*sq1;
    const float * k_s = k + iq3*sq3 + iq1*sq1;
    const int64_t gb0 = sequence*sb3 + h*sb1;

    const int64_t t0    = c*C;
    const int     valid = (int) min((int64_t) C, n_tokens - t0);
    const bool qk_vec = ((((uintptr_t) q) | ((uintptr_t) k)) % 16 == 0) && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0;

    gdn_cf_stage_qk(sq, sk, q_s, k_s, sq2, t0, valid, qk_vec, scale, tid);
    float * r = rec + ((sequence*H + h)*n_chunks + c)*GDN_CF_REC;
    if (w == 0 && lane < C) {
        float gg = lane < valid ? g[gb0 + (t0 + lane)*sb2] : 0.0f;
#pragma unroll
        for (int off = 1; off < C; off *= 2) {
            const float prev = ggml_cuda_shfl_up(gg, off, C);
            if (lane >= off) {
                gg += prev;
            }
        }
        spf[lane]   = gg;
        sbeta[lane] = lane < valid ? beta[gb0 + (t0 + lane)*sb2] : 0.0f;
        const float last = ggml_cuda_shfl(gg, C - 1, C);
        r[GDN_CF_REC_EPF + lane] = expf(gg);
        r[GDN_CF_REC_DEC + lane] = expf(last - gg);
        if (lane == 0) {
            r[GDN_CF_REC_LAST] = expf(last);
        }
    }
    __syncthreads();

    // L and P: wave w has tokens t = 4w .. 4w + 3, lane bits [5:4] tokens s = 4sg .. 4sg + 3, lane bits [3:0] 8 of D
    {
        const int sg = (lane >> 4) & 3;
        const int ds = lane & 15;
        float a[32]; // K K^T then Q K^T, [i][j] for t = 4w + i, s = 4sg + j
#pragma unroll
        for (int e = 0; e < 32; ++e) {
            a[e] = 0.0f;
        }
        if (sg <= w) {
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int dd = gdn_cf_pad(8*ds + 4*h2);
                float4 kt[4];
                float4 qt[4];
                float4 ks[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kt[i] = *((const float4 *) &sk[4*w  + i][dd]);
                    qt[i] = *((const float4 *) &sq[4*w  + i][dd]);
                    ks[i] = *((const float4 *) &sk[4*sg + i][dd]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[     i*4 + j] += kt[i].x*ks[j].x + kt[i].y*ks[j].y + kt[i].z*ks[j].z + kt[i].w*ks[j].w;
                        a[16 + i*4 + j] += qt[i].x*ks[j].x + qt[i].y*ks[j].y + qt[i].z*ks[j].z + qt[i].w*ks[j].w;
                    }
                }
#pragma unroll
                for (int e = 0; e < 32; ++e) {
                    GDN_CF_PIN(a[e]);
                }
            }
        }
        gdn_cf_reduce_scatter<8, 16>(a, lane);
        gdn_cf_reduce_scatter<4,  8>(a, lane);
        gdn_cf_reduce_scatter<2,  4>(a, lane);
        gdn_cf_reduce_scatter<1,  2>(a, lane);
        // a[0], a[1]: entries 2*ds, 2*ds + 1 (of K K^T for ds < 8, else of Q K^T)
        const int e0 = 2*(ds & 7);
        const int t  = 4*w + e0/4;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int ss = 4*sg + e0%4 + u;
            const float dec = expf(spf[t] - spf[ss]);
            if (ds < 8) {
                sL[t][ss] = ss <  t ? sbeta[t]*a[u]*dec : 0.0f;
            } else {
                sP[t][ss] = ss <= t ? a[u]*dec : 0.0f;
            }
        }
    }
    __syncthreads();

    // column j of T = (I + L)^-1 by forward substitution over the 16 lanes of a row group (lane = row), M = P T
    {
        const int row = lane & 15;
        const int j   = 4*w + (lane >> 4);
        float y = row == j ? 1.0f : 0.0f;
        float m = 0.0f;
#pragma unroll
        for (int ss = 0; ss < C; ++ss) {
            const float ys = __int_as_float(__builtin_amdgcn_ds_bpermute(((lane & ~15) | ss)*4, __float_as_int(y)));
            y -= sL[row][ss]*ys;
            m += sP[row][ss]*ys;
        }
        const float bj = sbeta[j];
        r[GDN_CF_REC_T + row*C + j] = y*bj;
        r[GDN_CF_REC_M + row*C + j] = m*bj;
    }
}

// LDS-only barrier: __syncthreads() also waits for all global loads, which would stall the next chunk's prefetch
static __device__ __forceinline__ void gdn_cf_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// the next chunk's inputs, loaded into registers one chunk ahead
struct gdn_cf_prefetch {
    float4 q[2];
    float4 k[2];
    float4 r0;
    float4 r1;
    float  va;
    float  vb;
};

static __device__ __forceinline__ void gdn_cf_load(
        gdn_cf_prefetch & pf, const float * q_s, const float * k_s, const float * v_s, const float * r_s,
        const int64_t sq2, const int64_t sv2, const int64_t c, const int64_t n_tokens,
        const int tid, const int ta, const int tb) {
    constexpr int C = GDN_CF_C;
    const int64_t t0 = c*C;
    const int valid = (int) min((int64_t) C, n_tokens - t0);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int e = tid + 256*it;
        const int t = e / (GDN_CF_D/4);
        const int d = (e % (GDN_CF_D/4))*4;
        pf.q[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        pf.k[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < valid) {
            const int64_t off = (t0 + t)*sq2 + d;
            pf.q[it] = *((const float4 *) (q_s + off));
            pf.k[it] = *((const float4 *) (k_s + off));
        }
    }
    const float * r = r_s + c*GDN_CF_REC;
    if (tid < 2*C*C/4) {
        pf.r0 = *((const float4 *) (r + tid*4));
    } else if (tid < 2*C*C/4 + C/4) {
        const int e = (tid - 2*C*C/4)*4;
        pf.r0 = *((const float4 *) (r + GDN_CF_REC_EPF + e));
        pf.r1 = *((const float4 *) (r + GDN_CF_REC_DEC + e));
    } else if (tid == 2*C*C/4 + C/4) {
        pf.r0.x = r[GDN_CF_REC_LAST];
    }
    pf.va = ta < valid ? v_s[(t0 + ta)*sv2] : 0.0f;
    pf.vb = tb < valid ? v_s[(t0 + tb)*sv2] : 0.0f;
}

// One block = one head and GDN_CF_V state columns, 256 threads. Lane bits: [1:0] column within a quad, [4:2] row group
// (16 state rows), [5] column. The 4 lanes of a quad share their rows: each reads a quarter of a q/k row segment from LDS
// and gets the rest from the quad via DPP (LDS bandwidth is the limit otherwise).
// After the reduce-scatter over the row groups lane rg has tokens rg and rg + C/2.
__global__ void __launch_bounds__(256, 2) gated_delta_net_chunk_f32(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ rec, const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state,
        const int64_t H, const int64_t n_tokens, const int64_t n_chunks,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const uint3 neqk1_magic, const uint3 rq3_magic, const float scale) {
    constexpr int D = GDN_CF_D;
    constexpr int C = GDN_CF_C;
    constexpr int V = GDN_CF_V;

    __shared__ __align__(16) float sq[C][GDN_CF_QS];
    __shared__ __align__(16) float sk[C][GDN_CF_QS];
    __shared__ __align__(16) float sT[C][GDN_CF_MS];
    __shared__ __align__(16) float sM[C][GDN_CF_MS];
    __shared__ __align__(16) float sepf[C];
    __shared__ __align__(16) float sdec[C];
    __shared__ float slast;

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = w*64 + lane;
    const int cq   = lane & 3;
    const int rg   = (lane >> 2) & 7;
    const int cl   = w*8 + (lane >> 5)*4 + cq; // column within the block
    const int d0   = rg*16;

    const int h        = blockIdx.x / (D/V);
    const int col      = (blockIdx.x % (D/V))*V + cl;
    const int sequence = blockIdx.y;

    const uint32_t iq1 = fastmodulo(h, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_s = q + iq3*sq3 + iq1*sq1;
    const float * k_s = k + iq3*sq3 + iq1*sq1;
    const float * v_s = v + sequence*sv3 + h*sv1 + col;
    const float * r_s = rec + (sequence*H + h)*n_chunks*GDN_CF_REC;
    float * out = dst + (sequence*n_tokens*H + h)*D + col;

    const int64_t soff = (sequence*H + h)*D*D + (int64_t) col*D + d0;

    float S[16];
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 x = *((const float4 *) (curr_state + soff + i));
        S[i + 0] = x.x; S[i + 1] = x.y; S[i + 2] = x.z; S[i + 3] = x.w;
    }

    const int ta = rg;
    const int tb = rg + C/2;
    const int dq = gdn_cf_pad(d0 + 4*cq); // this lane's quarter of the row group's q/k segment

    gdn_cf_prefetch pf;
    gdn_cf_load(pf, q_s, k_s, v_s, r_s, sq2, sv2, 0, n_tokens, tid, ta, tb);

    for (int64_t c = 0; c < n_chunks; ++c) {
        const int64_t t0 = c*C;
        const int valid = (int) min((int64_t) C, n_tokens - t0);

#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int e = tid + 256*it;
            const int t = e / (D/4);
            const int d = (e % (D/4))*4;
            const float4 qq = pf.q[it];
            *((float4 *) &sq[t][gdn_cf_pad(d)]) = make_float4(qq.x*scale, qq.y*scale, qq.z*scale, qq.w*scale);
            *((float4 *) &sk[t][gdn_cf_pad(d)]) = pf.k[it];
        }
        if (tid < 2*C*C/4) {
            const int m = tid / (C*C/4);
            const int e = (tid % (C*C/4))*4;
            *((float4 *) &(m ? sM : sT)[e / C][e % C]) = pf.r0;
        } else if (tid < 2*C*C/4 + C/4) {
            const int e = (tid - 2*C*C/4)*4;
            *((float4 *) &sepf[e]) = pf.r0;
            *((float4 *) &sdec[e]) = pf.r1;
        } else if (tid == 2*C*C/4 + C/4) {
            slast = pf.r0.x;
        }
        const float va = pf.va;
        const float vb = pf.vb;
        gdn_cf_lds_barrier();

        // the next chunk's loads are in flight during this one
        if (c + 1 < n_chunks) {
            gdn_cf_load(pf, q_s, k_s, v_s, r_s, sq2, sv2, c + 1, n_tokens, tid, ta, tb);
        }

        // Q S0 and K S0 for this column: partial sums over the thread's 16 rows, then reduce-scatter over the 8 row groups,
        // in two halves of C/2 tokens
        float rq[2];
        float rk[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float aq[C/2];
            float ak[C/2];
#pragma unroll
            for (int j = 0; j < C/2; ++j) {
                const int t = hf*(C/2) + j;
                aq[j] = gdn_cf_dotq(*((const float4 *) &sq[t][dq]), S);
                ak[j] = gdn_cf_dotq(*((const float4 *) &sk[t][dq]), S);
                GDN_CF_PIN(aq[j]);
                GDN_CF_PIN(ak[j]);
            }
            gdn_cf_reduce_scatter<16, 4>(aq, lane);
            gdn_cf_reduce_scatter<16, 4>(ak, lane);
            gdn_cf_reduce_scatter< 8, 2>(aq, lane);
            gdn_cf_reduce_scatter< 8, 2>(ak, lane);
            gdn_cf_reduce_scatter< 4, 1>(aq, lane);
            gdn_cf_reduce_scatter< 4, 1>(ak, lane);
            rq[hf] = aq[0];
            rk[hf] = ak[0];
        }

        // u = V - exp(pf) K S0, X = T diag(beta) u, out = exp(pf) Q S0 + P T diag(beta) u
        float xa = 0.0f;
        float xb = 0.0f;
        {
            const float ea = sepf[ta];
            const float eb = sepf[tb];
            const float ua = va - ea*rk[0];
            const float ub = vb - eb*rk[1];
            float oa = ea*rq[0];
            float ob = eb*rq[1];
#pragma unroll
            for (int s4 = 0; s4 < C; s4 += 4) {
                const float4 Ta = *((const float4 *) &sT[ta][s4]);
                const float4 Tb = *((const float4 *) &sT[tb][s4]);
                const float4 Ma = *((const float4 *) &sM[ta][s4]);
                const float4 Mb = *((const float4 *) &sM[tb][s4]);
                const float u0 = gdn_cf_bcast_rg(s4 < C/2 ? ua : ub, (s4 + 0) % 8);
                const float u1 = gdn_cf_bcast_rg(s4 < C/2 ? ua : ub, (s4 + 1) % 8);
                const float u2 = gdn_cf_bcast_rg(s4 < C/2 ? ua : ub, (s4 + 2) % 8);
                const float u3 = gdn_cf_bcast_rg(s4 < C/2 ? ua : ub, (s4 + 3) % 8);
                xa += Ta.x*u0 + Ta.y*u1 + Ta.z*u2 + Ta.w*u3;
                xb += Tb.x*u0 + Tb.y*u1 + Tb.z*u2 + Tb.w*u3;
                oa += Ma.x*u0 + Ma.y*u1 + Ma.z*u2 + Ma.w*u3;
                ob += Mb.x*u0 + Mb.y*u1 + Mb.z*u2 + Mb.w*u3;
                GDN_CF_PIN(xa);
                GDN_CF_PIN(xb);
                GDN_CF_PIN(oa);
                GDN_CF_PIN(ob);
                GDN_CF_FENCE();
            }
            if (ta < valid) {
                out[(t0 + ta)*H*D] = oa;
            }
            if (tb < valid) {
                out[(t0 + tb)*H*D] = ob;
            }
        }

        // S = exp(pf_last) S0 + K^T (X * exp(pf_last - pf))
        {
            const float dlast = slast;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                S[i] *= dlast;
            }
#pragma unroll
            for (int ss = 0; ss < C; ++ss) {
                const float xt = gdn_cf_bcast_rg(ss < C/2 ? xa : xb, ss % 8)*sdec[ss];
                gdn_cf_axpyq(*((const float4 *) &sk[ss][dq]), xt, S);
                if (ss % 4 == 3) {
                    GDN_CF_FENCE();
                }
            }
        }
        gdn_cf_lds_barrier();
    }

#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        *((float4 *) (state + soff + i)) = make_float4(S[i], S[i + 1], S[i + 2], S[i + 3]);
    }
}
#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GDN_CHUNK_F32)

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

#ifdef GGML_GDN_CHUNK_F32
    {
        static const bool chunk_off = getenv("GGML_CUDA_DISABLE_GDN_CHUNK") != nullptr;
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool qk_vec = ((((uintptr_t) q_d) | ((uintptr_t) k_d)) % 16 == 0) && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0;
        if (!chunk_off && GGML_CUDA_CC_IS_GCN(cc) && !kda && !keep_rs && !src_pend && S_v == GDN_CF_D && n_tokens >= 32 &&
                qk_vec && ggml_cuda_info().devices[ctx.device].warp_size == 64) {
            const int64_t n_chunks = (n_tokens + GDN_CF_C - 1) / GDN_CF_C;
            ggml_cuda_pool_alloc<float> rec(ctx.pool(), n_seqs*H*n_chunks*GDN_CF_REC);
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            const dim3 block(64, 4, 1);
            gated_delta_net_chunk_prep_f32<<<dim3(H, n_chunks, n_seqs), block, 0, stream>>>(q_d, k_d, g_d, b_d, rec.get(),
                H, n_tokens, n_chunks, sq1, sq2, sq3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
            gated_delta_net_chunk_f32<<<dim3(H*(GDN_CF_D/GDN_CF_V), n_seqs, 1), block, 0, stream>>>(q_d, k_d, v_d, rec.get(),
                s_d, dst_d, state_d, H, n_tokens, n_chunks, sq1, sq2, sq3, sv1, sv2, sv3, neqk1_magic, rq3_magic, scale);
            return;
        }
    }
#endif // GGML_GDN_CHUNK_F32

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
