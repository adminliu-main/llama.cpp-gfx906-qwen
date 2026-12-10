#pragma once

// k-quant x q8_1 GEMM for GCN (gfx906) at large batch sizes, an alternative to mul_mat_q.
// The output tile is 128 rows x NT/4 columns, each thread computes 8 rows x 4 columns:
//   - dense (2D) matmuls: 512 threads, 128 columns (2 waves per SIMD, <= 128 VGPRs),
//   - MUL_MAT_ID: 256 threads, 64 columns, 2 blocks per CU. A tile only holds the columns of one expert, so it is often
//     partly empty: each wave computes 16 adjacent columns and skips the K loop if they are all empty.
// K advances 128 values per step: x (half a k-quant superblock) is unpacked to int8 in shared memory with the
// per-32 scale and min precomputed, y is one block_q8_1_mmq per column copied as is (DS4 layout).
// The next step's x and y are loaded into registers while the current step computes.
// The loop over the 8 dot4 of an output runs over q outermost so the 4 columns are independent dot4 chains.

#include "common.cuh"
#include "mmq.cuh"
#include "mmid.cuh"

#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)

#define GCN_KQ_TI  128
#define GCN_KQ_NT  512 // dense
#define GCN_KQ_IDS_NT 256 // MUL_MAT_ID
#define GCN_KQ_IDS_TJ (GCN_KQ_IDS_NT/4)
#define GCN_KQ_XS  36  // ints per x row in shared memory (32 + 4 padding)
#define GCN_KQ_YS  36  // ints per y column in shared memory (= sizeof(block_q8_1_mmq)/4)
// MUL_MAT_ID (256 threads): y of a step is loaded at the start of the step instead of during the previous one, so that
// its 9 VGPRs are not live in the K loop (the 256 thread kernel spills otherwise). -DGGML_CUDA_GCN_KQ_IDS_YLATE=0: without.
#ifndef GGML_CUDA_GCN_KQ_IDS_YLATE
#define GGML_CUDA_GCN_KQ_IDS_YLATE 1
#endif

static_assert(sizeof(block_q8_1_mmq) == GCN_KQ_YS*sizeof(int), "bad block_q8_1_mmq size");

// qwen4exp prefill: the hyper-connection up projection (rows = 4 streams x n_embd) fused with dsv4_hc_pre (gated), see
// ggml_cuda_mul_mat_q_hc_pre. Tile row r is row (r/32)*n_embd + 32*blockIdx.x + r%32, i.e. 32 embedding columns of all
// 4 streams, so a thread holds the gates of 2 embedding columns of every stream and mixes them in the same order as
// dsv4_hc_pre_f32: dst[e + t*stride_dst] = scale * sum_s xn[e + s*s_xn_s + t*s_xn_t] * sigmoid(gate[s*n_embd + e, t]).
// The gate matrix is never written.
#define GCN_KQ_HC 4
struct gcn_kq_hc_args {
    const float * xn;
    int64_t s_xn_s;
    int64_t s_xn_t;
    int     n_embd;
    float   scale;
};

// d*sc and dmin*m of sub-block u of half h of a Q5_K / Q4_K superblock, hdr0..3 = d, dmin, scales[12]
static __device__ __forceinline__ void gcn_kq_scale_k4(const int hdr0, const int hdr1, const int hdr2, const int hdr3,
        const int h, const int u, float & sc_out, float & mn_out) {
    const half2 dm = *((const half2 *) &hdr0);
    const int sh = 8*u;
    int sc;
    int m;
    if (h == 0) {
        sc = (hdr1 >> sh) & 63;
        m  = (hdr2 >> sh) & 63;
    } else {
        sc = ((hdr3 >> sh) & 0xF)      | (((hdr1 >> sh) >> 6 & 3) << 4);
        m  = ((hdr3 >> sh) >> 4 & 0xF) | (((hdr2 >> sh) >> 6 & 3) << 4);
    }
    sc_out = __low2float(dm)*sc;
    mn_out = __high2float(dm)*m;
}

// dense: tile_spec == nullptr, column tile blockIdx.y of ncols columns, y has ncols_y == ncols columns.
//   With gridDim.z > 1 the K range is split, part blockIdx.z goes to dst + blockIdx.z*stride_split, see gcn_kq_split_reduce.
// MUL_MAT_ID: tile blockIdx.y is tile_spec[blockIdx.y] (expert, columns col_low..col_high of the compact y with ncols_y
// columns), output column c goes to dst column ids_dst[c], x of expert e starts at x + e*stride_expert.
template <ggml_type type, int NT, bool has_ids, bool hc_pre = false>
__global__ void __launch_bounds__(NT, 512/NT) mul_mat_gcn_kq(
        const char * __restrict__ x, const block_q8_1_mmq * __restrict__ y, float * __restrict__ dst,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int64_t stride_x, const int64_t stride_expert, const int ncols_y, const int ncols, const int K, const int64_t stride_dst,
        const int64_t stride_split, const gcn_kq_hc_args hc) {
    static_assert(!hc_pre || (NT == 512 && !has_ids && GCN_KQ_TI == 32*GCN_KQ_HC), "bad hc_pre config");
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0, "unsupported type");
    using block_x = typename std::conditional<type == GGML_TYPE_Q8_0, block_q8_0,
        typename std::conditional<type == GGML_TYPE_Q6_K, block_q6_K,
        typename std::conditional<type == GGML_TYPE_Q5_K, block_q5_K, block_q4_K>::type>::type>::type;
    constexpr int TI  = GCN_KQ_TI;
    constexpr int TJ  = NT/4;
    constexpr int XS  = GCN_KQ_XS;
    constexpr int YS  = GCN_KQ_YS;
    constexpr int NTC = NT/16;       // threads along the columns
    constexpr int NJ  = TJ/NTC;      // columns per thread
    // y is loaded in pieces of YW ints, 256 threads: dwords as they load 64 columns in 9 of them (fewer VGPRs than 3 int4)
    constexpr int YW  = NT < 512 ? 1 : 4;
    using y_piece = typename std::conditional<(NT < 512), int, int4>::type;
    constexpr int NYR = (TJ*YS/YW + NT - 1)/NT;
    static_assert(NJ == 4, "bad tile");
    constexpr bool y_late = has_ids && GGML_CUDA_GCN_KQ_IDS_YLATE;

    __shared__ __align__(16) int   xs[TI*XS];
    __shared__ __align__(16) float xsc[TI*4]; // Q4_K / Q5_K: d*sc, Q6_K: d*sc of the first 16 values of a sub-block, Q8_0: d
    __shared__ __align__(16) float xmn[TI*4]; // Q4_K / Q5_K: dmin*m, Q6_K: d*sc of the last 16 values
    __shared__ __align__(16) int   ys[TJ*YS];

    const int tid  = threadIdx.x;
    const int tr   = tid % 16;
    const int tc   = tid / 16;
    const int row0 = blockIdx.x*TI;
    const int nks  = K/128;
    const int ks0  = blockIdx.z*nks/gridDim.z;
    const int ks1  = (blockIdx.z + 1)*nks/gridDim.z;
    dst += blockIdx.z*stride_split;

    int col_low    = blockIdx.y*TJ;
    int ncols_tile = min(TJ, ncols - col_low);
    if constexpr (has_ids) {
        const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
        if (ts.col_low == ts.col_high) {
            return;
        }
        col_low    = ts.col_low;
        ncols_tile = ts.col_high - ts.col_low;
        x += ts.expert*stride_expert;
    }
    // dense: thread columns tc + NTC*j, MUL_MAT_ID: NJ*tc + j so that a wave has 16 adjacent columns
    auto col_of = [&](const int j) { return has_ids ? NJ*tc + j : tc + NTC*j; };
    const bool active = !has_ids || 16*__builtin_amdgcn_readfirstlane(tid/64) < ncols_tile;

    // 4 threads per x row, each 8 values of each of the 4 sub-blocks of a step
    const int lrow = tid / 4;
    const int t4   = tid % 4;

    y_piece py[NYR];
#pragma unroll
    for (int r = 0; r < NYR; ++r) {
        py[r] = y_piece{};
    }

    // NT/4 threads load NT/4 x rows per pass
    constexpr int NXP = TI/(NT/4);
    int2 pql0[NXP];
    int2 pql1[NXP];
    int2 pqh[NXP];
    int2 pq3[NXP]; // Q8_0 only
    int  phdr[NXP];

    // x row of tile row r
    auto xrow = [&](const int r) -> int64_t {
        if constexpr (hc_pre) {
            return (int64_t) (r >> 5)*hc.n_embd + 32*blockIdx.x + (r & 31);
        } else {
            return row0 + r;
        }
    };

    auto load_y = [&](const int ks) {
        const y_piece * yb = (const y_piece *) (y + (int64_t) ks*ncols_y + col_low);
#pragma unroll
        for (int r = 0; r < NYR; ++r) {
            const int e = tid + NT*r;
            if (e < TJ*YS/YW && e/(YS/YW) < ncols_tile) {
                py[r] = yb[e];
            }
        }
    };

    auto prefetch = [&](const int ks) {
        const int h = ks % 2;
#pragma unroll
        for (int p = 0; p < NXP; ++p) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                // 4 blocks of 32 per step, 34 bytes each: 2 byte aligned int2 loads (fine on GCN)
                const block_q8_0 * b = (const block_q8_0 *) (x + xrow(lrow + p*(NT/4))*stride_x) + 4*ks;
                pql0[p] = *((const int2 *) (b[0].qs + 8*t4));
                pql1[p] = *((const int2 *) (b[1].qs + 8*t4));
                pqh[p]  = *((const int2 *) (b[2].qs + 8*t4));
                pq3[p]  = *((const int2 *) (b[3].qs + 8*t4));
                phdr[p] = *((const uint16_t *) &b[t4].d);
                continue;
            }
            const block_x * b = (const block_x *) (x + xrow(lrow + p*(NT/4))*stride_x) + ks/2;
            if constexpr (type == GGML_TYPE_Q6_K) {
                // block_q6_K is 210 bytes: the int2 loads are only 2 byte aligned for odd blocks (fine on GCN)
                pql0[p] = *((const int2 *) (b->ql + 64*h      + 8*t4));
                pql1[p] = *((const int2 *) (b->ql + 64*h + 32 + 8*t4));
                pqh[p]  = *((const int2 *) (b->qh + 32*h      + 8*t4));
                phdr[p] = *((const uint16_t *) (b->scales + 8*h + 2*t4)) | (*((const uint16_t *) &b->d) << 16);
            } else {
                pql0[p] = *((const int2 *) (b->qs + 64*h      + 8*t4));
                pql1[p] = *((const int2 *) (b->qs + 64*h + 32 + 8*t4));
                if constexpr (type == GGML_TYPE_Q5_K) {
                    pqh[p] = *((const int2 *) (b->qh + 8*t4));
                } else {
                    pqh[p] = make_int2(0, 0);
                }
                phdr[p] = ((const int *) b)[t4]; // the 4 threads of a row, the header goes around with DPP
            }
        }
        if constexpr (!y_late) {
            load_y(ks);
        }
    };

    float acc[8][NJ];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    prefetch(ks0);

    for (int ks = ks0; ks < ks1; ++ks) {
        __syncthreads();
        if constexpr (y_late) {
            load_y(ks); // in flight while x is unpacked
        }
        {
            // Q4_K / Q5_K: subs 0, 1 of the step are the low / high nibbles of qs pair 2h, subs 2, 3 of pair 2h + 1
            // Q6_K: subs 0, 1 are the low nibbles of ql[64h..] / ql[64h + 32..], subs 2, 3 the high nibbles, qh bits 2u, 2u + 1
            const int h  = ks % 2;
            const int sb = 4*h;
#pragma unroll
            for (int p = 0; p < NXP; ++p) {
                const int r = lrow + p*(NT/4);
                const int ql0[2] = {pql0[p].x, pql0[p].y};
                const int ql1[2] = {pql1[p].x, pql1[p].y};
                const int qh[2]  = {pqh[p].x,  pqh[p].y};
                int v[4][2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if constexpr (type == GGML_TYPE_Q8_0) {
                        v[0][q] = q == 0 ? pql0[p].x : pql0[p].y;
                        v[1][q] = q == 0 ? pql1[p].x : pql1[p].y;
                        v[2][q] = q == 0 ? pqh[p].x  : pqh[p].y;
                        v[3][q] = q == 0 ? pq3[p].x  : pq3[p].y;
                        continue;
                    }
                    if constexpr (type == GGML_TYPE_Q6_K) {
                        v[0][q] =  ql0[q]       & 0x0F0F0F0F;
                        v[1][q] =  ql1[q]       & 0x0F0F0F0F;
                        v[2][q] = (ql0[q] >> 4) & 0x0F0F0F0F;
                        v[3][q] = (ql1[q] >> 4) & 0x0F0F0F0F;
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int b6 = v[u][q] | (((qh[q] >> 2*u) & 0x03030303) << 4);
                            // - 32 per byte (0..63 -> -32..31): flip bit 5, set bits 6, 7 if it was 0
                            const int m = ~b6 & 0x20202020;
                            v[u][q] = (b6 ^ 0x20202020) | (m << 1) | (m << 2);
                        }
                        continue;
                    }
                    v[0][q] =  ql0[q]       & 0x0F0F0F0F;
                    v[1][q] = (ql0[q] >> 4) & 0x0F0F0F0F;
                    v[2][q] =  ql1[q]       & 0x0F0F0F0F;
                    v[3][q] = (ql1[q] >> 4) & 0x0F0F0F0F;
                    if constexpr (type == GGML_TYPE_Q5_K) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            v[u][q] |= ((qh[q] >> (sb + u)) & 0x01010101) << 4;
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    *((int2 *) (xs + r*XS + u*8 + 2*t4)) = make_int2(v[u][0], v[u][1]);
                }
                float sc;
                float mn;
                if constexpr (type == GGML_TYPE_Q8_0) {
                    sc = __half2float(__ushort_as_half((unsigned short) phdr[p]));
                    mn = 0.0f;
                } else if constexpr (type == GGML_TYPE_Q6_K) {
                    // the 2 scales of sub-block t4 and d
                    const float d = __half2float(__ushort_as_half((unsigned short) (phdr[p] >> 16)));
                    sc = d*(int8_t) (phdr[p] & 0xFF);
                    mn = d*(int8_t) ((phdr[p] >> 8) & 0xFF);
                } else {
                    // the 4 threads of a row are a quad: quad_perm broadcasts of the header ints, thread t4 does sub-block t4
                    gcn_kq_scale_k4(__builtin_amdgcn_mov_dpp(phdr[p], 0x00, 0xF, 0xF, false), __builtin_amdgcn_mov_dpp(phdr[p], 0x55, 0xF, 0xF, false),
                                    __builtin_amdgcn_mov_dpp(phdr[p], 0xAA, 0xF, 0xF, false), __builtin_amdgcn_mov_dpp(phdr[p], 0xFF, 0xF, 0xF, false),
                                    h, t4, sc, mn);
                }
                xsc[r*4 + t4] = sc;
                xmn[r*4 + t4] = mn;
            }
#pragma unroll
            for (int r = 0; r < NYR; ++r) {
                const int e = tid + NT*r;
                if (e < TJ*YS/YW) {
                    ((y_piece *) ys)[e] = py[r];
                }
            }
        }
        __syncthreads();
        if (ks + 1 < ks1) {
            prefetch(ks + 1);
        }

        if (!active) {
            continue;
        }

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            int   yv[NJ][8];
            float yd[NJ];
            float ysum[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int * yc = ys + col_of(j)*YS;
                const int4 a = *((const int4 *) (yc + 4 + s*8));
                const int4 b = *((const int4 *) (yc + 8 + s*8));
                yv[j][0] = a.x; yv[j][1] = a.y; yv[j][2] = a.z; yv[j][3] = a.w;
                yv[j][4] = b.x; yv[j][5] = b.y; yv[j][6] = b.z; yv[j][7] = b.w;
                if constexpr (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                    yd[j]   = ((const float *) yc)[s]; // D4 layout
                    ysum[j] = 0.0f;
                } else {
                    const half2 ds = *((const half2 *) (yc + s));
                    yd[j]   = __low2float(ds);
                    ysum[j] = __high2float(ds);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = tr + 16*i;
                const int4 xa = *((const int4 *) (xs + r*XS + s*8 + 0));
                const int4 xb = *((const int4 *) (xs + r*XS + s*8 + 4));
                const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                const float sc = xsc[r*4 + s];
                const float mn = xmn[r*4 + s];
                if constexpr (type == GGML_TYPE_Q8_0) {
                    int sumi[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        sumi[j] = 0;
                    }
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            sumi[j] = ggml_cuda_dp4a(xv[q], yv[j][q], sumi[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j] = fmaf((float) sumi[j]*sc, yd[j], acc[i][j]);
                    }
                    continue;
                }
                if constexpr (type == GGML_TYPE_Q6_K) {
                    int sumi_a[NJ];
                    int sumi_b[NJ];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        sumi_a[j] = 0;
                        sumi_b[j] = 0;
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            sumi_a[j] = ggml_cuda_dp4a(xv[q],     yv[j][q],     sumi_a[j]);
                            sumi_b[j] = ggml_cuda_dp4a(xv[q + 4], yv[j][q + 4], sumi_b[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j] = fmaf(fmaf((float) sumi_a[j], sc, (float) sumi_b[j]*mn), yd[j], acc[i][j]);
                    }
                    continue;
                }
                int sumi[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sumi[j] = 0;
                }
#pragma unroll
                for (int q = 0; q < 8; ++q) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        sumi[j] = ggml_cuda_dp4a(xv[q], yv[j][q], sumi[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    acc[i][j] = fmaf((float) sumi[j]*sc, yd[j], acc[i][j]);
                    acc[i][j] = fmaf(-mn, ysum[j], acc[i][j]);
                }
            }
        }
    }

    if constexpr (hc_pre) {
        // thread rows tr + 16*i: stream i/2, embedding column 32*blockIdx.x + tr + 16*(i % 2)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int col = col_of(j);
            if (col < ncols_tile) {
                const int64_t t = col_low + col;
#pragma unroll
                for (int eh = 0; eh < 2; ++eh) {
                    const int64_t e = 32*blockIdx.x + tr + 16*eh;
                    float sum = 0.0f;
#pragma unroll
                    for (int s = 0; s < GCN_KQ_HC; ++s) {
                        const float xv = hc.xn[e + s*hc.s_xn_s + t*hc.s_xn_t];
                        const float wv = 1.0f / (1.0f + expf(-acc[2*s + eh][j]));
                        sum += xv * wv;
                    }
                    dst[e + t*stride_dst] = hc.scale * sum;
                }
            }
        }
        return;
    }

#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int col = col_of(j);
        if (col < ncols_tile) {
            const int64_t dcol = has_ids ? ids_dst[col_low + col] : col_low + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[dcol*stride_dst + row0 + tr + 16*i] = acc[i][j];
            }
        }
    }
}

// dst = sum of the nsplit partial results in tmp (nsplit x ncols x nrows)
static __global__ void gcn_kq_split_reduce(const float * __restrict__ tmp, float * __restrict__ dst, const int nrows, const int ncols,
        const int nsplit, const int64_t stride_dst) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) nrows*ncols/4) {
        return;
    }
    const int64_t col = 4*i / nrows;
    const int64_t row = 4*i % nrows;
    float4 sum = ((const float4 *) tmp)[i];
    for (int z = 1; z < nsplit; ++z) {
        const float4 t = ((const float4 *) tmp)[z*((int64_t) nrows*ncols/4) + i];
        sum.x += t.x; sum.y += t.y; sum.z += t.z; sum.w += t.w;
    }
    *((float4 *) (dst + col*stride_dst + row)) = sum;
}

// GGML_CUDA_GCN_KQ_Q6K (default on, 0 = off): Q6_K with mul_mat_gcn_kq, dense and MUL_MAT_ID.
static bool ggml_cuda_gcn_kq_q6_K_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_Q6K");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// GGML_CUDA_GCN_KQ_Q8 (default on, 0 = off): dense Q8_0 with mul_mat_gcn_kq.
static bool ggml_cuda_gcn_kq_q8_0_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_Q8");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// dense launch shape: threads per block (512: 128 columns; 256: 64 columns, 2 blocks per CU, measured slower) and K splits.
// Few tiles split K until there are >= 4 blocks per CU, each split keeping >= 4 K steps; long K (>= 32 steps) also below 8
// blocks per CU. Measured on gfx906 (60 CUs), us: Q5_K 2048 x 512 x 4096 720 -> 567 (4 splits), 2048 x 2048 x 4096
// 1953 -> 1900 (2), 8192 x 512 x 2048 959 -> 974 (2, so not split); Q8_0 512 x 2048 x 2048 385 -> 346 (4).
// GGML_CUDA_GCN_KQ_NT / GGML_CUDA_GCN_KQ_SPLIT override them (tests, tuning).
static void ggml_cuda_gcn_kq_shape(const int64_t nrows, const int64_t ncols, const int64_t K, const int nsm, int & nt, int & nsplit) {
    static const int nt_env = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_NT");
        return e == nullptr ? 0 : atoi(e);
    }();
    static const int nsplit_env = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_SPLIT");
        return e == nullptr ? 0 : atoi(e);
    }();
    const int64_t nks = K/128;
    nt = nt_env == GCN_KQ_IDS_NT ? GCN_KQ_IDS_NT : GCN_KQ_NT;
    const int64_t ntiles = (nrows/GCN_KQ_TI)*((ncols + nt/4 - 1)/(nt/4));
    nsplit = 1;
    while (ntiles*nsplit < 4*nsm && nks/(2*nsplit) >= 4) {
        nsplit *= 2;
    }
    if (nsplit == 1 && ntiles < 8*nsm && nks >= 32) {
        nsplit = 2;
    }
    if (nsplit_env > 0) {
        nsplit = std::min<int64_t>(nsplit_env, nks);
    }
}

// GGML_CUDA_GCN_KQ (default on, 0 = off): 2D Q5_K / Q6_K / Q8_0 matmuls with >= 256 columns, rows a multiple of 128 and >= 512
// (MMQ with stream-k is faster for e.g. Qwen4 hc down, 256 x 8192 Q6_K: 748 vs 827 us at 2048 tokens), K a multiple of 256.
static bool ggml_cuda_gcn_kq_supported(const ggml_type type, const int cc, const int64_t nrows, const int64_t ncols, const int64_t K) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_GCN(cc) &&
        (type == GGML_TYPE_Q5_K || (type == GGML_TYPE_Q6_K && ggml_cuda_gcn_kq_q6_K_enabled()) || (type == GGML_TYPE_Q8_0 && ggml_cuda_gcn_kq_q8_0_enabled())) &&
        nrows % GCN_KQ_TI == 0 && nrows >= 4*GCN_KQ_TI && K % QK_K == 0 && ncols >= 256 && ncols <= INT_MAX/2 && K <= INT_MAX/2;
}

// GGML_CUDA_GCN_KQ_IDS (0 = off, n = from n tokens per expert on average): MUL_MAT_ID for Q4_K / Q5_K experts with rows
// a multiple of 128 and K a multiple of 256. By default from 48 (Q4_K) / 32 (Q5_K) tokens per expert, measured on gfx906 with
// 256 experts, 8 used (512 x 2048 and 2048 x 512): Q4_K 1024 tokens 1363 -> 1459 us, 1536 1903 -> 1689 us, 2048
// 2563 -> 2304 us; Q5_K 512 965 -> 1382 us, 1024 1838 -> 1615 us, 2048 3608 -> 2555 us.
static bool ggml_cuda_gcn_kq_ids_supported(const ggml_type type, const int cc, const int64_t nrows, const int64_t K, const int64_t ncols_per_expert) {
    static const int min_cols_env = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_IDS");
        return e == nullptr ? -1 : atoi(e);
    }();
    const int min_cols = min_cols_env >= 0 ? min_cols_env : (type == GGML_TYPE_Q4_K ? 48 : 32);
    return min_cols > 0 && ncols_per_expert >= min_cols && GGML_CUDA_CC_IS_GCN(cc) &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || (type == GGML_TYPE_Q6_K && ggml_cuda_gcn_kq_q6_K_enabled())) && nrows % GCN_KQ_TI == 0 && K % QK_K == 0 && K <= INT_MAX/2;
}

template <ggml_type type>
static void ggml_cuda_gcn_kq_launch(const char * x, const block_q8_1_mmq * y, float * dst, const int64_t nrows, const int64_t ncols,
        const int64_t K, const int64_t stride_x, const int64_t stride_dst, const int64_t stride_split, const int nt, const int nsplit,
        cudaStream_t stream) {
    const dim3 grid(nrows/GCN_KQ_TI, (ncols + nt/4 - 1)/(nt/4), nsplit);
    if (nt == GCN_KQ_NT) {
        mul_mat_gcn_kq<type, GCN_KQ_NT, false><<<grid, GCN_KQ_NT, 0, stream>>>(
            x, y, dst, nullptr, nullptr, stride_x, 0, (int) ncols, (int) ncols, (int) K, stride_dst, stride_split, gcn_kq_hc_args{});
    } else {
        mul_mat_gcn_kq<type, GCN_KQ_IDS_NT, false><<<grid, GCN_KQ_IDS_NT, 0, stream>>>(
            x, y, dst, nullptr, nullptr, stride_x, 0, (int) ncols, (int) ncols, (int) K, stride_dst, stride_split, gcn_kq_hc_args{});
    }
}

// y: block_q8_1_mmq indexed by (k/128)*ncols + col, as quantize_mmq_q8_1_cuda writes it for one matrix
static void ggml_cuda_gcn_kq(ggml_cuda_pool & pool, const ggml_type type, const char * x, const block_q8_1_mmq * y, float * dst,
        const int64_t nrows, const int64_t ncols, const int64_t K, const int64_t stride_x, const int64_t stride_dst,
        cudaStream_t stream) {
    int nt;
    int nsplit;
    ggml_cuda_gcn_kq_shape(nrows, ncols, K, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm, nt, nsplit);

    ggml_cuda_pool_alloc<float> tmp(pool);
    float * dst_k = dst;
    int64_t stride_dst_k = stride_dst;
    if (nsplit > 1) {
        dst_k = tmp.alloc(nsplit*nrows*ncols);
        stride_dst_k = nrows;
    }
    const int64_t stride_split = nsplit > 1 ? nrows*ncols : 0;
    switch (type) {
        case GGML_TYPE_Q5_K:
            ggml_cuda_gcn_kq_launch<GGML_TYPE_Q5_K>(x, y, dst_k, nrows, ncols, K, stride_x, stride_dst_k, stride_split, nt, nsplit, stream);
            break;
        case GGML_TYPE_Q6_K:
            ggml_cuda_gcn_kq_launch<GGML_TYPE_Q6_K>(x, y, dst_k, nrows, ncols, K, stride_x, stride_dst_k, stride_split, nt, nsplit, stream);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_gcn_kq_launch<GGML_TYPE_Q8_0>(x, y, dst_k, nrows, ncols, K, stride_x, stride_dst_k, stride_split, nt, nsplit, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    if (nsplit > 1) {
        const int64_t n4 = nrows*ncols/4;
        gcn_kq_split_reduce<<<(n4 + 255)/256, 256, 0, stream>>>(dst_k, dst, (int) nrows, (int) ncols, nsplit, stride_dst);
    }
}

// y: the compact block_q8_1_mmq of MUL_MAT_ID with ncols_y columns, tile_spec / ids_dst from ggml_cuda_launch_mm_ids_helper
// with a tile width of GCN_KQ_IDS_TJ
static void ggml_cuda_gcn_kq_ids(const ggml_type type, const char * x, const block_q8_1_mmq * y, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec, float * dst, const int64_t nrows, const int64_t ncols_y, const int64_t K,
        const int64_t ntiles, const int64_t stride_x, const int64_t stride_expert, const int64_t stride_dst, cudaStream_t stream) {
    GGML_ASSERT(ntiles <= 65535);
    const dim3 grid(nrows/GCN_KQ_TI, ntiles, 1);
    switch (type) {
        case GGML_TYPE_Q4_K:
            mul_mat_gcn_kq<GGML_TYPE_Q4_K, GCN_KQ_IDS_NT, true><<<grid, GCN_KQ_IDS_NT, 0, stream>>>(
                x, y, dst, ids_dst, tile_spec, stride_x, stride_expert, (int) ncols_y, 0, (int) K, stride_dst, 0, gcn_kq_hc_args{});
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_gcn_kq<GGML_TYPE_Q5_K, GCN_KQ_IDS_NT, true><<<grid, GCN_KQ_IDS_NT, 0, stream>>>(
                x, y, dst, ids_dst, tile_spec, stride_x, stride_expert, (int) ncols_y, 0, (int) K, stride_dst, 0, gcn_kq_hc_args{});
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_gcn_kq<GGML_TYPE_Q6_K, GCN_KQ_IDS_NT, true><<<grid, GCN_KQ_IDS_NT, 0, stream>>>(
                x, y, dst, ids_dst, tile_spec, stride_x, stride_expert, (int) ncols_y, 0, (int) K, stride_dst, 0, gcn_kq_hc_args{});
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_GCN_KQ_HC_PRE (default on, 0 = off): qwen4exp prefill hc up projection fused with dsv4_hc_pre, see gcn_kq_hc_args
static bool ggml_cuda_gcn_kq_hc_pre_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GCN_KQ_HC_PRE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// x: GCN_KQ_HC*n_embd rows of K values, y: ncols columns (block_q8_1_mmq indexed by (k/128)*ncols + col), dst: n_embd x ncols
static void ggml_cuda_gcn_kq_hc_pre(const ggml_type type, const char * x, const block_q8_1_mmq * y, float * dst,
        const int64_t n_embd, const int64_t ncols, const int64_t K, const int64_t stride_x, const int64_t stride_dst,
        const gcn_kq_hc_args & hc, cudaStream_t stream) {
    GGML_ASSERT(n_embd % 32 == 0 && hc.n_embd == n_embd);
    const dim3 grid(n_embd/32, (ncols + GCN_KQ_NT/4 - 1)/(GCN_KQ_NT/4), 1);
    switch (type) {
        case GGML_TYPE_Q5_K:
            mul_mat_gcn_kq<GGML_TYPE_Q5_K, GCN_KQ_NT, false, true><<<grid, GCN_KQ_NT, 0, stream>>>(
                x, y, dst, nullptr, nullptr, stride_x, 0, (int) ncols, (int) ncols, (int) K, stride_dst, 0, hc);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_gcn_kq<GGML_TYPE_Q6_K, GCN_KQ_NT, false, true><<<grid, GCN_KQ_NT, 0, stream>>>(
                x, y, dst, nullptr, nullptr, stride_x, 0, (int) ncols, (int) ncols, (int) K, stride_dst, 0, hc);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_gcn_kq<GGML_TYPE_Q8_0, GCN_KQ_NT, false, true><<<grid, GCN_KQ_NT, 0, stream>>>(
                x, y, dst, nullptr, nullptr, stride_x, 0, (int) ncols, (int) ncols, (int) K, stride_dst, 0, hc);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#endif // defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_GCN_KQ)
