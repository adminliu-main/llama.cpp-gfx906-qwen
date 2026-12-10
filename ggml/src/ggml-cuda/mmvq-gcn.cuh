#pragma once

// matrix x vector building blocks shared by mmvq.cu and fused kernels elsewhere (topk-moe.cu)

#include "common.cuh"
#include "unary.cuh"

// dst is contiguous and its rows are whole q8_1 blocks: the last of the QK8_1/rows_per_block blocks that write the 32
// values of a q8_1 block quantizes them, the same way as quantize_q8_1. dst points at the first row of the block, i0 is
// its index in dst. Called by a whole warp (the first one of the block in mul_mat_vec_q).
template <int rows_per_block>
static __device__ __forceinline__ void mmvq_store_q8_1(
        const ggml_cuda_mm_fusion_args_device & fusion, const float * dst, const uint32_t i0) {
    static_assert(QK8_1 % rows_per_block == 0, "a block's rows must not cross q8_1 blocks");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int      lane = threadIdx.x % warp_size;
    const uint32_t ib = i0 / QK8_1;
    __threadfence();
    int last = 0;
    if (lane == 0) {
        last = atomicAdd(fusion.q8_1_counters + ib, 1u) == QK8_1/rows_per_block - 1;
    }
    last = ggml_cuda_shfl(last, 0, warp_size);
    if (last) {
        __threadfence();
        // written by other blocks: volatile loads bypass the non-coherent L1
        const volatile float * xb = (const volatile float *) (dst - i0 % QK8_1);
        const float xi = xb[lane % QK8_1];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int  sum = warp_reduce_sum<QK8_1, true>((int) q);
        block_q8_1 * yq = (block_q8_1 *) fusion.dst_q8_1 + ib;
        if (lane < QK8_1) {
            yq->qs[lane] = q;
        }
        if (lane == 0) {
            yq->ds = make_half2(d, d * sum);
            fusion.q8_1_counters[ib] = 0;
        }
    }
}

#if defined(GGML_USE_HIP)
// GCN (gfx906): Q4_K/Q5_K/Q6_K x q8_1 (Q8_0 for the fusions) for a single column, one wave per block. Eight lanes share a 256 value block and each
// lane takes 32 values of it, loading 16 bytes of quants with one load instead of the 4 byte loads of mul_mat_vec_q.
// The q8_1 values a lane needs only depend on its position in the row, so they are loaded once per pass over K and
// reused for all rows of the block. Short rows (2 or 4 blocks) put rows_per_pass rows side by side in the wave.
// The kernel is latency bound: few registers (more waves per SIMD) matter more than anything else.
template <ggml_type type> struct mmvq_gcn;

// Lane c: values 64*(c/2) + [0, 32) (low nibbles, sub-block 2*(c/2)) and + [32, 64) (high nibbles), half c%2 of each.
template <> struct mmvq_gcn<GGML_TYPE_Q4_K> {
    using block = block_q4_K;
    struct ylane { int4 a, b; float da, db, sa, sb; };
    struct xlane { int4 hdr, q; };

    static __device__ __forceinline__ ylane load_y(const block_q8_1 * y, const int c) {
        const block_q8_1 * ya = y + 2*(c >> 1);
        ylane r;
        r.a  = ((const int4 *) ya[0].qs)[c & 1];
        r.b  = ((const int4 *) ya[1].qs)[c & 1];
        r.da = __low2float(ya[0].ds);
        r.db = __low2float(ya[1].ds);
#ifdef GGML_CUDA_MMVQ_GCN_EXACT_MIN
        // exact sums of the 16 values for the min term, as vec_dot_q4_K_q8_1 does per q8_1 block
        r.sa = r.da*ggml_cuda_dp4a(0x01010101, r.a.w, ggml_cuda_dp4a(0x01010101, r.a.z,
                    ggml_cuda_dp4a(0x01010101, r.a.y, ggml_cuda_dp4a(0x01010101, r.a.x, 0))));
        r.sb = r.db*ggml_cuda_dp4a(0x01010101, r.b.w, ggml_cuda_dp4a(0x01010101, r.b.z,
                    ggml_cuda_dp4a(0x01010101, r.b.y, ggml_cuda_dp4a(0x01010101, r.b.x, 0))));
#else
        // the min term of the whole 32 value sub-block (d*sum of the q8_1 block, as MMQ uses it) on the even lane of
        // the pair that shares it: 8 dp4a less per column
        r.sa = (c & 1) ? 0.0f : __high2float(ya[0].ds);
        r.sb = (c & 1) ? 0.0f : __high2float(ya[1].ds);
#endif // GGML_CUDA_MMVQ_GCN_EXACT_MIN
        return r;
    }
    static __device__ __forceinline__ xlane load_x(const block * bx, const int c) {
        return { *(const int4 *) bx, ((const int4 *) bx->qs)[c] };
    }
    static __device__ __forceinline__ float dot(const xlane & x, const ylane & y, const int c) {
        // the scales and mins of sub-blocks 2*(c/2) and 2*(c/2) + 1, see get_scale_min_k4
        float sc[2], mn[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int idx = 2*(c >> 1) + t;
            const int sh  = 8*(idx & 3);
            const uint32_t a = ((uint32_t) x.hdr.y >> sh) & 0xFF;
            const uint32_t m = ((uint32_t) x.hdr.z >> sh) & 0xFF;
            const uint32_t w = ((uint32_t) x.hdr.w >> sh) & 0xFF;
            sc[t] = idx < 4 ? a & 63 : (w & 0xF) | ((a >> 6) << 4);
            mn[t] = idx < 4 ? m & 63 : (w >> 4)  | ((m >> 6) << 4);
        }
        int lo = 0, hi = 0;
        lo = ggml_cuda_dp4a(x.q.x & 0x0F0F0F0F, y.a.x, lo); hi = ggml_cuda_dp4a((x.q.x >> 4) & 0x0F0F0F0F, y.b.x, hi);
        lo = ggml_cuda_dp4a(x.q.y & 0x0F0F0F0F, y.a.y, lo); hi = ggml_cuda_dp4a((x.q.y >> 4) & 0x0F0F0F0F, y.b.y, hi);
        lo = ggml_cuda_dp4a(x.q.z & 0x0F0F0F0F, y.a.z, lo); hi = ggml_cuda_dp4a((x.q.z >> 4) & 0x0F0F0F0F, y.b.z, hi);
        lo = ggml_cuda_dp4a(x.q.w & 0x0F0F0F0F, y.a.w, lo); hi = ggml_cuda_dp4a((x.q.w >> 4) & 0x0F0F0F0F, y.b.w, hi);
        const float2 dm = __half22float2(*(const half2 *) &x.hdr.x);
        return dm.x*(sc[0]*y.da*lo + sc[1]*y.db*hi) - dm.y*(mn[0]*y.sa + mn[1]*y.sb);
    }
};

// As q4_K (176 byte blocks, the same header), plus the fifth bits: qh bytes 16*(c%2) + [0, 16), bit 2*(c/2) for the low
// nibbles and 2*(c/2) + 1 for the high ones.
template <> struct mmvq_gcn<GGML_TYPE_Q5_K> {
    using block = block_q5_K;
    using ylane = mmvq_gcn<GGML_TYPE_Q4_K>::ylane;
    struct xlane { int4 hdr, q, h; };

    static __device__ __forceinline__ ylane load_y(const block_q8_1 * y, const int c) {
        return mmvq_gcn<GGML_TYPE_Q4_K>::load_y(y, c);
    }
    static __device__ __forceinline__ xlane load_x(const block * bx, const int c) {
        return { *(const int4 *) bx, ((const int4 *) bx->qs)[c], ((const int4 *) bx->qh)[c & 1] };
    }
    static __device__ __forceinline__ float dot(const xlane & x, const ylane & y, const int c) {
        float sc[2], mn[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int idx = 2*(c >> 1) + t;
            const int sh  = 8*(idx & 3);
            const uint32_t a = ((uint32_t) x.hdr.y >> sh) & 0xFF;
            const uint32_t m = ((uint32_t) x.hdr.z >> sh) & 0xFF;
            const uint32_t w = ((uint32_t) x.hdr.w >> sh) & 0xFF;
            sc[t] = idx < 4 ? a & 63 : (w & 0xF) | ((a >> 6) << 4);
            mn[t] = idx < 4 ? m & 63 : (w >> 4)  | ((m >> 6) << 4);
        }
        const int sl = 2*(c >> 1);
        int lo = 0, hi = 0;
#define MMVQ_GCN_Q5_K_WORD(w)                                                                                         \
        lo = ggml_cuda_dp4a((x.q.w & 0x0F0F0F0F)        | (((x.h.w >> sl)       & 0x01010101) << 4), y.a.w, lo);      \
        hi = ggml_cuda_dp4a(((x.q.w >> 4) & 0x0F0F0F0F) | (((x.h.w >> (sl + 1)) & 0x01010101) << 4), y.b.w, hi);
        MMVQ_GCN_Q5_K_WORD(x) MMVQ_GCN_Q5_K_WORD(y) MMVQ_GCN_Q5_K_WORD(z) MMVQ_GCN_Q5_K_WORD(w)
#undef MMVQ_GCN_Q5_K_WORD
        const float2 dm = __half22float2(*(const half2 *) &x.hdr.x);
        return dm.x*(sc[0]*y.da*lo + sc[1]*y.db*hi) - dm.y*(mn[0]*y.sa + mn[1]*y.sb);
    }
};

// Lane c, n = c/4, k = c%4: ql bytes 64*n + 16*k + [0, 16). Their low nibbles are values 128*n + 16*k + [0, 16) (scale
// 8*n + k), the high nibbles 128*n + 64 + 16*k + [0, 16) (scale 8*n + k + 4); the upper 2 bits are in qh bytes
// 32*n + 16*(k%2) + [0, 16) at bit 2*(k/2), resp. 4 + 2*(k/2). Blocks are 210 bytes, so the loads are only 2 byte
// aligned: fine for GCN global loads.
template <> struct mmvq_gcn<GGML_TYPE_Q6_K> {
    using block = block_q6_K;
    struct ylane { int4 a, b; float da, db; int sa, sb; };
    struct xlane { int4 ql, qh; int2 sc; half d; };

    static __device__ __forceinline__ ylane load_y(const block_q8_1 * y, const int c) {
        const block_q8_1 * ya = y + 4*(c >> 2) + ((c & 3) >> 1);
        ylane r;
        r.a  = ((const int4 *) ya[0].qs)[c & 1];
        r.b  = ((const int4 *) ya[2].qs)[c & 1];
        r.da = __low2float(ya[0].ds);
        r.db = __low2float(ya[2].ds);
        // the quants are stored + 32
        r.sa = 32*ggml_cuda_dp4a(0x01010101, r.a.w, ggml_cuda_dp4a(0x01010101, r.a.z,
                   ggml_cuda_dp4a(0x01010101, r.a.y, ggml_cuda_dp4a(0x01010101, r.a.x, 0))));
        r.sb = 32*ggml_cuda_dp4a(0x01010101, r.b.w, ggml_cuda_dp4a(0x01010101, r.b.z,
                   ggml_cuda_dp4a(0x01010101, r.b.y, ggml_cuda_dp4a(0x01010101, r.b.x, 0))));
        return r;
    }
    static __device__ __forceinline__ xlane load_x(const block * bx, const int c) {
        const int n = c >> 2, k = c & 3;
        return { *(const int4 *) (bx->ql + 64*n + 16*k), *(const int4 *) (bx->qh + 32*n + 16*(k & 1)),
                 *(const int2 *) (bx->scales + 8*n), bx->d };
    }
    static __device__ __forceinline__ float dot(const xlane & x, const ylane & y, const int c) {
        const int k  = c & 3;
        const int sl = 2*(k >> 1);
        const int sh = 4 + sl;
        int lo = 0, hi = 0;
#define MMVQ_GCN_Q6_K_WORD(w)                                                                                         \
        lo = ggml_cuda_dp4a((x.ql.w & 0x0F0F0F0F)        | (((x.qh.w >> sl) & 0x03030303) << 4), y.a.w, lo);          \
        hi = ggml_cuda_dp4a(((x.ql.w >> 4) & 0x0F0F0F0F) | (((x.qh.w >> sh) & 0x03030303) << 4), y.b.w, hi);
        MMVQ_GCN_Q6_K_WORD(x) MMVQ_GCN_Q6_K_WORD(y) MMVQ_GCN_Q6_K_WORD(z) MMVQ_GCN_Q6_K_WORD(w)
#undef MMVQ_GCN_Q6_K_WORD
        const int sc_lo = (int8_t) ((uint32_t) x.sc.x >> (8*k));
        const int sc_hi = (int8_t) ((uint32_t) x.sc.y >> (8*k));
        return __half2float(x.d)*(sc_lo*y.da*(lo - y.sa) + sc_hi*y.db*(hi - y.sb));
    }
};

// Eight q8_0 blocks as one 256 value block; lane c takes q8_0 block c, which lines up with q8_1 block c of y.
struct block_q8_0x8 {
    block_q8_0 b[QK_K/QK8_0];
};
static_assert(sizeof(block_q8_0x8) == (QK_K/QK8_0)*sizeof(block_q8_0), "wrong q8_0x8 block size/padding");

template <> struct mmvq_gcn<GGML_TYPE_Q8_0> {
    using block = block_q8_0x8;
    struct ylane { int4 a, b; float d; };
    struct xlane { int4 a, b; half d; };

    static __device__ __forceinline__ ylane load_y(const block_q8_1 * y, const int c) {
        const block_q8_1 * ya = y + c;
        return { ((const int4 *) ya->qs)[0], ((const int4 *) ya->qs)[1], __low2float(ya->ds) };
    }
    // 34 byte blocks: the quants are only 2 byte aligned, fine for GCN global loads (as for q6_K)
    static __device__ __forceinline__ xlane load_x(const block * bx, const int c) {
        const block_q8_0 * b = bx->b + c;
        return { *(const int4 *) b->qs, *(const int4 *) (b->qs + 16), b->d };
    }
    static __device__ __forceinline__ float dot(const xlane & x, const ylane & y, const int c) {
        GGML_UNUSED(c);
        int s = 0;
        s = ggml_cuda_dp4a(x.a.x, y.a.x, s); s = ggml_cuda_dp4a(x.a.y, y.a.y, s);
        s = ggml_cuda_dp4a(x.a.z, y.a.z, s); s = ggml_cuda_dp4a(x.a.w, y.a.w, s);
        s = ggml_cuda_dp4a(x.b.x, y.b.x, s); s = ggml_cuda_dp4a(x.b.y, y.b.y, s);
        s = ggml_cuda_dp4a(x.b.z, y.b.z, s); s = ggml_cuda_dp4a(x.b.w, y.b.w, s);
        return __half2float(x.d)*y.d*s;
    }
};

// nmat matrices with the same layout (up and gate) are loaded together for more loads in flight. With single_pass
// the row is exactly one pass wide (8 blocks per wave).
template <ggml_type type, int rows_per_pass, int npass, int nmat, bool single_pass>
static __device__ __forceinline__ void mmvq_gcn_rows(
        const typename mmvq_gcn<type>::block * const (&x)[nmat], const block_q8_1 * y, const int blocks_per_row,
        const uint32_t stride_row_x, const int row_first, const int row_last, float (&sum)[nmat][npass]) {
    using traits = mmvq_gcn<type>;
    constexpr int lanes_per_row   = 64 / rows_per_pass;
    constexpr int blocks_per_pass = lanes_per_row / 8;

    const int lane = threadIdx.x % 64;
    const int rr   = lane / lanes_per_row;
    const int b    = (lane % lanes_per_row) >> 3; // block within the pass
    const int c    = lane & 7;                    // part of the block

    // rows of the passes, the last block clamped to the last row (its results are not written)
    uint32_t row_off[npass];
#pragma unroll
    for (int p = 0; p < npass; ++p) {
        row_off[p] = min(row_first + p*rows_per_pass + rr, row_last) * stride_row_x;
    }

#pragma unroll
    for (int m = 0; m < nmat; ++m) {
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            sum[m][p] = 0.0f;
        }
    }

    const int npasses = single_pass ? 1 : (blocks_per_row + blocks_per_pass - 1) / blocks_per_pass;
    for (int ip = 0; ip < npasses; ++ip) {
        const int  kb    = ip*blocks_per_pass + b;
        const bool valid = single_pass || kb < blocks_per_row;
        const int  kbc   = valid ? kb : blocks_per_row - 1;

        const typename traits::ylane yl = traits::load_y(y + kbc*(QK_K/QK8_1), c);

        typename traits::xlane xl[nmat][npass];
#pragma unroll
        for (int p = 0; p < npass; ++p) {
#pragma unroll
            for (int m = 0; m < nmat; ++m) {
                xl[m][p] = traits::load_x(x[m] + (row_off[p] + kbc), c);
            }
        }
#pragma unroll
        for (int m = 0; m < nmat; ++m) {
#pragma unroll
            for (int p = 0; p < npass; ++p) {
                const float r = traits::dot(xl[m][p], yl, c);
                sum[m][p] += valid ? r : 0.0f;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < nmat; ++m) {
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            sum[m][p] = warp_reduce_sum<lanes_per_row>(sum[m][p]);
        }
    }
}

// As mmvq_gcn_rows (nmat 1) for ncols columns of y (stride_col_y blocks apart): the x quants are loaded once per pass
// and used for all columns.
template <ggml_type type, int rows_per_pass, int npass, int ncols, bool single_pass>
static __device__ __forceinline__ void mmvq_gcn_rows_nc(
        const typename mmvq_gcn<type>::block * x, const block_q8_1 * y, const uint32_t stride_col_y, const int blocks_per_row,
        const uint32_t stride_row_x, const int row_first, const int row_last, float (&sum)[ncols][npass]) {
    using traits = mmvq_gcn<type>;
    constexpr int lanes_per_row   = 64 / rows_per_pass;
    constexpr int blocks_per_pass = lanes_per_row / 8;

    const int lane = threadIdx.x % 64;
    const int rr   = lane / lanes_per_row;
    const int b    = (lane % lanes_per_row) >> 3;
    const int c    = lane & 7;

    uint32_t row_off[npass];
#pragma unroll
    for (int p = 0; p < npass; ++p) {
        row_off[p] = min(row_first + p*rows_per_pass + rr, row_last) * stride_row_x;
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            sum[j][p] = 0.0f;
        }
    }

    const int npasses = single_pass ? 1 : (blocks_per_row + blocks_per_pass - 1) / blocks_per_pass;
    for (int ip = 0; ip < npasses; ++ip) {
        const int  kb    = ip*blocks_per_pass + b;
        const bool valid = single_pass || kb < blocks_per_row;
        const int  kbc   = valid ? kb : blocks_per_row - 1;

        typename traits::xlane xl[npass];
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            xl[p] = traits::load_x(x + (row_off[p] + kbc), c);
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const typename traits::ylane yl = traits::load_y(y + j*stride_col_y + kbc*(QK_K/QK8_1), c);
#pragma unroll
            for (int p = 0; p < npass; ++p) {
                const float r = traits::dot(xl[p], yl, c);
                sum[j][p] += valid ? r : 0.0f;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            sum[j][p] = warp_reduce_sum<lanes_per_row>(sum[j][p]);
        }
    }
}

// As mmvq_gcn_rows (npass 1) for the y vectors ypos(l) of the nact <= ncols lowest set bits l of ymask (wave uniform):
// the x quants of nmat matrices are loaded once and used for all of them.
template <ggml_type type, int rows_per_pass, int nmat, int ncols, bool single_pass, typename ypos_t>
static __device__ __forceinline__ void mmvq_gcn_rows_ys(
        const typename mmvq_gcn<type>::block * const (&x)[nmat], const uint64_t ymask, const ypos_t & ypos, const int nact,
        const int blocks_per_row, const uint32_t stride_row_x, const int row_first, const int row_last,
        float (&sum)[ncols][nmat]) {
    using traits = mmvq_gcn<type>;
    constexpr int lanes_per_row   = 64 / rows_per_pass;
    constexpr int blocks_per_pass = lanes_per_row / 8;

    const int lane = threadIdx.x % 64;
    const int rr   = lane / lanes_per_row;
    const int b    = (lane % lanes_per_row) >> 3;
    const int c    = lane & 7;

    const uint32_t row_off = min(row_first + rr, row_last) * stride_row_x;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int m = 0; m < nmat; ++m) {
            sum[j][m] = 0.0f;
        }
    }

    const int npasses = single_pass ? 1 : (blocks_per_row + blocks_per_pass - 1) / blocks_per_pass;
    for (int ip = 0; ip < npasses; ++ip) {
        const int  kb    = ip*blocks_per_pass + b;
        const bool valid = single_pass || kb < blocks_per_row;
        const int  kbc   = valid ? kb : blocks_per_row - 1;

        typename traits::xlane xl[nmat];
#pragma unroll
        for (int m = 0; m < nmat; ++m) {
            xl[m] = traits::load_x(x[m] + (row_off + kbc), c);
        }
        uint64_t mask = ymask;
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if (j < nact) {
                const int l = __builtin_ctzll(mask);
                mask &= mask - 1;
                const typename traits::ylane yl = traits::load_y(ypos(l) + kbc*(QK_K/QK8_1), c);
#pragma unroll
                for (int m = 0; m < nmat; ++m) {
                    const float r = traits::dot(xl[m], yl, c);
                    sum[j][m] += valid ? r : 0.0f;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (j < nact) {
#pragma unroll
            for (int m = 0; m < nmat; ++m) {
                sum[j][m] = warp_reduce_sum<lanes_per_row>(sum[j][m]);
            }
        }
    }
}

// The gate/up/GLU of one wave's 2 rows (row0, row0 + 1) of a matrix exactly 8 256 value blocks wide (n_embd 2048), for
// kernels that run it next to other work (router_topk_moe_cuda): dst gets the GLU, dst_q8_1 (if not null) its q8_1
// copy (q8_1_counters as in mmvq_store_q8_1). Called by a whole wave.
template <ggml_type type>
static __device__ __forceinline__ void mmvq_gcn_glu_2rows(
        const void * up, const void * gate, const block_q8_1 * y, const uint32_t stride_row, const int row0, const int nrows,
        const ggml_glu_op glu_op, const float glu_limit, float * dst, void * dst_q8_1, unsigned int * q8_1_counters) {
    using block = typename mmvq_gcn<type>::block;
    const block * xs[2] = { (const block *) up, (const block *) gate };
    float sum[2][2];
    mmvq_gcn_rows<type, 1, 2, 2, true>(xs, y, 8, stride_row, row0, nrows - 1, sum);
    const int lane = threadIdx.x % 64;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (lane == p && row0 + p < nrows) {
            const float g = sum[1][p];
            float result = sum[0][p];
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(g);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(g);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    result = ggml_cuda_op_swiglu_oai_single(g, result);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    result = ggml_cuda_op_swiglu_clamp_single(g, result, glu_limit);
                    break;
                default:
                    result = result * g;
                    break;
            }
            dst[row0 + p] = result;
        }
    }
    if (dst_q8_1 != nullptr) {
        ggml_cuda_mm_fusion_args_device f{};
        f.dst_q8_1      = dst_q8_1;
        f.q8_1_counters = q8_1_counters;
        mmvq_store_q8_1<2>(f, dst + row0, row0);
    }
}
#endif // defined(GGML_USE_HIP)
