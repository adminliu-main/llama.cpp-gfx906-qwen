#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// TOP_K -> TOP_K_MASK of one row (decode): one block selects the top k scores with a radix select in shared memory and
// writes the mask, instead of the multi-pass top_k (init, 4 x histogram + select, gather) and the mask kernel. The
// top_k indices themselves are not written (their only reader is the mask). Ties at the threshold take the first
// cells found, top_k makes no promise either.
#define TOP_K_MASK_FUSED_MAX_N 8192
#define TOP_K_MASK_FUSED_BLOCK 1024

static __device__ __forceinline__ uint32_t top_k_mask_key(const float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename T>
static __global__ void __launch_bounds__(TOP_K_MASK_FUSED_BLOCK, 1)
top_k_mask_fused_kernel(const float * __restrict__ score, const int n, const int k, const T * __restrict__ mask,
                        const int32_t * __restrict__ blocks, const int64_t sb0, const int64_t sb1, const int n_blk,
                        const int n_pick, const int32_t * __restrict__ extra, const int64_t se0, const int n_extra,
                        T * __restrict__ dst, const int n_kv, const bool vec) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ uint32_t s_key[TOP_K_MASK_FUSED_MAX_N];
    __shared__ int      s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_kleft;
    __shared__ int      s_eq;

    const int tid = threadIdx.x;

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int i = tid; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst)[i] = fill4;
        }
    } else {
        for (int i = tid; i < n_kv; i += blockDim.x) {
            dst[i] = ninf;
        }
    }

    for (int i = tid; i < n; i += blockDim.x) {
        s_key[i] = top_k_mask_key(score[i]);
    }

    // select key > thr, and need_eq of the cells with key == thr
    const bool all = k >= n;
    uint32_t thr     = 0;
    int      need_eq = 0;
    if (!all) {
        uint32_t prefix = 0;
        uint32_t pmask  = 0;
        int      kleft  = k;
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8*pass;
            if (tid < 256) {
                s_hist[tid] = 0;
            }
            __syncthreads();
            for (int i = tid; i < n; i += blockDim.x) {
                const uint32_t key = s_key[i];
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & 0xFF], 1);
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                // the bins from the top, 256/warp_size per lane: the bin where the count from the top reaches kleft
                constexpr int per_lane = 256/warp_size;
                int cnt[per_lane];
                int sum = 0;
#pragma unroll
                for (int j = 0; j < per_lane; ++j) {
                    cnt[j] = s_hist[255 - (per_lane*tid + j)];
                    sum += cnt[j];
                }
                int incl = sum;
#pragma unroll
                for (int off = 1; off < warp_size; off <<= 1) {
                    const int v = __shfl_up(incl, off, warp_size);
                    if (tid >= off) {
                        incl += v;
                    }
                }
                int before = incl - sum;
#pragma unroll
                for (int j = 0; j < per_lane; ++j) {
                    if (before < kleft && kleft <= before + cnt[j]) {
                        s_prefix = prefix | ((uint32_t) (255 - (per_lane*tid + j)) << shift);
                        s_kleft  = kleft - before;
                    }
                    before += cnt[j];
                }
            }
            __syncthreads();
            prefix = s_prefix;
            kleft  = s_kleft;
            pmask |= 0xFFu << shift;
        }
        thr     = prefix;
        need_eq = kleft;
    }
    if (tid == 0) {
        s_eq = 0;
    }
    __syncthreads();

    for (int p = tid; p < n; p += blockDim.x) {
        const uint32_t key = s_key[p];
        const bool sel = all || key > thr || (key == thr && atomicAdd(&s_eq, 1) < need_eq);
        if (!sel || p >= n_pick || !(score[p] > -INFINITY)) {
            continue;
        }
        for (int kk = 0; kk < n_blk; ++kk) {
            const int32_t c = blocks[kk*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst[c] = mask[c];
            }
        }
    }
    for (int j = tid; j < n_extra; j += blockDim.x) {
        const int32_t c = extra[j*se0];
        if (c >= 0 && c < n_kv) {
            dst[c] = mask[c];
        }
    }
}

// TOP_K -> TOP_K_MASK of many rows (prefill QSA: a row of pool scores per token): one block of 256 threads per row, the
// radix select of the decode kernel above with the row's keys in dynamic shared memory, instead of top_k (bitonic sort
// of every row, ~870 us for 2048 x 600 pools) and the mask kernel. Ties at the threshold take the lowest pools (a block
// scan in pool order), so the result does not depend on thread timing. GGML_CUDA_TOP_K_MASK_ROWS=0: off.
#define TOP_K_MASK_ROWS_BLOCK 256

// inclusive block prefix sum of v, total of the block in total
static __device__ __forceinline__ int top_k_mask_rows_scan(int v, int * wsum, int & total) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nw = TOP_K_MASK_ROWS_BLOCK/warp_size;
    const int lane = threadIdx.x % warp_size;
    const int w    = threadIdx.x / warp_size;
#pragma unroll
    for (int o = 1; o < warp_size; o <<= 1) {
        const int t = __shfl_up(v, o, warp_size);
        if (lane >= o) {
            v += t;
        }
    }
    if (lane == warp_size - 1) {
        wsum[w] = v;
    }
    __syncthreads();
    int off = 0;
    total = 0;
#pragma unroll
    for (int i = 0; i < nw; ++i) {
        off   += i < w ? wsum[i] : 0;
        total += wsum[i];
    }
    __syncthreads();
    return v + off;
}

template <typename T>
static __global__ void __launch_bounds__(TOP_K_MASK_ROWS_BLOCK)
top_k_mask_rows_kernel(const float * __restrict__ score, const int64_t ss1, const int n, const int k,
                       const T * __restrict__ mask, const int64_t sm1, const int m1,
                       const int32_t * __restrict__ blocks, const int64_t sb0, const int64_t sb1, const int n_blk,
                       const int n_pick, const int32_t * __restrict__ extra, const int64_t se0, const int64_t se1,
                       const int n_extra, T * __restrict__ dst, const int64_t sd1, const int n_kv, const bool vec) {
    extern __shared__ uint32_t s_rkey[];
    __shared__ int      s_hist[256];
    __shared__ int      s_wsum[TOP_K_MASK_ROWS_BLOCK/32];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_kleft;
    __shared__ int      s_cnt;

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    score += row*ss1;
    mask  += (row % m1)*sm1;
    dst   += row*sd1;
    extra += row*se1;

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int i = tid; i < n_kv/nv; i += TOP_K_MASK_ROWS_BLOCK) {
            ((int4 *) dst)[i] = fill4;
        }
    } else {
        for (int i = tid; i < n_kv; i += TOP_K_MASK_ROWS_BLOCK) {
            dst[i] = ninf;
        }
    }

    for (int i = tid; i < n; i += TOP_K_MASK_ROWS_BLOCK) {
        s_rkey[i] = top_k_mask_key(score[i]);
    }

    // select key > thr, and the first need_eq of the n_eq_all cells with key == thr
    const bool all = k >= n;
    uint32_t thr      = 0;
    int      need_eq  = 0;
    int      n_eq_all = 0;
    if (!all) {
        uint32_t prefix = 0;
        uint32_t pmask  = 0;
        int      kleft  = k;
#pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < n; i += TOP_K_MASK_ROWS_BLOCK) {
                const uint32_t key = s_rkey[i];
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & 0xFF], 1);
                }
            }
            __syncthreads();
            // thread t has bin 255 - t: the bin where the count from the top reaches kleft
            const int cnt = s_hist[255 - tid];
            int total;
            const int incl = top_k_mask_rows_scan(cnt, s_wsum, total);
            if (incl - cnt < kleft && kleft <= incl) {
                s_prefix = prefix | ((uint32_t) (255 - tid) << shift);
                s_kleft  = kleft - (incl - cnt);
                s_cnt    = cnt;
            }
            __syncthreads();
            prefix = s_prefix;
            kleft  = s_kleft;
            pmask |= 0xFFu << shift;
        }
        thr      = prefix;
        need_eq  = kleft;
        n_eq_all = s_cnt;
    }
    __syncthreads(); // the fill before the kept cells

    const bool scan_eq = !all && need_eq < n_eq_all;
    int n_eq = 0;
#pragma unroll 1
    for (int p0 = 0; p0 < n; p0 += TOP_K_MASK_ROWS_BLOCK) {
        const int p = p0 + tid;
        const uint32_t key = p < n ? s_rkey[p] : 0;
        bool sel = p < n && (all || key >= thr);
        if (scan_eq) {
            const bool eq = p < n && key == thr;
            int total;
            const int incl = top_k_mask_rows_scan(eq ? 1 : 0, s_wsum, total);
            if (eq && n_eq + incl > need_eq) {
                sel = false;
            }
            n_eq += total;
        }
        if (!sel || p >= n_pick || !(score[p] > -INFINITY)) {
            continue;
        }
        for (int kk = 0; kk < n_blk; ++kk) {
            const int32_t c = blocks[kk*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst[c] = mask[c];
            }
        }
    }
    for (int j = tid; j < n_extra; j += TOP_K_MASK_ROWS_BLOCK) {
        const int32_t c = extra[j*se0];
        if (c >= 0 && c < n_kv) {
            dst[c] = mask[c];
        }
    }
}

static int ggml_cuda_try_top_k_mask_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * top_k, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_MASK_ROWS");
        return e == nullptr || atoi(e) != 0;
    }();
    const ggml_tensor * score  = top_k->src[0];
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    const int64_t n     = score->ne[0];
    const int64_t nrows = score->ne[1];
    const int64_t n_kv  = mask->ne[0];
    const size_t  ts    = ggml_type_size(dst->type);
    const int     device = ggml_cuda_get_device();
    if (!enabled || score->type != GGML_TYPE_F32 || score->nb[0] != sizeof(float) || score->ne[2] != 1 || score->ne[3] != 1 ||
        nrows < 2 || nrows > INT_MAX || n*sizeof(uint32_t) + 2048 > ggml_cuda_info().devices[device].smpb ||
        top_k->ne[0] > n || top_k->ne[1] != nrows ||
        (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) || mask->type != dst->type ||
        dst->ne[0] != n_kv || dst->ne[1] != nrows || dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != ts ||
        mask->nb[0] != ts || (mask->ne[1] != 1 && mask->ne[1] != nrows) || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        blocks == nullptr || blocks->type != GGML_TYPE_I32 || blocks->ne[1] > n || blocks->ne[2] != 1 || blocks->ne[3] != 1 ||
        (extra != nullptr && (extra->type != GGML_TYPE_I32 || (extra->ne[1] != 1 && extra->ne[1] != nrows) ||
                              extra->ne[2] != 1 || extra->ne[3] != 1))) {
        return 0;
    }
    const bool vec = (n_kv*ts) % sizeof(int4) == 0 && dst->nb[1] % sizeof(int4) == 0 && (uintptr_t) dst->data % sizeof(int4) == 0;
    const size_t si = sizeof(int32_t);
    const int    k  = (int) top_k->ne[0];
    const int32_t * ed = extra ? (const int32_t *) extra->data : nullptr;
    const int64_t  se0 = extra ? extra->nb[0]/si : 0;
    const int64_t  se1 = extra && extra->ne[1] > 1 ? extra->nb[1]/si : 0;
    const int      n_extra = extra ? (int) extra->ne[0] : 0;
    const size_t   smem = n*sizeof(uint32_t);
    cudaStream_t stream = ctx.stream();
    if (dst->type == GGML_TYPE_F16) {
        top_k_mask_rows_kernel<half><<<(int) nrows, TOP_K_MASK_ROWS_BLOCK, smem, stream>>>(
                (const float *) score->data, score->nb[1]/sizeof(float), (int) n, k,
                (const half *) mask->data, mask->nb[1]/ts, (int) mask->ne[1],
                (const int32_t *) blocks->data, blocks->nb[0]/si, blocks->nb[1]/si, (int) blocks->ne[0], (int) blocks->ne[1],
                ed, se0, se1, n_extra, (half *) dst->data, dst->nb[1]/ts, (int) n_kv, vec);
    } else {
        top_k_mask_rows_kernel<float><<<(int) nrows, TOP_K_MASK_ROWS_BLOCK, smem, stream>>>(
                (const float *) score->data, score->nb[1]/sizeof(float), (int) n, k,
                (const float *) mask->data, mask->nb[1]/ts, (int) mask->ne[1],
                (const int32_t *) blocks->data, blocks->nb[0]/si, blocks->nb[1]/si, (int) blocks->ne[0], (int) blocks->ne[1],
                ed, se0, se1, n_extra, (float *) dst->data, dst->nb[1]/ts, (int) n_kv, vec);
    }
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

int ggml_cuda_try_top_k_mask_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_TOP_K_MASK_FUSION") != nullptr;
    const ggml_tensor * top_k = cgraph->nodes[i];
    if (disabled || top_k->op != GGML_OP_TOP_K || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * dst = cgraph->nodes[i + 1];
    const ggml_tensor * score = top_k->src[0];
    if (dst->op != GGML_OP_TOP_K_MASK || dst->src[1] != top_k || dst->src[2] != score || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    const int64_t n    = score->ne[0];
    const int64_t n_kv = mask->ne[0];
    if (ggml_nrows(score) > 1) {
        return ggml_cuda_try_top_k_mask_rows(ctx, top_k, dst);
    }
    if (score->type != GGML_TYPE_F32 || !ggml_is_contiguous(score) || ggml_nrows(score) != 1 || n > TOP_K_MASK_FUSED_MAX_N ||
        top_k->ne[0] > n || ggml_nrows(dst) != 1 || ggml_nrows(mask) != 1 || dst->ne[0] != n_kv ||
        (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) || mask->type != dst->type ||
        mask->nb[0] != ggml_type_size(dst->type) || dst->nb[0] != ggml_type_size(dst->type) ||
        blocks == nullptr || blocks->type != GGML_TYPE_I32 || blocks->ne[1] > n ||
        (extra != nullptr && (extra->type != GGML_TYPE_I32 || ggml_nrows(extra) != 1))) {
        return 0;
    }
    const size_t ts = ggml_type_size(dst->type);
    const bool vec = (n_kv*ts) % sizeof(int4) == 0 && (uintptr_t) dst->data % sizeof(int4) == 0;
    const size_t si = sizeof(int32_t);
    const int    k  = (int) top_k->ne[0];
    const int32_t * ed = extra ? (const int32_t *) extra->data : nullptr;
    const int64_t  se0 = extra ? extra->nb[0]/si : 0;
    const int      n_extra = extra ? (int) extra->ne[0] : 0;
    cudaStream_t stream = ctx.stream();
    if (dst->type == GGML_TYPE_F16) {
        top_k_mask_fused_kernel<half><<<1, TOP_K_MASK_FUSED_BLOCK, 0, stream>>>((const float *) score->data, (int) n, k,
                (const half *) mask->data, (const int32_t *) blocks->data, blocks->nb[0]/si, blocks->nb[1]/si, (int) blocks->ne[0],
                (int) blocks->ne[1], ed, se0, n_extra, (half *) dst->data, (int) n_kv, vec);
    } else {
        top_k_mask_fused_kernel<float><<<1, TOP_K_MASK_FUSED_BLOCK, 0, stream>>>((const float *) score->data, (int) n, k,
                (const float *) mask->data, (const int32_t *) blocks->data, blocks->nb[0]/si, blocks->nb[1]/si, (int) blocks->ne[0],
                (int) blocks->ne[1], ed, se0, n_extra, (float *) dst->data, (int) n_kv, vec);
    }
    CUDA_CHECK(cudaGetLastError());
    return 1;
}
