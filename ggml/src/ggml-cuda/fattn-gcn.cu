#include "common.cuh"
#include "fattn-gcn.cuh"

// fattn.cu
void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

// Single-token flash attention decode for GCN (gfx906): f16 K/V, head size 256, 8 Q heads per KV head.
// The generic tile kernel launches ~1 workgroup per CU with a long serial loop and its combine kernel
// walks the partial results one by one, so it only reaches ~190 GB/s at 4k context.
// One wave (= one workgroup) handles HPW of the 8 Q heads of one KV head and loops over 16 KV positions at a time:
//   KQ:  lane = 4*position + phase. A lane reads the 16 B pieces phase, phase+4, ... of its K row, so 4 lanes cover
//        64 contiguous bytes per load. Q (f16, pre-scaled) comes from LDS, v_dot2_f32_f16 accumulates in f32 and
//        the 4 phases are summed with two DPP quad permutes.
//   softmax: online per head over the wave, P is stored to LDS as f16 pairs {P[pos], P[pos+1]}.
//   VKQ: lane = 4 output dims, every V row is read once for all HPW heads, v_perm builds {V[pos][d], V[pos+1][d]}
//        so v_dot2 handles two positions at once.
// Partial results of the splits are merged by a second kernel that spreads the splits over 16 waves.
// sparse (qwen4exp QSA, only a few % of the keys are selected at depth): each wave scans the mask of its range 64 positions
// at a time, appends the selected positions to a ring buffer in LDS (ballot + popc) and runs a chunk whenever 16 are queued,
// so only the selected K/V rows are read.

#if defined(GGML_USE_HIP)

#define FATTN_GCN_D      256
#define FATTN_GCN_GQA    8
#define FATTN_GCN_CHUNK  16

typedef __fp16   fattn_gcn_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 fattn_gcn_f2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float fattn_gcn_dot2(const uint32_t a, const uint32_t b, const float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(fattn_gcn_h2, a), __builtin_bit_cast(fattn_gcn_h2, b), c, false);
}

static __device__ __forceinline__ uint32_t fattn_gcn_pack(const float a, const float b) {
    const fattn_gcn_f2 h = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, h);
}

static __device__ __forceinline__ float fattn_gcn_wave_max(float x) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_xor(x, off, 64));
    }
    return x;
}

static __device__ __forceinline__ float fattn_gcn_quad_sum(float x) {
    // DPP quad_perm [1,0,3,2] then [2,3,0,1]
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0xB1, 0xF, 0xF, false));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x4E, 0xF, 0xF, false));
    return x;
}

// max/sum over the 16 positions of a chunk (lanes that differ in bits 2..5)
static __device__ __forceinline__ float fattn_gcn_pos_max(float x) {
#pragma unroll
    for (int off = 32; off >= 4; off >>= 1) {
        x = fmaxf(x, __shfl_xor(x, off, 64));
    }
    return x;
}

static __device__ __forceinline__ float fattn_gcn_pos_sum(float x) {
#pragma unroll
    for (int off = 32; off >= 4; off >>= 1) {
        x += __shfl_xor(x, off, 64);
    }
    return x;
}

template <int HPW, bool sparse> // Q heads per wave
__launch_bounds__(64, 2)
static __global__ void flash_attn_gcn_dec(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ dst, float * __restrict__ parts, float2 * __restrict__ meta,
        const float scale, const int n_kv, const int chunks_per_split,
        const int64_t nb02, const int nb11, const int64_t nb12, const int nb21, const int64_t nb22) {
    constexpr float neg_big = -FLT_MAX/2.0f;
    constexpr int ngroups = FATTN_GCN_GQA/HPW;
    constexpr int npiece  = FATTN_GCN_D/8;          // 16 B pieces per K row
    constexpr int npl     = npiece/4;               // pieces per lane

    const int lane   = threadIdx.x;
    const int ph     = lane & 3;                    // phase
    const int pl     = lane >> 2;                   // position in chunk
    const int g      = blockIdx.y / ngroups;                       // KV head
    const int head0  = g*FATTN_GCN_GQA + (blockIdx.y % ngroups)*HPW; // first Q head of this wave
    const int split  = blockIdx.x;
    const int nsplit = gridDim.x;

    const int kv0 = split*chunks_per_split*FATTN_GCN_CHUNK;
    const int kv1 = min(n_kv, kv0 + chunks_per_split*FATTN_GCN_CHUNK);

    __shared__ uint4    Qs[HPW][npiece];                // 8 dims (4 x half2) per entry
    __shared__ uint32_t Ps[FATTN_GCN_CHUNK/2][HPW];     // {P[2j], P[2j+1]} as half2

    for (int h = lane >> 5; h < HPW; h += 2) {
        const float4 * qp = (const float4 *) (Q + (int64_t)(head0 + h)*nb02) + 2*(lane & 31);
        const float4 a = qp[0];
        const float4 b = qp[1];
        Qs[h][lane & 31] = make_uint4(fattn_gcn_pack(a.x*scale, a.y*scale), fattn_gcn_pack(a.z*scale, a.w*scale),
                                      fattn_gcn_pack(b.x*scale, b.y*scale), fattn_gcn_pack(b.z*scale, b.w*scale));
    }
    __syncthreads();

    const char * Kg = K + g*nb12 + ph*16;
    const char * Vg = V + g*nb22 + lane*8;

    float kq_max[HPW];
    float kq_sum[HPW];
    float acc[HPW][4];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        kq_max[h] = neg_big;
        kq_sum[h] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[h][k] = 0.0f;
        }
    }

    // one chunk of 16 positions: lane 4*p + phase holds position p (clamped to a valid one), the first nvalid are used
    auto chunk = [&](const int pos, const int base, const int nvalid) {
        // read the mask first: the null check is a branch, and LLVM sinks the whole KQ computation below it otherwise
        const float mk = mask ? __half2float(mask[pos]) : 0.0f;

        const uint4 * Kr = (const uint4 *) (Kg + pos*nb11);
        uint4 kr[npl];
#pragma unroll
        for (int t = 0; t < npl; ++t) {
            kr[t] = Kr[4*t];
        }

        // Q is loop invariant: without this the compiler hoists all LDS reads of Q out of the loop and spills
        int qoff = 0;
        asm volatile("" : "+s"(qoff));

        float s[HPW];
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            s[h] = 0.0f;
        }
#pragma unroll
        for (int t = 0; t < npl; ++t) {
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                const uint4 q = Qs[h][4*t + ph + qoff];
                s[h] = fattn_gcn_dot2(q.x, kr[t].x, s[h]);
                s[h] = fattn_gcn_dot2(q.y, kr[t].y, s[h]);
                s[h] = fattn_gcn_dot2(q.z, kr[t].z, s[h]);
                s[h] = fattn_gcn_dot2(q.w, kr[t].w, s[h]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        // V rows of this chunk, P is 0 for positions >= nvalid and their V rows are clamped to a valid row
        uint2 va[FATTN_GCN_CHUNK/2];
        uint2 vb[FATTN_GCN_CHUNK/2];
#pragma unroll
        for (int j = 0; j < FATTN_GCN_CHUNK/2; ++j) {
            if constexpr (sparse) {
                // lane 4*p holds the (clamped) position p of the chunk
                va[j] = *(const uint2 *) (Vg + (int64_t) __builtin_amdgcn_readlane(pos, 8*j + 0)*nb21);
                vb[j] = *(const uint2 *) (Vg + (int64_t) __builtin_amdgcn_readlane(pos, 8*j + 4)*nb21);
            } else {
                va[j] = *(const uint2 *) (Vg + (base + min(2*j + 0, nvalid - 1))*nb21);
                vb[j] = *(const uint2 *) (Vg + (base + min(2*j + 1, nvalid - 1))*nb21);
            }
        }

        const bool valid = pl < nvalid;
        __half * Ph = (__half *) &Ps[0][0];
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const float sq    = fattn_gcn_quad_sum(s[h]); // all lanes: DPP must not be inside a branch
            const float sh    = valid ? sq + mk : -INFINITY;
            const float m_new = fmaxf(kq_max[h], fattn_gcn_pos_max(sh));
            const float m_scale = expf(kq_max[h] - m_new);
            kq_max[h] = m_new;
            const float p = expf(sh - m_new);
            kq_sum[h] = kq_sum[h]*m_scale + fattn_gcn_pos_sum(p);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[h][k] *= m_scale;
            }
            // the 4 phase lanes store the same value; no branch here, LLVM would sink the KQ dot products into it
            Ph[((pl >> 1)*HPW + h)*2 + (pl & 1)] = __float2half(p);
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < FATTN_GCN_CHUNK/2; ++j) {
            const uint32_t v0 = __builtin_amdgcn_perm(vb[j].x, va[j].x, 0x05040100);
            const uint32_t v1 = __builtin_amdgcn_perm(vb[j].x, va[j].x, 0x07060302);
            const uint32_t v2 = __builtin_amdgcn_perm(vb[j].y, va[j].y, 0x05040100);
            const uint32_t v3 = __builtin_amdgcn_perm(vb[j].y, va[j].y, 0x07060302);
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                const uint32_t pp = Ps[j][h];
                acc[h][0] = fattn_gcn_dot2(pp, v0, acc[h][0]);
                acc[h][1] = fattn_gcn_dot2(pp, v1, acc[h][1]);
                acc[h][2] = fattn_gcn_dot2(pp, v2, acc[h][2]);
                acc[h][3] = fattn_gcn_dot2(pp, v3, acc[h][3]);
            }
        }
        __syncthreads();
    };

    if constexpr (!sparse) {
        for (int base = kv0; base < kv1; base += FATTN_GCN_CHUNK) {
            chunk(min(base + pl, kv1 - 1), base, kv1 - base);
        }
    } else {
        constexpr int nring = 128;
        __shared__ int ring[nring];
        int head = 0; // wave uniform
        int tail = 0;
        for (int w = kv0; w < kv1; w += 64) {
            const int  p   = w + lane;
            const bool sel = p < kv1 && isfinite(__half2float(mask[p]));
            const uint64_t bal = __ballot(sel);
            if (sel) {
                ring[(tail + __popcll(bal & ((1ull << lane) - 1))) & (nring - 1)] = p;
            }
            tail += __popcll(bal);
            __syncthreads();
            while (tail - head >= FATTN_GCN_CHUNK) {
                chunk(ring[(head + pl) & (nring - 1)], 0, FATTN_GCN_CHUNK);
                head += FATTN_GCN_CHUNK;
            }
        }
        if (tail > head) {
            const int nvalid = tail - head;
            chunk(ring[(head + min(pl, nvalid - 1)) & (nring - 1)], 0, nvalid);
        }
    }

#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const int head = head0 + h;
        if (nsplit == 1) {
            const float inv = kq_sum[h] > 0.0f ? 1.0f/kq_sum[h] : 0.0f;
            *(float4 *) (dst + head*FATTN_GCN_D + 4*lane) = make_float4(acc[h][0]*inv, acc[h][1]*inv, acc[h][2]*inv, acc[h][3]*inv);
        } else {
            *(float4 *) (parts + ((int64_t) head*nsplit + split)*FATTN_GCN_D + 4*lane) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            if (lane == 0) {
                meta[head*nsplit + split] = make_float2(kq_max[h], kq_sum[h]);
            }
        }
    }
}

// grid: n_head, block: 1024 (16 waves). Wave w merges the splits w, w+16, ...; lane = 4 output dims (16 B loads).
__launch_bounds__(1024, 1)
static __global__ void flash_attn_gcn_combine(
        const float * __restrict__ parts, const float2 * __restrict__ meta, float * __restrict__ dst, const int nsplit) {
    constexpr int nw = 16;
    const int head = blockIdx.x;
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;

    parts += (int64_t) head*nsplit*FATTN_GCN_D;
    meta  += head*nsplit;

    float m = -FLT_MAX/2.0f;
    for (int s = lane; s < nsplit; s += 64) {
        m = fmaxf(m, meta[s].x);
    }
    m = fattn_gcn_wave_max(m);

    float4 num = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  den = 0.0f;
#pragma unroll 4
    for (int s = wave; s < nsplit; s += nw) {
        const float2 mt = meta[s];
        const float  w  = expf(mt.x - m);
        const float4 v  = ((const float4 *) (parts + (int64_t) s*FATTN_GCN_D))[lane];
        num.x += w*v.x;
        num.y += w*v.y;
        num.z += w*v.z;
        num.w += w*v.w;
        den   += w*mt.y;
    }

    __shared__ float4 red[nw][64];
    __shared__ float  red_den[nw];
    red[wave][lane] = num;
    if (lane == 0) {
        red_den[wave] = den;
    }
    __syncthreads();
    if (wave == 0) {
        den = 0.0f;
#pragma unroll
        for (int w = 0; w < nw; ++w) {
            const float4 r = red[w][lane];
            if (w > 0) {
                num.x += r.x;
                num.y += r.y;
                num.z += r.z;
                num.w += r.w;
            }
            den += red_den[w];
        }
        const float inv = den > 0.0f ? 1.0f/den : 0.0f;
        ((float4 *) (dst + head*FATTN_GCN_D))[lane] = make_float4(num.x*inv, num.y*inv, num.z*inv, num.w*inv);
    }
}

template <int ctrl> static __device__ __forceinline__ uint32_t fattn_gcn_dpp_u(const uint32_t v) {
    return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, ctrl, 0xf, 0xf, true);
}
template <int ctrl> static __device__ __forceinline__ float fattn_gcn_dpp_f(const float v) {
    return __uint_as_float(fattn_gcn_dpp_u<ctrl>(__float_as_uint(v)));
}
#define FATTN_GCN_QP_XOR1     0xB1  // quad_perm [1,0,3,2]
#define FATTN_GCN_QP_XOR2     0x4E  // quad_perm [2,3,0,1]
#define FATTN_GCN_ROW_MIRROR  0x140
#define FATTN_GCN_HALF_MIRROR 0x141
#define FATTN_GCN_ROR8        0x128
// max over the 16 lanes of a DPP row (all of them get it)
static __device__ __forceinline__ float fattn_gcn_row_max(float v) {
    v = fmaxf(v, fattn_gcn_dpp_f<FATTN_GCN_QP_XOR1>(v));
    v = fmaxf(v, fattn_gcn_dpp_f<FATTN_GCN_QP_XOR2>(v));
    v = fmaxf(v, fattn_gcn_dpp_f<FATTN_GCN_HALF_MIRROR>(v));
    v = fmaxf(v, fattn_gcn_dpp_f<FATTN_GCN_ROW_MIRROR>(v));
    return v;
}

// kq_i8: K f16 [D, n_kv, n_head_kv] -> int8 rows [n_head_kv][n_kv][D] and one scale per row, half a wave per row,
// 256 threads = 8 rows per block. u8: bytes are value + 128 (V of the sparse kernel)
template <bool u8 = false>
static __global__ void flash_attn_gcn_pf_k8(
        const char * __restrict__ K, uint2 * __restrict__ K8, float * __restrict__ Ksc, const int n_kv, const int64_t nbK1, const int64_t nbK2) {
    const int row = blockIdx.x*8 + threadIdx.x/32;
    const int col = threadIdx.x % 32;
    const int g   = blockIdx.y;
    if (row >= n_kv) {
        return;
    }
    const uint4 kv = ((const uint4 *) (K + g*nbK2 + row*nbK1))[col];
    const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
    float kf[8];
    float m = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const fattn_gcn_f2 h = __builtin_bit_cast(fattn_gcn_f2, kw[e]);
        kf[2*e] = (float) h.x; kf[2*e + 1] = (float) h.y;
        m = fmaxf(m, fmaxf(fabsf(kf[2*e]), fabsf(kf[2*e + 1])));
    }
    m = fattn_gcn_row_max(m);
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(m), 0x401F))); // xor 16
    const float inv = m > 0.0f ? 127.0f/m : 0.0f;
    uint32_t u[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        u[e/4] |= ((uint32_t) __float2int_rn(kf[e]*inv) & 0xff) << (8*(e%4));
    }
    if (u8) {
        u[0] ^= 0x80808080u; u[1] ^= 0x80808080u;
    }
    const int64_t r = (int64_t) g*n_kv + row;
    K8[r*32 + col] = make_uint2(u[0], u[1]);
    if (col == 0) {
        Ksc[r] = m*(1.0f/127.0f);
    }
}
// Prefill over a sparse selection (qwen4exp QSA: n_kv_max = the selected keys per query, far fewer than n_kv at depth).
// The tile kernel shares K/V tiles between 32 queries, so it walks the whole cache (~20% visible at 8k depth).
// Here one wave = one query x the 8 Q heads of one KV head, and it reads only the keys of its own query's list:
//   KQ:  lane = one key of the list, its K row is read straight from memory (no LDS, no barriers),
//        Q (f16, pre-scaled) is uniform and comes from scalar loads, v_dot2_f32_f16 accumulates in f32.
//   softmax: online per head, max over the wave with DPP. P goes to LDS as f16 pairs {P[key], P[key + 1]}.
//   VKQ: lane = 4 output dims, the list entries are uniform (scalar loads), v_perm pairs two V rows for v_dot2,
//        f32 accumulators.
// The lists come from the compaction of the mask (ggml_cuda_flash_attn_ext_compact_mask, one list per query).
// Every key is read by about n_kv_max/n_kv of the queries, so the kernel is bound by the scattered K/V row reads;
// by default K and V are first rounded to int8 rows with one scale per row (half the bytes, see kq_i8 / v_i8).

#define FATTN_GCN_SP_WAVES 4

typedef uint32_t fattn_gcn_u32x16 __attribute__((ext_vector_type(16)));

// max over the 64 lanes, uniform result
static __device__ __forceinline__ float fattn_gcn_wave_max_dpp(float v) {
#define FATTN_GCN_DPP_MAX(ctrl, rm) v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), ctrl, rm, 0xf, false)))
    FATTN_GCN_DPP_MAX(0xB1,  0xf); // quad_perm [1,0,3,2]
    FATTN_GCN_DPP_MAX(0x4E,  0xf); // quad_perm [2,3,0,1]
    FATTN_GCN_DPP_MAX(0x141, 0xf); // row_half_mirror
    FATTN_GCN_DPP_MAX(0x140, 0xf); // row_mirror
    FATTN_GCN_DPP_MAX(0x142, 0xa); // row_bcast:15
    FATTN_GCN_DPP_MAX(0x143, 0xc); // row_bcast:31
#undef FATTN_GCN_DPP_MAX
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
}

// Q f32 [D, n_q, n_head] -> f16*scale [n_q][n_head_kv][D/8][8 heads] (16 B = 8 dims of one head)
static __global__ void flash_attn_gcn_sp_q(
        const char * __restrict__ Q, uint4 * __restrict__ Qh, const int n_q, const int n_head_kv, const float scale,
        const int64_t nbQ1, const int64_t nbQ2) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_q*n_head_kv*(FATTN_GCN_D/8)*FATTN_GCN_GQA) {
        return;
    }
    const int c  = i % FATTN_GCN_GQA;
    const int dc = (i / FATTN_GCN_GQA) % (FATTN_GCN_D/8);
    const int g  = (i / (FATTN_GCN_GQA*(FATTN_GCN_D/8))) % n_head_kv;
    const int t  = i / ((int64_t) FATTN_GCN_GQA*(FATTN_GCN_D/8)*n_head_kv);
    const float4 * src = (const float4 *) (Q + t*nbQ1 + (g*FATTN_GCN_GQA + c)*nbQ2) + 2*dc;
    const float4 a = src[0];
    const float4 b = src[1];
    Qh[i] = make_uint4(fattn_gcn_pack(a.x*scale, a.y*scale), fattn_gcn_pack(a.z*scale, a.w*scale),
                       fattn_gcn_pack(b.x*scale, b.y*scale), fattn_gcn_pack(b.z*scale, b.w*scale));
}

// kq_i8: Q f32 -> int8 [n_q][n_head_kv][D/16][8 heads] (16 B = 16 dims of one head) and scale/127*max|q| per token and head,
// a block of 128 threads per token and KV head, lane = head*16 + 16-dim piece
static __global__ void flash_attn_gcn_sp_q8(
        const char * __restrict__ Q, uint4 * __restrict__ Q8, float * __restrict__ Qsc, const int n_head_kv, const float scale,
        const int64_t nbQ1, const int64_t nbQ2) {
    const int t = blockIdx.x;
    const int g = blockIdx.y;
    const int c = threadIdx.x / 16;
    const int p = threadIdx.x % 16;
    const float4 * src = (const float4 *) (Q + t*nbQ1 + (g*FATTN_GCN_GQA + c)*nbQ2) + 4*p;
    float qf[16];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = src[i];
        qf[4*i + 0] = v.x; qf[4*i + 1] = v.y; qf[4*i + 2] = v.z; qf[4*i + 3] = v.w;
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    m = fattn_gcn_row_max(m);
    const float inv = m > 0.0f ? 127.0f/m : 0.0f;
    uint32_t u[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        u[e/4] |= ((uint32_t) __float2int_rn(qf[e]*inv) & 0xff) << (8*(e%4));
    }
    const int64_t tg = (int64_t) t*n_head_kv + g;
    Q8[(tg*(FATTN_GCN_D/16) + p)*FATTN_GCN_GQA + c] = make_uint4(u[0], u[1], u[2], u[3]);
    if (p == 0) {
        Qsc[tg*FATTN_GCN_GQA + c] = m*(1.0f/127.0f)*scale;
    }
}

typedef float fattn_gcn_f32x8 __attribute__((ext_vector_type(8)));

// kq_i8: Qh is flash_attn_gcn_sp_q8 output, K int8 rows from flash_attn_gcn_pf_k8 (nbK1 = D), KQ with v_dot4_i32_i8
// v_i8: V rows as bytes v/s + 128 (flash_attn_gcn_pf_k8<true>, nbV1 = D) and scale s per key. The key scale goes into P
// (P' = P*s*FATTN_GCN_SP_VMUL), 0x6400 | byte is the f16 1024 + byte, so PV stays v_dot2 and 1152*sum(P') is taken
// off at the end (sum of the same f16-rounded P')
#define FATTN_GCN_SP_VMUL 256.0f
template <bool kq_i8, bool v_i8>
__launch_bounds__(64*FATTN_GCN_SP_WAVES, 2)
static __global__ void flash_attn_gcn_sp(
        const uint4 * __restrict__ Qh, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        const int * __restrict__ lists, const int * __restrict__ counts, float * __restrict__ dst,
        const int n_q, const int n_head_kv, const int n_kv_max,
        const int64_t nbK1, const int64_t nbK2, const int64_t nbV1, const int64_t nbV2, const int64_t nbm1,
        const float * __restrict__ Qsc, const float * __restrict__ Ksc, const float * __restrict__ Vsc, const int n_kv) {
    constexpr int G = FATTN_GCN_GQA;
    constexpr int D = FATTN_GCN_D;

    __shared__ uint4 P_pairs[FATTN_GCN_SP_WAVES][32][2];

    const int lane = threadIdx.x % 64;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int g    = blockIdx.y;
    const int t    = blockIdx.x*FATTN_GCN_SP_WAVES + w;
    if (t >= n_q) {
        return;
    }
    const int   n    = counts[t];
    const int * list = lists + (int64_t) t*n_kv_max;

    const char * Kg = K + g*nbK2;
    const char * Vg = V + g*nbV2 + lane*(v_i8 ? 4 : 8);
    const fattn_gcn_u32x16 * Qv = (const fattn_gcn_u32x16 *) (Qh + ((int64_t) t*n_head_kv + g)*(kq_i8 ? D/16 : D/8)*G);
    const half * mask_t = (const half *) ((const char *) mask + t*nbm1);

    float M[G], L[G], LV[G], O[G][4];
#pragma unroll
    for (int c = 0; c < G; ++c) {
        M[c] = -INFINITY;
        L[c] = 0.0f;
        LV[c] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            O[c][i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < n; k0 += 64) {
        const int key = k0 + lane < n ? list[k0 + lane] : -1;
        const int kk  = key < 0 ? 0 : key;
        const uint4 * Kr = (const uint4 *) (Kg + kk*nbK1);

        float kq[G];
        if constexpr (kq_i8) {
            const float ks = Ksc[(int64_t) g*n_kv + kk];
            int kqi[G];
#pragma unroll
            for (int c = 0; c < G; ++c) {
                kqi[c] = 0;
            }
            // the int8 K row in 4 steps of 64 B
            uint4 ka[4], kb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ka[i] = Kr[i];
            }
#pragma unroll 2
            for (int s = 0; s < 4; ++s) {
                if (s + 1 < 4) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kb[i] = Kr[(s + 1)*4 + i];
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int dc = s*4 + i;
                    const fattn_gcn_u32x16 qa = Qv[2*dc + 0]; // heads 0..3
                    const fattn_gcn_u32x16 qb = Qv[2*dc + 1]; // heads 4..7
#pragma unroll
                    for (int c = 0; c < G; ++c) {
                        const int b = 4*(c % 4);
                        kqi[c] = __builtin_amdgcn_sdot4((int) ka[i].x, (int) (c < 4 ? qa[b + 0] : qb[b + 0]), kqi[c], false);
                        kqi[c] = __builtin_amdgcn_sdot4((int) ka[i].y, (int) (c < 4 ? qa[b + 1] : qb[b + 1]), kqi[c], false);
                        kqi[c] = __builtin_amdgcn_sdot4((int) ka[i].z, (int) (c < 4 ? qa[b + 2] : qb[b + 2]), kqi[c], false);
                        kqi[c] = __builtin_amdgcn_sdot4((int) ka[i].w, (int) (c < 4 ? qa[b + 3] : qb[b + 3]), kqi[c], false);
                    }
                }
                if (s + 1 < 4) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ka[i] = kb[i];
                    }
                }
            }
            const fattn_gcn_f32x8 qs = *(const fattn_gcn_f32x8 *) (Qsc + ((int64_t) t*n_head_kv + g)*G);
#pragma unroll
            for (int c = 0; c < G; ++c) {
                kq[c] = (float) kqi[c]*(qs[c]*ks);
            }
        } else {
#pragma unroll
            for (int c = 0; c < G; ++c) {
                kq[c] = 0.0f;
            }
            // the K row in 8 steps of 64 B, the next step loaded while the current one is used
            uint4 ka[4], kb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ka[i] = Kr[i];
            }
#pragma unroll 2
            for (int s = 0; s < 8; ++s) {
                if (s + 1 < 8) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kb[i] = Kr[(s + 1)*4 + i];
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int dc = s*4 + i;
                    const fattn_gcn_u32x16 qa = Qv[2*dc + 0]; // heads 0..3
                    const fattn_gcn_u32x16 qb = Qv[2*dc + 1]; // heads 4..7
#pragma unroll
                    for (int c = 0; c < G; ++c) {
                        const uint32_t q0 = c < 4 ? qa[4*c + 0] : qb[4*(c - 4) + 0];
                        const uint32_t q1 = c < 4 ? qa[4*c + 1] : qb[4*(c - 4) + 1];
                        const uint32_t q2 = c < 4 ? qa[4*c + 2] : qb[4*(c - 4) + 2];
                        const uint32_t q3 = c < 4 ? qa[4*c + 3] : qb[4*(c - 4) + 3];
                        kq[c] = fattn_gcn_dot2(ka[i].x, q0, kq[c]);
                        kq[c] = fattn_gcn_dot2(ka[i].y, q1, kq[c]);
                        kq[c] = fattn_gcn_dot2(ka[i].z, q2, kq[c]);
                        kq[c] = fattn_gcn_dot2(ka[i].w, q3, kq[c]);
                    }
                }
                if (s + 1 < 8) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ka[i] = kb[i];
                    }
                }
            }
        }

        const float mv = key < 0 ? -INFINITY : __half2float(mask_t[kk]);
        const float vs = v_i8 ? Vsc[(int64_t) g*n_kv + kk]*FATTN_GCN_SP_VMUL : 1.0f;
        uint32_t pw[G];
#pragma unroll
        for (int c = 0; c < G; ++c) {
            const float s     = kq[c] + mv;
            const float m_new = fmaxf(M[c], fattn_gcn_wave_max_dpp(s));
            const float m_use = m_new == -INFINITY ? 0.0f : m_new;
            const float alpha = __expf(M[c] - m_use);
            const float p     = __expf(s - m_use);
            L[c] = L[c]*alpha + p;
            M[c] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                O[c][i] *= alpha;
            }
            float pv = p;
            if (v_i8) {
                pv = (float) (_Float16) (p*vs);
                LV[c] = LV[c]*alpha + pv;
            }
            // {P[key], P[key + 1]} on the even lane
            const float p_next = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(pv), 0xB1, 0xf, 0xf, false));
            pw[c] = fattn_gcn_pack(pv, p_next);
        }
        if (lane % 2 == 0) {
            P_pairs[w][lane/2][0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
            P_pairs[w][lane/2][1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
        }

        // V: 8 list entries at a time (uniform, scalar loads), entries past the end repeat the last one with P = 0
        const int n_last = n - 1;
#pragma unroll 1
        for (int j0 = 0; j0 < 64; j0 += 8) {
            if (k0 + j0 >= n) {
                break;
            }
            uint2 vv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (v_i8) {
                    vv[i].x = *(const uint32_t *) (Vg + list[min(k0 + j0 + i, n_last)]*nbV1);
                } else {
                    vv[i] = *(const uint2 *) (Vg + list[min(k0 + j0 + i, n_last)]*nbV1);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint4 pa = P_pairs[w][(j0 + i)/2][0];
                const uint4 pb = P_pairs[w][(j0 + i)/2][1];
                const uint32_t pc[G] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
                uint32_t v2[4];
                if (v_i8) {
                    // {1024 + byte d of key i, 1024 + byte d of key i + 1}
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        v2[d] = __builtin_amdgcn_perm(vv[i + 1].x, vv[i].x, 0x0c000c00u | ((4 + d) << 16) | d) | 0x64006400u;
                    }
                } else {
                    v2[0] = __builtin_amdgcn_perm(vv[i + 1].x, vv[i].x, 0x05040100);
                    v2[1] = __builtin_amdgcn_perm(vv[i + 1].x, vv[i].x, 0x07060302);
                    v2[2] = __builtin_amdgcn_perm(vv[i + 1].y, vv[i].y, 0x05040100);
                    v2[3] = __builtin_amdgcn_perm(vv[i + 1].y, vv[i].y, 0x07060302);
                }
#pragma unroll
                for (int c = 0; c < G; ++c) {
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        O[c][d] = fattn_gcn_dot2(v2[d], pc[c], O[c][d]);
                    }
                }
            }
        }
    }

    // dst [D, n_head, n_q]
#pragma unroll
    for (int c = 0; c < G; ++c) {
        float l = L[c];
        float lv = LV[c];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            l += __shfl_xor(l, off, 64);
            if (v_i8) {
                lv += __shfl_xor(lv, off, 64);
            }
        }
        float inv = l > 0.0f ? 1.0f/l : 0.0f;
        if (v_i8) {
            inv *= 1.0f/FATTN_GCN_SP_VMUL;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                O[c][d] -= 1152.0f*lv;
            }
        }
        ((float4 *) (dst + ((int64_t) t*n_head_kv*G + g*G + c)*D))[lane] =
            make_float4(O[c][0]*inv, O[c][1]*inv, O[c][2]*inv, O[c][3]*inv);
    }
}

static bool ggml_cuda_fattn_gcn_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_FATTN_GCN") != nullptr;
    return disabled;
}

bool ggml_cuda_flash_attn_ext_gcn_supported(const int cc, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_GCN(cc) || ggml_cuda_fattn_gcn_disabled()) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false; // sinks, kv_rows, bias
    }
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != FATTN_GCN_D || K->ne[0] != FATTN_GCN_D || V->ne[0] != FATTN_GCN_D) {
        return false;
    }
    if (Q->ne[1] != 1 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] != V->ne[1] || V->ne[2] != K->ne[2] ||
            Q->ne[2] != FATTN_GCN_GQA*K->ne[2] || K->ne[1] < 1 ||
            K->ne[1]*K->nb[1] > INT_MAX || V->ne[1]*V->nb[1] > INT_MAX) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[2] % 16 != 0 || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 8 != 0 || V->nb[2] % 8 != 0 ||
            (uintptr_t) Q->data % 16 != 0 || (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 8 != 0) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

// GGML_CUDA_FATTN_GCN_DEC_SPARSE_RATIO: read only the selected keys (n_kv_max of them) once n_kv >= ratio*n_kv_max, 0 = never
static float ggml_cuda_fattn_gcn_dec_sparse_ratio() {
    static const float ratio = getenv("GGML_CUDA_FATTN_GCN_DEC_SPARSE_RATIO") ? atof(getenv("GGML_CUDA_FATTN_GCN_DEC_SPARSE_RATIO")) : 1.5f;
    return ratio;
}

// sparse: about this many selected keys per split (GGML_CUDA_FATTN_GCN_DEC_SPARSE_SEL). Measured on gfx906 with 2051 of
// 4k..32k keys selected: 8..16 per split and 4 Q heads per wave are best (kv32768 130 -> 26 us), 64 per split 37 us.
static int ggml_cuda_fattn_gcn_dec_sparse_sel() {
    static const int sel = getenv("GGML_CUDA_FATTN_GCN_DEC_SPARSE_SEL") ? std::max(1, atoi(getenv("GGML_CUDA_FATTN_GCN_DEC_SPARSE_SEL"))) : 16;
    return sel;
}

void ggml_cuda_flash_attn_ext_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int   n_kv_max = ggml_get_op_params_i32(dst, 4);
    const float ratio    = ggml_cuda_fattn_gcn_dec_sparse_ratio();
    const bool  sparse   = mask && n_kv_max > 0 && ratio > 0.0f && K->ne[1] >= ratio*n_kv_max;

    const int n_kv      = K->ne[1];
    const int n_head    = Q->ne[2];
    const int n_head_kv = K->ne[2];
    const int nchunks   = (n_kv + FATTN_GCN_CHUNK - 1)/FATTN_GCN_CHUNK;

    // ~7 waves per CU; 4 Q heads per wave up to 8k context (more waves), 8 above (K/V read once per KV head).
    // Measured on gfx906 at 4k and 16k context. At most 256 splits (combine limit).
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int target = 7*nsm; // waves
    const int hpw    = (sparse ? n_kv_max : n_kv) <= 8192 ? 4 : 8;
    const int ngroups = n_head_kv*(FATTN_GCN_GQA/hpw);
    int max_splits = std::min(256, std::max(1, target/ngroups));
    if (sparse) {
        max_splits = std::min(max_splits, std::max(1, n_kv_max/ggml_cuda_fattn_gcn_dec_sparse_sel()));
    }
    const int chunks_per_split = (nchunks + max_splits - 1)/max_splits;
    const int nsplit = (nchunks + chunks_per_split - 1)/chunks_per_split;
    GGML_ASSERT(nsplit <= 256);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float>  parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit*n_head*FATTN_GCN_D);
        meta.alloc((size_t) nsplit*n_head);
    }

    const dim3 grid(nsplit, ngroups, 1);
    const char * Qd = (const char *) Q->data;
    const char * Kd = (const char *) K->data;
    const char * Vd = (const char *) V->data;
    const half * Md = mask ? (const half *) mask->data : nullptr;
    auto launch = [&](auto kernel) {
        kernel<<<grid, 64, 0, stream>>>(Qd, Kd, Vd, Md, (float *) dst->data, parts.ptr, meta.ptr,
            scale, n_kv, chunks_per_split, Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
    };
    if (sparse) {
        hpw == 8 ? launch(flash_attn_gcn_dec<8, true>) : launch(flash_attn_gcn_dec<4, true>);
    } else {
        hpw == 8 ? launch(flash_attn_gcn_dec<8, false>) : launch(flash_attn_gcn_dec<4, false>);
    }
    CUDA_CHECK(cudaGetLastError());

    if (nsplit > 1) {
        flash_attn_gcn_combine<<<n_head, 1024, 0, stream>>>(
            parts.ptr, meta.ptr, (float *) dst->data, nsplit);
        CUDA_CHECK(cudaGetLastError());
    }
}


// GGML_CUDA_DISABLE_FATTN_GCN_SPARSE=1: prefill over a sparse selection goes back to the tile kernel
static bool ggml_cuda_fattn_gcn_sparse_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_FATTN_GCN_SPARSE") != nullptr;
    return disabled;
}

bool ggml_cuda_flash_attn_ext_gcn_sparse_supported(const int cc, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_GCN(cc) || ggml_cuda_fattn_gcn_sparse_disabled()) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    // each query reads its own selection, the tile kernel reads the whole cache once per 32 queries:
    // measured on gfx906 (D 256, gqa 8, 2048 queries) about even at n_kv = 1.25*n_kv_max (GGML_CUDA_FATTN_GCN_SPARSE_RATIO)
    static const float min_ratio = getenv("GGML_CUDA_FATTN_GCN_SPARSE_RATIO") ? atof(getenv("GGML_CUDA_FATTN_GCN_SPARSE_RATIO")) : 1.25f;
    if (n_kv_max <= 0 || Q->ne[1] < 2 || K->ne[1] < min_ratio*n_kv_max) {
        return false;
    }
    if (dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false; // sinks, kv_rows, bias
    }
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != FATTN_GCN_D || K->ne[0] != FATTN_GCN_D || V->ne[0] != FATTN_GCN_D) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] != V->ne[1] || V->ne[2] != K->ne[2] ||
            Q->ne[2] != FATTN_GCN_GQA*K->ne[2] || K->ne[1] > INT_MAX) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 8 != 0 || V->nb[2] % 8 != 0 ||
            (uintptr_t) Q->data % 16 != 0 || (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 8 != 0) {
        return false;
    }
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[0] != sizeof(half)) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

// GGML_CUDA_FATTN_GCN_SPARSE_I8: 0 = f16, 1 = K in int8 (see flash_attn_gcn_sp_q8), 2 (default) = K and V in int8
static int ggml_cuda_fattn_gcn_sp_i8() {
    static const int mode = getenv("GGML_CUDA_FATTN_GCN_SPARSE_I8") == nullptr ? 2 : atoi(getenv("GGML_CUDA_FATTN_GCN_SPARSE_I8"));
    return mode;
}

void ggml_cuda_flash_attn_ext_gcn_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_q       = Q->ne[1];
    const int n_head_kv = K->ne[2];
    const int n_kv_max  = ggml_get_op_params_i32(dst, 4);

    cudaStream_t stream = ctx.stream();

    const int  mode = ggml_cuda_fattn_gcn_sp_i8();
    const bool i8   = mode >= 1;
    const bool v_i8 = mode >= 2 && V->nb[1] % 16 == 0 && V->nb[2] % 16 == 0 && (uintptr_t) V->data % 16 == 0;
    const int  n_kv = K->ne[1];

    ggml_cuda_pool_alloc<uint4>   Qh(ctx.pool(), (size_t) n_q*n_head_kv*(FATTN_GCN_D/(i8 ? 16 : 8))*FATTN_GCN_GQA);
    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool(), (size_t) n_q*n_kv_max + n_q);
    int32_t * counts = lists.ptr + (size_t) n_q*n_kv_max;

    ggml_cuda_flash_attn_ext_compact_mask(mask, lists.ptr, counts, n_q, 1, n_kv_max, stream);

    const dim3 grid((n_q + FATTN_GCN_SP_WAVES - 1)/FATTN_GCN_SP_WAVES, n_head_kv, 1);
    if (i8) {
        ggml_cuda_pool_alloc<float> Qsc(ctx.pool(), (size_t) n_q*n_head_kv*FATTN_GCN_GQA);
        ggml_cuda_pool_alloc<uint2> K8(ctx.pool(), (size_t) n_head_kv*n_kv*(FATTN_GCN_D/8));
        ggml_cuda_pool_alloc<float> Ksc(ctx.pool(), (size_t) n_head_kv*n_kv);
        flash_attn_gcn_sp_q8<<<dim3(n_q, n_head_kv, 1), 16*FATTN_GCN_GQA, 0, stream>>>(
            (const char *) Q->data, Qh.ptr, Qsc.ptr, n_head_kv, scale, Q->nb[1], Q->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        flash_attn_gcn_pf_k8<false><<<dim3((n_kv + 7)/8, n_head_kv, 1), 256, 0, stream>>>(
            (const char *) K->data, K8.ptr, Ksc.ptr, n_kv, K->nb[1], K->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        if (v_i8) {
            ggml_cuda_pool_alloc<uint2> V8(ctx.pool(), (size_t) n_head_kv*n_kv*(FATTN_GCN_D/8));
            ggml_cuda_pool_alloc<float> Vsc(ctx.pool(), (size_t) n_head_kv*n_kv);
            flash_attn_gcn_pf_k8<true><<<dim3((n_kv + 7)/8, n_head_kv, 1), 256, 0, stream>>>(
                (const char *) V->data, V8.ptr, Vsc.ptr, n_kv, V->nb[1], V->nb[2]);
            CUDA_CHECK(cudaGetLastError());
            flash_attn_gcn_sp<true, true><<<grid, 64*FATTN_GCN_SP_WAVES, 0, stream>>>(Qh.ptr, (const char *) K8.ptr, (const char *) V8.ptr,
                (const half *) mask->data, lists.ptr, counts, (float *) dst->data, n_q, n_head_kv, n_kv_max,
                FATTN_GCN_D, (int64_t) n_kv*FATTN_GCN_D, FATTN_GCN_D, (int64_t) n_kv*FATTN_GCN_D, mask->nb[1], Qsc.ptr, Ksc.ptr, Vsc.ptr, n_kv);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        flash_attn_gcn_sp<true, false><<<grid, 64*FATTN_GCN_SP_WAVES, 0, stream>>>(Qh.ptr, (const char *) K8.ptr, (const char *) V->data,
            (const half *) mask->data, lists.ptr, counts, (float *) dst->data, n_q, n_head_kv, n_kv_max,
            FATTN_GCN_D, (int64_t) n_kv*FATTN_GCN_D, V->nb[1], V->nb[2], mask->nb[1], Qsc.ptr, Ksc.ptr, nullptr, n_kv);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t nq = (int64_t) n_q*n_head_kv*(FATTN_GCN_D/8)*FATTN_GCN_GQA;
    flash_attn_gcn_sp_q<<<(nq + 255)/256, 256, 0, stream>>>((const char *) Q->data, Qh.ptr, n_q, n_head_kv, scale, Q->nb[1], Q->nb[2]);
    CUDA_CHECK(cudaGetLastError());

    flash_attn_gcn_sp<false, false><<<grid, 64*FATTN_GCN_SP_WAVES, 0, stream>>>(Qh.ptr, (const char *) K->data, (const char *) V->data,
        (const half *) mask->data, lists.ptr, counts, (float *) dst->data, n_q, n_head_kv, n_kv_max,
        K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1], nullptr, nullptr, nullptr, n_kv);
    CUDA_CHECK(cudaGetLastError());
}
// Dense prefill FA for gfx906 (D 256, gqa 8, f16 K/V). A block = 4 waves = 8 tokens x the 8 Q heads of one KV head,
// K/V go through LDS in chunks of 32 keys (double buffered, the next chunk is loaded to registers during the current one).
//   lane = tt*32 + hq*16 + s: token tt (2 per wave), head quad hq, s = 16 B slice of the K row (16 slices x 8 dims, twice).
//   A lane keeps Q of 4 heads in its own order: slot j of lane (B3,B2) (bits 3,2 of s) holds local head
//   j0 = (B3,B2), j1 = (B3,!B2), j2 = (!B3,!B2), j3 = (!B3,B2), so the 16-lane sum of the 4 head scores is
//   row_mirror (slots 0+2, 1+3) -> row_half_mirror (0+1) -> quad xor1, xor2; the lane then owns the score of head j0,
//   and P / rescale factors / L of the other 3 slots come from row_half_mirror, row_mirror, row_ror:8.
//   PV: V is stored in LDS as pairs {V[2i][d], V[2i+1][d]} so v_dot2 adds two keys at once, O = 4 heads x 16 dims.
// Softmax in log2 units (exp2), O is only rescaled when the max of some row changed.
// 239 VGPRs, so one wave per SIMD; at that occupancy a single wave issues v_dot2 at ~78% of peak, the kernel reaches
// ~12 TFLOPS (tile kernel ~9.6).
#define FATTN_GCN_PF_BK  32 // keys per chunk
#define FATTN_GCN_PF_NW  4  // waves per block
#define FATTN_GCN_PF_TPB (2*FATTN_GCN_PF_NW)
#define FATTN_GCN_PF_NTH (64*FATTN_GCN_PF_NW)
#define FATTN_GCN_PF_MIN_Q 512 // fewer queries: the tile kernel (GGML_CUDA_FATTN_GCN_PREFILL_MIN_Q)

// per block of FATTN_GCN_PF_TPB tokens: end of the last chunk that has a key visible to one of them
static __global__ void flash_attn_gcn_pf_kv_max(
        const half * __restrict__ mask, int * __restrict__ kv_max, const int n_q, const int n_kv, const int64_t s_m1) {
    const int r = threadIdx.x / FATTN_GCN_PF_BK;
    const int c = threadIdx.x % FATTN_GCN_PF_BK;
    const int t = min((int) blockIdx.x*FATTN_GCN_PF_TPB + r, n_q - 1);
    const half * m = mask + t*s_m1;
    int ch = n_kv/FATTN_GCN_PF_BK - 1;
    for (; ch >= 0; --ch) {
        if (__syncthreads_or(__half2float(m[ch*FATTN_GCN_PF_BK + c]) != -INFINITY)) {
            break;
        }
    }
    if (threadIdx.x == 0) {
        kv_max[blockIdx.x] = (ch + 1)*FATTN_GCN_PF_BK;
    }
}

// keep the compiler from hoisting all LDS reads of a chunk into registers
#define FATTN_GCN_SCHED_FENCE() do { asm volatile("" ::: "memory"); __builtin_amdgcn_sched_barrier(0); } while (0)

// kq_i8: Q and K are rounded to int8 with one scale per row (Q: per token and head, K: per key, done while a chunk
// is stored to LDS) and KQ uses v_dot4_i32_i8 (twice the rate of v_dot2_f32_f16); softmax and PV stay as above
template <bool use_mask, bool kq_i8>
__launch_bounds__(FATTN_GCN_PF_NTH, 1)
static __global__ void flash_attn_gcn_pf(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        const int * __restrict__ kv_max, float * __restrict__ dst, float scale, const int n_q, const int n_kv, const int n_head,
        const int64_t nbQ1, const int64_t nbQ2, const int64_t nbK1, const int64_t nbK2, const int64_t nbV1, const int64_t nbV2,
        const int64_t s_m1, const float * __restrict__ Ksc) {
    constexpr int D  = FATTN_GCN_D;
    constexpr int G  = FATTN_GCN_GQA;
    constexpr int BK = FATTN_GCN_PF_BK;
    constexpr int NTH = FATTN_GCN_PF_NTH;
    constexpr int KPF = (kq_i8 ? BK*16 : BK*32)/NTH; // K uint4 per thread per chunk (K is int8 for kq_i8, see flash_attn_gcn_pf_k8)
    constexpr int VPF = BK/2*32/NTH; // V (pair, 8 dims) items per thread per chunk
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ uint4 Ks[2][kq_i8 ? BK*16 : BK*32]; // [key][32 x uint4 = 8 f16] or [key][16 x uint4 = 16 int8]
    __shared__ float Kscale[2][kq_i8 ? BK : 1];
    __shared__ uint4 Vs[2][BK/2*64]; // [pair][64 x uint4], uint4 = 4 dims x {key 2i, key 2i+1}

    const int lane = threadIdx.x % 64;
    const int w    = threadIdx.x / 64;
    const int tt = lane / 32, hq = (lane / 16) % 2, s = lane % 16;
    const int B3 = (s / 8) % 2, B2 = (s / 4) % 2;
    int hl[4];
    hl[0] = 2*B3 + B2; hl[1] = 2*B3 + (1 - B2); hl[2] = 2*(1 - B3) + (1 - B2); hl[3] = 2*(1 - B3) + B2;
    const int g  = blockIdx.y;
    const int t  = blockIdx.x*FATTN_GCN_PF_TPB + 2*w + tt;
    const int tq = min(t, n_q - 1);
    const int kend = use_mask ? kv_max[blockIdx.x] : n_kv;
    const int nch  = max(1, (kend + BK - 1)/BK);
    scale *= LOG2E; // scores in log2 units

    const char * Kg = K + g*nbK2;
    const char * Vg = V + g*nbV2;
    const half * mt = use_mask ? mask + tq*s_m1 : nullptr;

    // f16: Q of slot j: dims 8*(s + 16i) + 2jj (+1), pre-scaled f16
    // i8:  Q of slot j: dims 16*s + 4w .. 16*s + 4w + 3 in q8[j][w], scale of slot 0 (with the softmax scale) in sq0
    uint32_t q[4][2][4];
    uint32_t q8[4][4];
    float sq0 = 0.0f;
    if constexpr (kq_i8) {
        float qv[4][16];
        float mj[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 * qp = (const float4 *) ((const float *) (Q + tq*nbQ1 + (g*G + 4*hq + hl[j])*nbQ2) + 16*s);
            mj[j] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a = qp[i];
                qv[j][4*i + 0] = a.x; qv[j][4*i + 1] = a.y; qv[j][4*i + 2] = a.z; qv[j][4*i + 3] = a.w;
                mj[j] = fmaxf(mj[j], fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
            }
        }
        // the 16 lanes of a token and head quad hold head hl[j] in slot j: max per head over them
        float mh[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            mh[h] = fattn_gcn_row_max(hl[0] == h ? mj[0] : hl[1] == h ? mj[1] : hl[2] == h ? mj[2] : mj[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m   = hl[j] == 0 ? mh[0] : hl[j] == 1 ? mh[1] : hl[j] == 2 ? mh[2] : mh[3];
            const float inv = m > 0.0f ? 127.0f/m : 0.0f;
            if (j == 0) {
                sq0 = m*(1.0f/127.0f)*scale;
            }
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                uint32_t u = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    u |= ((uint32_t) __float2int_rn(qv[j][4*w4 + e]*inv) & 0xff) << (8*e);
                }
                q8[j][w4] = u;
            }
        }
    } else
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float * qp = (const float *) (Q + tq*nbQ1 + (g*G + 4*hq + hl[j])*nbQ2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 a = *(const float4 *) (qp + 8*(s + 16*i));
            const float4 b = *(const float4 *) (qp + 8*(s + 16*i) + 4);
            q[j][i][0] = fattn_gcn_pack(a.x*scale, a.y*scale);
            q[j][i][1] = fattn_gcn_pack(a.z*scale, a.w*scale);
            q[j][i][2] = fattn_gcn_pack(b.x*scale, b.y*scale);
            q[j][i][3] = fattn_gcn_pack(b.z*scale, b.w*scale);
        }
    }

    float O[4][4][4]; // [slot][m][e]: dims 4*(s + 16m) + e
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            O[j][m][0] = O[j][m][1] = O[j][m][2] = O[j][m][3] = 0.0f;
        }
    }
    float M = -INFINITY, L = 0.0f; // of slot 0

    uint4 kpf[KPF], vpf[VPF][2];
    float4 ksf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float * Kscg = kq_i8 ? Ksc + (int64_t) g*n_kv : nullptr;
    auto load_chunk = [&](const int ch) {
        const int k0 = ch*BK;
        constexpr int KROW = kq_i8 ? 16 : 32; // uint4 per K row
#pragma unroll
        for (int r = 0; r < KPF; ++r) {
            const int idx = threadIdx.x + NTH*r;
            kpf[r] = ((const uint4 *) (Kg + (k0 + idx/KROW)*nbK1))[idx%KROW];
        }
        if (kq_i8 && threadIdx.x < BK/4) {
            ksf = ((const float4 *) (Kscg + k0))[threadIdx.x];
        }
#pragma unroll
        for (int r = 0; r < VPF; ++r) {
            const int idx = threadIdx.x + NTH*r;
            const int p = idx/32, col = idx%32;
            vpf[r][0] = ((const uint4 *) (Vg + (k0 + 2*p    )*nbV1))[col];
            vpf[r][1] = ((const uint4 *) (Vg + (k0 + 2*p + 1)*nbV1))[col];
        }
    };
    auto store_chunk = [&](const int b) {
        if constexpr (kq_i8) {
            if (threadIdx.x < BK/4) {
                ((float4 *) Kscale[b])[threadIdx.x] = ksf;
            }
        }
        {
#pragma unroll
            for (int r = 0; r < KPF; ++r) {
                Ks[b][threadIdx.x + NTH*r] = kpf[r];
            }
        }
#pragma unroll
        for (int r = 0; r < VPF; ++r) {
            const int idx = threadIdx.x + NTH*r;
            const int p = idx/32, col = idx%32;
            const uint4 a = vpf[r][0], e = vpf[r][1];
            uint4 o0, o1;
            o0.x = __builtin_amdgcn_perm(e.x, a.x, 0x05040100); o0.y = __builtin_amdgcn_perm(e.x, a.x, 0x07060302);
            o0.z = __builtin_amdgcn_perm(e.y, a.y, 0x05040100); o0.w = __builtin_amdgcn_perm(e.y, a.y, 0x07060302);
            o1.x = __builtin_amdgcn_perm(e.z, a.z, 0x05040100); o1.y = __builtin_amdgcn_perm(e.z, a.z, 0x07060302);
            o1.z = __builtin_amdgcn_perm(e.w, a.w, 0x05040100); o1.w = __builtin_amdgcn_perm(e.w, a.w, 0x07060302);
            Vs[b][p*64 + 2*col    ] = o0;
            Vs[b][p*64 + 2*col + 1] = o1;
        }
    };

    load_chunk(0);
    store_chunk(0);
    load_chunk(min(1, nch - 1));
    __syncthreads();
    // mask of the next chunk is loaded before the K/V prefetch so that waiting for it does not wait for K/V
    uint4 mvn[BK/8];
    if (use_mask) {
#pragma unroll
        for (int k8 = 0; k8 < BK/8; ++k8) {
            mvn[k8] = *(const uint4 *) (mt + 8*k8);
        }
    }

#pragma unroll 1
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch % 2;

        // KQ, the K reads of key k+1 are issued while key k is computed
        float sc[BK];
        if constexpr (kq_i8) {
            int sci[BK];
            uint4 kr[2];
            kr[0] = Ks[b][s];
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (k + 1 < BK) {
                    kr[(k + 1) % 2] = Ks[b][(k + 1)*16 + s];
                }
                const uint4 kv = kr[k % 2];
                int a[4] = {0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a[j] = __builtin_amdgcn_sdot4((int) kv.x, (int) q8[j][0], a[j], false);
                    a[j] = __builtin_amdgcn_sdot4((int) kv.y, (int) q8[j][1], a[j], false);
                    a[j] = __builtin_amdgcn_sdot4((int) kv.z, (int) q8[j][2], a[j], false);
                    a[j] = __builtin_amdgcn_sdot4((int) kv.w, (int) q8[j][3], a[j], false);
                }
                const int r0 = a[0] + (int) fattn_gcn_dpp_u<FATTN_GCN_ROW_MIRROR>((uint32_t) a[2]);
                const int r1 = a[1] + (int) fattn_gcn_dpp_u<FATTN_GCN_ROW_MIRROR>((uint32_t) a[3]);
                sci[k] = r0 + (int) fattn_gcn_dpp_u<FATTN_GCN_HALF_MIRROR>((uint32_t) r1);
            }
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                sci[k] += (int) fattn_gcn_dpp_u<FATTN_GCN_QP_XOR1>((uint32_t) sci[k]);
            }
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                sci[k] += (int) fattn_gcn_dpp_u<FATTN_GCN_QP_XOR2>((uint32_t) sci[k]);
            }
#pragma unroll
            for (int k4 = 0; k4 < BK/4; ++k4) {
                const float4 ks = ((const float4 *) Kscale[b])[k4];
                sc[4*k4 + 0] = (float) sci[4*k4 + 0]*(sq0*ks.x);
                sc[4*k4 + 1] = (float) sci[4*k4 + 1]*(sq0*ks.y);
                sc[4*k4 + 2] = (float) sci[4*k4 + 2]*(sq0*ks.z);
                sc[4*k4 + 3] = (float) sci[4*k4 + 3]*(sq0*ks.w);
            }
        } else {
            uint4 kr[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                kr[0][i] = Ks[b][s + 16*i];
            }
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (k + 1 < BK) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        kr[(k + 1) % 2][i] = Ks[b][(k + 1)*32 + s + 16*i];
                    }
                }
                float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 kv = kr[k % 2][i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a[j] = fattn_gcn_dot2(kv.x, q[j][i][0], a[j]);
                        a[j] = fattn_gcn_dot2(kv.y, q[j][i][1], a[j]);
                        a[j] = fattn_gcn_dot2(kv.z, q[j][i][2], a[j]);
                        a[j] = fattn_gcn_dot2(kv.w, q[j][i][3], a[j]);
                    }
                }
                const float r0 = a[0] + fattn_gcn_dpp_f<FATTN_GCN_ROW_MIRROR>(a[2]);
                const float r1 = a[1] + fattn_gcn_dpp_f<FATTN_GCN_ROW_MIRROR>(a[3]);
                sc[k] = r0 + fattn_gcn_dpp_f<FATTN_GCN_HALF_MIRROR>(r1);
            }
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                sc[k] += fattn_gcn_dpp_f<FATTN_GCN_QP_XOR1>(sc[k]);
            }
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                sc[k] += fattn_gcn_dpp_f<FATTN_GCN_QP_XOR2>(sc[k]);
            }
        }

        if (use_mask) {
            uint32_t any = 0;
#pragma unroll
            for (int k8 = 0; k8 < BK/8; ++k8) {
                any |= (mvn[k8].x | mvn[k8].y | mvn[k8].z | mvn[k8].w) & 0x7fff7fff;
            }
            if (__builtin_amdgcn_read_exec() & __ballot(any != 0)) { // skipped for chunks without masked keys
#pragma unroll
                for (int k8 = 0; k8 < BK/8; ++k8) {
                    const uint32_t mw[4] = {mvn[k8].x, mvn[k8].y, mvn[k8].z, mvn[k8].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const fattn_gcn_f2 h = __builtin_bit_cast(fattn_gcn_f2, mw[j]);
                        sc[8*k8 + 2*j    ] += LOG2E*(float) h.x;
                        sc[8*k8 + 2*j + 1] += LOG2E*(float) h.y;
                    }
                }
            }
        }

        FATTN_GCN_SCHED_FENCE();
        float mx = M;
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            mx = fmaxf(mx, sc[k]);
        }
        const float ms = mx == -INFINITY ? 0.0f : mx;
        const bool changed = __ballot(mx != M) != 0;
        const float al0 = __builtin_amdgcn_exp2f(M - ms);
        M = mx;
        uint32_t P[4][BK/2];
        float ls = 0.0f;
#pragma unroll
        for (int jj = 0; jj < BK/2; ++jj) {
            const float p0 = __builtin_amdgcn_exp2f(sc[2*jj] - ms), p1 = __builtin_amdgcn_exp2f(sc[2*jj + 1] - ms);
            ls += p0 + p1;
            P[0][jj] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(p0, p1));
        }
        L = L*al0 + ls;
#pragma unroll
        for (int jj = 0; jj < BK/2; ++jj) {
            P[1][jj] = fattn_gcn_dpp_u<FATTN_GCN_HALF_MIRROR>(P[0][jj]);
            P[2][jj] = fattn_gcn_dpp_u<FATTN_GCN_ROW_MIRROR>(P[0][jj]);
            P[3][jj] = fattn_gcn_dpp_u<FATTN_GCN_ROR8>(P[0][jj]);
        }
        if (changed) {
            const float al[4] = {al0, fattn_gcn_dpp_f<FATTN_GCN_HALF_MIRROR>(al0), fattn_gcn_dpp_f<FATTN_GCN_ROW_MIRROR>(al0),
                                 fattn_gcn_dpp_f<FATTN_GCN_ROR8>(al0)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    O[j][m][0] *= al[j]; O[j][m][1] *= al[j]; O[j][m][2] *= al[j]; O[j][m][3] *= al[j];
                }
            }
        }

        FATTN_GCN_SCHED_FENCE();
        // PV, the V reads of pair jj+1 are issued while pair jj is computed
        {
            uint4 vr[2][4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                vr[0][m] = Vs[b][s + 16*m];
            }
#pragma unroll
            for (int jj = 0; jj < BK/2; ++jj) {
                if (jj + 1 < BK/2) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        vr[(jj + 1) % 2][m] = Vs[b][(jj + 1)*64 + s + 16*m];
                    }
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint4 v = vr[jj % 2][m];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        O[j][m][0] = fattn_gcn_dot2(v.x, P[j][jj], O[j][m][0]);
                        O[j][m][1] = fattn_gcn_dot2(v.y, P[j][jj], O[j][m][1]);
                        O[j][m][2] = fattn_gcn_dot2(v.z, P[j][jj], O[j][m][2]);
                        O[j][m][3] = fattn_gcn_dot2(v.w, P[j][jj], O[j][m][3]);
                    }
                }
            }
        }

        // the PV results are pinned here, otherwise the compiler sinks the v_dot2 below the K conversion of store_chunk
        // and keeps all V reads of the chunk in registers (spills with kq_i8)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                asm volatile("" : "+v"(O[j][m][0]), "+v"(O[j][m][1]), "+v"(O[j][m][2]), "+v"(O[j][m][3]));
            }
        }
        FATTN_GCN_SCHED_FENCE();
        store_chunk(b ^ 1);
        if (use_mask) {
#pragma unroll
            for (int k8 = 0; k8 < BK/8; ++k8) {
                mvn[k8] = *(const uint4 *) (mt + min(ch + 1, nch - 1)*BK + 8*k8);
            }
        }
        load_chunk(min(ch + 2, nch - 1));
        __syncthreads();
    }

    if (t >= n_q) {
        return;
    }
    const float Ls[4] = {L, fattn_gcn_dpp_f<FATTN_GCN_HALF_MIRROR>(L), fattn_gcn_dpp_f<FATTN_GCN_ROW_MIRROR>(L),
                         fattn_gcn_dpp_f<FATTN_GCN_ROR8>(L)};
    // dst [D, n_head, n_q]
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float il = Ls[j] > 0.0f ? 1.0f/Ls[j] : 0.0f;
        float * op = dst + ((int64_t) t*n_head + g*G + 4*hq + hl[j])*D;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            *(float4 *) (op + 4*(s + 16*m)) = make_float4(O[j][m][0]*il, O[j][m][1]*il, O[j][m][2]*il, O[j][m][3]*il);
        }
    }
}

// KQ in int8 (see flash_attn_gcn_pf), GGML_CUDA_FATTN_GCN_PREFILL_I8=0: f16
static bool ggml_cuda_fattn_gcn_pf_i8() {
    static const bool on = getenv("GGML_CUDA_FATTN_GCN_PREFILL_I8") == nullptr || atoi(getenv("GGML_CUDA_FATTN_GCN_PREFILL_I8")) != 0;
    return on;
}

// GGML_CUDA_DISABLE_FATTN_GCN_PREFILL=1: dense prefill goes back to the tile kernel
static bool ggml_cuda_fattn_gcn_pf_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_FATTN_GCN_PREFILL") != nullptr;
    return disabled;
}

bool ggml_cuda_flash_attn_ext_gcn_prefill_supported(const int cc, const ggml_tensor * dst) {
    if (!GGML_CUDA_CC_IS_GCN(cc) || ggml_cuda_fattn_gcn_pf_disabled()) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    static const int min_q = getenv("GGML_CUDA_FATTN_GCN_PREFILL_MIN_Q") ? atoi(getenv("GGML_CUDA_FATTN_GCN_PREFILL_MIN_Q")) : FATTN_GCN_PF_MIN_Q;
    if (Q->ne[1] < std::max(2, min_q)) {
        return false;
    }
    if (dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false; // sinks, kv_rows, bias
    }
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != FATTN_GCN_D || K->ne[0] != FATTN_GCN_D || V->ne[0] != FATTN_GCN_D) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] != V->ne[1] || V->ne[2] != K->ne[2] ||
            Q->ne[2] != FATTN_GCN_GQA*K->ne[2] || K->ne[1] % FATTN_GCN_PF_BK != 0 || K->ne[1] > INT_MAX/2 ||
            Q->ne[1] > INT_MAX/2 || K->ne[1]*K->nb[1] > INT_MAX || V->ne[1]*V->nb[1] > INT_MAX) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0 ||
            (uintptr_t) Q->data % 16 != 0 || (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != 1 || mask->nb[0] != sizeof(half) || mask->nb[1] % 16 != 0 ||
            (uintptr_t) mask->data % 16 != 0)) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

void ggml_cuda_flash_attn_ext_gcn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_q       = Q->ne[1];
    const int n_kv      = K->ne[1];
    const int n_head    = Q->ne[2];
    const int n_head_kv = K->ne[2];
    const int nblk      = (n_q + FATTN_GCN_PF_TPB - 1)/FATTN_GCN_PF_TPB;

    cudaStream_t stream = ctx.stream();

    const dim3 grid(nblk, n_head_kv, 1);
    const char * Qd = (const char *) Q->data;
    const char * Kd = (const char *) K->data;
    const char * Vd = (const char *) V->data;
    const bool i8 = ggml_cuda_fattn_gcn_pf_i8();
    ggml_cuda_pool_alloc<uint2> K8(ctx.pool());
    ggml_cuda_pool_alloc<float> Ksc(ctx.pool());
    int64_t nbK1 = K->nb[1], nbK2 = K->nb[2];
    if (i8) {
        K8.alloc((size_t) n_head_kv*n_kv*(FATTN_GCN_D/8));
        Ksc.alloc((size_t) n_head_kv*n_kv);
        flash_attn_gcn_pf_k8<false><<<dim3(n_kv/8, n_head_kv, 1), 256, 0, stream>>>(
            Kd, K8.ptr, Ksc.ptr, n_kv, K->nb[1], K->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        Kd   = (const char *) K8.ptr;
        nbK1 = FATTN_GCN_D;
        nbK2 = (int64_t) n_kv*FATTN_GCN_D;
    }
    if (mask) {
        const int64_t s_m1 = mask->nb[1]/sizeof(half);
        ggml_cuda_pool_alloc<int> kv_max(ctx.pool(), nblk);
        flash_attn_gcn_pf_kv_max<<<nblk, FATTN_GCN_PF_TPB*FATTN_GCN_PF_BK, 0, stream>>>(
            (const half *) mask->data, kv_max.ptr, n_q, n_kv, s_m1);
        CUDA_CHECK(cudaGetLastError());
        auto kernel = i8 ? flash_attn_gcn_pf<true, true> : flash_attn_gcn_pf<true, false>;
        kernel<<<grid, FATTN_GCN_PF_NTH, 0, stream>>>(Qd, Kd, Vd, (const half *) mask->data, kv_max.ptr,
            (float *) dst->data, scale, n_q, n_kv, n_head, Q->nb[1], Q->nb[2], nbK1, nbK2, V->nb[1], V->nb[2], s_m1, Ksc.ptr);
    } else {
        auto kernel = i8 ? flash_attn_gcn_pf<false, true> : flash_attn_gcn_pf<false, false>;
        kernel<<<grid, FATTN_GCN_PF_NTH, 0, stream>>>(Qd, Kd, Vd, nullptr, nullptr,
            (float *) dst->data, scale, n_q, n_kv, n_head, Q->nb[1], Q->nb[2], nbK1, nbK2, V->nb[1], V->nb[2], 0, Ksc.ptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_flash_attn_ext_gcn_supported(const int cc, const ggml_tensor * dst) {
    GGML_UNUSED(cc); GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_flash_attn_ext_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("fatal error");
}

bool ggml_cuda_flash_attn_ext_gcn_sparse_supported(const int cc, const ggml_tensor * dst) {
    GGML_UNUSED(cc); GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_flash_attn_ext_gcn_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("fatal error");
}

bool ggml_cuda_flash_attn_ext_gcn_prefill_supported(const int cc, const ggml_tensor * dst) {
    GGML_UNUSED(cc); GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_flash_attn_ext_gcn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("fatal error");
}

#endif // defined(GGML_USE_HIP)
