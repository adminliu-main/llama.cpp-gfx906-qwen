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

template <int HPW> // Q heads per wave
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

    for (int base = kv0; base < kv1; base += FATTN_GCN_CHUNK) {
        const int pos = min(base + pl, kv1 - 1);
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

        // V rows of this chunk, P is 0 for positions >= kv1 and their V rows are clamped to a valid row
        const int nvalid = kv1 - base;
        uint2 va[FATTN_GCN_CHUNK/2];
        uint2 vb[FATTN_GCN_CHUNK/2];
#pragma unroll
        for (int j = 0; j < FATTN_GCN_CHUNK/2; ++j) {
            va[j] = *(const uint2 *) (Vg + (base + min(2*j + 0, nvalid - 1))*nb21);
            vb[j] = *(const uint2 *) (Vg + (base + min(2*j + 1, nvalid - 1))*nb21);
        }

        const bool valid = base + pl < kv1;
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

// Prefill over a sparse selection (qwen4exp QSA: n_kv_max = the selected keys per query, far fewer than n_kv at depth).
// The tile kernel shares K/V tiles between 32 queries, so it walks the whole cache (~20% visible at 8k depth).
// Here one wave = one query x the 8 Q heads of one KV head, and it reads only the keys of its own query's list:
//   KQ:  lane = one key of the list, its K row is read straight from memory (no LDS, no barriers),
//        Q (f16, pre-scaled) is uniform and comes from scalar loads, v_dot2_f32_f16 accumulates in f32.
//   softmax: online per head, max over the wave with DPP. P goes to LDS as f16 pairs {P[key], P[key + 1]}.
//   VKQ: lane = 4 output dims, the list entries are uniform (scalar loads), v_perm pairs two V rows for v_dot2,
//        f32 accumulators.
// The lists come from the compaction of the mask (ggml_cuda_flash_attn_ext_compact_mask, one list per query).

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

__launch_bounds__(64*FATTN_GCN_SP_WAVES, 2)
static __global__ void flash_attn_gcn_sp(
        const uint4 * __restrict__ Qh, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        const int * __restrict__ lists, const int * __restrict__ counts, float * __restrict__ dst,
        const int n_q, const int n_head_kv, const int n_kv_max,
        const int64_t nbK1, const int64_t nbK2, const int64_t nbV1, const int64_t nbV2, const int64_t nbm1) {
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
    const char * Vg = V + g*nbV2 + lane*8;
    const fattn_gcn_u32x16 * Qv = (const fattn_gcn_u32x16 *) (Qh + ((int64_t) t*n_head_kv + g)*(D/8)*G);
    const half * mask_t = (const half *) ((const char *) mask + t*nbm1);

    float M[G], L[G], O[G][4];
#pragma unroll
    for (int c = 0; c < G; ++c) {
        M[c] = -INFINITY;
        L[c] = 0.0f;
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

        const float mv = key < 0 ? -INFINITY : __half2float(mask_t[kk]);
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
            // {P[key], P[key + 1]} on the even lane
            const float p_next = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(p), 0xB1, 0xf, 0xf, false));
            pw[c] = fattn_gcn_pack(p, p_next);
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
                vv[i] = *(const uint2 *) (Vg + list[min(k0 + j0 + i, n_last)]*nbV1);
            }
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint4 pa = P_pairs[w][(j0 + i)/2][0];
                const uint4 pb = P_pairs[w][(j0 + i)/2][1];
                const uint32_t pc[G] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
                const uint32_t v2[4] = {
                    __builtin_amdgcn_perm(vv[i + 1].x, vv[i].x, 0x05040100), __builtin_amdgcn_perm(vv[i + 1].x, vv[i].x, 0x07060302),
                    __builtin_amdgcn_perm(vv[i + 1].y, vv[i].y, 0x05040100), __builtin_amdgcn_perm(vv[i + 1].y, vv[i].y, 0x07060302)};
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
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            l += __shfl_xor(l, off, 64);
        }
        const float inv = l > 0.0f ? 1.0f/l : 0.0f;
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

void ggml_cuda_flash_attn_ext_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_kv      = K->ne[1];
    const int n_head    = Q->ne[2];
    const int n_head_kv = K->ne[2];
    const int nchunks   = (n_kv + FATTN_GCN_CHUNK - 1)/FATTN_GCN_CHUNK;

    // ~7 waves per CU; 4 Q heads per wave up to 8k context (more waves), 8 above (K/V read once per KV head).
    // Measured on gfx906 at 4k and 16k context. At most 256 splits (combine limit).
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int target = 7*nsm; // waves
    const int hpw    = n_kv <= 8192 ? 4 : 8;
    const int ngroups = n_head_kv*(FATTN_GCN_GQA/hpw);
    const int max_splits = std::min(256, std::max(1, target/ngroups));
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
    if (hpw == 8) {
        flash_attn_gcn_dec<8><<<grid, 64, 0, stream>>>(Qd, Kd, Vd, Md, (float *) dst->data, parts.ptr, meta.ptr,
            scale, n_kv, chunks_per_split, Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
    } else {
        flash_attn_gcn_dec<4><<<grid, 64, 0, stream>>>(Qd, Kd, Vd, Md, (float *) dst->data, parts.ptr, meta.ptr,
            scale, n_kv, chunks_per_split, Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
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

    ggml_cuda_pool_alloc<uint4>   Qh(ctx.pool(), (size_t) n_q*n_head_kv*(FATTN_GCN_D/8)*FATTN_GCN_GQA);
    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool(), (size_t) n_q*n_kv_max + n_q);
    int32_t * counts = lists.ptr + (size_t) n_q*n_kv_max;

    ggml_cuda_flash_attn_ext_compact_mask(mask, lists.ptr, counts, n_q, 1, n_kv_max, stream);

    const int64_t nq = (int64_t) n_q*n_head_kv*(FATTN_GCN_D/8)*FATTN_GCN_GQA;
    flash_attn_gcn_sp_q<<<(nq + 255)/256, 256, 0, stream>>>((const char *) Q->data, Qh.ptr, n_q, n_head_kv, scale, Q->nb[1], Q->nb[2]);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid((n_q + FATTN_GCN_SP_WAVES - 1)/FATTN_GCN_SP_WAVES, n_head_kv, 1);
    flash_attn_gcn_sp<<<grid, 64*FATTN_GCN_SP_WAVES, 0, stream>>>(Qh.ptr, (const char *) K->data, (const char *) V->data,
        (const half *) mask->data, lists.ptr, counts, (float *) dst->data, n_q, n_head_kv, n_kv_max,
        K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1]);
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

#endif // defined(GGML_USE_HIP)
