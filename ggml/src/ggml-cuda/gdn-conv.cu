#include "gdn-conv.cuh"
#include "unary.cuh"

#include <algorithm>

// One block per (head-sized channel group, sequence), one thread per channel: the window of each channel stays in
// registers across the tokens, a group inside q or k is one head, normalized per token with a block reduction.
// With direct, x is past [K - 1, C, S] (strides sx1, sx2) and the window continues with cur [C, T, S]; the last K - 1
// columns of the window go to cell (row stride s_cell), which may alias past: each thread reads its window first.
// cur: the row of token t of sequence s at (s*T + t)*s_cur.
#define GDN_CONV_PARAMS                                                                                            \
    const float * x, const float * __restrict__ w, float * __restrict__ y,                                         \
    float * __restrict__ q, float * __restrict__ k,                                                                \
    const float * __restrict__ cur, const int64_t s_cur, float * cell, const int64_t s_cell,                       \
    const int K, const int T, const int C,                                                                         \
    const int64_t sx1, const int64_t sx2, const int64_t sw1,                                                       \
    const int64_t sy1, const int64_t sy2,                                                                          \
    const int q_off, const int H_q, const int k_off, const int H_k,                                                \
    const float eps_q, const float s_q, const float b_q,                                                           \
    const float eps_k, const float s_k, const float b_k
#define GDN_CONV_ARGS x, w, y, q, k, cur, s_cur, cell, s_cell, K, T, C, sx1, sx2, sw1, sy1, sy2, q_off, H_q, k_off, H_k, \
    eps_q, s_q, b_q, eps_k, s_k, b_k

template <int D, bool direct>
static __device__ __forceinline__ void gdn_conv_block(GDN_CONV_PARAMS, const int bx, const int s) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = D / warp_size;
    static_assert(D % warp_size == 0, "D must be a multiple of the warp size");

    const int tid = threadIdx.x;
    const int c   = bx*D + tid;

    // which normalized output this group belongs to, if any
    float * out = nullptr;
    float eps = 0.0f, sc = 0.0f, bi = 0.0f;
    int   h = 0, H = 0;
    if (bx*D >= q_off && bx*D < q_off + H_q*D) {
        out = q; h = (bx*D - q_off)/D; H = H_q; eps = eps_q; sc = s_q; bi = b_q;
    } else if (bx*D >= k_off && bx*D < k_off + H_k*D) {
        out = k; h = (bx*D - k_off)/D; H = H_k; eps = eps_k; sc = s_k; bi = b_k;
    }

    const float * xc = x + s*sx2 + c*sx1;
    float wr[GGML_CUDA_GDN_CONV_MAX_K];
    float xr[GGML_CUDA_GDN_CONV_MAX_K + GGML_CUDA_GDN_CONV_MAX_TOKENS];
#pragma unroll
    for (int j = 0; j < GGML_CUDA_GDN_CONV_MAX_K; ++j) {
        wr[j] = j < K ? w[c*sw1 + j] : 0.0f;
    }
    if constexpr (direct) {
#pragma unroll
        for (int j = 0; j < GGML_CUDA_GDN_CONV_MAX_K + GGML_CUDA_GDN_CONV_MAX_TOKENS; ++j) {
            xr[j] = j < K - 1 ? xc[j] : j < K - 1 + T ? cur[((int64_t) s*T + j - (K - 1))*s_cur + c] : 0.0f;
        }
        float * cc = cell + s*s_cell + (int64_t) c*(K - 1);
#pragma unroll
        for (int j = 0; j < GGML_CUDA_GDN_CONV_MAX_K - 1; ++j) {
            if (j < K - 1) {
                cc[j] = xr[T + j];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < GGML_CUDA_GDN_CONV_MAX_K + GGML_CUDA_GDN_CONV_MAX_TOKENS; ++j) {
            xr[j] = j < K - 1 + T ? xc[j] : 0.0f;
        }
    }

    __shared__ float s_sum[nwarps];

#pragma unroll
    for (int t = 0; t < GGML_CUDA_GDN_CONV_MAX_TOKENS; ++t) {
        if (t >= T) {
            break;
        }
        // same order as ssm_conv_f32
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < GGML_CUDA_GDN_CONV_MAX_K; ++j) {
            if (j < K) {
                sumf += xr[t + j]*wr[j];
            }
        }
        const float v = ggml_cuda_op_silu_single(sumf);
        y[s*sy2 + t*sy1 + c] = v;

        if (out != nullptr) {
            float sq = warp_reduce_sum<warp_size>(v*v);
            if constexpr (nwarps > 1) {
                if (tid % warp_size == 0) {
                    s_sum[tid / warp_size] = sq;
                }
                __syncthreads();
                sq = 0.0f;
#pragma unroll
                for (int i = 0; i < nwarps; ++i) {
                    sq += s_sum[i];
                }
                __syncthreads();
            }
            const float scale = rsqrtf(sq / D + eps);
            out[((int64_t) (s*T + t)*H + h)*D + tid] = sc*(scale*v) + bi;
        }
    }
}

template <int D, bool direct>
static __global__ void gdn_conv_f32(GDN_CONV_PARAMS) {
    gdn_conv_block<D, direct>(GDN_CONV_ARGS, blockIdx.x, blockIdx.y);
}

// the conv blocks first, then the gdn_gate blocks (independent work of the same layer, one launch less)
template <int D, bool direct, bool q8_0>
static __global__ void gdn_conv_gate_f32(GDN_CONV_PARAMS, const int S,
                                         const float * __restrict__ gx, const char * __restrict__ w_alpha,
                                         const char * __restrict__ w_beta, const float * __restrict__ dt,
                                         const float * __restrict__ ga, float * __restrict__ gate,
                                         float * __restrict__ beta, const int ncols4, const int64_t nb1_x,
                                         const int64_t nb1_alpha, const int64_t nb1_beta, const int n_heads,
                                         const int n_tokens) {
    const int n_conv = C / D;
    if ((int) blockIdx.x < n_conv) {
        if ((int) blockIdx.y < S) {
            gdn_conv_block<D, direct>(GDN_CONV_ARGS, blockIdx.x, blockIdx.y);
        }
    } else if ((int) blockIdx.y < n_tokens) {
        gdn_gate_block<D, q8_0>(gx, w_alpha, w_beta, dt, ga, gate, beta, ncols4, nb1_x, nb1_alpha, nb1_beta,
                          blockIdx.x - n_conv, blockIdx.y, n_heads);
    }
}

// More tokens (prefill), the concat deferred, D = 128: one thread per 4 consecutive channels, 64 threads (two heads) per
// block, a block walks TT tokens of one sequence. Half a wave holds one head as rms_norm_f32 does with 32 threads, so the
// sum of squares, and with it y, q and k, come out bitwise the same as ssm_conv + silu and rms_norm + scale unfused.
// Only the first chunk reads past; it stores the new state into cell (which may alias past) after its reads, and the
// state comes from cur alone (T > K - 1).
template <int K, int TT>
static __global__ void __launch_bounds__(64) gdn_conv_long_f32(
        const float * past, const float * __restrict__ w, float * __restrict__ y, float * __restrict__ q,
        float * __restrict__ k, const float * __restrict__ cur, const int64_t s_cur, float * cell, const int64_t s_cell,
        const int T, const int C, const int64_t sx1, const int64_t sx2, const int64_t sw1, const int64_t sy1,
        const int64_t sy2, const int q_off, const int H_q, const int k_off, const int H_k,
        const float eps_q, const float s_q, const float b_q, const float eps_k, const float s_k, const float b_k) {
    constexpr int D = 128;
    const int  c      = 4*(blockIdx.x*64 + threadIdx.x);
    const bool active = c < C; // C % D == 0: a head (32 lanes) is active as a whole
    const int  s      = blockIdx.z;
    const int  t0     = blockIdx.y*TT;

    float * out = nullptr;
    float eps = 0.0f, sc = 0.0f, bi = 0.0f;
    int   h = 0, H = 0, d = 0;
    if (c >= q_off && c < q_off + H_q*D) {
        out = q; h = (c - q_off)/D; d = (c - q_off)%D; H = H_q; eps = eps_q; sc = s_q; bi = b_q;
    } else if (c >= k_off && c < k_off + H_k*D) {
        out = k; h = (c - k_off)/D; d = (c - k_off)%D; H = H_k; eps = eps_k; sc = s_k; bi = b_k;
    }

    float4 wr[K];
    float4 xr[K - 1 + TT]; // xr[i]: column t0 + i of concat(past, cur^T)
    if (active) {
#pragma unroll
        for (int j = 0; j < K; ++j) {
            wr[j] = make_float4(w[c*sw1 + j], w[(c + 1)*sw1 + j], w[(c + 2)*sw1 + j], w[(c + 3)*sw1 + j]);
        }
        const float * cs = cur + (int64_t) s*T*s_cur + c;
#pragma unroll
        for (int i = 0; i < K - 1 + TT; ++i) {
            const int p = t0 + i - (K - 1);
            if (p < 0) {
                const float * xp = past + s*sx2 + c*sx1 + (K - 1) + p;
                xr[i] = make_float4(xp[0], xp[sx1], xp[2*sx1], xp[3*sx1]);
            } else if (p < T) {
                xr[i] = *(const float4 *) (cs + p*s_cur);
            } else {
                xr[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (blockIdx.y == 0) {
            float4 st[K - 1];
#pragma unroll
            for (int j = 0; j < K - 1; ++j) {
                st[j] = *(const float4 *) (cs + (int64_t) (T - (K - 1) + j)*s_cur);
            }
            float * cc = cell + s*s_cell + (int64_t) c*(K - 1);
#pragma unroll
            for (int j = 0; j < K - 1; ++j) {
                cc[j]               = st[j].x;
                cc[(K - 1) + j]     = st[j].y;
                cc[2*(K - 1) + j]   = st[j].z;
                cc[3*(K - 1) + j]   = st[j].w;
            }
        }
    }

#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        const int t = t0 + tt;
        if (t >= T) {
            break;
        }
        // same order as ssm_conv_f32
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < K; ++j) {
            a.x += xr[tt + j].x*wr[j].x;
            a.y += xr[tt + j].y*wr[j].y;
            a.z += xr[tt + j].z*wr[j].z;
            a.w += xr[tt + j].w*wr[j].w;
        }
        const float4 v = make_float4(ggml_cuda_op_silu_single(a.x), ggml_cuda_op_silu_single(a.y),
                                     ggml_cuda_op_silu_single(a.z), ggml_cuda_op_silu_single(a.w));
        if (active) {
            *(float4 *) (y + s*sy2 + t*sy1 + c) = v;
        }
        if (out != nullptr) {
            // as rms_norm_f32<32, 1, vec> with the scale fused
            float tmp = 0.0f;
            tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            tmp = warp_reduce_sum(tmp);
            const float scale = rsqrtf(tmp / D + eps);
            float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
            r.x *= sc;
            r.y *= sc;
            r.z *= sc;
            r.w *= sc;
            if (bi != 0.0f) {
                r.x += bi;
                r.y += bi;
                r.z += bi;
                r.w += bi;
            }
            *(float4 *) (out + ((int64_t) (s*T + t)*H + h)*D + d) = r;
        }
    }
}

static bool ggml_cuda_gdn_aligned(const void * p, const int64_t n) {
    return ((uintptr_t) p) % n == 0;
}

bool ggml_cuda_gdn_conv_long_ok(const ggml_cuda_gdn_conv_args & a) {
    static const bool disabled = []() {
        const char * e = getenv("GGML_CUDA_GDN_CONV_LONG");
        return e != nullptr && atoi(e) == 0;
    }();
    if (disabled || a.past == nullptr || a.cur == nullptr || a.cell == nullptr) {
        return false;
    }
    const ggml_tensor * cur = a.cur;
    const int64_t K = a.w->ne[0];
    const int64_t T = a.y->ne[1];
    const int64_t fs = sizeof(float);
    return a.q->ne[0] == 128 && a.k->ne[0] == 128 && (K == 3 || K == 4) && T > K - 1 && a.past->nb[0] == fs &&
        cur->nb[0] == fs && cur->nb[1] % (4*fs) == 0 && ggml_cuda_gdn_aligned(cur->data, 4*fs) &&
        a.y->nb[1] % (4*fs) == 0 && a.y->nb[2] % (4*fs) == 0 && ggml_cuda_gdn_aligned(a.y->data, 4*fs) &&
        ggml_is_contiguous(a.q) && ggml_is_contiguous(a.k) &&
        ggml_cuda_gdn_aligned(a.q->data, 4*fs) && ggml_cuda_gdn_aligned(a.k->data, 4*fs) &&
        a.y->ne[2] <= 65535 && (T + 3)/4 <= 65535;
}

static int ggml_cuda_gdn_conv_long_tt() {
    static const int tt = []() {
        const char * e = getenv("GGML_CUDA_GDN_CONV_LONG_TT");
        const int v = e != nullptr ? atoi(e) : 8;
        return v == 4 || v == 16 ? v : 8;
    }();
    return tt;
}

static void ggml_cuda_op_gdn_conv_long(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_args & a) {
    const ggml_tensor * x = a.past;
    const int K = (int) a.w->ne[0];
    const int C = (int) x->ne[1];
    const int T = (int) a.y->ne[1];
    const int S = (int) x->ne[2];
    const int64_t fs = sizeof(float);
    const int tt = ggml_cuda_gdn_conv_long_tt();
    const dim3 grid((C/4 + 63)/64, (T + tt - 1)/tt, S);
#define GDN_CONV_LONG_LAUNCH(K_, TT_)                                                                                \
    gdn_conv_long_f32<K_, TT_><<<grid, 64, 0, ctx.stream()>>>(                                                       \
        (const float *) x->data, (const float *) a.w->data, (float *) a.y->data, (float *) a.q->data,                 \
        (float *) a.k->data, (const float *) a.cur->data, a.cur->nb[1]/fs, (float *) a.cell->data, a.cell->nb[1]/fs, \
        T, C, x->nb[1]/fs, x->nb[2]/fs, a.w->nb[1]/fs, a.y->nb[1]/fs, a.y->nb[2]/fs,                                  \
        (int) a.q_off, (int) a.q->ne[1], (int) a.k_off, (int) a.k->ne[1],                                            \
        a.eps_q, a.s_q, a.b_q, a.eps_k, a.s_k, a.b_k)
#define GDN_CONV_LONG_LAUNCH_TT(K_)                                                                                  \
    if (tt == 4) { GDN_CONV_LONG_LAUNCH(K_, 4); } else if (tt == 16) { GDN_CONV_LONG_LAUNCH(K_, 16); } else { GDN_CONV_LONG_LAUNCH(K_, 8); }
    if (K == 4) {
        GDN_CONV_LONG_LAUNCH_TT(4);
    } else {
        GDN_CONV_LONG_LAUNCH_TT(3);
    }
#undef GDN_CONV_LONG_LAUNCH_TT
#undef GDN_CONV_LONG_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_args & a,
                           const ggml_cuda_gdn_gate_args * g) {
    if (a.y->ne[1] > GGML_CUDA_GDN_CONV_MAX_TOKENS) {
        GGML_ASSERT(g == nullptr && ggml_cuda_gdn_conv_long_ok(a));
        ggml_cuda_op_gdn_conv_long(ctx, a);
        return;
    }
    const bool direct = a.past != nullptr;
    const ggml_tensor * x = direct ? a.past : a.conv_input;
    const int D = (int) a.q->ne[0];
    const int K = (int) a.w->ne[0];
    const int C = (int) x->ne[1];
    const int T = (int) a.y->ne[1];
    const int S = (int) x->ne[2];
    GGML_ASSERT(K >= 1 && K <= GGML_CUDA_GDN_CONV_MAX_K && T >= 1 && T <= GGML_CUDA_GDN_CONV_MAX_TOKENS);
    GGML_ASSERT(a.conv_input->ne[0] == K - 1 + T && C % D == 0 && a.k->ne[0] == D);
    GGML_ASSERT(!direct || (x->ne[0] == K - 1 && x->nb[0] == sizeof(float) && a.cell->ne[0] == (K - 1)*C));

    const int64_t fs = sizeof(float);
    const float * cur    = direct ? (const float *) a.cur->data : nullptr;
    const int64_t s_cur  = direct ? a.cur->nb[1]/fs : 0;
    float *       cell   = direct ? (float *) a.cell->data : nullptr;
    const int64_t s_cell = direct ? a.cell->nb[1]/fs : 0;
    const dim3 grid(C / D, S, 1);
#define GDN_CONV_ARGS_HOST                                                                                         \
        (const float *) x->data, (const float *) a.w->data, (float *) a.y->data, (float *) a.q->data,              \
        (float *) a.k->data, cur, s_cur, cell, s_cell, K, T, C, x->nb[1]/fs, x->nb[2]/fs, a.w->nb[1]/fs,                 \
        a.y->nb[1]/fs, a.y->nb[2]/fs, (int) a.q_off, (int) a.q->ne[1], (int) a.k_off, (int) a.k->ne[1],          \
        a.eps_q, a.s_q, a.b_q, a.eps_k, a.s_k, a.b_k
    if (g != nullptr) {
        const int n_heads  = (int) g->n_heads;
        const int n_tokens = (int) g->x->ne[1];
        const dim3 grid_g(C / D + n_heads, std::max(S, n_tokens), 1);
#define GDN_CONV_GATE_LAUNCH_Q(D_, direct_, q8_0_)                                                                   \
        gdn_conv_gate_f32<D_, direct_, q8_0_><<<grid_g, D_, 0, ctx.stream()>>>(GDN_CONV_ARGS_HOST, S,               \
            (const float *) g->x->data, (const char *) g->w_alpha->data + g->alpha_offs,                           \
            (const char *) g->w_beta->data + g->beta_offs,                                                          \
            (const float *) g->dt->data, (const float *) g->a->data, (float *) g->gate->data,                     \
            (float *) g->beta->data, (int) (g->x->ne[0] / 4), g->x->nb[1], g->w_alpha->nb[1], g->w_beta->nb[1],   \
            n_heads, n_tokens)
#define GDN_CONV_GATE_LAUNCH(D_, direct_)                                                                            \
        if (g->q8_0) { GDN_CONV_GATE_LAUNCH_Q(D_, direct_, true); } else { GDN_CONV_GATE_LAUNCH_Q(D_, direct_, false); }
        switch (D) {
            case 64:  if (direct) { GDN_CONV_GATE_LAUNCH(64,  true); } else { GDN_CONV_GATE_LAUNCH(64,  false); } break;
            case 128: if (direct) { GDN_CONV_GATE_LAUNCH(128, true); } else { GDN_CONV_GATE_LAUNCH(128, false); } break;
            case 256: if (direct) { GDN_CONV_GATE_LAUNCH(256, true); } else { GDN_CONV_GATE_LAUNCH(256, false); } break;
            default:  GGML_ABORT("unsupported head size %d", D);
        }
#undef GDN_CONV_GATE_LAUNCH
#undef GDN_CONV_GATE_LAUNCH_Q
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#define GDN_CONV_LAUNCH(D_, direct_)                                                                                 \
    gdn_conv_f32<D_, direct_><<<grid, D_, 0, ctx.stream()>>>(GDN_CONV_ARGS_HOST)
    switch (D) {
        case 64:  if (direct) { GDN_CONV_LAUNCH(64,  true); } else { GDN_CONV_LAUNCH(64,  false); } break;
        case 128: if (direct) { GDN_CONV_LAUNCH(128, true); } else { GDN_CONV_LAUNCH(128, false); } break;
        case 256: if (direct) { GDN_CONV_LAUNCH(256, true); } else { GDN_CONV_LAUNCH(256, false); } break;
        default:  GGML_ABORT("unsupported head size %d", D);
    }
#undef GDN_CONV_LAUNCH
#undef GDN_CONV_ARGS_HOST
    CUDA_CHECK(cudaGetLastError());
}
