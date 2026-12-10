#include "kpool-norm.cuh"
#include "convert.cuh"

#include <cstring>

static constexpr int KPOOL_NORM_D   = 128; // one float4 per thread of a 32 thread block, as rms_norm_f32 for 128 columns
static constexpr int KPOOL_NORM_MAX = 8;   // members per block

// one block of D/4 threads per new block r: member k is row idxs[r*kpool + k] of src (row stride s_src elements);
// returns the 4 normalized columns 4*tid .. 4*tid+3 of r
template <typename src_t, int kpool>
static __device__ __forceinline__ float4 kpool_norm_row(const src_t * __restrict__ src, const int32_t * __restrict__ idxs,
                                                        const float * __restrict__ w, const int64_t s_src,
                                                        const float scale, const float bias, const float eps) {
    constexpr int block_size = KPOOL_NORM_D/4;
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < kpool; ++k) {
        const src_t * row = src + (int64_t) idxs[r*kpool + k]*s_src + 4*tid;
        const float4 x = make_float4(ggml_cuda_cast<float>(row[0]), ggml_cuda_cast<float>(row[1]),
                                     ggml_cuda_cast<float>(row[2]), ggml_cuda_cast<float>(row[3]));
        if (k == 0) {
            v = x;
        } else {
            v.x = v.x + x.x; v.y = v.y + x.y; v.z = v.z + x.z; v.w = v.w + x.w;
        }
    }
    // scale_f32
    v.x = scale*v.x + bias; v.y = scale*v.y + bias; v.z = scale*v.z + bias; v.w = scale*v.w + bias;

    // rms_norm_f32<float, 32, 1, true, true> (vectorized, multiply fused)
    __shared__ float s_sum[32];
    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float rs = rsqrtf(tmp / KPOOL_NORM_D + eps);
    float4 o = make_float4(rs*v.x, rs*v.y, rs*v.z, rs*v.w);
    const float4 m = ((const float4 *) w)[tid];
    o.x *= m.x; o.y *= m.y; o.z *= m.z; o.w *= m.w;
    return o;
}

template <typename src_t, int kpool>
static __global__ void kpool_norm_f32(const src_t * __restrict__ src, const int32_t * __restrict__ idxs,
                                      const float * __restrict__ w, float * __restrict__ dst, const int64_t s_src,
                                      const float scale, const float bias, const float eps) {
    const float4 o = kpool_norm_row<src_t, kpool>(src, idxs, w, s_src, scale, bias, eps);
    ((float4 *) (dst + (int64_t) blockIdx.x*KPOOL_NORM_D))[threadIdx.x] = o;
}

// the multi-section rope of rope.cu (rope_multi, forward), copied so that the math stays the same
struct kpool_rope_args {
    const int32_t * pos;          // 4*n_new positions
    const float *   freq_factors; // or nullptr
    const int64_t * rows;         // set_rows destination row of each r
    void *          dst;          // set_rows destination
    int64_t         s_dst;        // its row stride in elements
    int             n_dims;
    int             n_offs;
    int             nchannels;    // n_new
    float           theta_scale;
    float           freq_scale;
    float           ext_factor;
    float           attn_factor;
    float           corr_dims[2];
    int             sections[4];
    bool            is_imrope;
};

static __device__ float kpool_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ void kpool_rope_yarn(const float theta_extrap, const float freq_scale, const float corr0, const float corr1,
                                       const int64_t i0, const float ext_factor, float mscale,
                                       float & cos_theta, float & sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = kpool_rope_yarn_ramp(corr0, corr1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

static __device__ __forceinline__ int kpool_mrope_pos_idx(const int iw, const int channel, const int nchannels,
                                                          const int * sections, const bool is_imrope) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[1] + sections[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

// as kpool_norm_f32, then rope_multi of the normalized row and set_rows of the result into row rows[r] of dst;
// D/2 threads, one rotated pair (or copied pair of columns) each: the angle does not depend on the row, so it is
// computed while the member rows load, the first D/4 threads then pool and normalize the row as kpool_norm_f32
template <typename src_t, int kpool, typename dst_t>
static __global__ void kpool_norm_rope_f32(const src_t * __restrict__ src, const int32_t * __restrict__ idxs,
                                           const float * __restrict__ w, const int64_t s_src,
                                           const float scale, const float bias, const float eps, const kpool_rope_args a) {
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const int i0  = 2*tid;

    const bool rot = i0 >= a.n_offs && i0 < a.n_offs + a.n_dims;
    const int  iw  = i0 - a.n_offs;
    float cos_theta = 1.0f;
    float sin_theta = 0.0f;
    if (rot) {
        const float theta_base  = a.pos[kpool_mrope_pos_idx(iw, r, a.nchannels, a.sections, a.is_imrope)] * powf(a.theta_scale, iw / 2.0f);
        const float freq_factor = a.freq_factors ? a.freq_factors[iw/2] : 1.0f;
        kpool_rope_yarn(theta_base/freq_factor, a.freq_scale, a.corr_dims[0], a.corr_dims[1], iw, a.ext_factor, a.attn_factor,
                        cos_theta, sin_theta);
    }

    __shared__ float s_o[KPOOL_NORM_D];
    if (tid < KPOOL_NORM_D/4) {
        ((float4 *) s_o)[tid] = kpool_norm_row<src_t, kpool>(src, idxs, w, s_src, scale, bias, eps);
    }
    __syncthreads();

    dst_t * drow = (dst_t *) a.dst + a.rows[r]*a.s_dst;
    if (!rot) {
        drow[i0 + 0] = ggml_cuda_cast<dst_t>(s_o[i0 + 0]);
        drow[i0 + 1] = ggml_cuda_cast<dst_t>(s_o[i0 + 1]);
        return;
    }
    const float x0 = s_o[a.n_offs + iw/2];
    const float x1 = s_o[a.n_offs + iw/2 + a.n_dims/2];

    drow[a.n_offs + iw/2]              = ggml_cuda_cast<dst_t>(x0*cos_theta - x1*sin_theta);
    drow[a.n_offs + iw/2 + a.n_dims/2] = ggml_cuda_cast<dst_t>(x0*sin_theta + x1*cos_theta);
}

static const ggml_tensor * kpool_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool kpool_is_view_like(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_NONE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// next node from j on that is not a view, or n_nodes
static int kpool_next(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && kpool_is_view_like(cgraph->nodes[j])) {
        ++j;
    }
    return j;
}

// every node after i reading t (directly or through views) is a view or the node `consumer`, and no view of t is an output
static bool kpool_only_reader(const ggml_cgraph * cgraph, int i, const ggml_tensor * t, const ggml_tensor * consumer) {
    for (int n = i + 1; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * u = cgraph->nodes[n];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = u->src[s];
            while (x != nullptr && x != t && x->view_src != nullptr) {
                x = x->view_src;
            }
            if (x != t) {
                continue;
            }
            if (kpool_is_view_like(u) ? (u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 : u != consumer) {
                return false;
            }
        }
    }
    return true;
}

// the nodes after the mul at jm: (views) rope_multi (views) set_rows; returns the index of the set_rows, or 0
static int kpool_try_rope_set_rows(const ggml_cgraph * cgraph, const int jm, const ggml_tensor * src, const int64_t n_new,
                                   kpool_rope_args & ra, const ggml_tensor * & set_rows) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_KPOOL_ROPE_FUSION") != nullptr;
    if (disabled) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[jm];
    const int64_t D = KPOOL_NORM_D;

    const int jr = kpool_next(cgraph, jm + 1);
    if (jr >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rope = cgraph->nodes[jr];
    if (rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) ||
        (rope->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * x   = rope->src[0];
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (x->data != mul->data || kpool_root(x) != mul || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        x->ne[0] != D || x->ne[1] != 1 || x->ne[2] != n_new || x->ne[3] != 1 ||
        pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || ggml_nelements(pos) != 4*n_new ||
        (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff)))) {
        return 0;
    }
    const int32_t * rp = (const int32_t *) rope->op_params;
    const int n_dims = rp[1];
    const int mode   = rp[2];
    const int n_offs = rp[15];
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    if (!is_mrope || mode == GGML_ROPE_TYPE_VISION || (mode & GGML_ROPE_TYPE_NEOX) || n_dims <= 0 || n_dims % 2 != 0 ||
        n_offs < 0 || n_offs % 2 != 0 || n_offs + n_dims > D || (ff != nullptr && ggml_nelements(ff) < n_dims/2)) {
        return 0;
    }

    const int js = kpool_next(cgraph, jr + 1);
    if (js >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * sr   = cgraph->nodes[js];
    const ggml_tensor * vals = sr->src[0];
    const ggml_tensor * rows = sr->src[1];
    if (sr->op != GGML_OP_SET_ROWS || (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) ||
        vals->data != rope->data || kpool_root(vals) != rope || vals->type != GGML_TYPE_F32 || !ggml_is_contiguous(vals) ||
        vals->ne[0] != D || vals->ne[1] != n_new || vals->ne[2] != 1 || vals->ne[3] != 1 ||
        rows->type != GGML_TYPE_I64 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != n_new ||
        sr->ne[0] != D || sr->ne[2] != 1 || sr->ne[3] != 1 || sr->nb[0] != ggml_type_size(sr->type) ||
        sr->nb[1] % ggml_type_size(sr->type) != 0) {
        return 0;
    }
    // the kernel reads the member rows of src while it writes the rows of sr: they must not overlap
    if (kpool_root(sr) == kpool_root(src)) {
        const ggml_tensor * root = kpool_root(sr);
        const int64_t row = sr->nb[1];
        if (src->nb[1] != row) {
            return 0;
        }
        const int64_t c_src = ((const char *) src->data - (const char *) root->data) % row;
        const int64_t c_dst = ((const char *) sr->data  - (const char *) root->data) % row;
        const int64_t l_src = D*ggml_type_size(src->type);
        const int64_t l_dst = D*ggml_type_size(sr->type);
        if (c_src + l_src > row || c_dst + l_dst > row || (c_src < c_dst + l_dst && c_dst < c_src + l_src)) {
            return 0;
        }
    }
    if (!kpool_only_reader(cgraph, jm, mul, rope) || !kpool_only_reader(cgraph, jr, rope, sr)) {
        return 0;
    }

    float freq_base;
    float beta_fast;
    float beta_slow;
    memcpy(&freq_base,      rp +  5, sizeof(float));
    memcpy(&ra.freq_scale,  rp +  6, sizeof(float));
    memcpy(&ra.ext_factor,  rp +  7, sizeof(float));
    memcpy(&ra.attn_factor, rp +  8, sizeof(float));
    memcpy(&beta_fast,      rp +  9, sizeof(float));
    memcpy(&beta_slow,      rp + 10, sizeof(float));
    memcpy(ra.sections,     rp + 11, sizeof(int)*4);
    if (ra.sections[0] + ra.sections[1] + ra.sections[2] + ra.sections[3] <= 0) {
        return 0;
    }
    const int n_ctx_orig = rp[4];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), ra.corr_dims);

    ra.pos          = (const int32_t *) pos->data;
    ra.freq_factors = ff ? (const float *) ff->data : nullptr;
    ra.rows         = (const int64_t *) rows->data;
    ra.dst          = sr->data;
    ra.s_dst        = sr->nb[1] / ggml_type_size(sr->type);
    ra.n_dims       = n_dims;
    ra.n_offs       = n_offs;
    ra.nchannels    = (int) n_new;
    ra.theta_scale  = powf(freq_base, -2.0f / n_dims);
    ra.is_imrope    = mode == GGML_ROPE_TYPE_IMROPE;
    set_rows = sr;
    return js;
}

int ggml_cuda_try_kpool_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_KPOOL_NORM_FUSION") != nullptr;
    const ggml_tensor * g = cgraph->nodes[i];
    if (disabled || g->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const ggml_tensor * src  = g->src[0];
    const ggml_tensor * idxs = g->src[1];
    const int64_t D = g->ne[0];
    if (D != KPOOL_NORM_D || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) || g->ne[2] != 1 || g->ne[3] != 1 ||
        (src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32) || src->ne[0] != D ||
        src->nb[0] != ggml_type_size(src->type) || src->nb[1] % ggml_type_size(src->type) != 0 ||
        src->ne[2] != 1 || src->ne[3] != 1 || ((uintptr_t) src->data) % 8 != 0 || src->nb[1] % 8 != 0 ||
        idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(idxs) || ggml_nelements(idxs) != g->ne[1] ||
        (g->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    // cont(slice 0), add(prev, slice k) for k = 1 .. kpool-1, scale, rms_norm, mul
    int j = kpool_next(cgraph, i + 1);
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONT) {
        return 0;
    }
    const ggml_tensor * c  = cgraph->nodes[j];
    const ggml_tensor * s0 = c->src[0];
    const int64_t n_new = s0->ne[1];
    if (n_new < 1 || g->ne[1] % n_new != 0) {
        return 0;
    }
    const int64_t kpool = g->ne[1] / n_new;
    // slice k: rows[:, k] of rows = reshape(g, D, kpool, n_new)
    const auto is_slice = [&](const ggml_tensor * s, const int64_t k) {
        return s->type == GGML_TYPE_F32 && s->ne[0] == D && s->ne[1] == n_new && s->ne[2] == 1 && s->ne[3] == 1 &&
               s->nb[0] == sizeof(float) && (n_new == 1 || s->nb[1] == kpool*g->nb[1]) &&
               s->data == (const char *) g->data + k*g->nb[1];
    };
    if (kpool < 2 || kpool > KPOOL_NORM_MAX || !is_slice(s0, 0) || !ggml_node_has_n_uses(cgraph, j, 1) ||
        c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c)) {
        return 0;
    }
    const ggml_tensor * prev = c;
    for (int64_t k = 1; k < kpool; ++k) {
        j = kpool_next(cgraph, j + 1);
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * a = cgraph->nodes[j];
        if (a->op != GGML_OP_ADD || a->src[0] != prev || !is_slice(a->src[1], k) || a->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(a, c) || !ggml_is_contiguous(a) || !ggml_node_has_n_uses(cgraph, j, 1)) {
            return 0;
        }
        prev = a;
    }
    j = kpool_next(cgraph, j + 1);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * scl = cgraph->nodes[j];
    if (scl->op != GGML_OP_SCALE || scl->src[0] != prev || !ggml_is_contiguous(scl) || !ggml_node_has_n_uses(cgraph, j, 1)) {
        return 0;
    }
    const int jn = kpool_next(cgraph, j + 1);
    if (jn + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * norm = cgraph->nodes[jn];
    ggml_tensor *       mul  = cgraph->nodes[jn + 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != scl || !ggml_node_has_n_uses(cgraph, jn, 1) ||
        mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm) || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mul, norm) || !ggml_is_contiguous(mul) || ggml_nrows(mul) != n_new) {
        return 0;
    }
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != D || ((uintptr_t) w->data) % 16 != 0 ||
        ((uintptr_t) mul->data) % 16 != 0) {
        return 0;
    }
    // the gathered rows (g and its views) must have no other reader: every node reading g or a view of it is one of ours
    for (int n = i + 1; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (kpool_is_view_like(t) || t == c) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = t->src[s];
            while (x != nullptr && x != g && x->view_src != nullptr) {
                x = x->view_src;
            }
            if (x == g && !(t->op == GGML_OP_ADD && n <= j)) {
                return 0;
            }
        }
    }

    float scale;
    float bias;
    float eps;
    memcpy(&scale, (const float *) scl->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scl->op_params + 1, sizeof(float));
    memcpy(&eps,   norm->op_params, sizeof(float));

    if (kpool != 2 && kpool != 3 && kpool != 4 && kpool != 8) {
        return 0;
    }

    const int64_t s_src = src->nb[1] / ggml_type_size(src->type);
    const int32_t * id = (const int32_t *) idxs->data;
    const float * wd = (const float *) w->data;
    cudaStream_t stream = ctx.stream();

    // optionally the rope of the normalized rows and the set_rows of the result into the cache, see qwen4exp:
    //   reshape_3d(mul, D, 1, n_new) -> rope_multi(pos) -> reshape_2d -> set_rows(cache view, rows)
    kpool_rope_args ra;
    const ggml_tensor * set_rows = nullptr;
    const int js = kpool_try_rope_set_rows(cgraph, jn + 1, src, n_new, ra, set_rows);
    if (js > 0) {
        const auto go = [&](auto src_tag, auto kp_tag, auto dst_tag) {
            using src_t = decltype(src_tag);
            using dst_t = decltype(dst_tag);
            constexpr int kp = decltype(kp_tag)::value;
            kpool_norm_rope_f32<src_t, kp, dst_t><<<(unsigned) n_new, KPOOL_NORM_D/2, 0, stream>>>(
                (const src_t *) src->data, id, wd, s_src, scale, bias, eps, ra);
        };
        const auto go_dst = [&](auto src_tag, auto kp_tag) {
            if (set_rows->type == GGML_TYPE_F16) {
                go(src_tag, kp_tag, half{});
            } else {
                go(src_tag, kp_tag, float{});
            }
        };
        const auto go_kp = [&](auto src_tag) {
            switch (kpool) {
                case 2: go_dst(src_tag, std::integral_constant<int, 2>{}); break;
                case 3: go_dst(src_tag, std::integral_constant<int, 3>{}); break;
                case 4: go_dst(src_tag, std::integral_constant<int, 4>{}); break;
                case 8: go_dst(src_tag, std::integral_constant<int, 8>{}); break;
                default: GGML_ABORT("unexpected kpool");
            }
        };
        if (src->type == GGML_TYPE_F16) {
            go_kp(half{});
        } else {
            go_kp(float{});
        }
        CUDA_CHECK(cudaGetLastError());
        return js - i;
    }

    float * dd = (float *) mul->data;
    const auto go = [&](auto src_tag, auto kp_tag) {
        using src_t = decltype(src_tag);
        constexpr int kp = decltype(kp_tag)::value;
        kpool_norm_f32<src_t, kp><<<(unsigned) n_new, KPOOL_NORM_D/4, 0, stream>>>(
            (const src_t *) src->data, id, wd, dd, s_src, scale, bias, eps);
    };
    const auto go_kp = [&](auto src_tag) {
        switch (kpool) {
            case 2: go(src_tag, std::integral_constant<int, 2>{}); break;
            case 3: go(src_tag, std::integral_constant<int, 3>{}); break;
            case 4: go(src_tag, std::integral_constant<int, 4>{}); break;
            case 8: go(src_tag, std::integral_constant<int, 8>{}); break;
            default: GGML_ABORT("unexpected kpool");
        }
    };
    if (src->type == GGML_TYPE_F16) {
        go_kp(half{});
    } else {
        go_kp(float{});
    }
    CUDA_CHECK(cudaGetLastError());
    return jn + 1 - i;
}
