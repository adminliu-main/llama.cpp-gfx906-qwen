#include "gdn-gate.cuh"

#include <cstdint>

static constexpr int GDN_GATE_BLOCK_SIZE = 256;

// One block per (head, token).
template <int block_size, bool q8_0>
static __global__ void gdn_gate_f32(const float * __restrict__ x,
                                    const char * __restrict__  w_alpha,
                                    const char * __restrict__  w_beta,
                                    const float * __restrict__ dt,
                                    const float * __restrict__ a,
                                    float * __restrict__       gate,
                                    float * __restrict__       beta,
                                    const int                  ncols4,
                                    const int64_t              nb1_x,
                                    const int64_t              nb1_alpha,
                                    const int64_t              nb1_beta) {
    gdn_gate_block<block_size, q8_0>(x, w_alpha, w_beta, dt, a, gate, beta, ncols4, nb1_x, nb1_alpha, nb1_beta,
                               blockIdx.x, blockIdx.y, gridDim.x);
}

bool ggml_cuda_gdn_gate_supported(const ggml_tensor * x, const ggml_tensor * w_alpha, const ggml_tensor * w_beta) {
    const auto aligned16 = [](const void * p) { return ((uintptr_t) p) % 16 == 0; };
    return x->type == GGML_TYPE_F32 && w_alpha->type == GGML_TYPE_F32 && w_beta->type == GGML_TYPE_F32 &&
           x->ne[0] % 4 == 0 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && aligned16(x->data) &&
           x->ne[1] <= GGML_CUDA_GDN_GATE_MAX_TOKENS && x->ne[2] == 1 && x->ne[3] == 1 &&
           w_alpha->nb[0] == sizeof(float) && w_beta->nb[0] == sizeof(float) &&
           w_alpha->nb[1] % 16 == 0 && w_beta->nb[1] % 16 == 0 &&
           aligned16(w_alpha->data) && aligned16(w_beta->data);
}

bool ggml_cuda_gdn_gate_q8_0_supported(const ggml_tensor * x, const ggml_tensor * w) {
    return x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_Q8_0 &&
           x->ne[0] % QK8_0 == 0 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && ((uintptr_t) x->data) % 16 == 0 &&
           x->ne[1] <= GGML_CUDA_GDN_GATE_MAX_TOKENS && x->ne[2] == 1 && x->ne[3] == 1 &&
           w->ne[0] == x->ne[0] && w->nb[0] == sizeof(block_q8_0) && ((uintptr_t) w->data) % 2 == 0 && w->nb[1] % 2 == 0;
}

void ggml_cuda_op_gdn_gate(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_gate_args & g) {
    const int n_heads  = (int) g.n_heads;
    const int n_tokens = (int) g.x->ne[1];
    GGML_ASSERT(ggml_nelements(g.gate) == n_heads*n_tokens && ggml_nelements(g.beta) == n_heads*n_tokens);
    GGML_ASSERT(ggml_nelements(g.dt) == n_heads && ggml_nelements(g.a) == n_heads);

    const dim3 grid(n_heads, n_tokens, 1);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, GDN_GATE_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float *) g.x->data, (const char *) g.w_alpha->data + g.alpha_offs, (const char *) g.w_beta->data + g.beta_offs,
            (const float *) g.dt->data, (const float *) g.a->data, (float *) g.gate->data, (float *) g.beta->data,
            (int) (g.x->ne[0] / 4), g.x->nb[1], g.w_alpha->nb[1], g.w_beta->nb[1]);
    };
    if (g.q8_0) {
        launch(gdn_gate_f32<GDN_GATE_BLOCK_SIZE, true>);
    } else {
        launch(gdn_gate_f32<GDN_GATE_BLOCK_SIZE, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}
