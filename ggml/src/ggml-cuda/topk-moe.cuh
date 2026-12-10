#include "common.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

// The shared expert gate/up/GLU of the same token, computed by extra blocks of the router kernel (GCN only): up and gate
// are contiguous, n_embd 2048 (8 256 value blocks per row) and of the same type (Q4_K, Q6_K or Q8_0), nrows % 32 == 0.
struct ggml_cuda_router_shexp {
    ggml_type      type;
    const void *   up;
    const void *   gate;
    const void *   y;           // block_q8_1: the input quantized
    float *        dst;         // the GLU, nrows floats
    void *         dst_q8_1;    // its q8_1 copy, or nullptr
    unsigned int * q8_1_counters;
    int            nrows;
    int            stride_row;  // in 256 value blocks
    ggml_glu_op    glu_op;
    float          glu_limit;
};

// f32 router matrix x vector of one token (logits = router_w x) + softmax top-k (the topk_moe fusion of the nodes after it)
// in one kernel; counter: a zeroed device counter, back to zero when the kernel is done. With shexp the same launch
// computes the shared expert gate/up/GLU (its q8_1 counters must not include counter).
void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router_w,
                                  const ggml_tensor *             x,
                                  ggml_tensor *                   logits,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args,
                                  unsigned int *                  counter,
                                  const ggml_cuda_router_shexp *  shexp = nullptr);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);
