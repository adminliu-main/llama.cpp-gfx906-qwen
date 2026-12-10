#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// TOP_K -> TOP_K_MASK of one row at node i in one kernel (the lightning indexer of qwen4exp during decode): returns the
// number of nodes to skip (1), or 0 if not applicable. GGML_CUDA_DISABLE_TOP_K_MASK_FUSION turns it off.
int ggml_cuda_try_top_k_mask_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
