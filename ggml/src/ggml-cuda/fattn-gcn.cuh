#include "common.cuh"

// single-token decode for GCN: f16 K/V, head size 256, 8 Q heads per KV head
bool ggml_cuda_flash_attn_ext_gcn_supported(int cc, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_gcn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// prefill over a sparse selection (op param n_kv_max), see fattn-gcn.cu
bool ggml_cuda_flash_attn_ext_gcn_sparse_supported(int cc, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_gcn_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
