#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// q8_1 copies of mul_mat_vec_q inputs reused within a graph evaluation, see ggml_backend_cuda_context::q8_1_cache:
// reset at the start of an evaluation, invalidated by every node that writes over a cached input
void ggml_cuda_q8_1_cache_reset(ggml_backend_cuda_context & ctx);
void ggml_cuda_q8_1_cache_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// claim a slot for the q8_1 copy of t, written by its producer: the slot survives the invalidation by that producer
// (ggml_cuda_q8_1_cache_unpin ends this); nullptr if t is not cached
void * ggml_cuda_q8_1_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * t, cudaStream_t stream);
void ggml_cuda_q8_1_cache_unpin(ggml_backend_cuda_context & ctx);

// MUL_MAT_ID (src0, src1, ids -> dst) of one token on mul_mat_vec_q with the shared expert down projection (sh_w x sh_src1
// -> sh_dst) in the same launch (ggml_cuda_mm_fusion_args_host::shared_src1); GCN only
bool ggml_cuda_mmvq_shared_down_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const ggml_tensor * sh_w, const ggml_tensor * sh_src1, const ggml_tensor * sh_dst);

// the q8_1 copy of the contiguous f32 matrix t for mul_mat_vec_q from the cache, quantized now if it is not there yet;
// nullptr if t is not cached
const void * ggml_cuda_q8_1_cache_get_or_quantize(ggml_backend_cuda_context & ctx, const ggml_tensor * t, cudaStream_t stream);

// zeroed block counters for the kernels that write a q8_1 copy of their output; nullptr if not yet allocated during a
// stream capture
unsigned int * ggml_cuda_q8_1_counters(ggml_backend_cuda_context & ctx, cudaStream_t stream);

// n (2 or 3) MUL_MATs of one column that read the same f32 vector (src[1]) with rows of 2048 values (Q4_K/Q5_K/Q6_K/Q8_0
// first, Q4_K/Q6_K/Q8_0 for the others, the third of the type of the second) in one launch; GCN only
bool ggml_cuda_mmvq_multi_supported(const ggml_tensor * const * mm, int n);

// a single column MUL_MAT (Q4_K/Q5_K/Q6_K, the shapes of mul_mat_vec_q_gcn_ks) and the SCALE (no bias) of its result in
// one launch that writes the SCALE; GCN only, GGML_CUDA_DISABLE_MMVQ_SCALE_FUSION switches it off
bool ggml_cuda_mmvq_ks_scale_supported(const ggml_tensor * mm, const ggml_tensor * sc);
void ggml_cuda_mul_mat_vec_q_ks_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * sc);
void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mm, int n);
