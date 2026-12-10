#include "mmvq.cuh"
#include "mmvq-gcn.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_K:
                return ne11 <= 7;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// Types whose ncols_dst == 1 launch shape was tuned on GCN (gfx906, Radeon Pro Vega II).
static constexpr __host__ __device__ bool mmvq_gcn_tuned_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                if (mmvq_gcn_tuned_type(type)) {
                    // one wave per block, several rows per wave; two waves only once K is long (halve_iters)
                    return halve_iters ? 2 : 1;
                }
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GCN && ncols_dst == 1 && mmvq_gcn_tuned_type(type)) {
        // short rows leave most of a 64-wide wave idle, so give each wave more rows
        return small_k ? 4 : 2;
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}


template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (has_fusion && ncols_dst == 1) {
        if (fusion.dst_q8_1 != nullptr) {
            mmvq_store_q8_1<rows_per_cuda_block>(fusion, dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0);
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

#if defined(GGML_USE_HIP)

// rows_per_pass*npass consecutive rows per block; grid as for mul_mat_vec_q with ncols_dst == 1. With glu the gate is
// fused (fusion.gate, and the shared expert in the last blockIdx.y if fusion.shared_up), and dst may get a q8_1 copy.
// With sh_type != GGML_TYPE_COUNT (no glu) blockIdx.y 0 is the shared expert down projection next to the routed ones
// (blockIdx.y - 1; first, so that its blocks do not queue up at the end): fusion.shared_up of type sh_type (same shape),
// input fusion.shared_y, output fusion.shared_dst.
template <ggml_type type, int rows_per_pass, int npass, bool glu, bool single_pass, ggml_type sh_type = GGML_TYPE_COUNT>
__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_q_gcn(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr, const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint3 channel_ratio,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst) {
    using block = typename mmvq_gcn<type>::block;
    constexpr int rows_per_block = rows_per_pass*npass;
    constexpr int lanes_per_row  = 64 / rows_per_pass;
    constexpr int nmat           = glu ? 2 : 1;

    if constexpr (sh_type != GGML_TYPE_COUNT) {
        static_assert(!glu, "the shared expert gate/up has its own fusion");
        if (blockIdx.y == 0) {
            using sh_block = typename mmvq_gcn<sh_type>::block;
            const int row0 = rows_per_block*blockIdx.x;
            const sh_block * xs[1] = { (const sh_block *) fusion.shared_up };
            float sum[1][npass];
            ggml_cuda_pdl_sync();
            mmvq_gcn_rows<sh_type, rows_per_pass, npass, 1, single_pass>(
                xs, (const block_q8_1 *) fusion.shared_y, ncols_x / QK_K, fusion.shared_stride_row, row0, nrows_x - 1, sum);
            ggml_cuda_pdl_lc();
            const int rr = threadIdx.x / lanes_per_row;
            const int li = threadIdx.x % lanes_per_row;
#pragma unroll
            for (int p = 0; p < npass; ++p) {
                const int r = p*rows_per_pass + rr;
                if (li == p && row0 + r < (int) nrows_x) {
                    fusion.shared_dst[row0 + r] = sum[0][p];
                }
            }
            return;
        }
    }

    const void * vx  = vx_ptr;
    float      * dst = dst_ptr;

    const bool shared_expert = glu && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : sh_type != GGML_TYPE_COUNT ? blockIdx.y - 1 : blockIdx.y;
    if (shared_expert) {
        vx  = fusion.shared_up;
        dst = fusion.shared_dst;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids_ptr ? ids_ptr[channel_dst] : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y = ids_ptr ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    const int row0 = rows_per_block*blockIdx.x;
    const block_q8_1 * y = (const block_q8_1 *) vy_ptr + channel_y*stride_channel_y;
    const size_t x_offset = (size_t) channel_x*stride_channel_x;

    // sum[0]: x, sum[1]: gate
    const block * xs[nmat];
    xs[0] = (const block *) vx + x_offset;
    if constexpr (glu) {
        xs[1] = (const block *) (shared_expert ? fusion.shared_gate : fusion.gate) + x_offset;
    }
    float sum[nmat][npass];
    mmvq_gcn_rows<type, rows_per_pass, npass, nmat, single_pass>(xs, y, ncols_x / QK_K, stride_row_x, row0, nrows_x - 1, sum);
    ggml_cuda_pdl_lc();

    // lane p of each row group writes the row of pass p
    const int lane = threadIdx.x;
    const int rr   = lane / lanes_per_row;
    const int li   = lane % lanes_per_row;
    dst += channel_dst*stride_channel_dst + row0;
#pragma unroll
    for (int p = 0; p < npass; ++p) {
        const int r = p*rows_per_pass + rr;
        if (li == p && row0 + r < (int) nrows_x) {
            float result = sum[0][p];
            if constexpr (!glu && sh_type == GGML_TYPE_COUNT) {
                if (fusion.x_bias != nullptr) {
                    result += ((const float *) fusion.x_bias)[channel_dst*stride_channel_dst + row0 + r];
                }
            }
            if constexpr (glu) {
                const float g = sum[nmat - 1][p];
                switch (fusion.glu_op) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(g);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(g);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(g, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(g, result, fusion.glu_limit);
                        break;
                    default:
                        result = result * g;
                        break;
                }
            }
            dst[r] = result;
        }
    }

    if constexpr (glu) {
        if (fusion.dst_q8_1 != nullptr) {
            mmvq_store_q8_1<rows_per_block>(fusion, dst, channel_dst*stride_channel_dst + row0);
        }
    }
}

// one column, no fusion, long rows and few of them (the qwen4exp hyper-connection down projection: K 8192, 260 rows):
// 2 rows per block as mul_mat_vec_q_gcn<type, 1, 2>, the K range split over nwaves waves (one pass of 8 blocks each when
// single_pass), the partial sums added in wave order through LDS. GGML_CUDA_DISABLE_MMVQ_GCN_KSPLIT switches it off.
template <ggml_type type, int nwaves, bool single_pass>
__launch_bounds__(64*nwaves, 1)
static __global__ void mul_mat_vec_q_gcn_ks(
        const void * vx, const void * vy, float * dst, const uint32_t blocks_per_wave, const uint32_t nrows_x,
        const uint32_t stride_row_x, const float scale) {
    using block = typename mmvq_gcn<type>::block;
    const int w    = threadIdx.x / 64;
    const int row0 = 2*blockIdx.x;
    const block * xs[1] = { (const block *) vx + w*blocks_per_wave };
    const block_q8_1 * y = (const block_q8_1 *) vy + w*blocks_per_wave*(QK_K/QK8_1);

    ggml_cuda_pdl_sync();
    float sum[1][2];
    mmvq_gcn_rows<type, 1, 2, 1, single_pass>(xs, y, blocks_per_wave, stride_row_x, row0, nrows_x - 1, sum);
    ggml_cuda_pdl_lc();

    __shared__ float s_sum[nwaves][2];
    if (threadIdx.x % 64 == 0) {
        s_sum[w][0] = sum[0][0];
        s_sum[w][1] = sum[0][1];
    }
    __syncthreads();
    if (threadIdx.x < 2 && row0 + (int) threadIdx.x < (int) nrows_x) {
        float r = s_sum[0][threadIdx.x];
#pragma unroll
        for (int k = 1; k < nwaves; ++k) {
            r += s_sum[k][threadIdx.x];
        }
        dst[row0 + threadIdx.x] = r * scale;
    }
}

// waves of mul_mat_vec_q_gcn_ks for rows of blocks_per_row 256 value blocks, 0 if it does not cover the shape
static int mul_mat_vec_q_gcn_ks_nwaves(const int64_t ncols_x, const int64_t nrows_x) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN_KSPLIT") != nullptr;
    // at most this many rows (GGML_CUDA_MMVQ_GCN_KSPLIT_ROWS): above, 2 rows per wave already fill the GPU
    static const int max_rows = getenv("GGML_CUDA_MMVQ_GCN_KSPLIT_ROWS") ? atoi(getenv("GGML_CUDA_MMVQ_GCN_KSPLIT_ROWS")) : 1024;
    const int64_t blocks_per_row = ncols_x / QK_K;
    if (disabled || nrows_x > max_rows || ncols_x % QK_K != 0 || blocks_per_row < 16 || blocks_per_row % 8 != 0) {
        return 0;
    }
    if (blocks_per_row % 32 == 0) {
        return 4;
    }
    if (blocks_per_row == 16) {
        return 2;
    }
    // 8*odd blocks: one pass of 8 blocks per wave
    const int64_t nwaves = blocks_per_row / 8;
    return nwaves == 3 || nwaves == 5 || nwaves == 6 || nwaves == 7 ? (int) nwaves : 0;
}

// dst = scale * x . y (scale 1.0f exactly the product)
template <ggml_type type>
static void mul_mat_vec_q_gcn_ks_launch(const void * vx, const void * vy, float * dst, const int ncols_x, const int nrows_x,
        const int stride_row_x, const float scale, cudaStream_t stream) {
    const int blocks_per_row = ncols_x / QK_K;
    const int nwaves = mul_mat_vec_q_gcn_ks_nwaves(ncols_x, nrows_x);
    const dim3 grid((nrows_x + 1) / 2);
    const auto go = [&](auto kernel) {
        const ggml_cuda_kernel_launch_params launch_params(grid, dim3(64*nwaves, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, dst, (uint32_t) (blocks_per_row / nwaves), (uint32_t) nrows_x,
                                (uint32_t) stride_row_x, scale);
    };
    switch (nwaves) {
        case 2: go(mul_mat_vec_q_gcn_ks<type, 2, true>); break;
        case 3: go(mul_mat_vec_q_gcn_ks<type, 3, true>); break;
        case 4:
            if (blocks_per_row == 32) {
                go(mul_mat_vec_q_gcn_ks<type, 4, true>);
            } else {
                go(mul_mat_vec_q_gcn_ks<type, 4, false>);
            }
            break;
        case 5: go(mul_mat_vec_q_gcn_ks<type, 5, true>); break;
        case 6: go(mul_mat_vec_q_gcn_ks<type, 6, true>); break;
        case 7: go(mul_mat_vec_q_gcn_ks<type, 7, true>); break;
        default: GGML_ABORT("mul_mat_vec_q_gcn_ks: bad shape");
    }
}

template <ggml_type type>
static bool mul_mat_vec_q_gcn_ks_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int nchannels_dst, const int nsamples_dst,
        cudaStream_t stream) {
    if (ids != nullptr || nchannels_dst != 1 || nsamples_dst != 1 ||
            fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr || fusion.shared_up != nullptr ||
            fusion.dst_q8_1 != nullptr || fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
            mul_mat_vec_q_gcn_ks_nwaves(ncols_x, nrows_x) == 0) {
        return false;
    }
    mul_mat_vec_q_gcn_ks_launch<type>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, 1.0f, stream);
    return true;
}

// up to 3 single column mat-vecs with rows of 8 256 value blocks (n_embd 2048) that read the same q8_1 vector in one
// launch (q/k/v of attention, qkv/z of the Gated DeltaNet): blocks [0, seg[0].nblocks) do matrix 0, the next ones
// matrix 1, then matrix 2 (tc == GGML_TYPE_COUNT: no matrix 2); 2 rows per block as mul_mat_vec_q_gcn<type, 1, 2>
struct mmvq_gcn_multi_seg {
    const void * x;
    float      * dst;
    int          nrows;
    int          nblocks;
    uint32_t     stride_row; // in mmvq_gcn<type>::block
};
struct mmvq_gcn_multi_args {
    mmvq_gcn_multi_seg seg[3];
};

template <ggml_type type>
static __device__ __forceinline__ void mmvq_gcn_multi_rows(const mmvq_gcn_multi_seg & sg, const block_q8_1 * y, const int blk) {
    using block = typename mmvq_gcn<type>::block;
    const block * xs[1] = { (const block *) sg.x };
    const int row0 = 2*blk;
    float sum[1][2];
    mmvq_gcn_rows<type, 1, 2, 1, true>(xs, y, 8, sg.stride_row, row0, sg.nrows - 1, sum);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (threadIdx.x == p && row0 + p < sg.nrows) {
            sg.dst[row0 + p] = sum[0][p];
        }
    }
}

template <ggml_type ta, ggml_type tb, ggml_type tc>
__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_q_gcn_multi(const mmvq_gcn_multi_args args, const block_q8_1 * __restrict__ y) {
    int blk = blockIdx.x;
    if (blk < args.seg[0].nblocks) {
        mmvq_gcn_multi_rows<ta>(args.seg[0], y, blk);
        return;
    }
    blk -= args.seg[0].nblocks;
    if constexpr (tc != GGML_TYPE_COUNT) {
        if (blk >= args.seg[1].nblocks) {
            mmvq_gcn_multi_rows<tc>(args.seg[2], y, blk - args.seg[1].nblocks);
            return;
        }
    }
    mmvq_gcn_multi_rows<tb>(args.seg[1], y, blk);
}
#endif // defined(GGML_USE_HIP)

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

#if defined(GGML_USE_HIP)
template <ggml_type type, int rows_per_pass, bool single_pass>
static void mul_mat_vec_q_gcn_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint3 channel_ratio,
        const uint32_t stride_row_x, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const int nchannels_dst, cudaStream_t stream) {
    constexpr int npass          = 2; // measured on gfx906: 1 and 4 are slower
    constexpr int rows_per_block = rows_per_pass*npass;
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst + (fusion.shared_up != nullptr), 1);
    const dim3 block_dims(64, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    if (fusion.gate == nullptr && fusion.shared_up != nullptr) {
        const auto launch_sh = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y,
                channel_ratio, stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst);
        };
        switch (fusion.shared_type) {
            case GGML_TYPE_Q4_K: launch_sh(mul_mat_vec_q_gcn<type, rows_per_pass, npass, false, single_pass, GGML_TYPE_Q4_K>); break;
            case GGML_TYPE_Q6_K: launch_sh(mul_mat_vec_q_gcn<type, rows_per_pass, npass, false, single_pass, GGML_TYPE_Q6_K>); break;
            case GGML_TYPE_Q8_0: launch_sh(mul_mat_vec_q_gcn<type, rows_per_pass, npass, false, single_pass, GGML_TYPE_Q8_0>); break;
            default: GGML_ABORT("mul_mat_vec_q_gcn: unsupported shared expert type");
        }
        return;
    }
    if (fusion.gate != nullptr) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_gcn<type, rows_per_pass, npass, true, single_pass>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, channel_ratio,
            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_gcn<type, rows_per_pass, npass, false, single_pass>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, channel_ratio,
            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

// GCN, MUL_MAT_ID for 2..MMVQ_GCN_MOE_MAX_TOKENS tokens: block (row block, slot e, token t) of the n_used experts each
// token picked. The first (token, slot) pair of an expert computes it for every token that picked it, loading its
// weights once; the later pairs return. With glu, up (vx) and gate (fusion.gate) are fused as in mul_mat_vec_q_gcn.
// y of (e, t): vy + (e % nchannels_y)*stride_channel_y + t*stride_col_y, dst: e*stride_channel_dst + t*stride_col_dst.
static constexpr int MMVQ_GCN_MOE_MAX_TOKENS = 8;

template <ggml_type type, int rows_per_pass, bool glu, bool single_pass, int ncols>
__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_q_gcn_moe(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst, const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride) {
    using block = typename mmvq_gcn<type>::block;
    constexpr int nmat          = glu ? 2 : 1;
    constexpr int lanes_per_row = 64 / rows_per_pass;

    const int n_used = gridDim.y;
    const int e      = blockIdx.y;
    const int t      = blockIdx.z;

    ggml_cuda_pdl_sync();
    // lane l holds the expert of pair l = token*n_used + slot (n_used*n_tokens <= 64), loaded at once
    const int npairs = n_used*gridDim.z;
    const int lane   = threadIdx.x;
    const int32_t id_l = lane < npairs ? ids[lane % n_used + (lane / n_used)*ids_stride] : -1;
    const int32_t expert = __shfl(id_l, e + t*n_used, 64);
    if (expert < 0) {
        return;
    }
    // an earlier token picked the same expert: done there (a token picks an expert at most once)
    if (__any(lane < t*n_used && id_l == expert)) {
        return;
    }
    const uint64_t match = __ballot(lane >= t*n_used && id_l == expert);
    const int      nact  = min(__popcll(match), ncols);
    const auto ypos = [&](const int l) {
        const int t1 = l / n_used;
        const int e1 = l - t1*n_used;
        return (const block_q8_1 *) vy + fastmodulo(e1, nchannels_y)*stride_channel_y + t1*stride_col_y;
    };

    const int row0 = rows_per_pass*blockIdx.x;
    const size_t x_offset = (size_t) expert*stride_channel_x;
    const block * xs[nmat];
    xs[0] = (const block *) vx + x_offset;
    if constexpr (glu) {
        xs[1] = (const block *) fusion.gate + x_offset;
    }
    float sum[ncols][nmat];
    mmvq_gcn_rows_ys<type, rows_per_pass, nmat, ncols, single_pass>(xs, match, ypos, nact, ncols_x / QK_K, stride_row_x, row0, nrows_x - 1, sum);
    ggml_cuda_pdl_lc();

    const int rr = threadIdx.x / lanes_per_row;
    const int li = threadIdx.x % lanes_per_row;
    const int r  = row0 + rr;
    uint64_t mask = match;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (j < nact) {
            const int l  = __builtin_ctzll(mask);
            mask &= mask - 1;
            if (li == j && r < (int) nrows_x) {
                const int t1 = l / n_used;
                const int e1 = l - t1*n_used;
                float result = sum[j][0];
                if constexpr (glu) {
                    const float g = sum[j][nmat - 1];
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(g);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(g);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(g, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(g, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * g;
                            break;
                    }
                }
                dst[e1*stride_channel_dst + t1*stride_col_dst + r] = result;
            }
        }
    }
}

// GGML_CUDA_DISABLE_MMVQ_GCN_MOE switches it off
template <ggml_type type>
static bool mul_mat_vec_q_gcn_moe_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const uint3 nchannels_y,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ncols_dst, const int ids_stride, const int nchannels_dst, cudaStream_t stream) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr || getenv("GGML_CUDA_DISABLE_MMVQ_GCN_MOE") != nullptr;
    const int blocks_per_row = ncols_x / QK_K;
    if (disabled || ncols_dst > MMVQ_GCN_MOE_MAX_TOKENS || nchannels_dst*ncols_dst > 64 || ncols_x % QK_K != 0 || fusion.x_bias != nullptr ||
            fusion.gate_bias != nullptr || fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
            fusion.shared_up != nullptr || fusion.dst_q8_1 != nullptr ||
            (blocks_per_row < 8 && blocks_per_row != 4 && blocks_per_row != 2)) {
        return false;
    }
    const auto launch = [&](auto rows_per_pass_tag, auto single_pass_tag) {
        constexpr int  rows_per_pass = decltype(rows_per_pass_tag)::value;
        constexpr bool single_pass   = decltype(single_pass_tag)::value;
        const dim3 block_nums((nrows_x + rows_per_pass - 1) / rows_per_pass, nchannels_dst, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, dim3(64, 1, 1), 0, stream);
        const auto go = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, ids, fusion, dst, (uint32_t) ncols_x, (uint32_t) nrows_x,
                nchannels_y, (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst, (uint32_t) ids_stride);
        };
        // ncols: the most tokens that can share an expert
        if (fusion.gate != nullptr) {
            if (ncols_dst <= 4) {
                go(mul_mat_vec_q_gcn_moe<type, rows_per_pass, true, single_pass, 4>);
            } else {
                go(mul_mat_vec_q_gcn_moe<type, rows_per_pass, true, single_pass, MMVQ_GCN_MOE_MAX_TOKENS>);
            }
        } else {
            if (ncols_dst <= 4) {
                go(mul_mat_vec_q_gcn_moe<type, rows_per_pass, false, single_pass, 4>);
            } else {
                go(mul_mat_vec_q_gcn_moe<type, rows_per_pass, false, single_pass, MMVQ_GCN_MOE_MAX_TOKENS>);
            }
        }
    };
    switch (blocks_per_row) {
        case 2:  launch(std::integral_constant<int, 4>{}, std::true_type{});  break;
        case 4:  launch(std::integral_constant<int, 2>{}, std::true_type{});  break;
        case 8:  launch(std::integral_constant<int, 1>{}, std::true_type{});  break;
        default: launch(std::integral_constant<int, 1>{}, std::false_type{}); break;
    }
    return true;
}

// GCN, 2..8 columns of a dense matrix (no ids, no fusion): as mul_mat_vec_q_gcn, each pass over K loads the x quants
// once for all columns. GGML_CUDA_DISABLE_MMVQ_GCN_NC switches it off.
template <ggml_type type, int rows_per_pass, int npass, int ncols, bool single_pass>
__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_q_gcn_nc(
        const void * vx, const void * vy, float * dst, const uint32_t ncols_x, const uint32_t nrows_x, const uint3 channel_ratio,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    using block = typename mmvq_gcn<type>::block;
    constexpr int rows_per_block = rows_per_pass*npass;
    constexpr int lanes_per_row  = 64 / rows_per_pass;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const int row0 = rows_per_block*blockIdx.x;
    const block_q8_1 * y = (const block_q8_1 *) vy + channel_dst*stride_channel_y;
    const block      * x = (const block *) vx + (size_t) channel_x*stride_channel_x;

    ggml_cuda_pdl_sync();
    float sum[ncols][npass];
    mmvq_gcn_rows_nc<type, rows_per_pass, npass, ncols, single_pass>(x, y, stride_col_y, ncols_x / QK_K, stride_row_x, row0, nrows_x - 1, sum);
    ggml_cuda_pdl_lc();

    const int rr = threadIdx.x / lanes_per_row;
    const int li = threadIdx.x % lanes_per_row;
    dst += channel_dst*stride_channel_dst + row0;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int p = 0; p < npass; ++p) {
            const int r = p*rows_per_pass + rr;
            if (li == (j*npass + p) % lanes_per_row && row0 + r < (int) nrows_x) {
                dst[j*stride_col_dst + r] = sum[j][p];
            }
        }
    }
}

template <ggml_type type, int ncols>
static bool mul_mat_vec_q_gcn_nc_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const uint3 channel_ratio,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nchannels_dst, const int nsamples_dst, cudaStream_t stream) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN_NC") != nullptr;
    const int blocks_per_row = ncols_x / QK_K;
    if (disabled || ids != nullptr || nsamples_dst != 1 || fusion.gate != nullptr || fusion.x_bias != nullptr ||
            fusion.gate_bias != nullptr || fusion.shared_up != nullptr || fusion.dst_q8_1 != nullptr ||
            (blocks_per_row < 8 && blocks_per_row != 4 && blocks_per_row != 2)) {
        return false;
    }
    // q8_0: mmvq_gcn works on 8 q8_0 blocks at a time (block_q8_0x8)
    constexpr int xdiv = type == GGML_TYPE_Q8_0 ? QK_K/QK8_0 : 1;
    if (ncols_x % QK_K != 0 || stride_row_x % xdiv != 0 || stride_channel_x % xdiv != 0) {
        return false;
    }
    constexpr int npass = 1; // measured on gfx906: 2 passes need too many registers
    const auto launch = [&](auto rows_per_pass_tag, auto single_pass_tag) {
        constexpr int  rows_per_pass = decltype(rows_per_pass_tag)::value;
        constexpr bool single_pass   = decltype(single_pass_tag)::value;
        constexpr int  rows_per_block = rows_per_pass*npass;
        const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst, 1);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, dim3(64, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_gcn_nc<type, rows_per_pass, npass, ncols, single_pass>, launch_params,
            vx, vy, dst, (uint32_t) ncols_x, (uint32_t) nrows_x, channel_ratio, (uint32_t) (stride_row_x / xdiv), (uint32_t) stride_col_y,
            (uint32_t) stride_col_dst, (uint32_t) (stride_channel_x / xdiv), (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst);
    };
    switch (blocks_per_row) {
        case 2:  launch(std::integral_constant<int, 4>{}, std::true_type{});  break;
        case 4:  launch(std::integral_constant<int, 2>{}, std::true_type{});  break;
        case 8:  launch(std::integral_constant<int, 1>{}, std::true_type{});  break;
        default: launch(std::integral_constant<int, 1>{}, std::false_type{}); break;
    }
    return true;
}

// the GCN kernel for one column: false if it does not cover the case (GGML_CUDA_DISABLE_MMVQ_GCN switches it off)
template <ggml_type type>
static bool mul_mat_vec_q_gcn_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const uint3 nchannels_y, const uint3 channel_ratio,
        const int stride_row_x, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nchannels_dst, const int nsamples_dst, cudaStream_t stream) {
    static const bool disabled      = getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr ||
        (type == GGML_TYPE_Q5_K && getenv("GGML_CUDA_DISABLE_MMVQ_GCN_Q5_K") != nullptr);
    static const bool bias_disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN_BIAS") != nullptr;
    const int blocks_per_row = ncols_x / QK_K;
    // x_bias: only the dense projection followed by an ADD of the same shape (the residual add after ssm_out / attn_output)
    const bool bad_bias = fusion.x_bias != nullptr &&
        (bias_disabled || fusion.gate != nullptr || fusion.shared_up != nullptr || ids != nullptr ||
         (type == GGML_TYPE_Q6_K && blocks_per_row > 8)); // q6_K K 4096: the generic kernel is faster (gfx906)
    if (disabled || nsamples_dst != 1 || bad_bias || fusion.gate_bias != nullptr ||
            (fusion.gate == nullptr && fusion.dst_q8_1 != nullptr) ||
            (blocks_per_row < 8 && blocks_per_row != 4 && blocks_per_row != 2)) {
        return false;
    }
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        if (mul_mat_vec_q_gcn_ks_try<type>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, stride_row_x, nchannels_dst,
                                           nsamples_dst, stream)) {
            return true;
        }
    }
    const auto launch = [&](auto rows_per_pass, auto single_pass) {
        mul_mat_vec_q_gcn_launch<type, decltype(rows_per_pass)::value, decltype(single_pass)::value>(
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, channel_ratio,
            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, stream);
    };
    if (fusion.gate == nullptr && fusion.shared_up != nullptr) {
        // the shared expert down projection: only the shape of the Qwen3.5/3.6 MoE (K = 512) is instantiated
        GGML_ASSERT(blocks_per_row == 2 && ids != nullptr);
        launch(std::integral_constant<int, 4>{}, std::true_type{});
        return true;
    }
    switch (blocks_per_row) {
        case 2:  launch(std::integral_constant<int, 4>{}, std::true_type{});  break;
        case 4:  launch(std::integral_constant<int, 2>{}, std::true_type{});  break;
        case 8:  launch(std::integral_constant<int, 1>{}, std::true_type{});  break;
        default: launch(std::integral_constant<int, 1>{}, std::false_type{}); break;
    }
    return true;
}
#endif // defined(GGML_USE_HIP)

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        if (table_id == MMVQ_PARAMETERS_GCN && mmvq_gcn_tuned_type(type)) {
            return c_ncols_dst == 1 && blocks_per_row_x < 2*blocks_per_iter_1warp;
        }

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id == MMVQ_PARAMETERS_GCN && mmvq_gcn_tuned_type(type)) {
            // long K: a second wave per block pays off (measured on gfx906, dense mat-vec only)
            return !has_ids && blocks_per_row_x >= 4*blocks_per_iter_1warp;
        }
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
#if defined(GGML_USE_HIP)
        if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
            if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_moe_try<type>(vx, vy, ids, fusion, dst, ncols_x, nrows_x,
                    nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y,
                    stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream)) {
                return;
            }
        }
#endif // defined(GGML_USE_HIP)
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false) ||
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GCN, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GCN, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

#if defined(GGML_USE_HIP)
            // q8_0 (block_q8_0x8, 2 byte aligned quants) measured slower than mul_mat_vec_q here: only for the fusions
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
                if (table_id == MMVQ_PARAMETERS_GCN &&
                        mul_mat_vec_q_gcn_try<type>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, channel_ratio_fd,
                            stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst,
                            nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
#if defined(GGML_USE_HIP)
            if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
                if (table_id == MMVQ_PARAMETERS_GCN && mul_mat_vec_q_gcn_nc_try<type, c_ncols_dst>(vx, vy, ids, fusion, dst,
                        ncols_x, nrows_x, channel_ratio_fd, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsamples_dst, stream)) {
                    break;
                }
            }
#endif // defined(GGML_USE_HIP)
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_q8_1_cache_enabled() {
    // the slots are reused in stream order, so not with the concurrent streams of GGML_CUDA_GRAPH_OPT
    static const bool enabled = getenv("GGML_CUDA_DISABLE_Q8_1_CACHE") == nullptr && getenv("GGML_CUDA_GRAPH_OPT") == nullptr;
    return enabled;
}

void ggml_cuda_q8_1_cache_reset(ggml_backend_cuda_context & ctx) {
    for (auto & e : ctx.q8_1_cache) {
        e.src = nullptr;
    }
    ctx.mmq_ids_cache.src1 = nullptr;
}

void ggml_cuda_q8_1_cache_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node->data == nullptr) {
        return;
    }
    const char * a0 = (const char *) node->data;
    const char * a1 = a0 + ggml_nbytes(node);
    for (auto & e : ctx.q8_1_cache) {
        const char * b0 = (const char *) e.src;
        if (b0 != nullptr && !e.pinned && a0 < b0 + e.size && b0 < a1) {
            e.src = nullptr;
        }
    }
    auto & m = ctx.mmq_ids_cache;
    if (m.src1 != nullptr) {
        const char * s0 = (const char *) m.src1;
        const char * i0 = (const char *) m.ids;
        if ((a0 < s0 + m.src1_size && s0 < a1) || (a0 < i0 + m.ids_size && i0 < a1)) {
            m.src1 = nullptr;
        }
    }
}

void ggml_cuda_q8_1_cache_unpin(ggml_backend_cuda_context & ctx) {
    for (auto & e : ctx.q8_1_cache) {
        e.pinned = false;
    }
}

// the slot holding the q8_1 copy of src1 (hit), or a free slot for it, or nullptr if src1 is not cached
static ggml_backend_cuda_context::q8_1_cache_entry * ggml_cuda_q8_1_cache_get(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t nrows, size_t q_size, cudaStream_t stream, bool & hit) {
    hit = false;
    if (!ggml_cuda_q8_1_cache_enabled() || ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1) ||
        q_size > ggml_backend_cuda_context::Q8_1_CACHE_SLOT_SIZE) {
        return nullptr;
    }
    for (auto & e : ctx.q8_1_cache) {
        if (e.src == src1->data && e.type == src1->type && e.ne10 == src1->ne[0] && e.nrows == nrows) {
            hit = true;
            return &e;
        }
    }
    auto & e = ctx.q8_1_cache[ctx.q8_1_cache_next];
    if (e.buf == nullptr) {
        // allocate outside of a stream capture only
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        CUDA_CHECK(cudaMalloc(&e.buf, ggml_backend_cuda_context::Q8_1_CACHE_SLOT_SIZE));
    }
    ctx.q8_1_cache_next = (ctx.q8_1_cache_next + 1) % ggml_backend_cuda_context::Q8_1_CACHE_SLOTS;
    e.src   = src1->data;
    e.type  = src1->type;
    e.ne10  = src1->ne[0];
    e.nrows = nrows;
    e.size  = ggml_nbytes(src1);
    return &e;
}

void * ggml_cuda_q8_1_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t ne10_padded = GGML_PAD(t->ne[0], MATRIX_ROW_PADDING);
    const int64_t nrows       = ggml_nrows(t);
    const size_t  q_size      = nrows*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool hit = false;
    auto * e = ggml_cuda_q8_1_cache_get(ctx, t, nrows, q_size, stream, hit);
    if (e == nullptr) {
        return nullptr;
    }
    e->pinned = true;
    return e->buf;
}

const void * ggml_cuda_q8_1_cache_get_or_quantize(ggml_backend_cuda_context & ctx, const ggml_tensor * t, cudaStream_t stream) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    const int64_t ne10_padded = GGML_PAD(t->ne[0], MATRIX_ROW_PADDING);
    const int64_t nrows       = ggml_nrows(t);
    const size_t  q_size      = nrows*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool hit = false;
    auto * e = ggml_cuda_q8_1_cache_get(ctx, t, nrows, q_size, stream, hit);
    if (e == nullptr) {
        return nullptr;
    }
    if (!hit) {
        quantize_row_q8_1_cuda(t->data, t->type, e->buf, t->ne[0], t->ne[0], t->ne[0]*t->ne[1], t->ne[0]*t->ne[1]*t->ne[2],
                               ne10_padded, t->ne[1], t->ne[2], t->ne[3], stream);
    }
    return e->buf;
}

bool ggml_cuda_mmvq_multi_supported(const ggml_tensor * const * mm, const int n) {
#if defined(GGML_USE_HIP)
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr || getenv("GGML_CUDA_DISABLE_MMVQ_MULTI") != nullptr;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (disabled || get_device_table_id(cc) != MMVQ_PARAMETERS_GCN || n < 2 || n > 3) {
        return false;
    }
    const ggml_tensor * y = mm[0]->src[1];
    if (y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || y->ne[0] != 8*QK_K || ggml_nrows(y) != 1) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * t = mm[k];
        const ggml_tensor * w = t->src[0];
        const ggml_type type = w->type;
        const bool type_ok = k == 0 ? type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 :
                             k == 1 ? type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 :
                                      type == mm[1]->src[0]->type;
        if (t->op != GGML_OP_MUL_MAT || t->src[1] != y || !type_ok || ggml_get_src_scale(t, 0) != nullptr ||
            w->ne[0] != y->ne[0] || !ggml_is_matrix(w) || w->nb[0] != ggml_type_size(type) ||
            (w->nb[1] / ggml_type_size(type)) % (QK_K / ggml_blck_size(type)) != 0 ||
            t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != w->ne[1] || ggml_nrows(t) != 1) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(mm, n);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mm, const int n) {
#if defined(GGML_USE_HIP)
    cudaStream_t stream = ctx.stream();
    const void * y = ggml_cuda_q8_1_cache_get_or_quantize(ctx, mm[0]->src[1], stream);
    GGML_ASSERT(y != nullptr);
    mmvq_gcn_multi_args args{};
    int nblocks = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * w = mm[k]->src[0];
        auto & sg = args.seg[k];
        sg.x          = w->data;
        sg.dst        = (float *) mm[k]->data;
        sg.nrows      = (int) w->ne[1];
        sg.nblocks    = (sg.nrows + 1) / 2;
        sg.stride_row = w->nb[1] / ggml_type_size(w->type) / (QK_K / ggml_blck_size(w->type));
        nblocks += sg.nblocks;
    }
    const ggml_type ta = mm[0]->src[0]->type;
    const ggml_type tb = mm[1]->src[0]->type;
    const auto launch = [&](auto kernel) {
        kernel<<<nblocks, 64, 0, stream>>>(args, (const block_q8_1 *) y);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto launch_a = [&](auto tb_c, auto tc_c) {
        constexpr ggml_type TB = decltype(tb_c)::value;
        constexpr ggml_type TC = decltype(tc_c)::value;
        switch (ta) {
            case GGML_TYPE_Q4_K: launch(mul_mat_vec_q_gcn_multi<GGML_TYPE_Q4_K, TB, TC>); break;
            case GGML_TYPE_Q5_K: launch(mul_mat_vec_q_gcn_multi<GGML_TYPE_Q5_K, TB, TC>); break;
            case GGML_TYPE_Q6_K: launch(mul_mat_vec_q_gcn_multi<GGML_TYPE_Q6_K, TB, TC>); break;
            case GGML_TYPE_Q8_0: launch(mul_mat_vec_q_gcn_multi<GGML_TYPE_Q8_0, TB, TC>); break;
            default: GGML_ABORT("mul_mat_vec_q_gcn_multi: unsupported type");
        }
    };
    using T = ggml_type;
    const auto launch_b = [&](auto tb_c) {
        if (n == 3) {
            launch_a(tb_c, tb_c);
        } else {
            launch_a(tb_c, std::integral_constant<T, GGML_TYPE_COUNT>{});
        }
    };
    switch (tb) {
        case GGML_TYPE_Q4_K: launch_b(std::integral_constant<T, GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q6_K: launch_b(std::integral_constant<T, GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_Q8_0: launch_b(std::integral_constant<T, GGML_TYPE_Q8_0>{}); break;
        default: GGML_ABORT("mul_mat_vec_q_gcn_multi: unsupported type");
    }
#else
    GGML_UNUSED_VARS(ctx, mm, n);
    GGML_ABORT("mul_mat_vec_q_gcn_multi: GCN only");
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_mmvq_ks_scale_supported(const ggml_tensor * mm, const ggml_tensor * sc) {
#if defined(GGML_USE_HIP)
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr || getenv("GGML_CUDA_DISABLE_MMVQ_SCALE_FUSION") != nullptr;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (disabled || get_device_table_id(cc) != MMVQ_PARAMETERS_GCN || mm->op != GGML_OP_MUL_MAT || mm->src[2] != nullptr ||
            ggml_get_src_scale(mm, 0) != nullptr || sc->op != GGML_OP_SCALE || sc->src[0] != mm ||
            ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    const ggml_type type = w->type;
    return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) && w->op == GGML_OP_NONE &&
           ggml_is_matrix(w) && w->nb[0] == ggml_type_size(type) && w->nb[1] % ggml_type_size(type) == 0 &&
           y->type == GGML_TYPE_F32 && ggml_is_contiguous(y) && ggml_nrows(y) == 1 && y->ne[0] == w->ne[0] &&
           mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && ggml_nrows(mm) == 1 && mm->ne[0] == w->ne[1] &&
           sc->type == GGML_TYPE_F32 && ggml_is_contiguous(sc) && ggml_are_same_shape(sc, mm) &&
           mul_mat_vec_q_gcn_ks_nwaves(w->ne[0], w->ne[1]) != 0;
#else
    GGML_UNUSED_VARS(mm, sc);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_vec_q_ks_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * sc) {
#if defined(GGML_USE_HIP)
    cudaStream_t stream = ctx.stream();
    const void * y = ggml_cuda_q8_1_cache_get_or_quantize(ctx, mm->src[1], stream);
    GGML_ASSERT(y != nullptr);
    const ggml_tensor * w = mm->src[0];
    const int stride_row = w->nb[1] / ggml_type_size(w->type);
    const float scale = ggml_get_op_params_f32(sc, 0);
    float * dst = (float *) sc->data;
    switch (w->type) {
        case GGML_TYPE_Q4_K: mul_mat_vec_q_gcn_ks_launch<GGML_TYPE_Q4_K>(w->data, y, dst, w->ne[0], w->ne[1], stride_row, scale, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_gcn_ks_launch<GGML_TYPE_Q5_K>(w->data, y, dst, w->ne[0], w->ne[1], stride_row, scale, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_gcn_ks_launch<GGML_TYPE_Q6_K>(w->data, y, dst, w->ne[0], w->ne[1], stride_row, scale, stream); break;
        default: GGML_ABORT("mul_mat_vec_q_ks_scale: unsupported type");
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, mm, sc);
    GGML_ABORT("mul_mat_vec_q_ks_scale: GCN only");
#endif // defined(GGML_USE_HIP)
}

unsigned int * ggml_cuda_q8_1_counters(ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    if (ctx.q8_1_counters == nullptr) {
        // allocate outside of a stream capture only
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        const size_t size = ggml_backend_cuda_context::Q8_1_COUNTERS * sizeof(unsigned int);
        CUDA_CHECK(cudaMalloc(&ctx.q8_1_counters, size));
        CUDA_CHECK(cudaMemsetAsync(ctx.q8_1_counters, 0, size, stream));
    }
    return ctx.q8_1_counters;
}

bool ggml_cuda_mmvq_shared_down_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const ggml_tensor * sh_w, const ggml_tensor * sh_src1, const ggml_tensor * sh_dst) {
#if defined(GGML_USE_HIP)
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr || getenv("GGML_CUDA_DISABLE_SHEXP_DOWN_FUSION") != nullptr;
    // q5_K routed experts (Qwen4 opt-v1): the GCN kernel has to take them (GGML_CUDA_DISABLE_MMVQ_GCN_Q5_K)
    static const bool q5_k_ok = getenv("GGML_CUDA_DISABLE_MMVQ_GCN_Q5_K") == nullptr && getenv("GGML_CUDA_DISABLE_SHEXP_DOWN_Q5_K") == nullptr;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_type t = sh_w->type;
    return !disabled && get_device_table_id(cc) == MMVQ_PARAMETERS_GCN && ids != nullptr &&
           (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || (src0->type == GGML_TYPE_Q5_K && q5_k_ok)) &&
           (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0) &&
           src0->ne[0] == 2*QK_K && sh_w->ne[0] == src0->ne[0] && sh_w->ne[1] == src0->ne[1] && ggml_is_matrix(sh_w) &&
           ggml_is_contiguous(sh_w) && src0->ne[3] == 1 &&
           src1->type == GGML_TYPE_F32 && ids->ne[1] == 1 && src1->ne[2] == 1 && dst->ne[2] == 1 &&
           sh_src1->type == GGML_TYPE_F32 && ggml_is_contiguous(sh_src1) && sh_src1->ne[0] == sh_w->ne[0] && ggml_nrows(sh_src1) == 1 &&
           sh_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(sh_dst) && sh_dst->ne[0] == sh_w->ne[1] && ggml_nrows(sh_dst) == 1;
#else
    GGML_UNUSED_VARS(src0, src1, ids, dst, sh_w, sh_src1, sh_dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up && !fusion->gate) {
            GGML_ASSERT(ggml_cuda_mmvq_shared_down_supported(src0, src1, ids, dst, fusion->shared_up, fusion->shared_src1, fusion->shared_dst));
            const void * sh_y = ggml_cuda_q8_1_cache_get_or_quantize(ctx, fusion->shared_src1, stream);
            GGML_ASSERT(sh_y != nullptr);
            fusion_local.shared_up         = fusion->shared_up->data;
            fusion_local.shared_dst        = (float *) fusion->shared_dst->data;
            fusion_local.shared_y          = sh_y;
            fusion_local.shared_type       = fusion->shared_up->type;
            fusion_local.shared_stride_row = fusion->shared_up->nb[1] / ggml_type_size(fusion->shared_up->type) /
                                             (QK_K / ggml_blck_size(fusion->shared_up->type));
        } else if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;

        if (fusion->dst_q8_1) {
            // the kernel writes the q8_1 copy on the single-column path; elsewhere it is quantized after the matmul
            GGML_ASSERT(ggml_is_contiguous(dst) && ne0 % MATRIX_ROW_PADDING == 0);
            if (!fusion->shared_up && (ids ? ne2 : ne1) == 1 && ctx.q8_1_counters != nullptr &&
                ggml_nelements(dst) / QK8_1 <= ggml_backend_cuda_context::Q8_1_COUNTERS) {
                fusion_local.dst_q8_1      = fusion->dst_q8_1;
                fusion_local.q8_1_counters = ctx.q8_1_counters;
            }
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q_size      = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool hit = false;
    auto * cached = ggml_cuda_q8_1_cache_get(ctx, src1, ne11*ne12*ne13, q_size, stream, hit);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    char * src1_q = cached ? (char *) cached->buf : src1_q8_1.alloc(q_size);
    if (!hit) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);

    if (fusion && fusion->dst_q8_1 && !fusion_local.dst_q8_1) {
        quantize_row_q8_1_cuda(dst->data, dst->type, fusion->dst_q8_1, ggml_nelements(dst), 0, 0, 0,
                               ggml_nelements(dst), 1, 1, 1, stream);
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
