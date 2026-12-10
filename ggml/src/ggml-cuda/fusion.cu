#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "concat.cuh"
#include "cpy.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "gdn-conv.cuh"
#include "rms-norm-q8.cuh"
#include "hc-q8.cuh"
#include "kpool-norm.cuh"
#include "fill-concat-set-rows.cuh"
#include "top-k-mask.cuh"
#include "gdn-gate.cuh"
#include "shexp-gate.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA: the fused write-back relies on the MMA accumulator layout.
    // GCN: DP4A fused write-back for Q4_K/Q5_K/Q6_K, opt-in with GGML_CUDA_MMQ_FUSION_GCN=1: on gfx906 the fused kernel is
    // slower than the two unfused ones with the gathered q8_1 input reused (see ggml_backend_cuda_context::mmq_ids_cache).
    const int cc = ggml_cuda_info().devices[device].cc;
    if (GGML_CUDA_CC_IS_GCN(cc)) {
        static const bool gcn_fusion = [] {
            const char * e = getenv("GGML_CUDA_MMQ_FUSION_GCN");
            return e != nullptr && atoi(e) != 0;
        }();
        return gcn_fusion && (x_up->type == GGML_TYPE_Q4_K || x_up->type == GGML_TYPE_Q5_K || x_up->type == GGML_TYPE_Q6_K);
    }
    return turing_mma_available(cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = cur_in_place || Ts <= 8 ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// try and fuse nodes and return the number of nodes to skip
// qwen35/qwen35moe linear attention, one token: the gate inputs of GATED_DELTA_NET as one kernel instead of five
//   MUL_MAT(ssm_alpha, x) -> RESHAPE -> ADD(ssm_dt) -> SOFTPLUS -> MUL(ssm_a) -> RESHAPE   (gate)
//   MUL_MAT(ssm_beta,  x) -> RESHAPE -> SIGMOID                                           (beta)
static int ggml_cuda_match_gdn_gate_ba(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_gate_args & args);

// the gdn_gate subgraph at node i: its number of nodes, or 0
static int ggml_cuda_match_gdn_gate(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i,
                                    ggml_cuda_gdn_gate_args & args) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY,
    };
    constexpr int n_ops = sizeof(ops) / sizeof(ops[0]);

    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_GATE_FUSION") != nullptr;
    if (disabled || i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (const int n_ba = ggml_cuda_match_gdn_gate_ba(cgraph, i, args)) {
        return n_ba;
    }

    const int outputs[] = { i + 5, i + 8 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outputs, 2)) {
        return 0;
    }

    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * x       = n[0]->src[1];
    const ggml_tensor * w_alpha = n[0]->src[0];
    const ggml_tensor * w_beta  = n[6]->src[0];
    const ggml_tensor * dt      = n[2]->src[1];
    const ggml_tensor * a       = n[4]->src[1];
    const int64_t       n_heads = w_alpha->ne[1];
    const int64_t       n_tok   = x->ne[1];

    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != n[2] || n[4]->src[0] != n[3] ||
        n[5]->src[0] != n[4] || n[6]->src[1] != x || n[7]->src[0] != n[6] || n[8]->src[0] != n[7] ||
        ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(n[8]) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    if (n[1]->ne[0] != n_heads || w_alpha->ne[0] != x->ne[0] || w_beta->ne[0] != x->ne[0] || w_beta->ne[1] != n_heads ||
        ggml_nrows(w_alpha) != n_heads || ggml_nrows(w_beta) != n_heads ||
        ggml_get_src_scale(n[0], 0) || ggml_get_src_scale(n[6], 0) ||
        !ggml_cuda_gdn_gate_supported(x, w_alpha, w_beta)) {
        return 0;
    }
    for (const ggml_tensor * t : { dt, a }) {
        if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != n_heads || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    for (int k : { 2, 3, 4, 8 }) {
        if (n[k]->type != GGML_TYPE_F32 || ggml_nelements(n[k]) != n_heads*n_tok || !ggml_is_contiguous(n[k])) {
            return 0;
        }
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, outputs, 2)) {
        return 0;
    }

    args = { x, w_alpha, w_beta, dt, a, n[4], n[8], n_heads };
    return n_ops;
}

// qwen4exp: one matmul of the concatenated beta/alpha weights (Q8_0, the beta rows first) feeds both chains
//   MUL_MAT(ssm_beta_alpha, x) -> VIEW(alpha rows) -> ADD(ssm_dt) -> SOFTPLUS -> MUL(ssm_a) -> RESHAPE   (gate)
//                              -> VIEW(beta rows)  -> SIGMOID                                          (beta)
// (GGML_CUDA_DISABLE_GDN_GATE_BA_FUSION switches it off)
static int ggml_cuda_match_gdn_gate_ba(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_gate_args & args) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY,
    };
    constexpr int n_ops = sizeof(ops) / sizeof(ops[0]);

    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_GATE_BA_FUSION") != nullptr;
    const int outputs[] = { i + 5, i + 7 };
    if (disabled || !ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outputs, 2)) {
        return 0;
    }

    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * ba = n[0];
    const ggml_tensor * x  = ba->src[1];
    const ggml_tensor * w  = ba->src[0];
    const ggml_tensor * dt = n[2]->src[1];
    const ggml_tensor * a  = n[4]->src[1];
    const int64_t       H  = w->ne[1] / 2;
    const int64_t       T  = x->ne[1];

    if (n[1]->src[0] != ba || n[2]->src[0] != n[1] || n[3]->src[0] != n[2] || n[4]->src[0] != n[3] ||
        n[5]->src[0] != n[4] || n[6]->src[0] != ba || n[7]->src[0] != n[6] ||
        ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(n[7]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_src_scale(ba, 0) || !ggml_is_matrix(w) || w->ne[1] != 2*H ||
        !ggml_cuda_gdn_gate_q8_0_supported(x, w)) {
        return 0;
    }
    if (ba->type != GGML_TYPE_F32 || ba->ne[0] != 2*H || ba->ne[1] != T || ggml_nrows(ba) != T || !ggml_is_contiguous(ba)) {
        return 0;
    }
    const ggml_tensor * va = n[1];
    const ggml_tensor * vb = n[6];
    if (va->ne[0] != H || va->ne[1] != T || ggml_nelements(va) != H*T || va->nb[0] != sizeof(float) || va->nb[1] != ba->nb[1] ||
        va->view_offs != (size_t) H*sizeof(float) ||
        vb->ne[0] != 1 || vb->ne[1] != H || vb->ne[2] != T || ggml_nelements(vb) != H*T || vb->nb[1] != sizeof(float) ||
        vb->nb[2] != ba->nb[1] || vb->view_offs != 0) {
        return 0;
    }
    for (const ggml_tensor * t : { dt, a }) {
        if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != H || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    for (int k : { 2, 3, 4, 7 }) {
        if (n[k]->type != GGML_TYPE_F32 || ggml_nelements(n[k]) != H*T || !ggml_is_contiguous(n[k])) {
            return 0;
        }
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, outputs, 2)) {
        return 0;
    }

    args = { x, w, w, dt, a, n[4], n[7], H, (int64_t) (H*w->nb[1]), 0, true };
    return n_ops;
}

static int ggml_cuda_try_fuse_gdn_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_gdn_gate_args g;
    const int n_ops = ggml_cuda_match_gdn_gate(cuda_ctx, cgraph, i, g);
    if (n_ops == 0) {
        return 0;
    }
    ggml_cuda_op_gdn_gate(*cuda_ctx, g);
    return n_ops - 1;
}

// ssm_conv -> silu -> view(q) -> rms_norm -> scale -> view(k) -> rms_norm -> scale: the Gated DeltaNet conv and q/k l2 norms
static constexpr ggml_op GGML_CUDA_GDN_CONV_OPS[] = {
    GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
};

static bool ggml_cuda_gdn_conv_disabled(ggml_backend_cuda_context * cuda_ctx) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_CONV_FUSION") != nullptr;
    return disabled || !cuda_ctx->stream_context().concurrent_events.empty();
}

static bool ggml_cuda_gdn_concat_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_CONCAT_FUSION") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_GDN_CONV_FUSION") != nullptr;
    return disabled;
}

// the Gated DeltaNet conv at node i: ssm_conv -> silu -> q/k views -> rms_norm -> scale. More than
// GGML_CUDA_GDN_CONV_MAX_TOKENS tokens only with allow_long (the caller checks ggml_cuda_gdn_conv_long_ok)
static bool ggml_cuda_match_gdn_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_args & args, bool allow_long = false) {
    const ggml_op * ops = GGML_CUDA_GDN_CONV_OPS;
    constexpr int n_ops = sizeof(GGML_CUDA_GDN_CONV_OPS) / sizeof(GGML_CUDA_GDN_CONV_OPS[0]);

    if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV) {
        return false;
    }
    const int outputs[] = { i + 1, i + 4, i + 7 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outputs, 3)) {
        return false;
    }

    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * x = n[0]->src[0];
    const ggml_tensor * w = n[0]->src[1];
    ggml_tensor *       y = n[1];

    const int64_t K = w->ne[0];
    const int64_t C = x->ne[1];
    const int64_t T = y->ne[1];
    const int64_t D = n[2]->ne[0];
    if (n[1]->src[0] != n[0] || ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SILU || n[0]->src[2] != nullptr ||
        x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || x->ne[3] != 1 || !ggml_is_contiguous(w) || w->ne[1] != C || !ggml_is_contiguous(y) ||
        K > GGML_CUDA_GDN_CONV_MAX_K || (T > GGML_CUDA_GDN_CONV_MAX_TOKENS && !allow_long) || x->ne[0] != K - 1 + T ||
        y->ne[0] != C || y->ne[2] != x->ne[2] || (D != 64 && D != 128 && D != 256) || C % D != 0) {
        return false;
    }

    // a view of y as heads [D, H, T, S] at a head boundary, its rms_norm and scale
    int64_t off[2];
    for (int m = 0; m < 2; ++m) {
        const ggml_tensor * v  = n[2 + 3*m];
        const ggml_tensor * nr = n[3 + 3*m];
        const ggml_tensor * sc = n[4 + 3*m];
        if (v->view_src != y || nr->src[0] != v || sc->src[0] != nr || v->ne[0] != D || v->ne[2] != T || v->ne[3] != y->ne[2] ||
            v->nb[0] != sizeof(float) || v->nb[1] != D*sizeof(float) || v->nb[2] != y->nb[1] || v->nb[3] != y->nb[2] ||
            v->view_offs % (D*sizeof(float)) != 0 || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
            !ggml_are_same_shape(sc, v)) {
            return false;
        }
        off[m] = v->view_offs / sizeof(float);
        if (off[m] + v->ne[1]*D > C) {
            return false;
        }
    }
    // q and k are disjoint
    if (off[0] < off[1] + n[5]->ne[1]*D && off[1] < off[0] + n[2]->ne[1]*D) {
        return false;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, outputs, 3)) {
        return false;
    }

    args = {};
    args.conv_input = x;
    args.w          = w;
    args.y          = y;
    args.q          = n[4];
    args.k          = n[7];
    args.q_off      = off[0];
    args.k_off      = off[1];
    args.eps_q      = ggml_get_op_params_f32(n[3], 0);
    args.s_q        = ggml_get_op_params_f32(n[4], 0);
    args.b_q        = ggml_get_op_params_f32(n[4], 1);
    args.eps_k      = ggml_get_op_params_f32(n[6], 0);
    args.s_k        = ggml_get_op_params_f32(n[7], 0);
    args.b_k        = ggml_get_op_params_f32(n[7], 1);
    return true;
}

// run a deferred concat + state store as the graph has them (the conv after it is not fused after all)
static void ggml_cuda_gdn_concat_flush(ggml_backend_cuda_context * cuda_ctx) {
    auto & d = cuda_ctx->gdn_concat;
    if (d.cc != nullptr) {
        ggml_cuda_op_concat(*cuda_ctx, d.cc);
        ggml_cuda_cpy(*cuda_ctx, d.cpy->src[0], d.cpy->src[1]);
        d = {};
    }
}

void ggml_cuda_gdn_concat_end(ggml_backend_cuda_context * cuda_ctx) {
    ggml_cuda_gdn_concat_flush(cuda_ctx);
}

static int ggml_cuda_try_fuse_gdn_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    constexpr int n_ops = sizeof(GGML_CUDA_GDN_CONV_OPS) / sizeof(GGML_CUDA_GDN_CONV_OPS[0]);
    if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV) {
        return 0;
    }
    ggml_cuda_gdn_conv_args args;
    bool fuse = !ggml_cuda_gdn_conv_disabled(cuda_ctx) && ggml_cuda_match_gdn_conv(cgraph, i, args, true);

    auto & d = cuda_ctx->gdn_concat;
    if (d.cc != nullptr && d.cc == cgraph->nodes[i]->src[0]) {
        if (fuse) {
            args.past = d.past;
            args.cur  = d.cur;
            args.cell = d.cell;
        }
        if (fuse && args.y->ne[1] > GGML_CUDA_GDN_CONV_MAX_TOKENS && !ggml_cuda_gdn_conv_long_ok(args)) {
            fuse = false;
        }
        if (!fuse) {
            ggml_cuda_gdn_concat_flush(cuda_ctx);
            return 0;
        }
        d = {};
    }
    // more tokens: only from the deferred concat
    if (!fuse || (args.y->ne[1] > GGML_CUDA_GDN_CONV_MAX_TOKENS && args.past == nullptr)) {
        return 0;
    }

    // the gdn_gate right after the conv (in the model graph the v view sits between them) goes into the same launch when
    // the two do not touch each other's memory
    static const bool merge_disabled = getenv("GGML_CUDA_DISABLE_GDN_CONV_GATE_MERGE") != nullptr;
    int gap = 0;
    while (gap < 4 && i + n_ops + gap < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[i + n_ops + gap]->op)) {
        ++gap;
    }
    ggml_cuda_gdn_gate_args g;
    const int n_gate = merge_disabled ? 0 : ggml_cuda_match_gdn_gate(cuda_ctx, cgraph, i + n_ops + gap, g);
    if (n_gate > 0 && g.x->ne[1] <= GGML_CUDA_GDN_CONV_MAX_TOKENS) {
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        std::vector<const ggml_tensor *> conv_r = { args.w };
        std::vector<const ggml_tensor *> conv_w = { args.y, args.q, args.k };
        if (args.past != nullptr) {
            conv_r.push_back(args.past);
            conv_r.push_back(args.cur);
            conv_w.push_back(args.cell);
        } else {
            conv_r.push_back(args.conv_input);
        }
        bool ok = true;
        for (const ggml_tensor * gw : { (const ggml_tensor *) g.gate, (const ggml_tensor *) g.beta }) {
            for (const ggml_tensor * t : conv_r) { ok = ok && !overlap(gw, t); }
            for (const ggml_tensor * t : conv_w) { ok = ok && !overlap(gw, t); }
        }
        for (const ggml_tensor * cw : conv_w) {
            for (const ggml_tensor * t : { g.x, g.w_alpha, g.w_beta, g.dt, g.a }) { ok = ok && !overlap(cw, t); }
        }
        if (ok) {
            ggml_cuda_op_gdn_conv(*cuda_ctx, args, &g);
            return n_ops + gap + n_gate - 1;
        }
    }

    ggml_cuda_op_gdn_conv(*cuda_ctx, args);
    return n_ops - 1;
}

// cur of CONCAT(past, cur^T): transposed from a reshape of it, or (qwen4exp: the qkv rows of the qkvz matmul) from a view
// that is cur itself (GGML_CUDA_DISABLE_GDN_CONCAT_VIEW switches the view off)
static const ggml_tensor * ggml_cuda_gdn_concat_cur(const ggml_tensor * cc) {
    static const bool view_disabled = getenv("GGML_CUDA_DISABLE_GDN_CONCAT_VIEW") != nullptr;
    const ggml_tensor * xin = cc->src[1];
    if (xin == nullptr || xin->op != GGML_OP_TRANSPOSE || xin->src[0] == nullptr) {
        return nullptr;
    }
    const ggml_tensor * r = xin->src[0];
    if (r->op == GGML_OP_RESHAPE) {
        return r->src[0];
    }
    return r->op == GGML_OP_VIEW && !view_disabled ? r : nullptr;
}

// CONCAT(past, cur^T) -> VIEW(tail), VIEW(cell), CPY(tail, cell) -> ... -> SSM_CONV(concat) of a Gated DeltaNet conv: the
// node of the SSM_CONV, or -1
static int ggml_cuda_match_gdn_concat(const ggml_cgraph * cgraph, int i) {
    constexpr int max_gap = 16; // nodes between the state store and the conv

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 4 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];
    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_concat_cur(cc) == nullptr) {
        return -1;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;

    const ggml_tensor * cur = ggml_cuda_gdn_concat_cur(cc);
    if (K1 < 1 || Ts < 1 || past->ne[1] != C || past->ne[2] != S || past->ne[3] != 1 || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return -1;
    }
    // the rows of cur one stride apart (the qkv rows of the qkvz matmul: a whole qkvz row), as the fused conv reads them
    for (int m = 2; m < GGML_MAX_DIMS; ++m) {
        if (cur->ne[m] > 1 && cur->nb[m] != cur->nb[m - 1]*cur->ne[m - 1]) {
            return -1;
        }
    }

    // the state store without rollback slots: the last K - 1 columns copied to the cell of each sequence
    const ggml_tensor * tail = cgraph->nodes[i + 1];
    const ggml_tensor * cell = cgraph->nodes[i + 2];
    const ggml_tensor * cpy  = cgraph->nodes[i + 3];
    if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
        tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
        tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
        cell->ne[1] != S || ggml_get_op_params_i32(cpy, 0) != 0) {
        return -1;
    }

    for (int j = i + 4; j < cgraph->n_nodes && j < i + 4 + max_gap; ++j) {
        if (cgraph->nodes[j]->src[0] == cc) {
            return cgraph->nodes[j]->op == GGML_OP_SSM_CONV ? j : -1;
        }
    }
    return -1;
}

// the concat and the state store of a Gated DeltaNet conv whose SSM_CONV is fused by ggml_cuda_try_fuse_gdn_conv: nothing
// is launched here, the fused conv reads its window from past and cur and stores the tail into the cell itself
// (ggml_cuda_fusion_add_alloc_deps keeps past and cur alive until the conv)
static int ggml_cuda_try_defer_gdn_concat(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_gdn_concat_disabled() || cgraph->nodes[i]->op != GGML_OP_CONCAT || ggml_cuda_gdn_conv_disabled(cuda_ctx) ||
        cuda_ctx->gdn_concat.cc != nullptr) {
        return 0;
    }
    const int j = ggml_cuda_match_gdn_concat(cgraph, i);
    if (j < 0) {
        return 0;
    }

    ggml_tensor *       cc   = cgraph->nodes[i];
    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * cur  = ggml_cuda_gdn_concat_cur(cc);
    ggml_tensor *       cell = cgraph->nodes[i + 2];
    ggml_tensor *       cpy  = cgraph->nodes[i + 3];

    // the concat is read by the tail and the conv only, the tail by the state store only
    ggml_cuda_gdn_conv_args args;
    if (!ggml_cuda_match_gdn_conv(cgraph, j, args, true) || ggml_node_get_use_count(cgraph, i) != 2 ||
        ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    if (args.y->ne[1] > GGML_CUDA_GDN_CONV_MAX_TOKENS) {
        args.past = past;
        args.cur  = cur;
        args.cell = cell;
        if (!ggml_cuda_gdn_conv_long_ok(args)) {
            return 0;
        }
    }
    // the nodes in between neither read the concat or the cell nor write past, cur or the cell
    for (int k = i + 4; k < j; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        // views neither read nor write (a view of the stored cell, e.g. the state passed on, is read after the conv)
        const bool no_write = n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
                              n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
        if (no_write) {
            continue;
        }
        for (const ggml_tensor * t : { past, cur, (const ggml_tensor *) cell }) {
            if (ggml_cuda_tensors_overlap(n, t)) {
                return 0;
            }
        }
        for (int m = 0; m < GGML_MAX_SRC; ++m) {
            const ggml_tensor * src = n->src[m];
            if (src != nullptr && (ggml_cuda_tensors_overlap(src, cc) || ggml_cuda_tensors_overlap(src, cell))) {
                return 0;
            }
        }
    }

    auto & d = cuda_ctx->gdn_concat;
    d.cc   = cc;
    d.past = past;
    d.cur  = cur;
    d.cell = cell;
    d.cpy  = cpy;
    return 3;
}

static bool ggml_cuda_shexp_gate_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_SHEXP_GATE_FUSION") != nullptr;
    return disabled;
}

// the tail without the residual add (qwen4exp: the hyper-connection post follows), GGML_CUDA_DISABLE_SHEXP_GATE_NORES
static bool ggml_cuda_shexp_gate_nores_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_SHEXP_GATE_NORES") != nullptr;
    return disabled;
}

// mul_mat(w_gate, x) -> sigmoid -> mul(shexp) -> add(moe_out) [-> add(residual)]: gated shared expert tail.
// moe: moe_out is the output of a deferred MoE weighted reduction, read from the expert outputs instead
static int ggml_cuda_try_fuse_shexp_gate_impl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                              const ggml_cuda_shexp_moe_src * moe) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD };
    int n_ops = sizeof(ops) / sizeof(ops[0]);

    if (ggml_cuda_shexp_gate_disabled() || cgraph->nodes[i]->op != GGML_OP_MUL_MAT ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }

    ggml_tensor * const * n = cgraph->nodes + i;
    {
        const int out5 = i + 4;
        const bool res_add = ggml_can_fuse_subgraph(cgraph, i, 5, ops, &out5, 1) &&
                             (n[4]->src[0] == n[3] || n[4]->src[1] == n[3]);
        if (!res_add) {
            const int out4 = i + 3;
            if (ggml_cuda_shexp_gate_nores_disabled() || !ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out4, 1)) {
                return 0;
            }
            n_ops = 4;
        }
    }

    const ggml_tensor * w_gate = n[0]->src[0];
    const ggml_tensor * x      = n[0]->src[1];

    // the other operand of a binary node whose one operand is prev
    const auto other = [](const ggml_tensor * node, const ggml_tensor * prev) -> const ggml_tensor * {
        if (node->src[0] == prev) {
            return node->src[1];
        }
        return node->src[1] == prev ? node->src[0] : nullptr;
    };

    if (n[1]->src[0] != n[0] || ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SIGMOID || n[2]->src[1] != n[1]) {
        return 0;
    }
    const ggml_tensor * shexp    = n[2]->src[0];
    const ggml_tensor * moe_out  = other(n[3], n[2]);
    const ggml_tensor * residual = n_ops == 5 ? other(n[4], n[3]) : nullptr;
    if (!moe_out || (n_ops == 5 && !residual) || ggml_get_src_scale(n[0], 0) || !ggml_cuda_shexp_gate_supported(x, w_gate)) {
        return 0;
    }
    if (n[0]->ne[0] != 1 || n[0]->ne[1] != x->ne[1]) {
        return 0;
    }
    for (const ggml_tensor * t : { shexp, moe_out, residual, (const ggml_tensor *) n[2], (const ggml_tensor *) n[3],
                                   (const ggml_tensor *) n[n_ops - 1] }) {
        if (t == nullptr) {
            continue;
        }
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, x) || t->nb[0] != sizeof(float) || t->nb[1] % 16 != 0 ||
            ((uintptr_t) t->data) % 16 != 0) {
            return 0;
        }
    }
    // the graph allocator often puts dst in place over moe_out, or over x once the gate was its last reader: a block
    // reads and writes only its own row and reads all of x before the block barrier, so dst may alias the row inputs
    // exactly, but must not overlap anything else
    ggml_tensor * dst = n[n_ops - 1];
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(dst, w_gate)) {
        return 0;
    }
    for (const ggml_tensor * t : { x, shexp, moe_out, residual }) {
        if (t != nullptr && overlap(dst, t) && (t->data != dst->data || t->nb[1] != dst->nb[1])) {
            return 0;
        }
    }
    if (moe != nullptr && !ggml_cuda_shexp_moe_src_ok(*moe, moe_out, { dst })) {
        return 0;
    }

    // + the next rms_norm -> mul (attn_norm of the next layer) with the q8_1 copy for its matmul
    if (n_ops == 5) {
        static constexpr ggml_op ops_norm[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD,
                                                GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outputs[] = { i + 4, i + 6 };
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops + 2, ops_norm, outputs, 2) &&
            ggml_cuda_try_shexp_gate_rms_norm_q8_1(*cuda_ctx, cgraph, i + n_ops, x, w_gate, shexp, moe_out, residual, n[4],
                                                   moe)) {
            return n_ops + 1;
        }
    }

    ggml_cuda_op_shexp_gate(*cuda_ctx, x, w_gate, shexp, moe_out, residual, dst, moe);
    return n_ops - 1;
}

static bool ggml_cuda_moe_reduction_defer_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MOE_REDUCTION_DEFER") != nullptr;
    return disabled || ggml_cuda_shexp_gate_disabled();
}

// the gated shared expert tail (mul_mat .. add(residual), see above) a few nodes after the MoE weighted reduction match
// at node i that reads its output as moe_out, as the only reader: the node of the tail, or -1
static int ggml_cuda_match_moe_reduction_tail(const ggml_cgraph * cgraph, int i,
                                              const ggml_cuda_moe_weighted_reduction_match & match) {
    constexpr int max_gap = 16; // the shared expert gate/up/down in between

    const int out_idx = i + match.node_count - 1;
    if (cgraph->nodes[out_idx] != match.dst || ggml_node_get_use_count(cgraph, out_idx) != 1 ||
        (match.dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int k = out_idx + 1; k + 3 < cgraph->n_nodes && k <= out_idx + max_gap; ++k) {
        ggml_tensor * const * n = cgraph->nodes + k;
        if (n[0]->op != GGML_OP_MUL_MAT || n[1]->op != GGML_OP_UNARY || n[2]->op != GGML_OP_MUL ||
            n[3]->op != GGML_OP_ADD) {
            continue;
        }
        // without the residual add only as the tail of the no-residual fusion
        if ((k + 4 >= cgraph->n_nodes || n[4]->op != GGML_OP_ADD) && ggml_cuda_shexp_gate_nores_disabled()) {
            return -1;
        }
        const bool reads = (n[3]->src[0] == n[2] && n[3]->src[1] == match.dst) ||
                           (n[3]->src[1] == n[2] && n[3]->src[0] == match.dst);
        return reads ? k : -1;
    }
    return -1;
}

// launch a deferred MoE weighted reduction as the graph has it (the tail after it is not fused after all)
static void ggml_cuda_moe_reduction_flush(ggml_backend_cuda_context * cuda_ctx) {
    auto & d = cuda_ctx->moe_reduction;
    if (d.dst != nullptr) {
        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, d.experts, d.expert_scale, d.weights, d.dst);
        d = {};
    }
}

void ggml_cuda_moe_reduction_end(ggml_backend_cuda_context * cuda_ctx) {
    ggml_cuda_moe_reduction_flush(cuda_ctx);
}

// the MoE weighted reduction (mul by the router weights + sum over the experts) whose only reader is a gated shared
// expert tail: nothing is launched here, the fused tail reads the expert outputs and the weights itself
// (ggml_cuda_fusion_add_alloc_deps keeps them alive until the tail)
static int ggml_cuda_try_defer_moe_reduction(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL || ggml_cuda_moe_reduction_defer_disabled() ||
        cuda_ctx->moe_reduction.dst != nullptr || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
        return 0;
    }
    const int out_idx = i + match.node_count - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &out_idx, 1)) {
        return 0;
    }
    const int k = ggml_cuda_match_moe_reduction_tail(cgraph, i, match);
    if (k < 0) {
        return 0;
    }
    // the nodes in between do not write the expert outputs or the weights
    for (int j = out_idx + 1; j < k; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
            n->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (const ggml_tensor * t : { match.experts, match.expert_scale, match.weights }) {
            if (t != nullptr && ggml_cuda_tensors_overlap(n, t)) {
                return 0;
            }
        }
    }

    auto & d = cuda_ctx->moe_reduction;
    d.experts      = match.experts;
    d.expert_scale = match.expert_scale;
    d.weights      = match.weights;
    d.dst          = match.dst;
    d.tail         = k;
    return match.node_count - 1;
}

static int ggml_cuda_try_fuse_shexp_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    auto & d = cuda_ctx->moe_reduction;
    if (d.dst == nullptr || i < d.tail) {
        return ggml_cuda_try_fuse_shexp_gate_impl(cuda_ctx, cgraph, i, nullptr);
    }
    GGML_ASSERT(i == d.tail && "the shared expert tail of a deferred MoE reduction was skipped");
    const ggml_cuda_shexp_moe_src moe = { d.experts, d.expert_scale, d.weights };
    const int n = ggml_cuda_try_fuse_shexp_gate_impl(cuda_ctx, cgraph, i, &moe);
    if (n == 0) {
        ggml_cuda_moe_reduction_flush(cuda_ctx);
    }
    d = {};
    return n;
}

static bool ggml_cuda_gated_norm_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GATED_NORM_FUSION") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_RMS_NORM_Q8_1") != nullptr;
    return disabled;
}

// RMS_NORM -> MUL(weight) at node i whose only reader is silu(z) * norm a few nodes later, with the z matmul in between
// (the gated norm of the Gated DeltaNet output; Qwen4: sigmoid(z) right after the norm): the node of the silu, or -1
static int ggml_cuda_match_gated_norm(const ggml_cgraph * cgraph, int i) {
    static const bool sigmoid_disabled = getenv("GGML_CUDA_DISABLE_GATED_NORM_SIGMOID") != nullptr;
    constexpr int max_gap = 6;
    if (i + 3 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm) ||
        ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        ((norm->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int j = i + 2; j + 1 < cgraph->n_nodes && j <= i + 1 + max_gap; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        if (u->op == GGML_OP_UNARY && (ggml_get_unary_op(u) == GGML_UNARY_OP_SILU ||
                                       (!sigmoid_disabled && ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID))) {
            const ggml_tensor * m = cgraph->nodes[j + 1];
            const bool ok = m->op == GGML_OP_MUL && ggml_node_get_use_count(cgraph, j) == 1 &&
                            ((m->src[0] == u && m->src[1] == mul) || (m->src[1] == u && m->src[0] == mul));
            return ok ? j : -1;
        }
    }
    return -1;
}

void ggml_cuda_gated_norm_end(ggml_backend_cuda_context * cuda_ctx) {
    auto & d = cuda_ctx->gated_norm;
    if (d.norm != nullptr) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, d.norm, d.mul);
        d = {};
    }
}

// the rms_norm * weight of a gated norm (see above) is deferred to the silu(z) * norm, which runs both in one kernel
// (ggml_cuda_fusion_add_alloc_deps keeps the norm input alive until then); if that kernel does not apply, the norm runs
// right before the silu
static int ggml_cuda_try_fuse_gated_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    auto & d = cuda_ctx->gated_norm;
    if (d.norm != nullptr) {
        if (i < d.unary) {
            return 0;
        }
        GGML_ASSERT(i == d.unary && "the silu of a deferred gated norm was skipped");
        ggml_tensor * norm = d.norm;
        ggml_tensor * mul  = d.mul;
        d = {};
        if (ggml_cuda_try_rms_norm_silu_mul_q8_1(*cuda_ctx, cgraph, i, norm, mul)) {
            return 1;
        }
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, norm, mul);
        return 0;
    }

    if (ggml_cuda_gated_norm_disabled() || cgraph->nodes[i]->op != GGML_OP_RMS_NORM ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int j = ggml_cuda_match_gated_norm(cgraph, i);
    if (j < 0) {
        return 0;
    }
    // the nodes in between do not write the norm input
    const ggml_tensor * x = cgraph->nodes[i]->src[0];
    for (int k = i + 2; k < j; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_PERMUTE &&
            n->op != GGML_OP_TRANSPOSE && ggml_cuda_tensors_overlap(n, x)) {
            return 0;
        }
    }
    d.norm  = cgraph->nodes[i];
    d.mul   = cgraph->nodes[i + 1];
    d.unary = j;
    return 1;
}

struct ggml_cuda_router_topk_match {
    const ggml_tensor *     w;
    const ggml_tensor *     x;
    ggml_tensor *           mm;
    ggml_tensor *           weights;
    ggml_tensor *           ids;
    const ggml_tensor *     denom;
    const ggml_tensor *     scale;
    ggml_cuda_topk_moe_args args;
    int                     n_nodes;
};

// the graph only: the f32 router matmul of an MoE layer at node i, followed by the softmax of the topk_moe fusion
static bool ggml_cuda_is_router_matmul(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const ggml_tensor * sm = cgraph->nodes[i + 1];
    return w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
           (mm->ne[0] == 128 || mm->ne[0] == 256) && sm->op == GGML_OP_SOFT_MAX && sm->src[0] == mm;
}

// the f32 router matrix x vector of one token (MoE gate_inp) at node i whose only reader is a softmax top-k at i + 1 that the
// topk_moe fusion takes: both in one kernel (the logits never leave the kernel except as scratch for the last block)
static bool ggml_cuda_match_router_topk(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                        ggml_cuda_router_topk_match & m) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_ROUTER_TOPK_FUSION") != nullptr;
    ggml_tensor * mm = cgraph->nodes[i];
    if (disabled || mm->op != GGML_OP_MUL_MAT || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm) ||
        ggml_nrows(x) != 1 || ggml_nrows(mm) != 1 || w->ne[0] % 2 != 0 || ggml_get_src_scale(mm, 0) ||
        (mm->ne[0] != 128 && mm->ne[0] != 256) || ggml_cuda_info().devices[cuda_ctx->device].warp_size != 64) {
        return false;
    }
    ggml_tensor * sm = cgraph->nodes[i + 1];
    if (sm->op != GGML_OP_SOFT_MAX || sm->src[0] != mm || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) || !args.softmax || args.prob_bias || args.delayed_softmax ||
        args.n_groups > 0) {
        return false;
    }

    // the nodes of the topk_moe fusion at i + 1 (see below), with the matmul in front
    std::vector<ggml_op> ops = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                 GGML_OP_GET_ROWS };
    int out_nodes[2];
    out_nodes[0] = i + ops.size() - 2;
    ggml_tensor *       ids   = cgraph->nodes[out_nodes[0]];
    const ggml_tensor * denom = nullptr;
    const ggml_tensor * scale = nullptr;
    if (args.norm) {
        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                GGML_OP_DIV, GGML_OP_RESHAPE });
        denom = cgraph->nodes[i + ops.size() - 3];
    }
    if (args.scale) {
        ops.insert(ops.end(), { GGML_OP_SCALE });
        scale = cgraph->nodes[i + ops.size() - 1];
    }
    ggml_tensor * weights = cgraph->nodes[i + ops.size() - 1];
    out_nodes[1] = i + ops.size() - 1;

    if (!ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) ||
        !ggml_cuda_should_use_topk_moe(sm, weights, mm, ids) || ids->ne[1] != 1 ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
        return false;
    }
    m = { w, x, mm, weights, ids, denom, scale, args, (int) ops.size() };
    return true;
}

static int ggml_cuda_try_fuse_router_topk(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_router_topk_match m;
    if (!ggml_cuda_match_router_topk(cuda_ctx, cgraph, i, m)) {
        return 0;
    }
    unsigned int * counters = ggml_cuda_q8_1_counters(*cuda_ctx, cuda_ctx->stream());
    if (counters == nullptr) {
        return 0;
    }
    // the last counter: the q8_1 epilogues count from the first one, and all of them are zero between kernels
    ggml_cuda_op_router_topk_moe(*cuda_ctx, m.w, m.x, m.mm, m.weights, m.ids, m.denom, m.scale, m.args,
                                 counters + ggml_backend_cuda_context::Q8_1_COUNTERS - 1);
    return m.n_nodes - 1;
}

static bool ggml_cuda_router_shexp_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_ROUTER_SHEXP_FUSION") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_ROUTER_TOPK_FUSION") != nullptr ||
                                 getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr;
    return disabled;
}

// the graph only (batch size independent): the shared expert gate/up/GLU at nodes i..i + 2 that the router kernel can take
// along (see ggml_cuda_router_shexp), reading the same f32 input x
static bool ggml_cuda_is_router_shexp_glu(const ggml_cgraph * cgraph, int i, const ggml_tensor * x) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * glu = cgraph->nodes[i + 2];
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i])) ||
        glu->src[1] == nullptr || up->src[1] != x || gate->src[1] != x || ggml_get_src_scale(up, 0) || ggml_get_src_scale(gate, 0)) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wg = gate->src[0];
    const ggml_type t = wu->type;
    return (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0) && wg->type == t &&
           ggml_are_same_shape(wu, wg) && ggml_is_matrix(wu) && ggml_is_contiguous(wu) && ggml_is_contiguous(wg) &&
           wu->ne[0] == 8*QK_K && wu->ne[1] % QK8_1 == 0 && x->ne[0] == wu->ne[0] && ggml_nrows(x) == 1 &&
           glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu);
}

// shared expert gate/up/GLU at i..i + 2 (moved in front of the router by ggml_cuda_fusion_add_alloc_deps) + the router
// top-k at i + 3: one kernel (GGML_CUDA_DISABLE_ROUTER_SHEXP_FUSION switches it off)
static int ggml_cuda_try_fuse_router_shexp(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_router_shexp_disabled() || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || i + 4 >= cgraph->n_nodes ||
        !ggml_cuda_is_router_matmul(cgraph, i + 3)) {
        return 0;
    }
    const ggml_tensor * x = cgraph->nodes[i + 3]->src[1];
    if (!ggml_cuda_is_router_shexp_glu(cgraph, i, x) || !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}) ||
        !ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        return 0;
    }
    ggml_cuda_router_topk_match m;
    if (!ggml_cuda_match_router_topk(cuda_ctx, cgraph, i + 3, m)) {
        return 0;
    }
    unsigned int * counters = ggml_cuda_q8_1_counters(*cuda_ctx, cuda_ctx->stream());
    if (counters == nullptr) {
        return 0;
    }
    ggml_tensor * glu = cgraph->nodes[i + 2];
    // the input in q8_1 (usually written by the norm before), and a q8_1 copy of the GLU for the down projection
    const void * y = ggml_cuda_q8_1_cache_get_or_quantize(*cuda_ctx, x, cuda_ctx->stream());
    if (y == nullptr) {
        return 0;
    }
    void * dst_q8_1 = ggml_cuda_try_glu_q8_1(*cuda_ctx, cgraph, i + 2);
    const ggml_tensor * up = glu->src[1];
    const ggml_tensor * gate = glu->src[0];
    ggml_cuda_router_shexp sh;
    sh.type          = up->src[0]->type;
    sh.up            = up->src[0]->data;
    sh.gate          = gate->src[0]->data;
    sh.y             = y;
    sh.dst           = (float *) glu->data;
    sh.dst_q8_1      = dst_q8_1;
    sh.q8_1_counters = counters;
    sh.nrows         = up->src[0]->ne[1];
    sh.stride_row    = up->src[0]->nb[1] / ggml_type_size(sh.type) / (QK_K / ggml_blck_size(sh.type));
    sh.glu_op        = ggml_get_glu_op(glu);
    sh.glu_limit     = ggml_get_op_params_f32(glu, 3);
    GGML_ASSERT(sh.nrows / QK8_1 < ggml_backend_cuda_context::Q8_1_COUNTERS - 1);
    ggml_cuda_op_router_topk_moe(*cuda_ctx, m.w, m.x, m.mm, m.weights, m.ids, m.denom, m.scale, m.args,
                                 counters + ggml_backend_cuda_context::Q8_1_COUNTERS - 1, &sh);
    return 3 + m.n_nodes - 1;
#else
    GGML_UNUSED_VARS(cuda_ctx, cgraph, i);
    return 0;
#endif // defined(GGML_USE_HIP)
}

// the graph only: node j is the shared expert down projection (MUL_MAT of a GLU output) that can go next to the routed
// down projection (MUL_MAT_ID) at node d: same shape, its input computed before d
static bool ggml_cuda_is_shexp_down_for(const ggml_cgraph * cgraph, int d, int j) {
    const ggml_tensor * down = cgraph->nodes[d];
    const ggml_tensor * sh   = cgraph->nodes[j];
    if (down->op != GGML_OP_MUL_MAT_ID || sh->op != GGML_OP_MUL_MAT || sh->src[1]->op != GGML_OP_GLU) {
        return false;
    }
    const ggml_tensor * w = sh->src[0];
    if (w->ne[0] != down->src[0]->ne[0] || w->ne[1] != down->src[0]->ne[1] || !ggml_is_matrix(w) ||
        ggml_get_src_scale(sh, 0) || ggml_get_src_scale(down, 0)) {
        return false;
    }
    for (int k = 0; k < d; ++k) {
        if (cgraph->nodes[k] == sh->src[1]) {
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_shexp_down_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_SHEXP_DOWN_FUSION") != nullptr || ggml_cuda_router_shexp_disabled();
    return disabled;
}

// the routed expert down projection (MUL_MAT_ID) of one token at i and the shared expert down projection at i + 1 (moved
// there by ggml_cuda_fusion_add_alloc_deps): one mul_mat_vec_q launch (GGML_CUDA_DISABLE_SHEXP_DOWN_FUSION switches it off)
static int ggml_cuda_try_fuse_shexp_down(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_shexp_down_disabled() || i + 1 >= cgraph->n_nodes || !ggml_cuda_is_shexp_down_for(cgraph, i, i + 1) ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * down = cgraph->nodes[i];
    ggml_tensor * sh   = cgraph->nodes[i + 1];
    if ((down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sh->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        // not ggml_cuda_should_fuse_mul_mat_vec_q(down): it takes the n_used rows of src1 for tokens, one token (checked
        // below) always goes to mul_mat_vec_q
        !ggml_cuda_should_fuse_mul_mat_vec_q(sh) ||
        !ggml_cuda_mmvq_shared_down_supported(down->src[0], down->src[1], down->src[2], down, sh->src[0], sh->src[1], sh)) {
        return 0;
    }
    // the two outputs are separate from all inputs
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (const ggml_tensor * o : { (const ggml_tensor *) down, (const ggml_tensor *) sh }) {
        for (const ggml_tensor * t : { down->src[1], down->src[2], sh->src[1] }) {
            if (overlap(o, t)) {
                return 0;
            }
        }
    }
    if (overlap(down, sh)) {
        return 0;
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.shared_up   = sh->src[0];
    fusion.shared_src1 = sh->src[1];
    fusion.shared_dst  = sh;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, down->src[0], down->src[1], down->src[2], down, &fusion);
    return 1;
}

static bool ggml_cuda_mmvq_multi_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_MULTI") != nullptr || getenv("GGML_CUDA_DISABLE_MMVQ_GCN") != nullptr;
    return disabled;
}

// a quantized single column MUL_MAT of 2048 wide rows that ggml_cuda_try_fuse_mmvq_multi may take
static bool ggml_cuda_is_mmvq_multi_candidate(const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT || t->src[2] != nullptr || ggml_get_src_scale(t, 0) != nullptr) {
        return false;
    }
    const ggml_type type = t->src[0]->type;
    const ggml_tensor * y = t->src[1];
    return (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) &&
           t->src[0]->op == GGML_OP_NONE && y->type == GGML_TYPE_F32 && y->ne[0] == 8*QK_K && ggml_nrows(y) == 1;
}

// up to 3 MUL_MATs of one column at i, i + 1, i + 2 that read the same vector (attention q/k/v, Gated DeltaNet qkv/z,
// grouped by ggml_cuda_fusion_add_alloc_deps): one launch (GGML_CUDA_DISABLE_MMVQ_MULTI switches it off)
static int ggml_cuda_try_fuse_mmvq_multi(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_mmvq_multi_disabled() || !ggml_cuda_is_mmvq_multi_candidate(cgraph->nodes[i]) ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * mm[3] = { cgraph->nodes[i], nullptr, nullptr };
    int n = 1;
    while (n < 3 && i + n < cgraph->n_nodes && cgraph->nodes[i + n]->op == GGML_OP_MUL_MAT &&
           cgraph->nodes[i + n]->src[1] == mm[0]->src[1]) {
        mm[n] = cgraph->nodes[i + n];
        ++n;
    }
    // a gate/up pair of a GLU has its own fusion
    if (n == 2 && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        return 0;
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (; n >= 2; --n) {
        bool ok = ggml_cuda_mmvq_multi_supported(mm, n);
        for (int k = 0; ok && k < n; ++k) {
            ok = (mm[k]->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_cuda_should_fuse_mul_mat_vec_q(mm[k]) &&
                 !overlap(mm[k], mm[0]->src[1]);
            for (int l = 0; ok && l < k; ++l) {
                ok = !overlap(mm[k], mm[l]);
            }
        }
        if (ok) {
            ggml_cuda_mul_mat_vec_q_multi(*cuda_ctx, mm, n);
            return n - 1;
        }
    }
    return 0;
}

// MUL_MAT at i and SCALE of it at i + 1 (the qwen4exp hyper-connection down projection, scaled by 1/hc): the scale is
// applied when mul_mat_vec_q_gcn_ks writes the sum, the MUL_MAT result is never written
static int ggml_cuda_try_fuse_mmvq_scale(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i + 1]->op != GGML_OP_SCALE) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    ggml_tensor * sc = cgraph->nodes[i + 1];
    if (!ggml_node_has_n_uses(cgraph, i, 1) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !cuda_ctx->stream_context().concurrent_events.empty() || !ggml_cuda_mmvq_ks_scale_supported(mm, sc)) {
        return 0;
    }
    ggml_cuda_mul_mat_vec_q_ks_scale(*cuda_ctx, mm, sc);
    return 1;
}

// qwen4exp prefill: MUL_MAT (hc up) at i [-> RESHAPE] -> DSV4_HC_PRE (gated by the MUL_MAT result) in one GEMM on GCN,
// see ggml_cuda_mul_mat_q_hc_pre
static int ggml_cuda_try_fuse_hc_up_pre(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes || !ggml_node_has_n_uses(cgraph, i, 1) ||
        (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || mm->type != GGML_TYPE_F32 || ggml_get_src_scale(mm, 0) != nullptr ||
        !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    int j = i + 1;
    const ggml_tensor * gin = mm;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == gin &&
           ggml_node_get_use_count(cgraph, j) == 1) {
        gin = cgraph->nodes[j++];
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * pre = cgraph->nodes[j];
    if (pre->op != GGML_OP_DSV4_HC_PRE || pre->src[1] != gin || ggml_get_op_params_i32(pre, 1) == 0 ||
        !ggml_is_contiguous(mm) || gin->ne[0] != pre->src[0]->ne[0] || gin->ne[1] != pre->src[0]->ne[1] ||
        !ggml_cuda_mul_mat_q_hc_pre_supported(mm->src[0], mm->src[1], pre->src[0], pre)) {
        return 0;
    }
    ggml_cuda_mul_mat_q_hc_pre(*cuda_ctx, mm->src[0], mm->src[1], pre->src[0], pre);
    return j - i;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_mmvq_scale(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_hc_up_pre(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_hc_post_rms_norm_q8_1(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_hc_post_rms_norm_mmq(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_hc_silu_up_pre_q8_1(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_kpool_norm(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fill_concat_set_rows(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_top_k_mask_fused(*cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_router_shexp(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_router_topk(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_shexp_down(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_mmvq_multi(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_gated_norm(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (cgraph->nodes[i]->op == GGML_OP_CONT && ggml_cuda_try_cont_unary_mul_q8_1(*cuda_ctx, cgraph, i)) {
        return 2;
    }

    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_gdn_gate(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_defer_gdn_concat(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_shexp_gate(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_defer_moe_reduction(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_gdn_conv(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.dst_q8_1   = ggml_cuda_try_glu_q8_1(*cuda_ctx, cgraph, i + 2);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        if (!ggml_cuda_try_rms_norm_mul_q8_1(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        if (!ggml_cuda_try_unary_mul_q8_1(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    // the shared expert gate/up/GLU reading the input of a router: in front of the router, for ggml_cuda_try_fuse_router_shexp
    if (!ggml_cuda_router_shexp_disabled()) {
        for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
            if (!ggml_cuda_is_router_matmul(cgraph, i)) {
                continue;
            }
            const ggml_tensor * x = cgraph->nodes[i]->src[1];
            for (int j = i + 2; j + 2 < cgraph->n_nodes; ++j) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (n->op == GGML_OP_RMS_NORM || ggml_cuda_is_router_matmul(cgraph, j)) {
                    break;  // next layer
                }
                // right after the routed gate/up/GLU it was grouped with them for the same type fusion above
                const bool grouped = cgraph->nodes[j - 1]->op == GGML_OP_GLU && cgraph->nodes[j - 2]->op == GGML_OP_MUL_MAT_ID;
                if (!grouped && ggml_cuda_is_router_shexp_glu(cgraph, j, x)) {
                    std::rotate(cgraph->nodes + i, cgraph->nodes + j, cgraph->nodes + j + 3);
                    i += 3;
                    break;
                }
            }
        }
    }
    // the shared expert down projection whose input is ready before the routed down projection: right after it, for
    // ggml_cuda_try_fuse_shexp_down
    if (!ggml_cuda_shexp_down_disabled()) {
        for (int d = 0; d + 1 < cgraph->n_nodes; ++d) {
            if (cgraph->nodes[d]->op != GGML_OP_MUL_MAT_ID || cgraph->nodes[d]->src[1]->op != GGML_OP_GLU) {
                continue;
            }
            for (int j = d + 1; j < cgraph->n_nodes; ++j) {
                const ggml_op op = cgraph->nodes[j]->op;
                if (op == GGML_OP_RMS_NORM || op == GGML_OP_MUL_MAT_ID) {
                    break;  // next layer
                }
                if (ggml_cuda_is_shexp_down_for(cgraph, d, j)) {
                    std::rotate(cgraph->nodes + d + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                    // the shared output must not take the place of the routed inputs (one launch reads them)
                    params->add_alloc_dep(params->user_data, cgraph->nodes[d]->src[1], cgraph->nodes[d + 1]);
                    params->add_alloc_dep(params->user_data, cgraph->nodes[d]->src[2], cgraph->nodes[d + 1]);
                    d += 1;
                    break;
                }
            }
        }
    }
    // ggml_cuda_try_fuse_gdn_conv runs a Gated DeltaNet conv and the gdn_gate after it in one launch only when the gate
    // outputs do not take the place of what the conv reads, which otherwise depends on where the allocator puts them:
    // keep the conv inputs (the window, or the past state and the current rows of its concat) alive until the gate
    static const bool gdn_gate_deps_disabled = getenv("GGML_CUDA_DISABLE_GDN_CONV_GATE_MERGE") != nullptr ||
                                               getenv("GGML_CUDA_DISABLE_GDN_CONV_GATE_DEPS") != nullptr;
    if (!gdn_gate_deps_disabled) {
        constexpr int n_conv = sizeof(GGML_CUDA_GDN_CONV_OPS) / sizeof(GGML_CUDA_GDN_CONV_OPS[0]);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * conv = cgraph->nodes[i];
            if (conv->op != GGML_OP_SSM_CONV) {
                continue;
            }
            int j = i + n_conv;
            for (int gap = 0; gap < 4 && j < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[j]->op); ++gap) {
                ++j;
            }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT) {
                continue;
            }
            ggml_tensor * last = cgraph->nodes[std::min(j + 8, cgraph->n_nodes - 1)];
            ggml_tensor * x = conv->src[0];
            std::vector<ggml_tensor *> keep = { x };
            if (x->op == GGML_OP_CONCAT) {
                keep.push_back(x->src[0]);
                // the current rows: a transposed view, or a copy of one
                for (ggml_tensor * c = x->src[1]; c != nullptr && keep.size() < 8; c = c->view_src ? c->view_src : c->src[0]) {
                    keep.push_back(c);
                    if (c->op == GGML_OP_MUL_MAT || c->op == GGML_OP_NONE) {
                        break;
                    }
                }
            }
            for (ggml_tensor * t : keep) {
                for (; t != nullptr; t = t->view_src) {
                    params->add_alloc_dep(params->user_data, t, last);
                }
            }
        }
    }
    // the later MUL_MATs of one column that read the vector of an earlier one (attention k/v after q, Gated DeltaNet z
    // after qkv): right after it, for ggml_cuda_try_fuse_mmvq_multi. GLU gate/up pairs stay as they are.
    if (!ggml_cuda_mmvq_multi_disabled()) {
        const auto in_glu = [&](int k) {
            for (int g = k + 1; g < cgraph->n_nodes && g <= k + 2; ++g) {
                const ggml_tensor * n = cgraph->nodes[g];
                if (n->op == GGML_OP_GLU && (n->src[0] == cgraph->nodes[k] || n->src[1] == cgraph->nodes[k])) {
                    return true;
                }
            }
            return false;
        };
        for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
            if (!ggml_cuda_is_mmvq_multi_candidate(cgraph->nodes[i]) || in_glu(i)) {
                continue;
            }
            const ggml_tensor * y = cgraph->nodes[i]->src[1];
            const ggml_tensor * y_root = y;
            while (y_root->view_src != nullptr) {
                y_root = y_root->view_src;
            }
            int n = 1;
            for (int j = i + 1; j < cgraph->n_nodes && j <= i + 24 && n < 3; ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                // this runs before the graph is allocated, so the data of the intermediate tensors is still null:
                // compare the view roots, and the data only once it is set
                const ggml_tensor * t_root = t;
                while (t_root->view_src != nullptr) {
                    t_root = t_root->view_src;
                }
                const bool writes_y = t != y && ((t_root == y_root && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) ||
                                                 (y->data != nullptr && t->data == y->data));
                if (t->op == GGML_OP_MUL_MAT_ID || writes_y) {
                    break;  // next layer, or y is written
                }
                if (t->src[1] != y || !ggml_cuda_is_mmvq_multi_candidate(t) || in_glu(j)) {
                    continue;
                }
                if (j != i + n) {
                    std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
                }
                ++n;
            }
            i += n - 1;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        // a deferred Gated DeltaNet concat is computed by the conv a few nodes later
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && !ggml_cuda_gdn_concat_disabled()) {
            const int j = ggml_cuda_match_gdn_concat(cgraph, i);
            if (j >= 0) {
                // until the last node of the fused conv: the q/k norm outputs must not take the place of cur either
                constexpr int n_conv = sizeof(GGML_CUDA_GDN_CONV_OPS) / sizeof(GGML_CUDA_GDN_CONV_OPS[0]);
                ggml_tensor * last = cgraph->nodes[std::min(j + n_conv - 1, cgraph->n_nodes - 1)];
                ggml_tensor * cc = cgraph->nodes[i];
                params->add_alloc_dep(params->user_data, cc->src[0], last);
                const ggml_tensor * cur = ggml_cuda_gdn_concat_cur(cc);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(cur), last);
                if (cur->view_src != nullptr) {
                    params->add_alloc_dep(params->user_data, cur->view_src, last);
                }
            }
        }

        // the gdn_gate merged into the launch of the conv before it (ggml_cuda_try_fuse_gdn_conv) must not write where the
        // conv reads: the conv inputs stay alive until the gate outputs
        if (cgraph->nodes[i]->op == GGML_OP_SSM_CONV) {
            constexpr int n_conv = sizeof(GGML_CUDA_GDN_CONV_OPS) / sizeof(GGML_CUDA_GDN_CONV_OPS[0]);
            static constexpr ggml_op gate_ops[] = {
                GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
                GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY,
            };
            constexpr int n_gate = sizeof(gate_ops) / sizeof(gate_ops[0]);
            int g = i + n_conv;
            while (g < cgraph->n_nodes && g < i + n_conv + 4 && ggml_op_is_empty(cgraph->nodes[g]->op)) {
                ++g;
            }
            bool is_gate = g + n_gate <= cgraph->n_nodes;
            for (int k = 0; is_gate && k < n_gate; ++k) {
                is_gate = cgraph->nodes[g + k]->op == gate_ops[k];
            }
            if (is_gate) {
                ggml_tensor * last = cgraph->nodes[g + n_gate - 1];
                ggml_tensor * conv = cgraph->nodes[i];
                for (int j = 0; j < GGML_MAX_SRC && conv->src[j]; ++j) {
                    params->add_alloc_dep(params->user_data, conv->src[j], last);
                }
                // a deferred concat: the conv reads its inputs (see the CONCAT case above)
                const ggml_tensor * cc = conv->src[0];
                if (cc->op == GGML_OP_CONCAT && cc->src[1] != nullptr && cc->src[1]->src[0] != nullptr) {
                    params->add_alloc_dep(params->user_data, cc->src[0], last);
                    params->add_alloc_dep(params->user_data, cc->src[1], last);
                    params->add_alloc_dep(params->user_data, cc->src[1]->src[0], last);
                    if (cc->src[1]->src[0]->src[0] != nullptr) {
                        params->add_alloc_dep(params->user_data, cc->src[1]->src[0]->src[0], last);
                    }
                    if (cc->src[1]->src[0]->view_src != nullptr) {
                        params->add_alloc_dep(params->user_data, cc->src[1]->src[0]->view_src, last);
                    }
                }
            }
        }

        // a deferred gated norm reads its input in the silu(z) * norm kernel
        if (!ggml_cuda_gated_norm_disabled() && cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            const int j = ggml_cuda_match_gated_norm(cgraph, i);
            if (j >= 0) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[j + 1]);
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            std::vector<ggml_tensor *> readers = { match.dst };
            // deferred to the shared expert tail: the inputs stay alive until the tail output, and the next norm output
            // the tail may write too
            const int k = ggml_cuda_moe_reduction_defer_disabled() ? -1 : ggml_cuda_match_moe_reduction_tail(cgraph, i, match);
            if (k >= 0) {
                readers.push_back(cgraph->nodes[k + 4]);
                if (k + 6 < cgraph->n_nodes && cgraph->nodes[k + 5]->op == GGML_OP_RMS_NORM &&
                    cgraph->nodes[k + 5]->src[0] == cgraph->nodes[k + 4] && cgraph->nodes[k + 6]->op == GGML_OP_MUL) {
                    readers.push_back(cgraph->nodes[k + 6]);
                }
            }
            for (ggml_tensor * r : readers) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), r);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), r);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), r);
                }
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
