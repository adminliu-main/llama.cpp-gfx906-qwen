#pragma once

#include "common.cuh"

// qwen4exp QSA indexer: the pooled key of each new block of kpool cells (llama_model_qwen4exp::graph::build_qsa_sel),
//   rows = get_rows(cache keys, idxs) -> [D, kpool, n_new], pooled = cont(rows[:, 0]) + rows[:, 1] + ... (in order),
//   rms_norm(scale(pooled)) * w
// in one kernel instead of get_rows, cont, kpool-1 adds, scale, rms_norm(+mul). Same order of the float operations as
// those kernels. Returns the number of extra nodes consumed, 0 if the graph does not match.
// GGML_CUDA_DISABLE_KPOOL_NORM_FUSION switches it off.
// When the rows go on through reshape -> rope_multi -> reshape -> set_rows (the pooled key into its cache row), the
// kernel also applies the rope (same math as rope_multi) and writes the cache rows itself, so the rope and set_rows
// kernels are skipped too. GGML_CUDA_DISABLE_KPOOL_ROPE_FUSION switches only that part off.
int ggml_cuda_try_kpool_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
