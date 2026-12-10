#pragma once

#include "common.cuh"

// qwen4exp QSA indexer cache write (llama_model_qwen4exp::graph::build_qsa_sel): the raw key of each token goes into
// its cache row next to a constant block (the pooled key slot, filled with zeros),
//   set_rows(cache, view(reshape(concat(k_raw, fill(c), dim 0))), k_idxs)
// in one kernel instead of fill, concat and set_rows. Exact: the values are copied and converted as set_rows does.
// Returns the number of extra nodes consumed, 0 if the graph does not match.
// GGML_CUDA_DISABLE_FILL_CONCAT_SET_ROWS_FUSION switches it off.
int ggml_cuda_try_fill_concat_set_rows(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
