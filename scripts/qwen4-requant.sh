#!/usr/bin/env bash
# Re-quantize unsloth Qwen4-35B-A3B UD-Q4_K_XL for faster decode on gfx906.
#
# UD-Q4_K_XL stores the large non-expert matrices (attention q / qkv_gate / output,
# ssm_out, hyper-connection matrices) as Q8_0. This script re-quantizes only those to
# Q5_K / Q6_K using unsloth's imatrix. Every other tensor (experts, embeddings, ...) is
# copied unchanged. Decode goes from ~97 to ~113 t/s on a Vega II; perplexity stays the same.
#
# Usage: scripts/qwen4-requant.sh <UD-Q4_K_XL first shard .gguf> <imatrix_unsloth.gguf> <output .gguf>
# Needs a build of this repo in ./build (llama-quantize) and python3 with numpy.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
in=${1:?usage: qwen4-requant.sh <input .gguf> <imatrix .gguf> <output .gguf>}
imatrix=${2:?missing imatrix}
out=${3:?missing output path}
types=$(mktemp)
python3 "$src/scripts/qwen4-requant-types.py" "$src/gguf-py" "$in" > "$types"
"$src/build/bin/llama-quantize" --allow-requantize --keep-split --imatrix "$imatrix" \
    --tensor-type-file "$types" "$in" "$out" Q4_K_M "$(nproc)"
rm -f "$types"
