# llama.cpp-gfx906-qwen

llama.cpp optimized for 32 GB AMD gfx906 GPUs (MI50 32GB / MI60 / Radeon Pro Vega II), focused on Qwen3.5 / Qwen3.6 / Qwen4 35B-A3B. Based on upstream llama.cpp `e5cd6e3`.

[中文](#中文)

## Speed

Single Radeon Pro Vega II, ROCm 6.2.4, tokens/s, upstream → this repo:

| Model | Prefill pp512 | Prefill pp2048 | Decode tg128 |
|---|---|---|---|
| Qwen3.5-35B-A3B Q4_K_M | 1425 → 1954 | 1424 → 2363 | 91 → 153 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 1435 → 2006 | 1417 → 2498 | 85 → 132 |
| Qwen4-35B-A3B UD-Q4_K_XL | 1152 → 1748 | 1150 → 2198 | 63 → 97 |
| Qwen4-35B-A3B UD-Q4_K_XL, re-quantized (see below) | — → 1735 | — → 2192 | — → 113 |

Similar gains at 8k context depth. Perplexity unchanged within noise.

## Build

```bash
git clone https://github.com/adminliu-main/llama.cpp-gfx906-qwen
cd llama.cpp-gfx906-qwen
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx906 -DGGML_HIP_NO_VMM=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
build/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -ot per_layer_token_embd=CPU --lazy-mode off \
    -ngl 99 -fa on -ctk f16 -ctv f16 -c 32768 -b 2048 -ub 2048 --jinja
```

- For Qwen3.5 / Qwen3.6, drop `-ot` and `--lazy-mode`.
- Use `-ub 2048` and f16 KV cache.

## Faster Qwen4 decode: re-quantization

unsloth's Qwen4 UD-Q4_K_XL stores the large non-expert matrices (attention, ssm_out, hyper-connection matrices) as Q8_0. They are read for every generated token, so they slow down decode.

`scripts/qwen4-requant.sh` re-quantizes only those matrices to Q5_K / Q6_K, using unsloth's imatrix. All other tensors, including the experts, are copied unchanged. Decode goes from 97 to 113 t/s and perplexity stays the same.

```bash
scripts/qwen4-requant.sh Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf imatrix_unsloth.gguf Qwen4-35B-A3B-requant.gguf
```

`imatrix_unsloth.gguf` is in the same unsloth repo as the GGUF. The script needs the build above and python3 with numpy.

## Notes

- Tested on Radeon Pro Vega II with ROCm 6.2.4.
- Tuned for these models; other models gain less.
- The original llama.cpp README is in [README.upstream.md](README.upstream.md).

## License

MIT, same as llama.cpp.

---

## 中文

针对 32 GB 的 AMD gfx906 显卡（MI50 32GB / MI60 / Radeon Pro Vega II）优化的 llama.cpp，主要优化 Qwen3.5 / Qwen3.6 / Qwen4 35B-A3B。基于上游 llama.cpp `e5cd6e3`。

### 速度

单张 Radeon Pro Vega II，ROCm 6.2.4，token/s，上游 → 本仓库：

| 模型 | 读入 pp512 | 读入 pp2048 | 生成 tg128 |
|---|---|---|---|
| Qwen3.5-35B-A3B Q4_K_M | 1425 → 1954 | 1424 → 2363 | 91 → 153 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 1435 → 2006 | 1417 → 2498 | 85 → 132 |
| Qwen4-35B-A3B UD-Q4_K_XL | 1152 → 1748 | 1150 → 2198 | 63 → 97 |
| Qwen4-35B-A3B UD-Q4_K_XL，重量化（见下文） | — → 1735 | — → 2192 | — → 113 |

已有 8k 上下文时提升差不多。PPL 在误差范围内不变。

### 编译

```bash
git clone https://github.com/adminliu-main/llama.cpp-gfx906-qwen
cd llama.cpp-gfx906-qwen
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx906 -DGGML_HIP_NO_VMM=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 运行

```bash
build/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -ot per_layer_token_embd=CPU --lazy-mode off \
    -ngl 99 -fa on -ctk f16 -ctv f16 -c 32768 -b 2048 -ub 2048 --jinja
```

- Qwen3.5 / Qwen3.6 去掉 `-ot` 和 `--lazy-mode`。
- 建议用 `-ub 2048` 和 f16 KV。

### Qwen4 生成提速：重量化

unsloth 的 Qwen4 UD-Q4_K_XL 把大的非专家矩阵（注意力、ssm_out、门控残差的矩阵）存成 Q8_0。每生成一个 token 都要读一遍这些矩阵，所以生成慢。

`scripts/qwen4-requant.sh` 只把这些矩阵用 unsloth 的 imatrix 重新量化成 Q5_K / Q6_K，其他张量（包括专家）原样拷贝。生成从 97 提到 113 t/s，PPL 不变。

```bash
scripts/qwen4-requant.sh Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf imatrix_unsloth.gguf Qwen4-35B-A3B-requant.gguf
```

`imatrix_unsloth.gguf` 和 GGUF 在同一个 unsloth 仓库里。脚本需要先按上面编译好，以及装有 numpy 的 python3。

### 说明

- 在 Radeon Pro Vega II + ROCm 6.2.4 上测试。
- 专门针对这几个模型调的，其他模型收益小。
- llama.cpp 原来的 README 在 [README.upstream.md](README.upstream.md)。

### 许可

MIT，和 llama.cpp 相同。
