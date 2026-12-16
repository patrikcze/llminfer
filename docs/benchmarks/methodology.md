# Benchmark Methodology & Hardware Verification Matrix

## 1. Benchmark v2 Schema & Statistical Reporting

`llminfer benchmark --json` emits a versioned JSON schema (`"schema_version": 2`) using monotonic clocks (`std::chrono::steady_clock`) with GPU synchronization (`llama_synchronize`) separating prompt prefill from token generation:

- **Descriptive statistics:** `min`, `max`, `mean`, `median`, `stddev`, `p95` across configurable `--warmup` and `--repeats` runs for:
  - `prompt_tok_per_sec`
  - `gen_tok_per_sec`
  - `ttft_ms`
  - `total_ms`
  - `queue_wait_ms`
- **Cache separation (`--cached-prefix`):** Runs a cold full-prefill suite first, then optionally measures a warm same-boundary continuation reporting `cached_tokens`, `prefix_cache_reused`, and reduced `ttft_ms`.
- **Metadata captured:** `llminfer_version`, `backend`, `backend_version`, `model`, `architecture`, `quantization`, `context_capacity`, `model_load_ms`, `effective_config`, `hardware`, `peak_rss_bytes`, `peak_vram_bytes`.

### Regression Detection

```bash
python3 scripts/benchmark_compare.py \
  --baseline bench_baseline.json \
  --candidate bench_candidate.json \
  --threshold-pct 5.0
```

Refuses cross-model comparisons (exit code 2) and flags median generation throughput regressions exceeding 5% for investigation.

## 2. Hardware & Platform Verification Matrix

Every entry uses strict evidence classification:
- **Verified (Execution)** — real model inference executed and measured on physical hardware.
- **Verified (CI Compile + Unit/Synthetic Tests)** — compiled and unit/API tests passed on CI runner without GPU hardware.
- **Implemented / Blocked (Hardware Unavailable)** — build preset & backend wiring implemented; physical GPU execution pending access to target hardware.

| Platform | Backend | Status | Evidence / Notes |
|---|---|---|---|
| **macOS ARM64 (Apple M5, 32 GiB)** | GGUF Metal | **Performance Verified** | Verified on `gpt2` (124M), `gemma-4-26B-A4B-it-Q4_0` (40.9 tok/s), 2-shard `Qwen4-35B-A3B` at 4K/16K/32K ctx (37–40 tok/s) |
| **macOS ARM64 (Apple M5, 32 GiB)** | GGUF CPU + Accelerate | **Performance Verified** | Verified on `gpt2` Q8_0 (629–697 tok/s median, 5× TTFT speedup on cached prefix) |
| **macOS ARM64 (Apple M5, 32 GiB)** | Native Swift MLX (`mlx-swift-lm` 3.33.0) | **Performance Verified** | Verified on `Qwen3-4B-Instruct-2507-4bit` at 4K/16K ctx (53–58 tok/s, tool calls, cancel/recovery) |
| **Windows 11 x64** | GGUF CPU (MSVC) | **CI Compiled + Unit Tested** | Green on `windows-2022` CI & `v0.1.0` release; real-model GPU/PowerShell execution pending Windows host |
| **Windows 11 x64** | GGUF NVIDIA CUDA / Vulkan | **Implemented (Hardware Unavailable)** | CMake presets `windows-x64-cuda-release` & `windows-x64-vulkan-release` present; GPU execution unverified |
| **Linux x64** | GGUF CPU + ASan/UBSan | **CI Compiled + Unit/Sanitizer Tested** | Green on `ubuntu-24.04` CI & `v0.1.0` release |
| **Linux x64** | GGUF NVIDIA CUDA / Vulkan / Multi-GPU | **Implemented (Hardware Unavailable)** | CMake presets + `--tensor-split` + `LLAMA_SPLIT_MODE_LAYER` implemented; GPU execution unverified |
| **Linux ARM64** | GGUF CPU | **CI Compiled + Unit Tested** | Green on `ubuntu-24.04-arm` CI & `v0.1.0` release |

## 3. Reproducible Multi-GPU Test Plan (e.g. 4× NVIDIA A16)

For systems equipped with 4× NVIDIA A16 (16 GiB VRAM per GPU, 64 GiB total):

1. Build CUDA binary natively:
   ```bash
   cmake --preset linux-x64-cuda-release
   cmake --build --preset linux-x64-cuda-release -j
   ```
2. Verify device enumeration and per-device VRAM reporting:
   ```bash
   ./build/linux-x64-cuda-release/llminfer devices --json
   ```
   Confirm all 4 `CUDA0`..`CUDA3` devices report ~16 GiB total VRAM.
3. Inspect memory estimate before loading (never exceed aggregate VRAM):
   ```bash
   ./build/linux-x64-cuda-release/llminfer models inspect /models/model-00001-of-00002.gguf --json
   ```
4. Execute equal 4-way layer split with synchronized benchmark v2:
   ```bash
   ./build/linux-x64-cuda-release/llminfer benchmark \
     --model /models/model-00001-of-00002.gguf \
     --gpu-layers -1 \
     --tensor-split 0.25,0.25,0.25,0.25 \
     --ctx-size 16384 --prompt-len 512 --gen-len 128 --warmup 1 --repeats 5 --cached-prefix --json
   ```
5. Verify single-device pinning (`--device CUDA0`) refuses silent fallback when an invalid device (`--device CUDA99`) is requested.
6. Compare median `gen_tok_per_sec` against upstream `llama-bench` using identical weights, `--tensor-split`, context size, and batch size via `scripts/benchmark_compare.py`.
