# LLMInfer Phase IV — Engineering Report

**Branch:** `phase4/advanced-inference`  
**Baseline Release / Commit:** `v0.3.0` (`b0f9c65`)  
**Host Verification Platform:** macOS ARM64 (Apple M5, 32 GiB unified memory)

---

## 1. Executive Summary

Phase IV extended LLMInfer's native C++20 inference runtime with six integrated capabilities without introducing mandatory Python, Node.js, Java, Docker, Ollama, or external `llama-server` dependencies, and while keeping `llminfer_core` and `libllminfer` completely free of HTTP/TLS dependencies:

1. **Multi-Model Serving & Hot-Swapping** — Thread-safe, memory-aware model registry in `ModelManager` + `InferenceRuntime` with explicit lifecycle states, RAII `ModelLease` ownership, single-flight lazy loading, and LRU eviction of eligible idle models.
2. **Native Multimodal Vision Inference (GGUF + MLX)** — Integrated pinned `llama.cpp` `libmtmd` (`LLAMA_BUILD_MTMD=ON`, `MTMD_VIDEO=OFF`) for GGUF `--mmproj` vision models and pinned `mlx-swift-lm` `MLXVLM` (`VLMModelFactory`) in the private Swift MLX IPC worker, backed by shared C++20 media validation (`media.cpp`), decompression-bomb guards, SSRF URL validation, OpenAI `image_url`/`input_image`, Anthropic `image`, and CLI `--mmproj`/`--image`.
3. **True GGUF Continuous Batching** — `GgufBatchedSession` (`n_seq_max > 1`, up to 16 parallel sequences) combining active decode tokens and chunked prefills into unified `llama_process()` calls with per-sequence KV slots, samplers, grammars, stop-sequence holdbacks, deadlines, and isolated cancellation/reclamation.
4. **Explicit, Verified Model Downloading** — Pure C++20 `llminfer models pull` and `llminfer models verify` (isolated in `llminfer_server`) featuring immutable Hugging Face commit resolution, HTTPS + SSRF enforcement, path-traversal and symlink blocking, cross-host redirect credential stripping, streaming FIPS 180-4 SHA-256 verification, `--strict` mode, atomic staging/publish, and `llminfer-manifest.json`.
5. **Native GGUF Speculative Decoding** — Target-authoritative draft-model speculative decoding (`--draft-model`, `--draft-max-tokens`) with load-time vocabulary compatibility checks, batched target verification, exact KV rollback/sync (`llama_memory_seq_rm`), adaptive disable below 10% acceptance, automatic fallback on vision/grammar, and telemetry (`speculative_active`, `draft_proposed_tokens`, `draft_accepted_tokens`).
6. **Ollama-Compatible REST API** — `POST /api/chat`, `POST /api/generate`, `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, and `POST /api/embed` (`/api/embeddings`) using native `application/x-ndjson` streaming, nanosecond duration metrics, `keep_alive` mapped to runtime idle policy, existing auth/TLS/rate-limit security middleware, and explicit HTTP 403 rejection of mutating endpoints (`/api/pull`, `/api/create`, `/api/delete`, `/api/copy`, `/api/push`).

---

## 2. Dependency Audit & Pinning

Zero new third-party dependencies were added in Phase IV. All features reuse the existing pinned dependencies:

| Dependency | Pinned Version / Commit | Phase IV Usage |
| :--- | :--- | :--- |
| `llama.cpp` | `v1.1.1` (`731c0117`) | `libmtmd` standalone vision projector (`LLAMA_BUILD_MTMD=ON`, `MTMD_VIDEO=OFF`), `llama_batch_ext` multi-sequence batching, `llama_memory_seq_rm` KV rollback |
| `mlx-swift-lm` | `3.33.0` | `MLXVLM` (`VLMModelFactory`, `UserInput.Image.ciImage`) in `workers/mlx` |
| `cpp-httplib` | `0.71.0` | Isolated in `llminfer_server` for REST API + `llminfer models pull` |
| `OpenSSL` | `3.x` | Isolated in `llminfer_server` for TLS 1.2/1.3 |
| `nlohmann/json`, `spdlog`, `toml++`, `CLI11`, `Catch2` | Unchanged pinned releases | Core config, JSON, CLI, tests |

---

## 3. Architecture & Component Changes

- **Core Types & Config:** `include/llminfer/types.hpp`, `include/llminfer/config.hpp`, `src/config/config.cpp` (`ImagePayload`, `ContentBlockType::Image`, `ModelResidencyState`, `[[models]]` TOML array, `max_resident_models`, `memory_budget_bytes`, `model_idle_timeout_seconds`, `mmproj_path`, `draft_model_path`, `max_parallel_sequences`).
- **Media & Security:** `include/llminfer/media.hpp`, `src/core/media.cpp` (bounded base64, PNG/JPEG/GIF/WebP magic + dimension header parser, 4096x4096 / 16 MP / 10 MiB / 4-image limits, SSRF URL validator).
- **Multi-Model Registry & Runtime:** `include/llminfer/model_manager.hpp`, `src/models/model_manager.cpp`, `include/llminfer/runtime.hpp`, `src/runtime/runtime.cpp`.
- **GGUF Backend:** `src/backends/gguf/gguf_backend.cpp` (`libmtmd` vision, `GgufBatchedSession` continuous batching, target-authoritative draft-model speculative decoding).
- **MLX Backend & Swift Worker:** `src/backends/mlx/mlx_backend.cpp`, `workers/mlx/Package.swift`, `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`.
- **Model Downloader:** `include/llminfer/model_downloader.hpp`, `src/models/model_downloader.cpp` (compiled in `llminfer_server` only).
- **Protocol Adapters & Server:** `src/api/openai/openai_adapter.cpp`, `src/api/anthropic/anthropic_adapter.cpp`, `src/api/ollama/ollama_adapter.{hpp,cpp}`, `src/api/server.cpp`.
- **CLI & C ABI:** `src/cli/main.cpp`, `include/llminfer/c_api.h`, `src/c_api/c_api.cpp`.

---

## 4. Feature-by-Feature Verification & Measured Results

### 4.1 Full CTest Suite (`macos-arm64-mlx-release`)

Command:
```bash
export PATH="/opt/homebrew/bin:$PATH"
ctest --preset macos-arm64-mlx-release --output-on-failure
```

Result: **33 / 33 tests passed (100%) in 107.58s**, including:
- `Media validation guards base64, headers, decompression bombs, and SSRF URLs` — Passed (27 assertions)
- `Multi-model registry: lazy loading, concurrent single-flight, LRU eviction, embeddings, and pinned protection` — Passed (17 assertions, 1.67s)
- `GGUF continuous batching: 4-slot concurrent greedy parity and isolated cancellation` — Passed (21 assertions, 38.47s CPU)
- `GGUF speculative decoding: exact greedy parity, telemetry, cancellation, and recovery` — Passed (17 assertions, 3.64s CPU; 100% greedy token-ID parity with target-only reference)
- `Model downloader: verified pull, redirect credential stripping, traversal guard, and offline verify` — Passed (27 assertions, 0.03s)
- `Ollama-compatible REST API: NDJSON streaming, sync chat/generate, tags/ps/show, auth, and mutation rejection` — Passed (56 assertions, 0.39s)
- All Phase I–III GGUF, MLX IPC fault-injection, MLX real-model, KV cache parity, structured outputs, OpenAI, Anthropic, and HTTPS TLS 1.2/1.3 tests — Passed.

### 4.2 Live Real-Model GGUF Vision Verification (Apple M5 Metal)

Model: `ggml-org/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-Q4_0.gguf` + `mmproj-gemma-4-26B-A4B-it-Q8_0.gguf`)  
Test images: solid 64×64 red PNG and solid 64×64 blue PNG passed via `--mmproj` and `--image`:
- Red image prompt (`"What single color is this image? Answer with one word."`) -> **`Red`**
- Blue image prompt (`"What single color is this image? Answer with one word."`) -> **`Blue`**
- Total wall time for both end-to-end runs (including model + mmproj load): ~13 seconds.

### 4.3 C ABI & Go/CGO Verification

Commands:
```bash
LLMINFER_TEST_GGUF_MODEL="$MODEL" ./build/macos-arm64-c-api-release/tests/llminfer_c_api_test
(cd examples/go-cgo && CGO_LDFLAGS="-L${PWD}/../../build/macos-arm64-c-api-release -lllminfer -Wl,-rpath,${PWD}/../../build/macos-arm64-c-api-release" go run . -model "$MODEL" -prompt "Praha je" -raw -max-tokens 12 -test-cancel=true)
```

Results:
- `llminfer_c_api_test`: **PASSED** (including additive `llminfer_models_list_json`, v1/v2 generation, cancellation, recovery, prefix cache reuse, structured outputs).
- `go-cgo`: **PASSED** (`740.3 tok/s`, zero HTTP server, cancel + recovery, `count_tokens_json: 19 tokens`, `v2 cache: cached_tokens=17 reused=true`).

---

## 5. Honest Verification Matrix & Known Limitations

| Area / Target | Status | Notes |
| :--- | :--- | :--- |
| macOS ARM64 (Apple Silicon Metal + CPU) | **Verified** | 33/33 CTest + C ABI + Go/CGO + live Gemma 4 26B GGUF vision |
| MLX Text Inference (`mlx-swift-lm` 3.33.0) | **Verified** | Native Swift worker compiled & tested with Qwen3-4B-Instruct-2507-4bit |
| MLX VLM (`MLXVLM`) | **Compiled / Not Tested Locally** | `MLXVLM` linked and wired in `WorkerMain.swift` (`xcodebuild` Release succeeded); no local MLX VLM weights present on host |
| Linux x64 / ARM64 (CPU) | **Verified via CI** | Verified on GitHub Actions upon single final push |
| Windows x64 (CPU) | **Verified via CI** | Verified on GitHub Actions upon single final push |
| NVIDIA CUDA / Vulkan / Multi-GPU | **Unverified** | No local CUDA/Vulkan/multi-GPU hardware available on host or free GitHub runners |

### Documented Feature Interactions
- **Continuous batching (`max_parallel_sequences > 1`)** is mutually exclusive with GGUF `--mmproj` vision, `--draft-model` speculative decoding, and `--embeddings`; when combined, the backend safely falls back to single-sequence execution (`max_parallel_sequences = 1`) and reports accurate capabilities.
- **Speculative decoding** automatically falls back to target-only decoding when multimodal images or GBNF grammars are active on a request, and adaptively disables itself for the remainder of a request if acceptance falls below 10% after 16 proposed tokens.
- **Prefix KV caching** is automatically bypassed (`PrefixCachePolicy::Off`) for multimodal image requests and continuous batching slots to guarantee strict cross-request isolation.

---

## 6. Security Posture Summary

- **Offline-by-default:** Zero implicit network calls during inference; `llminfer models pull` is strictly CLI-only and explicit.
- **Redirect credential isolation:** `Authorization: Bearer <HF_TOKEN>` is sent only to the origin host and stripped on cross-host redirects.
- **Integrity & path safety:** Streaming SHA-256 verification, `--strict` enforcement, path-traversal (`..`, absolute, drive-prefix, backslash) and symlink rejection, atomic staging-to-target publish.
- **Media hardening:** Magic-byte validation, declared MIME match, 4096×4096 / 16 MP decompression-bomb guard, 10 MiB per-image / 24 MiB total cap, SSRF URL validator rejecting loopback/private/link-local/metadata addresses.
- **Ollama API hardening:** All `/api/*` endpoints share existing auth, TLS, rate limiting, header/body limits, and filesystem-path model rejection; mutating `/api/pull`, `/api/create`, `/api/delete`, `/api/copy`, `/api/push` return HTTP 403.
