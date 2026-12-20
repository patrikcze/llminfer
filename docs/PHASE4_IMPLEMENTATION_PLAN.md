# LLMInfer Phase IV — Implementation Plan

**Initial Baseline Commit:** `b0f9c65` (`v0.3.0`, `master`)  
**Implementation Branch:** `phase4/advanced-inference`  
**Host Hardware:** Apple M5 (32 GiB unified memory, macOS ARM64)

## 1. Existing Architecture & Current Limitations

As of `v0.3.0` (`b0f9c65`), `llminfer` provides:
- Transport-independent C++20 runtime (`llminfer_core`) embedding `llama.cpp` (`731c0117`, v1.1.1) and lazy-spawned Swift MLX worker (`mlx-swift-lm` 3.33.0 / `mlx-swift` 0.33.1) over private length-prefixed JSON pipes.
- Single-model residency: `InferenceRuntime` holds one `active_state_` (`LoadedModelState`) with one `InferenceSession` serialized by `session_exec_mu`.
- Text-only `ContentBlockType` (`Text`, `Thinking`, `ToolUse`, `ToolResult`).
- Serialized GGUF decoding (`n_seq_max = 1`, single active generation).
- Local model discovery only (`models list`, `models inspect`); no `models pull` or `models verify`.
- No draft-model speculative decoding.
- OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) REST APIs; no Ollama-compatible NDJSON endpoints.

## 2. Upstream Dependency Verification (Zero New External Dependencies)

| Dependency | Pinned Revision | Phase IV Capabilities Verified in Tree |
| :--- | :--- | :--- |
| `llama.cpp` | `731c011799cf4944c5655e333ff055c5b6a29902` (v1.1.1) | `tools/mtmd/` (`mtmd.h`, `mtmd-helper.h`, `libmtmd` CMake target), multi-sequence `llama_batch_ext` / `llama_memory_seq_*`, and draft-model speculative decoding primitives (`llama_sampler`, KV rollback via `llama_memory_seq_rm`). |
| `mlx-swift-lm` | `3.33.0` | `MLXVLM` product in `Package.swift` alongside `MLXLLM`, `MLXLMCommon`, `MLXGuidedGeneration`. |
| `cpp-httplib` + OpenSSL 3 | `82d0e2ba` (v0.71.0) + OpenSSL 3 | Native HTTPS client/server for `llminfer models pull` and optional admin-enabled remote image fetch (isolated outside `llminfer_core`). |

No upstream version upgrade or new third-party dependency is required.

## 3. Proposed Architecture & Implementation Order

### Milestone 1 — Multi-Model Serving & Memory-Aware Registry (`ModelManager` + `InferenceRuntime`)
- Refactor `ModelManager` into a thread-safe, memory-aware model registry supporting:
  - Registered model definitions (`ModelRegistryEntry`: ID, aliases, backend, canonical path, architecture, quantization, `ModelLoadOptions`, optional `mmproj_path`, optional `draft_model_path`, idle timeout, pinned flag, estimated/reserved/measured memory, residency state machine `Registered -> Unloaded -> Loading -> Ready -> Unloading / Failed`, last access time, active lease count, load/failure counters).
  - Single-flight loading (`std::condition_variable` wait on in-flight `Loading` entry so concurrent callers share one load).
  - RAII `ModelLease` holding a `std::shared_ptr<LoadedModelState>` and active refcount so active requests can never be evicted or hit UAF.
  - Memory-aware LRU eviction of eligible idle models (`active_leases == 0 && !pinned`) respecting `max_resident_models`, `memory_budget_bytes` (unified memory on Apple Silicon), and `idle_timeout_seconds`.
  - Per-model isolated `InferenceBackend` ownership (each resident model owns its own `InferenceBackend` instance — avoiding single-model backend overwrite and allowing clean MLX worker teardown per unloaded model).
  - Backwards compatibility: `llminfer serve --model ...` registers and preloads a default model automatically.

### Milestone 2 — Native Vision & Multimodal Inference (GGUF `libmtmd` + MLX `MLXVLM`)
- Extend `ContentBlockType` with `Image` and add `ImagePayload` (`bytes`, `media_type`, `width`, `height`, `detail`, `sha256_hex`) with shared `src/core/media.cpp` validation (magic-byte PNG/JPEG/WEBP/GIF header parsing, dimension & pixel caps, byte caps, decompression-bomb protection, SSRF-safe optional URL fetcher disabled by default).
- **GGUF:** Build and link `mtmd` from pinned `llama.cpp/tools/mtmd`; add `--mmproj` option; wrap `mtmd_context` in RAII with synchronized evaluation (`mtmd_tokenize`, `mtmd_helper_eval_chunks`), accounting for image tokens and disabling KV prefix reuse by default on multimodal requests.
- **MLX:** Add `MLXVLM` to `workers/mlx/Package.swift`, load VLM models via `VLMModelFactory` when `vision_config` is present in `config.json`, extend IPC v1 with optional `images` base64 array (bounded by 16 MiB frame cap), and support real image-conditioned generation on Apple Silicon.
- **APIs & CLI:** Support OpenAI `image_url`, Responses `input_image`, Anthropic `image` (`base64`), Ollama `images`, and CLI `--mmproj` + `--image` (repeatable).

### Milestone 3 — True GGUF Continuous Batching
- Implement `GgufBatchScheduler` inside `src/backends/gguf/` managing a single shared `llama_context` configured with `n_seq_max = max_parallel_sequences` (`1..16`).
- Single execution loop thread owning all `llama_process()` calls:
  - Admits queued requests into free sequence slots `0..n_seq_max-1`.
  - Per-slot `llama_sampler`, grammar state, `StreamingUtf8Decoder`, stop-sequence holdback, position tracking, `CancelToken`, monotonic deadline, and bounded output callback.
  - Chunked prefill + batched multi-sequence decode step (`llama_batch_ext_add_token` for all active slots in one `llama_process` call).
  - Immediate per-slot KV cleanup (`llama_memory_seq_rm(mem, seq_id, -1, -1)`) on completion, cancellation, timeout, or error without affecting other active slots.
- When `max_parallel_sequences == 1` (default), preserves existing serial single-session behavior with zero overhead.

### Milestone 4 — Explicit, Secure Model Downloading (`llminfer models pull` & `verify`)
- Isolated native HTTPS downloader (`src/models/model_downloader.cpp`, compiled only when `LLMINFER_ENABLE_TLS=ON` / `LLMINFER_BUILD_SERVER=ON`, preserving core-only offline builds).
- `llminfer models pull hf://org/repo --revision REV [--file NAME | --backend mlx] [--sha256 HASH] [--strict] [--dest DIR]`.
- Resolves mutable refs to immutable commit SHAs via Hugging Face API, validates safe filenames (no traversal/symlinks), checks disk space, streams to staging directory with atomic publish, strips `Authorization` headers on cross-host redirects, verifies SHA-256 (distinguishing trusted pre-download hashes vs local hashes), writes `llminfer-manifest.json`, and supports `llminfer models verify MODEL`.

### Milestone 5 — Native GGUF Speculative Decoding
- Add `--draft-model PATH`, `--draft-max-tokens N` (default 5), `--draft-min-tokens N`, `--draft-gpu-layers N` to `ModelLoadOptions` and CLI.
- Target-authoritative speculative decoding in `src/backends/gguf/`:
  - Loads draft `llama_model` + `llama_context` alongside target model (participating in memory estimates and lifecycle).
  - Validates vocabulary compatibility (`llama_vocab_n_tokens` and sample token checks).
  - Drafts up to `K` tokens with greedy/target-compatible sampling, verifies in a single batched target decode, accepts matching prefix + authoritative target token, rolls back rejected draft KV entries via `llama_memory_seq_rm`, and adapts/disables when acceptance rate drops below threshold.
  - Records `draft_proposed_tokens`, `draft_accepted_tokens`, `speculative_active` in `PerformanceMetrics`.

### Milestone 6 — Ollama-Compatible REST API
- Add `src/api/ollama/ollama_adapter.{hpp,cpp}` wired into `ApiServer` under existing auth/TLS/rate-limit/timeout middleware:
  - Mandatory: `POST /api/chat`, `POST /api/generate`, `GET /api/tags`.
  - Secondary: `GET /api/version`, `POST /api/show`, `GET /api/ps`, `POST /api/embed`.
  - Native NDJSON (`application/x-ndjson`) streaming enabled by default (no SSE `data:` framing), nanosecond duration metrics, `keep_alive` mapped to registry idle policy (bounded by admin budgets), base64 `images`, `tools`, `format` (`json` or JSON Schema), and `think`.
  - Explicitly omits `/api/pull`, `/api/create`, `/api/delete` (returns `403`/`501` structured error).

### Milestone 7 — C ABI Extensions, Tests, Docs & Final Report
- Versioned C ABI extensions (`llminfer_models_list_json`, `llminfer_model_load_named`, `llminfer_model_unload_named`, multimodal image blocks in `llminfer_generate_v2_options_t` / v3 extension) preserving full ABI v1/v2 compatibility.
- Comprehensive unit, integration, security, fault-injection, sanitizer, and real-model tests.
- Update `README.md`, compatibility matrices, and create `docs/PHASE4_ENGINEERING_REPORT.md`.

## 4. Feature-Interaction Matrix

| Combination | Behavior |
| :--- | :--- |
| Multi-model + Continuous batching (GGUF) | **Supported** — each resident GGUF model has its own batch scheduler & context. |
| Multi-model + Embeddings | **Supported** — dedicated embedding model served alongside chat models. |
| Multi-model + Speculative decoding | **Supported** — draft model memory counted in target entry's reservation. |
| Multimodal (Vision) + Continuous batching | **Serialized safely** — multimodal requests execute serially outside batched text slots (upstream `mtmd` safety). |
| Multimodal (Vision) + KV prefix cache | **Disabled by default** — forced cold prefill to avoid media-position contamination. |
| Speculative decoding + Continuous batching | **Serialized safely** — speculative decoding runs when `max_parallel_sequences == 1`; batching disables speculation with explicit metric/log. |
| Speculative decoding + Grammar / Structured output | **Fallback to target-only** — guarantees 100% grammar validity without unverified draft leakage. |
| MLX + Continuous batching | **Serial** — MLX remains strictly serialized per worker; multiple MLX models use bounded managed workers. |

## 5. Security Risks & Mitigations

- **SSRF / DNS rebinding on remote image URLs:** Remote image fetching disabled by default (`allow_remote_image_urls = false`); when enabled, HTTPS-only, rejects private/loopback/link-local/metadata IPs, strips incoming auth headers, bounds bytes and redirects.
- **Image decompression bombs:** Bounded encoded bytes (default 10 MiB), bounded decoded dimensions (4096×4096) & total pixels (16 MP), max 4 images/request, strict magic-byte validation.
- **Path traversal & symlink attacks (`models pull` & API):** Reject `..`, leading `/`, backslashes, and symlinks; API `model` field never accepts filesystem paths.
- **Credential leakage on redirects:** `HF_TOKEN` sent only to `huggingface.co`, never forwarded on cross-origin redirects.
- **Cross-model / cross-tenant KV contamination:** Each resident model has isolated KV state; REST prefix cache remains `Off` by default and scoped by principal + model + session.

## 6. Baseline Test Results (`b0f9c65`)

- `ctest --preset macos-arm64-mlx-release --output-on-failure`: verified against `b0f9c65` before any Phase IV edits.
