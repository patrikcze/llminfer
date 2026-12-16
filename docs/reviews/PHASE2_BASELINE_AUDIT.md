# LLMinfer — Phase II Baseline Engineering Audit

**Audit Date:** 2026-12-16  
**Baseline Branch / Commit / Tag:** `master` @ `2a081a7` (`v0.1.0`)  
**Working Branch:** `phase2/hardening`  
**Audit Host:** Apple Silicon macOS 27.2.1 (ARM64, Apple M5, 10 cores, 32 GiB unified memory, Xcode 27.3, Apple Clang 21.0.0, Swift 6.4.4, Go 1.27.5, CMake 4.5.1, Ninja 1.13.2, OpenSSL 3.5.10)

---

## 1. Baseline Verification Snapshot

| Check | Status at `2a081a7` | Evidence |
|---|---|---|
| Local CMake build (`macos-arm64-mlx-release`) | **VERIFIED (PASS)** | Zero compiler warnings in `llminfer` targets; `llminfer 0.1.0 (GGUF: enabled, MLX: enabled, TLS: enabled)` |
| Local Swift MLX worker (`xcodebuild`) | **VERIFIED (PASS)** | `llminfer-mlx-worker` + Metal bundles built cleanly |
| Local Catch2 unit suite (`~[integration]`) | **VERIFIED (PASS)** | 11/11 test cases, 74/74 assertions |
| GitHub Actions CI (`master` run `49842547135`) | **VERIFIED (PASS)** | 4/4 green: `macos-26`, `windows-2022`, `ubuntu-24.04` (+ ASan/UBSan), `ubuntu-24.04-arm` |
| GitHub Actions Release (`v0.1.0` run `49842564353`) | **VERIFIED (PASS)** | 5/5 green; 6 published assets + CycloneDX SBOM + `SHA256SUMS.txt` + build provenance attestations |
| Pinned Upstream Dependencies | **VERIFIED** | `llama.cpp` v1.1.1 (`731c0117`), `mlx-swift` `0.33.1`, `mlx-swift-lm` `3.33.0` (`ca661dc6`), `swift-transformers` `1.4.0` (`402a8a11`), `CLI11` v2.7.2, `nlohmann/json` v3.12.0, `spdlog` v1.17.0, `tomlplusplus` v3.5.1, `cpp-httplib` v0.71.0, `Catch2` v3.16.1, `OpenSSL` 3.x |

---

## 2. Classified Findings

### P1-01 — Global Runtime Mutex Held Throughout Generation & Conflated Scheduler Concurrency
- **Classification:** Confirmed defect + Confirmed architectural limitation
- **Severity:** **P1 (High)**
- **Affected Components:** `include/llminfer/runtime.hpp`, `src/runtime/runtime.cpp`, `include/llminfer/backend.hpp`, `src/scheduler/scheduler.cpp`
- **Evidence:**
  - `src/runtime/runtime.cpp:273` acquires `std::lock_guard<std::mutex> lock(state_mu_)` inside `RequestScheduler::execute`'s work lambda and holds it across the entire `active_session_->generate_prompt(...)` call.
  - Read-only operational queries (`is_ready()` L201, `status()` L206, `prometheus_metrics()` L563) and `/health/ready` (`src/api/server.cpp:262`) also lock `state_mu_` and therefore **block** for the entire duration of active generation.
  - If `config_.runtime.max_parallel_requests > 1`, `RequestScheduler` admits multiple threads into `active_` while they immediately block on `state_mu_`, inflating `active_requests` metrics while actual backend concurrency is 1.
  - `BackendCapabilities` only exposes `max_parallel_sessions` and omits explicit concurrency flags (`supports_simultaneous_generation`, `supports_multiple_contexts`, `supports_continuous_batching`, `requires_serialized_execution`).
- **Proposed Resolution:**
  - Expand `BackendCapabilities` with explicit concurrency capability fields.
  - Clamp effective scheduler execution concurrency to `min(configured_max_parallel, active_backend.max_parallel_sessions)` (and track configured vs effective concurrency separately in `SchedulerStats` and `RuntimeStatus`).
  - Separate locks cleanly in `InferenceRuntime`:
    - `meta_mu_` (`std::shared_mutex`) for fast non-blocking reads of `RuntimeStatus`, `is_ready()`, model metadata, and metrics.
    - `lifecycle_mu_` for `load_model()` / `unload_model()` / `shutdown()` with reference-counted `std::shared_ptr<LoadedRuntimeState>` so `unload_model()` cannot invalidate an in-flight session.
    - Per-session execution mutex (`session_exec_mu_`) inside `LoadedRuntimeState` so operational probes never block on generation.
- **Acceptance Criteria:** `/health/ready` and `runtime.status()` respond in < 5 ms while generation is active; `max_parallel_requests > backend.max_parallel_sessions` is enforced accurately without mutex-inflated `active_requests`; concurrent unload/shutdown waits safely without UAF; TSan/unit tests pass.

### P1-02 — Request Timeout Applies Only to Queue Wait, Not End-to-End Inference; Queued Cancellation Stalls
- **Classification:** Confirmed defect
- **Severity:** **P1 (High)**
- **Affected Components:** `include/llminfer/scheduler.hpp`, `src/scheduler/scheduler.cpp`, `include/llminfer/types.hpp`, `include/llminfer/backend.hpp`, `src/runtime/runtime.cpp`, `src/backends/gguf/gguf_backend.cpp`, `src/backends/mlx/mlx_backend.cpp`, `src/api/server.cpp`, `include/llminfer/error.hpp`
- **Evidence:**
  - `src/scheduler/scheduler.cpp:70,95` computes `deadline = submit_time + timeout` and uses it solely for `cv_.wait_until(lock, deadline)`. It is never propagated into `work(...)`, `generate_prompt(...)`, or MLX `call_streaming(...)`.
  - `cv_.wait_until(lock, deadline)` is not woken when `cancel.cancel()` is invoked on another thread, causing queued cancellation to stall until the queue timeout expires or another request completes.
  - `ErrorCode` conflates `QueueTimeout` vs `InferenceTimeout` vs `ClientDisconnected` vs `ServerShuttingDown` (e.g., `scheduler.cpp:77` returns `ErrorCode::QueueFull` during shutdown).
  - `PipeIpcClient::call_streaming` (`src/backends/mlx/mlx_backend.cpp:226-265`) loops on 250 ms `poll()` slices with no overall monotonic deadline.
- **Proposed Resolution:**
  - Add a unified `RequestDeadline` (monotonic `std::chrono::steady_clock::time_point`) propagated through `GenerationRequest` -> `RequestScheduler` -> `InferenceRuntime` -> `InferenceSession::generate_prompt` -> GGUF abort callback & decode loop / MLX IPC streaming loop & worker cancel frame.
  - Make `CancelToken` support lightweight wake notification (or wake callbacks) so cancelling a queued request wakes `RequestScheduler` immediately (< 10 ms).
  - Add distinct `ErrorCode` values (`QueueTimeout`, `InferenceTimeout`, `ClientDisconnected`, `ServerShuttingDown`) mapped cleanly to HTTP statuses, OpenAI/Anthropic error types, and CLI exit codes.
  - Ensure partial streamed responses interrupted by timeout/error never emit false `response.completed` / `finish_reason: "stop"`.
- **Acceptance Criteria:** Queued requests cancel in < 50 ms; active GGUF and MLX generations abort when the single unified monotonic deadline expires; subsequent requests succeed cleanly; distinct error codes verified in unit + integration tests.

### P1-03 — Cancellation Latency Tracking, MLX IPC Request Correlation, and Worker Crash Recovery
- **Classification:** Confirmed defect
- **Severity:** **P1 (High)**
- **Affected Components:** `src/backends/gguf/gguf_backend.cpp`, `src/backends/mlx/mlx_backend.cpp`, `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`, `include/llminfer/types.hpp`
- **Evidence:**
  - `PipeIpcClient::call_streaming` (`mlx_backend.cpp:244-264`) does not verify `msg.value("request_id", 0ULL) == req_id` on incoming frames.
  - `PipeIpcClient::call` (`mlx_backend.cpp:199`) likewise does not verify `resp["request_id"] == req["request_id"]`.
  - If the MLX worker crashes mid-request (`WorkerCrashed`), `MlxBackend::model_loaded_` remains `true` until explicitly inspected, and `MlxSession` is not invalidated via a worker epoch/generation counter.
  - `PerformanceMetrics` does not record cancellation latency separately (`cancel_latency_ms`).
  - `GgufSession::generate_prompt` does not guard `llama_batch_ext` / `last_tokens_` cleanly if `abort_callback_fn` fires due to deadline expiration vs user cancellation.
- **Proposed Resolution:**
  - Validate `request_id` correlation in both `call()` and `call_streaming()` (reject mismatched frames as `ErrorCode::IpcError` and reset worker cleanly).
  - Track monotonic `worker_epoch_` in `PipeIpcClient`/`MlxBackend` so any worker restart/crash immediately invalidates old `MlxSession` instances with an explicit error (no silent replay of interrupted requests).
  - Record `cancel_latency_ms` when cancellation occurs, and test repeated generate->cancel->generate cycles on both GGUF and MLX backends.
- **Acceptance Criteria:** Repeated 3+ generate-cancel-generate cycles succeed on both GGUF and MLX without restarting `llminfer`; crashed MLX worker is detected, invalidates old session, and cleanly recovers on explicit reload; zero orphan workers remain.

### P1-04 — Chat Template Policy Transparency, Double-BOS Risk, and Missing Golden Reference Tests
- **Classification:** Confirmed defect + Confirmed architectural limitation
- **Severity:** **P1 (High)**
- **Affected Components:** `include/llminfer/chat_template.hpp`, `src/templates/chat_template.cpp`, `src/backends/gguf/gguf_backend.cpp`, `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`
- **Evidence:**
  - Upstream `llama.cpp` v1.1.1 (`include/llama.h:1357`) explicitly documents that `llama_chat_apply_template` does **not** use a Jinja parser and only supports built-in template signatures.
  - `GgufSession::generate_prompt` (`gguf_backend.cpp:205`) unconditionally calls `tokenize(formatted_prompt, true, true)`, completely ignoring `RenderedPrompt::add_bos`! For `render_llama3` (which prepends `<|begin_of_text|>`) and templates that already include BOS, passing `add_special = true` causes duplicate BOS tokens.
  - `WorkerMain.swift:307` ignores `add_generation_prompt` and `tools` when calling `context.tokenizer.applyChatTemplate(messages: msgs)`.
  - `ChatTemplateEngine::render` silently falls back from a failed native `backend_apply_fn` to architecture heuristics without recording the selection policy (`NativeModelTemplate`, `VerifiedArchitectureTemplate`, `ExplicitOverride`, `RawPrompt`) or fallback reason.
  - No golden reference fixture tests exist verifying rendered prompt bytes, BOS/EOS handling, tool definitions/results, and special-token placement across Qwen, Llama 3, Gemma, Mistral, and GPT-OSS.
- **Proposed Resolution:**
  - Propagate `add_bos` from `RenderedPrompt` into `InferenceSession::generate_prompt` and avoid duplicate BOS tokens when the formatted prompt already begins with the model's BOS token.
  - Add explicit `TemplateSelectionPolicy` + `selection_reason` metadata on `RenderedPrompt` (inspectable via diagnostic mode and CLI/tests) and refuse silent fallback to unverified templates when an unknown embedded template fails without a verified architecture match.
  - Pass `add_generation_prompt` and `tools` properly in MLX `WorkerMain.swift` `apply_chat_template`.
  - Add deterministic golden fixture tests covering Qwen/ChatML, Llama 3, Gemma, Mistral, and GPT-OSS (including system, developer, multi-turn, tool definitions, assistant tool calls, tool results, and stop sequences).
- **Acceptance Criteria:** Zero double-BOS tokens on Llama 3 / Qwen / Gemma; golden reference fixture suite passes; selection policy & reason clearly reported.

### P1-05 — Streaming Tool-Call Events, Multi-Format Tool Parsing, Responses Streaming Tool Items, and Diagnostic Trace
- **Classification:** Confirmed defect
- **Severity:** **P1 (High)**
- **Affected Components:** `include/llminfer/types.hpp`, `include/llminfer/tool_parser.hpp`, `src/tools/tool_parser.cpp`, `src/runtime/runtime.cpp`, `src/api/server.cpp`
- **Evidence:**
  - `GenerationEventType` lacks `ToolCallStart` and `ToolCallDelta` events; `runtime.cpp` never emits structured tool-call events during streaming.
  - `src/api/server.cpp:467-525` (OpenAI `/v1/responses` streaming) hardcodes a `message` output item and never emits `function_call` output items or `response.function_call_arguments.delta` / `.done` events when the model generates tool calls!
  - `ToolCallParser::parse` only parses `<tool_call>`, `<function_call>`, and whole-output JSON; it misses Mistral `[TOOL_CALLS] [...]` and Gemma `<|call:...>` / `call:name{...}` formats, and lacks an explicit opt-in diagnostic trace hook.
- **Proposed Resolution:**
  - Add `ToolCallStart` and `ToolCallDelta` to `GenerationEventType` (plus `tool_call_index`, `tool_call_id`, `tool_call_name`, `arguments_delta` fields on `GenerationEvent`) and emit ordered canonical events (`ToolCallStart` -> `ToolCallDelta` -> `ToolCallComplete`) from `InferenceRuntime`.
  - Fix OpenAI `/v1/responses` SSE streaming to emit proper `function_call` items (`response.output_item.added`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.output_item.done`) and accurate `response.incomplete` vs `response.completed` semantics.
  - Expand `ToolCallParser` to recognize Mistral `[TOOL_CALLS]` and Gemma tool-call syntax in addition to XML `<tool_call>`/`<function_call>` and raw JSON, while preserving all status classifications (`Valid`, `Incomplete`, `InvalidJson`, `UnknownTool`, `UnsupportedSyntax`).
  - Add explicit opt-in diagnostic trace mode (disabled by default; warns clearly about sensitive prompt/output content; written only to an owner-only `0600` local file or stderr when explicitly enabled).
- **Acceptance Criteria:** Streaming and non-streaming OpenAI Chat, OpenAI Responses, and Anthropic Messages produce semantically equivalent tool calls with zero dropped/duplicated calls; deterministic parser tests cover fragmented JSON, Unicode, multiple calls, mixed text+reasoning+tools, and cancelled tool generation.

### P1-06 — Context Budget Accounting & KV Cache Key Completeness
- **Classification:** Confirmed defect
- **Severity:** **P1 (High)**
- **Affected Components:** `include/llminfer/context_manager.hpp`, `src/runtime/context_manager.cpp`, `src/backends/gguf/gguf_backend.cpp`, `src/runtime/runtime.cpp`
- **Evidence:**
  - `CacheCompatibilityKey` (`gguf_backend.cpp:232-238`) keys on `metadata_.chat_template` rather than the actual effective template used (`template_used` + override) and omits KV cache quantization configuration (`kv_cache_type_k` / `kv_cache_type_v`) and session ownership ID.
  - When `opts_.allow_context_shift` shifts the KV cache mid-generation (`gguf_backend.cpp:474-480`), `last_tokens_` is still appended with unshifted tokens (L531-532), corrupting subsequent prefix-match positions!
  - `ContextManager::apply_overflow_policy` (`context_manager.cpp:81`) tests `cnt + 1 <= configured_context_` rather than checking `min_output_reserve`, and `GenerationResult` / `PerformanceMetrics` do not report whether prefix cache was reused vs full prefill reason.
- **Proposed Resolution:**
  - Include `effective_template`, `kv_cache_config`, and `session_id` in `CacheCompatibilityKey`.
  - Invalidate `last_tokens_` / `last_cache_key_` whenever context shifting modifies KV positions so stale shifted tokens are never prefix-matched.
  - Expose `backend_allocated_context`, `kv_cache_occupancy`, `cache_hit_tokens`, and `full_prefill_reason` explicitly; enforce checked arithmetic across all boundary cases (exact context limit, empty messages, large tool schemas).
- **Acceptance Criteria:** Verified prefix cache reuse accelerates same-boundary follow-up turns (`cached_tokens > 0`); mismatched boundary/template/KV config forces full prefill (`cached_tokens == 0`, zero contamination); post-cancellation and post-shift states are clean.

### P1-07 — Modern & Sharded Model Acceptance Validation
- **Classification:** Missing verification
- **Severity:** **P1 (High)**
- **Affected Components:** `tests/integration/`, locally cached models (`gemma-4-26B-A4B-it-Q4_0`, `Qwen4-35B-A3B-Uncensored` 2-shard MoE, `Qwen3-4B-Instruct-2507-4bit` MLX)
- **Evidence:**
  - Automated Catch2 integration suite only ran `ggml-czech-gpt2-oscar-q8_0.gguf` (124M) and `Qwen3-4B-Instruct-2507-4bit` (MLX). Sharded `Qwen4-35B-A3B` and `gemma-4-26B-A4B-it` were not validated through automated multi-turn/streaming/cancellation/long-context checks.
- **Proposed Resolution:**
  - Run and record real inference, streaming, cancellation, and conservative long-context sweeps (4K/8K/16K/32K as memory permits) on locally cached modern dense, MoE, sharded GGUF, reasoning, tool-calling, and native MLX models without downloading large models.
- **Acceptance Criteria:** Real measured results documented for small GGUF, modern MoE/reasoning sharded GGUF (`Qwen4-35B-A3B`), modern Gemma 4 MoE (`gemma-4-26B-A4B-it`), and native MLX (`Qwen3-4B-Instruct-2507-4bit`), with any memory-skipped context sizes honestly recorded.

### P1-08 — Benchmark Statistical Reporting & Versioned Schema
- **Classification:** Confirmed architectural limitation
- **Severity:** **P1 (Medium-High)**
- **Affected Components:** `src/cli/main.cpp` (`cmd_benchmark`), `docs/benchmarks/`
- **Evidence:**
  - `cmd_benchmark` computes only arithmetic means (`avg_pp`, `avg_tg`, `avg_ttft`), lacks `min`/`max`/`median`/`stddev`/`p95`, lacks a versioned JSON schema, lacks cached-prefix vs full-prefill separation, and lacks an upstream comparison harness script.
- **Proposed Resolution:**
  - Upgrade `llminfer benchmark` to emit `schema_version: 2`, full descriptive statistics (`min`, `max`, `mean`, `median`, `stddev`, `p95`), cold vs warm load separation, optional `--cached-prefix` comparison, effective config, dependency versions, and peak RSS.
  - Add a reproducible upstream comparison methodology & script (`scripts/benchmark_compare.py`) comparing equivalent `llama.cpp` / MLX runs.
- **Acceptance Criteria:** `llminfer benchmark --json` emits valid schema v2 with verified statistics; real measurements recorded on Apple M5.

### P1-09 — Mandatory Real-Model CI Mode, Go SDK Interop Tests, and Release Verification Summary
- **Classification:** Missing verification
- **Severity:** **P1 (High)**
- **Affected Components:** `tests/`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `tests/compatibility/`
- **Evidence:**
  - `test_runtime_integration.cpp` and `test_mlx_integration.cpp` call `SKIP(...)` whenever models are absent, allowing CI to pass green without executing real inference.
  - Official Go SDK interoperability tests (OpenAI Go SDK + Anthropic Go SDK), `curl`, and PowerShell `Invoke-RestMethod` suites are missing.
  - No pinned small license-compatible fixture manifest (`tests/fixtures/models.lock.json`) or machine-readable release verification report exists.
- **Proposed Resolution:**
  - Implement `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1` (fails via `FAIL(...)` instead of `SKIP(...)` when required fixtures are absent).
  - Add clearly separated CTest labels/profiles (`unit`, `integration_no_model`, `gguf_real`, `mlx_real`, `api`, `security`, `c_api`).
  - Add pinned small model fixture manifest (`tests/fixtures/models.lock.json`) and explicit auditable fetch script (`scripts/fetch_test_fixture.py`).
  - Add real official Go SDK test suite (`tests/compatibility/go-sdk/`) using pinned `github.com/openai/openai-go` and `github.com/anthropics/anthropic-sdk-go` over verified HTTPS, plus `curl` (`tests/compatibility/test_curl.sh`) and PowerShell (`tests/compatibility/test_powershell.ps1`) suites.
  - Add machine-readable release verification summary generator (`scripts/generate_verification_summary.py`).
- **Acceptance Criteria:** `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1` fails deterministically when model is absent and passes when provided; Go OpenAI + Go Anthropic SDK tests pass live over verified HTTPS on local host.

### P1-10 — Defensive Security Hardening Review
- **Classification:** Confirmed minor gaps + Missing verification
- **Severity:** **P1 (Medium-High)**
- **Affected Components:** `src/api/server.cpp`, `src/security/security.cpp`, `src/backends/mlx/mlx_backend.cpp`, `tests/unit/test_core.cpp`
- **Evidence:**
  - `server.cpp:564` builds legacy `/v1/completions` boundary using only client IP (without auth token hash, unlike chat/responses/messages).
  - `server.cpp:316,425,642` uses `std::hash<std::string>` (non-cryptographic) for auth token boundary hashing; using OpenSSL SHA-256 (or salted FNV/SHA-256 fallback) prevents hash collision across different API keys!
  - `server.cpp` does not enforce `config_.server.max_connections` via `cpp-httplib` thread-pool / active-connection tracking.
  - `server.cpp:671` pre-counts Anthropic streaming input tokens *before* acquiring a scheduler slot, which calls `runtime_.count_tokens` concurrently during active generation (previously blocked on `state_mu_`).
- **Proposed Resolution:**
  - Use cryptographic SHA-256 (when TLS/OpenSSL enabled, deterministic 128-bit fallback otherwise) for client boundary derivation consistently across ALL API endpoints including `/v1/completions`.
  - Enforce bounded active HTTP connections (`config_.server.max_connections`) in `ApiServer` with explicit 503 rejection on exhaustion.
  - Add dedicated defensive security tests covering boundary isolation, connection limits, IPC frame validation, and secret redaction.
- **Acceptance Criteria:** All security tests pass; zero secrets in logs; cross-client boundary collision prevented.

### P2-01 — Transport-Independent Core Architecture (`llminfer_core` Coupling)
- **Classification:** Confirmed architectural limitation
- **Severity:** **P2 (Medium-High)**
- **Affected Components:** `CMakeLists.txt`, `cmake/Dependencies.cmake`, `tests/CMakeLists.txt`, `src/api/`, `src/cli/`
- **Evidence:**
  - `CMakeLists.txt:32-66` compiles `src/api/openai/openai_adapter.cpp`, `src/api/anthropic/anthropic_adapter.cpp`, and `src/api/server.cpp` directly into `llminfer_core` and links `httplib::httplib` and `OpenSSL::SSL` publicly into `llminfer_core`.
  - Cannot build the inference core without HTTP server or API adapter dependencies.
- **Proposed Resolution:**
  - Refactor into clean, minimal targets:
    - `llminfer_core` (transport-independent: canonical types, config, security primitives, hardware, models, templates, tool parser, context manager, scheduler, GGUF/MLX backends, unified `InferenceRuntime`; zero `httplib` / OpenSSL TLS server dependency!).
    - `llminfer_api` (OpenAI, Responses, Anthropic protocol adapters).
    - `llminfer_server` (`ApiServer` HTTP/HTTPS/TLS/SSE transport, links `httplib` + `OpenSSL`).
    - `llminfer_cli` / `llminfer` executable (links `llminfer_core`, `CLI11`, and optionally `llminfer_server` when `LLMINFER_BUILD_SERVER=ON`).
  - Add CMake options: `LLMINFER_BUILD_SERVER=ON`, `LLMINFER_BUILD_CLI=ON`, `LLMINFER_BUILD_C_API=OFF` (enabled by default in C API preset/tests).
- **Acceptance Criteria:** Core-only build (`-DLLMINFER_BUILD_SERVER=OFF -DLLMINFER_ENABLE_TLS=OFF`) compiles and passes core & GGUF/MLX inference tests with zero `httplib`/OpenSSL headers or link dependencies; default full CLI+Server build preserves 100% existing CLI & REST behavior.

### P2-02 — Stable Experimental Native C ABI & Go/CGO Embedding Readiness
- **Classification:** Confirmed architectural limitation (Not implemented)
- **Severity:** **P2 (Medium-High)**
- **Affected Components:** `include/llminfer/c_api.h`, `src/c_api/`, `examples/c-embed/`, `examples/go-cgo/`, `docs/integration/`
- **Evidence:**
  - No C ABI header, shared/static C API library, pure C test app, or Go/CGO embedding example exists.
- **Proposed Resolution (Phase E, strictly after Phase D):**
  - Design and implement `include/llminfer/c_api.h` (pure C11 header, opaque handles, fixed-width types, `struct_size`/ABI version checks, zero C++ exceptions across boundary, explicit `llminfer_*_free` functions, callback-based streaming with documented non-reentrancy and cancellation semantics).
  - Build optional `llminfer_c` (`libllminfer.dylib` / `libllminfer.so` / `llminfer.dll` + static option) when `LLMINFER_BUILD_C_API=ON`.
  - Build and execute both a pure C integration test (`examples/c-embed/main.c`) and a real Go/CGO embedding example (`examples/go-cgo/`) demonstrating model loading, real streaming inference, cancellation, and repeated init/destroy cycles with zero HTTP server!
- **Acceptance Criteria:** Pure C test and Go/CGO example compile, link against `libllminfer`, execute real model inference & cancellation, and pass memory-safety checks cleanly.

### Already Resolved Items (Verified in Baseline `2a081a7`)
- **4-Platform CI & Release Workflow:** Verified green across `darwin-arm64`, `windows-x86_64`, `linux-x86_64`, `linux-arm64` with CycloneDX SBOM, `SHA256SUMS.txt`, Conventional Release Notes, and build provenance attestations.
- **macOS Self-Contained Static OpenSSL Linking:** Verified via `otool -L` in CI and local packaging.
- **GPU-Synchronized GGUF Prefill Timing (`llama_synchronize`) & Streaming `<think>` Separation:** Implemented and verified in `9963455`.
- **Constant-Time Auth, Fail-Closed Listener Policy, ANSI Sanitization, Sharded GGUF Integrity Validation:** Implemented and verified in `v0.1.0`.
