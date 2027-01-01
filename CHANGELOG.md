# Changelog

## [0.4.2] - 2027-01-01

### Fixed
- **Runtime Keep-Alive & Lease Release Concurrency (`#2`, `#3`)**: Upgraded the `active_executions` / `unload_after_use` atomic handshake between `InferenceRuntime::ModelLease::release()` and `InferenceRuntime::set_model_keep_alive()` to `std::memory_order_seq_cst`, eliminating a Store-Load reordering window across x86-64, ARM64, and RISC-V that could leave `keep_alive: 0` (`idle_timeout_seconds == 0`) models resident after concurrent lease completion.

### Added
- **Concurrency Regression Coverage & Build Hygiene**: Added barrier-synchronized spin-rendezvous regression tests colliding `ModelLease::release()` against `set_model_keep_alive(..., 0)` across both fake-MLX worker and GGUF multi-model runtime suites (verified under Release and ThreadSanitizer), and expanded `.gitignore` to cover Xcode MLX worker build directories.

## [0.4.1] - 2026-12-21

### Fixed
- **Multi-Model Lifecycle & Concurrency (P0)**: Linearized LRU and idle eviction under a single `unique_lock(meta_mu_)` with atomic `unloading` state guards; converted `LoadedModelState::last_access`, `idle_timeout_seconds`, `unloading`, and `unload_after_use` to atomics (verified zero data races under ThreadSanitizer); fixed first-model memory-budget bypass with overflow-safe accounting and RAII in-flight reservations; rejected duplicate/colliding model IDs and aliases and resident re-registration.
- **Secure Model Acquisition (P0)**: Upgraded `llminfer models pull` to transactional directory-level atomic publication (staging all files + `llminfer-manifest.json` and validating before a single directory rename, preserving prior valid installs on failure, idempotent re-pull), full ancestor symlink checks, `getaddrinfo()` DNS-resolved IPv4/IPv6 SSRF protection, strict TCP port `[1..65535]`, full-origin `(scheme, host, port)` redirect credential stripping, 4 MiB metadata cap, and strict 64-hex SHA-256 + expected-size verification.
- **Native MLX Vision Parity & IPC Bounds**: Aligned `MediaLimits::max_total_media_bytes` (20 MiB) with the 32 MiB bounded IPC frame across C++ and Swift; hardened `WorkerMain.swift` VLM branch with post-vision context-limit enforcement, repetition penalties, stop-sequence holdback, `.toolCall` preservation, accurate timing telemetry, and explicit rejection of unsupported guided JSON on VLM.
- **Speculative Decoding & Ollama `keep_alive`**: Upgraded draft/target vocabulary validation to verify vocab type, size, BOS/EOS/EOT, and token text/EOG/attribute equivalence; checked `llama_memory_seq_rm()` return values explicitly; propagated cancellation/deadlines into draft prefill/generation; fixed Ollama `keep_alive: 0` immediate unload on lease release, clamped positive `keep_alive` strictly to administrative idle ceiling, and rejected malformed durations with HTTP 400.

### Added
- **Additive Native C ABI v3**: Added `llminfer_model_register_json`, size-versioned `llminfer_generate_v3_options_t` / `llminfer_generate_v3` (`model_id`, `images_json_utf8`), and `llminfer_embed_json` preserving 100% v1/v2 binary compatibility.
- **Regression & Sanitizer Coverage**: Added barrier-synchronized lease-vs-eviction tests, 8-slot continuous batching multi-wave slot-reuse tests, speculative partial-rejection parity tests, and C ABI v3 multi-model tests (36/36 CTest, ASan+UBSan, TSan, and Go/CGO verified).

## [0.4.0] - 2026-12-20

### Added
- **Multi-Model Serving & Hot-Swapping**: Thread-safe, memory-aware model registry (`[[models]]` TOML array) with explicit lifecycle states, RAII `ModelLease` ownership, single-flight lazy loading, idle timeouts, pinned protection, LRU eviction, and multi-model routing across OpenAI, Anthropic, and Ollama adapters.
- **Native Multimodal Vision (GGUF `libmtmd` + MLX `MLXVLM`)**: Integrated standalone `llama.cpp` `libmtmd` (`--mmproj`, `--image`) and `mlx-swift-lm` `MLXVLM` (`VLMModelFactory`), backed by bounded C++20 media validation (PNG/JPEG/GIF/WebP magic bytes, 4096×4096 / 16 MP decompression-bomb guard, SSRF URL validator), OpenAI `image_url`/`input_image`, and Anthropic `image`.
- **True GGUF Continuous Batching**: Added `GgufBatchedSession` (`--parallel` / `n_seq_max > 1`, up to 16 parallel sequences) combining active decode tokens and chunked prefills into unified `llama_process()` calls with isolated per-sequence KV slots, samplers, grammars, deadlines, and cancellation/reclamation.
- **Explicit Verified Model Downloading**: Added pure C++20 `llminfer models pull` and `llminfer models verify` (isolated inside `llminfer_server`) with immutable Hugging Face commit resolution, HTTPS + SSRF enforcement, cross-host redirect credential stripping, path-traversal/symlink blocking, streaming FIPS 180-4 SHA-256 verification, `--strict` mode, atomic publish, and `llminfer-manifest.json`.
- **Native GGUF Speculative Decoding**: Added target-authoritative draft-model speculative decoding (`--draft-model`, `--draft-max-tokens`) with vocabulary compatibility checks, batched target verification, exact KV rollback/sync, adaptive disable below 10% acceptance, and telemetry.
- **Ollama-Compatible REST API**: Added `POST /api/chat`, `POST /api/generate` (`application/x-ndjson` streaming + sync + `keep_alive`), `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, and `POST /api/embed` under full auth/TLS/rate-limit middleware, with explicit HTTP 403 rejection of mutating endpoints (`/api/pull`, `/api/create`, `/api/delete`, `/api/copy`, `/api/push`).
- **Additive C ABI Multi-Model Extensions**: Added `llminfer_models_list_json`, `llminfer_model_load_named`, and `llminfer_model_unload_named` preserving 100% v1/v2 ABI compatibility.

## [0.3.0] - 2026-12-20

### Added
- **Opt-In KV Prefix Cache Policy Across GGUF & MLX**: Added explicit `PrefixCachePolicy` (`Off` default on REST API, opt-in `SessionScoped` via `X-LLMinfer-Cache-Session`, CLI/REPL, and C ABI v2) with deterministic cached-vs-fresh token-ID parity tests, EOS/stop turn invariant checks, penalty parity checks, and cached-vs-uncached TTFT benchmarks across both GGUF and MLX backends.
- **Structured Outputs & Strict JSON Schema Validation Across GGUF & MLX**: Added strict JSON Schema validation and GBNF compilation (`ToolCallParser`), guided generation support in `llminfer-mlx-worker` (with invalid schema/GBNF rejection and guided cancellation recovery), and OpenAI `/v1/chat/completions` `response_format` + `/v1/responses` `text.format` conformance.
- **Expanded Chat Template Coverage**: Added `Thinking` omission, `ToolResult.is_error`, Mistral/DeepSeek, and modern architecture family template handling with `override_template` support on MLX.
- **C ABI v2 & Go/CGO Stability**: Added `llminfer_generate_v2_options_t` / `llminfer_generate_ex`, `llminfer_count_tokens_json`, and prefix-cache telemetry (`cached_tokens`, `reused`) while preserving backwards compatibility with ABI v1; verified with ASan+UBSan, TSan, C ABI, and Go/CGO embedding tests.

### Fixed
- **Protocol Conformance & Error Containment**: Enforced strict 400 `invalid_request_error` validation for empty `/v1/responses` `input:[]`, invalid `tool_calls[].function.arguments` types, undeclared `tool_choice` names, invalid `thinking` configs, and invalid JSON schemas across OpenAI and Anthropic adapters.
- **UBSan & Cross-Platform Compatibility**: Eliminated UBSan enum-load UB on invalid `prefix_cache_policy` values in `llminfer_generate_ex`, switched `test_api_server.cpp` env helpers to portable `_putenv_s` on Windows MSVC, and raised structured-output test token budgets for small CI fixture models.

## [0.2.1] - 2026-12-20

### Added
- **MLX IPC Fault-Injection Suite & Pinned CI Fixture**: Added `llminfer_fake_mlx_worker` and `[mlx][ipc][fault]` tests (`tests/integration/test_mlx_fault_injection.cpp`) verifying worker env secret isolation, protocol/request-ID validation, split-frame reassembly, crash recovery, and deadline teardown; wired pinned SHA-256 GGUF fixture (`tests/fixtures/models.lock.json`) into serialized GitHub Actions CI.
- **Release Pipeline Verification & Smoke Tests**: Added clean-directory packaged archive smoke tests verifying `llminfer version` matches `VERSION` and the SemVer release tag.

### Security
- **Release Workflow Hardening (`.github/workflows/release.yml`)**: Enforced job-level least-privilege permissions, `env:`-bound workflow inputs, strict SemVer tag validation, hard-fail tag/`VERSION`/binary mismatch checks, and immutable release publishing without `--clobber`.
- **HTTP Request & Trace Hardening**: Validated `X-Forwarded-For` literals via `inet_pton`/`InetPtonA` with right-to-left trusted-proxy walking, bounded `RateLimiter` buckets (`16384` cap, failing closed), added per-principal active-request concurrency caps (`SlotLease`), added per-request KV boundary nonces on REST endpoints, and switched POSIX diagnostic trace files to atomic `open(..., O_NOFOLLOW, 0600)`.
- **MLX Worker Environment Isolation**: Removed CWD-relative worker binary lookup and switched worker spawn to `execve()` with a minimal allowlisted environment.

### Fixed
- **SSE Queue Concurrency, Heartbeats & Callback Safety**: Synchronized `BoundedSseQueue` across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` with event (64) and byte (2 MiB) ceilings, deadline-aware `push`/`pop`, 15 s SSE keep-alive heartbeats, RAII `QueueFinishGuard`, worker exception containment, and strict `safe_on_event` return-value checks.
- **MLX IPC Framing & Deadlines**: Enabled `O_NONBLOCK` and macOS `F_SETNOSIGPIPE`, added deadline-aware `write_all()`, persistent `RxState` partial-frame reassembly across `poll()` slices, strict `request_id` correlation, unconditional teardown on timeout/protocol errors, and bounded 200 ms best-effort shutdown writes.
- **GGUF KV Cache Commit Invariant & UTF-8 Holdback**: Recorded `last_tokens_` only from `committed_tokens` after `llama_process()` succeeds, and backed up stop-sequence holdback boundaries past UTF-8 continuation bytes so multi-byte code points are never split.
- **Template Tool-Call Deduplication & Structured Output Errors**: Cleared materialized `tool_calls`/`blocks` on local copies in `prepare_messages_with_tools()` to avoid duplicate `<tool_call>` blocks, and returned `ErrorCode::UnsupportedFeature` when `response_format_json` is requested on backends without grammar support (such as MLX).
- **C ABI Lifecycle & Role Validation**: Added process-wide refcounted `llama_backend_init()`/`llama_backend_free()`, active-call drain (`RuntimeCallGuard`) in `llminfer_runtime_destroy()`, strict message role validation returning `LLMINFER_STATUS_INVALID_ARGUMENT`, and `tool_call_id`/`tool_calls` passthrough.

## [0.2.0] - 2026-12-16

### Added
- **Transport-Independent Core (`llminfer_core`)**: Separated core inference runtime (zero HTTP, `cpp-httplib`, or OpenSSL dependencies) from `llminfer_api` and `llminfer_server`; added `LLMINFER_BUILD_SERVER`, `LLMINFER_BUILD_CLI`, `LLMINFER_BUILD_C_API` CMake options and core-only presets.
- **Experimental Versioned C ABI (`include/llminfer/c_api.h`, `libllminfer`)**: Pure C11 opaque-handle embedding interface (`ABI v0.1`) with zero C++ exceptions across the boundary, verified pure C11 test (`tests/c_api/test_c_api.c`), and Go/CGO embedding example (`examples/go-cgo/`).
- **Benchmark v2 Statistics**: Added `min`, `max`, `mean`, `median`, `stddev`, `p95`, `--cached-prefix` comparison, versioned JSON schema (`schema_version: 2`), and 5% regression comparator (`scripts/benchmark_compare.py`).
- **Mandatory Real-Model CI Mode & Interop Suites**: Added `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1`, pinned fixture manifest (`tests/fixtures/models.lock.json`), SHA-256 fixture fetcher, verification summary generator, verified HTTPS `curl` & PowerShell scripts, and official OpenAI Go SDK (`v1.12.0`) + Anthropic Go SDK (`v1.84.0`) interoperability tests.
- **Template Policy & Multi-Format Tool/Reasoning Parsing**: Added `TemplateSelectionPolicy`, golden reference tests (Qwen/ChatML, Llama 3, Gemma, Mistral, GPT-OSS), Mistral `[TOOL_CALLS]`, Gemma `<|call:...>`, Gemma 4 `<|channel>thought...<channel|>` separation, canonical `ToolCallStart`/`ToolCallDelta` events, OpenAI `/v1/responses` streaming `function_call` items & `response.incomplete`, and opt-in `0600` diagnostic trace.

### Fixed
- **Concurrency & Non-Blocking Status**: Separated `InferenceRuntime` locks (`lifecycle_mu_`, shared `meta_mu_`, per-state `session_exec_mu`) so `/health/ready`, `status()`, and `/metrics` never block during generation; clamped `RequestScheduler` concurrency to backend session capacity.
- **End-to-End Monotonic Deadlines & Instant Queued Cancel**: Propagated unified monotonic deadlines through scheduler, GGUF abort callback, and MLX streaming IPC; added `QueueTimeout`, `InferenceTimeout`, `ClientDisconnected`, `ServerShuttingDown`, and instant `CancelToken` wakeup for queued requests.
- **MLX IPC Correlation & Recovery**: Enforced `request_id` correlation, monotonic worker epoch session invalidation, and `add_generation_prompt` forwarding in `llminfer-mlx-worker`.
- **Anthropic Block-Array Content & Double-BOS Prevention**: Materialized Anthropic block-array message content for native chat template formatters and prevented duplicate BOS tokens during GGUF tokenization.
- **Security Hardening**: Upgraded tenant KV cache boundaries to SHA-256 across all endpoints (including `/v1/completions`), extended `CacheCompatibilityKey` (template + KV config + session ID), invalidated prefix cache after KV shift, and bounded HTTP thread pool to `max_connections`.

## [0.1.0] - 2026-12-16

### Added
- Unified C++20 inference runtime (`llminfer_core`) with backend abstraction (`InferenceBackend` / `InferenceSession`).
- Native `llama.cpp` v1.1.1 GGUF backend supporting single and sharded GGUF validation, CPU/Accelerate/Metal/CUDA/Vulkan, Flash Attention, KV cache quantization, GBNF JSON Schema grammar constraints, embeddings, and cooperative cancellation.
- Native Swift MLX worker (`llminfer-mlx-worker`) built on `mlx-swift-lm` 3.33.0 & `mlx-swift` 0.33.1 communicating via private inherited POSIX pipes using length-prefixed JSON IPC v1, with lazy startup, tool-call preservation, streaming, cancellation, and orphan-free teardown.
- CLI (`llminfer`) with `version`, `doctor`, `devices`, `models list/inspect`, `run`, interactive multi-turn `chat` REPL, `benchmark`, and `serve`.
- Secure embedded HTTP/HTTPS (OpenSSL 3 TLS 1.2/1.3) REST server with OpenAI (`/v1/models`, `/v1/chat/completions`, distinct `/v1/responses`, `/v1/completions`, `/v1/embeddings`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), SSE streaming, authentication, rate limiting, and `/health/*`, `/metrics`.
- Comprehensive Catch2 unit/integration/TLS/MLX tests, official OpenAI & Anthropic Python SDK interoperability suite, GitHub Actions CI/CD, macOS packaging script, and CycloneDX 1.5 SBOM generator.
