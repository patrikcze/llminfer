# Changelog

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
