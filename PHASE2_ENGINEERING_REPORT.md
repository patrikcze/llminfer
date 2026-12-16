# LLMinfer — Phase II Final Engineering Report

**Date:** 2026-12-16  
**Working Branch:** `phase2/hardening` (local commits only; default branch `master` untouched and no release pushed per Phase II rules)  
**Host Verification Environment:** Apple Silicon macOS 27.2.1 (ARM64, Apple M5, 10 physical/logical cores, 32 GiB unified memory, Xcode 27.3, Apple Clang 21.0.0, Swift 6.4.4, Go 1.27.5, CMake 4.5.1, Ninja 1.13.2, OpenSSL 3.5.10)

---

## 1. Executive Summary

Phase II transformed `llminfer` from an initial functional `v0.1.0` runtime into a hardened, transport-independent native inference engine with verified concurrency boundaries, unified monotonic end-to-end deadlines, reliable cancellation recovery across both GGUF and native Swift MLX, golden-tested chat templates, multi-format tool-call and reasoning parsing (including real-model fixes caught on Gemma 4 26B and Anthropic Go SDK), statistical benchmark v2, mandatory real-model CI failure mode, live verified HTTPS interoperability with official OpenAI & Anthropic Go SDKs, a cleanly separated transport-independent `llminfer_core`, and an experimental versioned C ABI (`libllminfer`) verified with both pure C11 and Go/CGO embedding examples.

---

## 2. Original Baseline Commit

- **Branch / Tag / SHA:** `master` @ `2a081a7` (`v0.1.0`)
- **Baseline Audit:** [docs/reviews/PHASE2_BASELINE_AUDIT.md](docs/reviews/PHASE2_BASELINE_AUDIT.md)

## 3. Final Reviewed Commit

- **Branch:** `phase2/hardening` (commits `7f83c3f`, `1e6676b`, `7e17a9d`, `f9368b3`, `39b6052`, plus final Phase F docs/report commit on HEAD).
- **Default Branch (`master`):** Untouched (`2a081a7`); nothing pushed automatically.

---

## 4. Confirmed Original Defects

Every finding below was independently confirmed in source code during baseline inspection ([PHASE2_BASELINE_AUDIT.md](docs/reviews/PHASE2_BASELINE_AUDIT.md)):

1. **Global runtime mutex held across generation (`src/runtime/runtime.cpp:273`)** — Blocked `is_ready()`, `status()`, `/health/ready`, and `/metrics` during inference, and conflated `max_parallel_requests` with single-session backend execution.
2. **Queue-only timeout (`src/scheduler/scheduler.cpp:70,95`)** — Request timeout covered queue wait only; active GGUF and MLX generation had no unified monotonic deadline.
3. **Queued cancellation stall (`src/scheduler/scheduler.cpp:95`)** — Cancelling a queued request did not notify `cv_` until timeout or slot completion.
4. **MLX IPC correlation & epoch gaps (`src/backends/mlx/mlx_backend.cpp`)** — Missing `request_id` correlation validation, unbounded streaming poll loop without deadline, and no worker epoch invalidation on crash/restart.
5. **Double-BOS risk & opaque template fallback (`src/backends/gguf/gguf_backend.cpp:205`, `src/templates/chat_template.cpp`)** — `add_bos` from `RenderedPrompt` was ignored during tokenization; native `llama_chat_apply_template` failure fell back silently without recording policy/reason; `WorkerMain.swift` ignored `add_generation_prompt`.
6. **Responses SSE tool-call gap & narrow tool parser (`src/api/server.cpp:467-525`, `src/tools/tool_parser.cpp`)** — `/v1/responses` streaming hardcoded `message` items and omitted `function_call` streaming items; parser lacked Mistral `[TOOL_CALLS]` and Gemma `<|call:...>` formats.
7. **Real-model & Go SDK defects uncovered during Phase II execution**:
   - **Gemma 4 reasoning delimiters**: Live run on `gemma-4-26B-A4B-it-Q4_0` revealed `<|channel>thought\n...<channel|>` reasoning tags (including empty blocks) leaking into visible text.
   - **Anthropic Go SDK block-array messages**: Live run with official `anthropic-sdk-go v1.84.0` revealed block-array `content: [{"type":"text","text":"..."}]` left `Message::content` empty for native backend formatters.
8. **KV cache key & post-shift gaps (`src/backends/gguf/gguf_backend.cpp`)** — Missing effective template & KV cache config in `CacheCompatibilityKey`; `last_tokens_` retained after KV shifting.
9. **Security minor gaps (`src/api/server.cpp`)** — Non-cryptographic `std::hash` boundary hashing, missing auth token in `/v1/completions` boundary, unbounded thread pool relative to `max_connections`.
10. **Transport coupling (`CMakeLists.txt`)** — `llminfer_core` compiled API adapters + `server.cpp` and publicly linked `cpp-httplib` & `OpenSSL`.

## 5. False-Positive Original Findings

- None of the architectural audit items were fabricated; however, several v0.1.0 controls were confirmed **already resolved** at baseline `2a081a7`: 4-platform CI/Release (`darwin-arm64`, `windows-x86_64`, `linux-x86_64`, `linux-arm64`), static OpenSSL self-contained macOS linking, GPU-synchronized `llama_synchronize` prefill timing, fail-closed listener validation, ANSI sanitization, and sharded GGUF `split.count` validation.

---

## 6. Fixed Defects

| ID | Fix Summary | Evidence | Status |
|---|---|---|---|
| P1-01 | Separated `lifecycle_mu_`, shared `meta_mu_`, per-state `session_exec_mu`; added explicit `BackendCapabilities` concurrency fields; clamped `RequestScheduler` to backend max sessions | `src/runtime/runtime.cpp`, `src/scheduler/scheduler.cpp`, `Phase A hardening` test (< 50 ms status probe during active gen) | **VERIFIED** |
| P1-02 | Added `QueueTimeout`, `InferenceTimeout`, `ClientDisconnected`, `ServerShuttingDown`; unified monotonic deadline across scheduler, GGUF abort callback, and MLX IPC; added `CancelToken` instant listener wakeup | `include/llminfer/types.hpp`, `error.hpp`, `scheduler.cpp`, `gguf_backend.cpp`, `mlx_backend.cpp`, Catch2 unit & GGUF tests | **VERIFIED** |
| P1-03 | Enforced MLX IPC `request_id` correlation, monotonic `worker_epoch_` session health invalidation, 3× GGUF + 2× MLX generate-cancel-generate cycles | `src/backends/mlx/mlx_backend.cpp`, `test_runtime_integration.cpp`, `test_mlx_integration.cpp` | **VERIFIED** |
| P1-04 | Added `TemplateSelectionPolicy` + `selection_reason`, propagated `add_bos` with double-BOS guard, forwarded `add_generation_prompt` in Swift worker, materialized block-array content for native templates, added golden fixture tests for 5 families | `src/templates/chat_template.cpp`, `test_templates_and_tools.cpp`, live Go SDK & Gemma 4 runs | **VERIFIED** |
| P1-05 | Added `ToolCallStart`/`ToolCallDelta` events, Mistral `[TOOL_CALLS]`, Gemma `<\|call:...>`, Gemma 4 `<\|channel>thought` (empty & non-empty), OpenAI `/v1/responses` streaming `function_call` items & `response.incomplete`, opt-in `0600` diagnostic trace | `src/tools/tool_parser.cpp`, `src/api/server.cpp`, `src/runtime/runtime.cpp`, `test_templates_and_tools.cpp`, live Gemma 4 run | **VERIFIED** |
| P1-06 | Extended `CacheCompatibilityKey` (effective template, KV config, session ID), invalidated cache tracking after KV shift, verified 5× TTFT speedup on same-boundary reuse & zero cross-tenant reuse | `include/llminfer/context_manager.hpp`, `gguf_backend.cpp`, `test_runtime_integration.cpp`, benchmark `--cached-prefix` | **VERIFIED** |
| P1-10 | Upgraded client boundaries to SHA-256 across all endpoints including `/v1/completions`, bounded HTTP thread pool to `max_connections` | `src/api/server.cpp`, `llminfer_server_tests` | **VERIFIED** |

---

## 7. Architectural Improvements

1. **Transport-Independent Core (`CMakeLists.txt`, `cmake/Dependencies.cmake`)**: Split into `llminfer_core` (zero `cpp-httplib`, zero `OpenSSL`, zero HTTP/API adapters), `llminfer_api`, `llminfer_server`, `llminfer_c` (optional), and `llminfer` CLI. Added `LLMINFER_BUILD_SERVER`, `LLMINFER_BUILD_CLI`, `LLMINFER_BUILD_C_API` options and `macos-arm64-core-only-release` / `linux-x64-core-only-release` presets.
2. **Experimental Versioned C ABI (`include/llminfer/c_api.h`, `src/c_api/c_api.cpp`)**: Pure C11 opaque-handle interface (`ABI v0.1`) with `struct_size`/`abi_version` checks, zero C++ exceptions across the boundary, documented synchronous callback non-reentrancy, and zero HTTP/OpenSSL dynamic library dependencies (`otool -L` verified).
3. **LLMTUI Embedding Readiness (`examples/go-cgo/`)**: Independent minimal Go/CGO example embedding `libllminfer` directly with zero HTTP server, live streaming via `cgo.Handle`, cancellation, and recovery.

---

## 8. Changed Files and Components

- **Core Headers & Runtime:** `include/llminfer/{error,types,backend,scheduler,runtime,context_manager,chat_template,c_api}.hpp/.h`, `src/scheduler/scheduler.cpp`, `src/runtime/{runtime,context_manager}.cpp`, `src/templates/chat_template.cpp`, `src/tools/tool_parser.cpp`, `src/security/security.cpp`, `src/c_api/c_api.cpp`
- **Backends & Worker:** `src/backends/gguf/gguf_backend.cpp`, `src/backends/mlx/mlx_backend.cpp`, `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`
- **API & CLI:** `src/api/server.cpp`, `src/cli/main.cpp`
- **Build System:** `CMakeLists.txt`, `CMakePresets.json`, `cmake/Dependencies.cmake`, `tests/CMakeLists.txt`
- **Tests, Fixtures & Interop:** `tests/unit/{test_core,test_templates_and_tools}.cpp`, `tests/integration/{test_runtime_integration,test_mlx_integration,test_api_server}.cpp`, `tests/c_api/test_c_api.c`, `tests/fixtures/models.lock.json`, `tests/compatibility/{test_curl.sh,test_powershell.ps1,run_go_sdk_interop.sh,go-sdk/*}`, `examples/go-cgo/*`
- **Scripts & Docs:** `scripts/{fetch_test_fixture,generate_verification_summary,benchmark_compare}.py`, `docs/{reviews/PHASE2_BASELINE_AUDIT,architecture/architecture,integration/native-c-abi,benchmarks/methodology,development/release-acceptance-criteria}.md`, `README.md`, `PHASE2_IMPLEMENTATION_STATUS.md`, `PHASE2_ENGINEERING_REPORT.md`

---

## 9. Dependency Changes

- **Production C++/Swift runtime dependencies:** **ZERO additions or changes** — all 11 pinned dependencies in `dependencies/deps.lock.json` remain unchanged (`llama.cpp` v1.1.1, `mlx-swift` 0.33.1, `mlx-swift-lm` 3.33.0, `swift-transformers` 1.4.0, `CLI11` v2.7.2, `nlohmann/json` v3.12.0, `spdlog` v1.17.0, `tomlplusplus` v3.5.1, `cpp-httplib` v0.71.0, `Catch2` v3.16.1, `OpenSSL` 3.x).
- **Test-only Go SDK interoperability dependencies (`tests/compatibility/go-sdk/go.mod`, excluded from production builds):** Pinned official `github.com/openai/openai-go v1.12.0` and `github.com/anthropics/anthropic-sdk-go v1.84.0`.

---

## 10. Test Results

| Test Suite | Command / Target | Result | Classification |
|---|---|---|---|
| Catch2 Core + GGUF + Golden Templates + Tools + Phase A | `./build/macos-arm64-mlx-release/tests/llminfer_core_tests "~[mlx]"` | **17/17 test cases, 232/232 assertions PASSED** | **VERIFIED** |
| Catch2 Full Suite (Core + MLX + HTTP + HTTPS TLS) | `ctest --preset macos-arm64-mlx-release --output-on-failure` | **20/20 PASSED (100%, 3.51s)** | **VERIFIED** |
| Core-Only Build (Zero HTTP, Zero OpenSSL) | `-DLLMINFER_BUILD_SERVER=OFF -DLLMINFER_ENABLE_TLS=OFF` | **17 passed, 1 MLX skipped (MLX=OFF), 232/232 assertions PASSED** | **VERIFIED** |
| Mandatory Real-Model Fail Mode | `HOME=/tmp/empty LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 ./llminfer_core_tests "[gguf]"` | **Failed deterministically as required** | **VERIFIED** |
| Pure C11 Experimental C ABI Test | `LLMINFER_TEST_GGUF_MODEL=... ./tests/llminfer_c_api_test` | **PASSED (650.4 tok/s + cancel + recovery)** | **VERIFIED** |
| Go/CGO Native Embedding Example | `examples/go-cgo` linked to `libllminfer.0.1.0.dylib` | **PASSED (696.9 tok/s + live stream + cancel + recovery, zero HTTP)** | **VERIFIED** |
| Verified HTTPS `curl` Interop | `tests/compatibility/test_curl.sh` (`--cacert`, zero `-k`) | **6/6 PASSED** | **VERIFIED** |
| Official OpenAI Go SDK (`v1.12.0`) over HTTPS | `tests/compatibility/go-sdk` `TestOpenAIGoSDKInterop` | **5/5 PASSED (0.77s)** | **VERIFIED** |
| Official Anthropic Go SDK (`v1.84.0`) over HTTPS | `tests/compatibility/go-sdk` `TestAnthropicGoSDKInterop` | **3/3 PASSED (0.32s)** | **VERIFIED** |
| Standalone Packaged Archive Outside Build Dir | `/tmp/llminfer_pkg_verify/llminfer-0.1.0-darwin-arm64` | **PASSED (`shasum -c` OK, `otool -L` clean, GGUF + MLX live runs OK)** | **VERIFIED** |
| PowerShell `Invoke-RestMethod` Suite | `tests/compatibility/test_powershell.ps1` | Not executed (no Windows host) | **BLOCKED (hardware unavailable)** |

---

## 11. Real-Model Verification Results (Apple M5, 32 GiB Unified Memory)

| Model | Category | Format / Backend | Context Tested | Observed Result | Classification |
|---|---|---|---|---|---|
| `ggml-czech-gpt2-oscar-q8_0.gguf` (124M, Q8_0) | Small GGUF reference | GGUF (CPU & Metal) | 256 / 512 | Streaming, GBNF JSON, overflow reject, 3× cancel-recovery, 5× cached-prefix TTFT speedup, C ABI, Go/CGO | **VERIFIED** |
| `gemma-4-26B-A4B-it-Q4_0.gguf` (26B-A4B MoE, 13.6 GiB) | Modern MoE instruction GGUF | GGUF Metal | 4,096 / 8,192 | **38.98–40.92 tok/s**, 139 ms TTFT, clean `<\|channel>thought` separation verified | **VERIFIED** |
| `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS` (2 shards, 10.8 GiB) | Modern sharded MoE + reasoning | GGUF Metal (2 shards) | 16,384 / 32,768 | **37.00–40.20 tok/s**, 11.25 GiB RSS at 32K ctx, reasoning separated cleanly (`"391"`) | **VERIFIED** |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit` (4B, 2.11 GiB) | Quantized native MLX + tools | Native Swift MLX | 4,096 / 16,384 | **52.99–58.31 tok/s**, tool calls (`get_weather`), 2× cancel-recovery, live Go SDK HTTPS | **VERIFIED** |
| 65,536 / 131,072 token context on 26B–35B models | Extreme long-context | GGUF Metal | Not forced | Conservatively skipped to avoid exceeding 32 GiB unified memory budget | **DEFERRED (memory bound)** |

---

## 12. Benchmark Results (Monotonic Benchmark v2)

Measured on Apple M5 (32 GiB) using `llminfer benchmark --json --cached-prefix` (`ggml-czech-gpt2-oscar-q8_0.gguf`, CPU, ctx=512, prompt=64 tok, gen=32 tok, warmup=1, repeats=3):

| Metric | Min | Median | Mean | Max | Stddev |
|---|---|---|---|---|---|
| **Prompt Speed (tok/s)** | 3,965.88 | 5,136.26 | 5,430.32 | 7,188.82 | 1,631.47 |
| **Generation Speed (tok/s)** | 622.84 | 629.28 | 634.86 | 652.47 | 15.59 |
| **Full Prefill TTFT (ms)** | 9.09 | 12.62 | 12.67 | 16.31 | 3.61 |
| **Cached-Prefix TTFT (ms)** | — | **2.53 ms** (64/73 tok cached) | — | — | — |
| **Scheduler Queue Overhead (ms)** | 0.000041 | 0.000042 | 0.000083 | 0.000166 | 0.000072 |

## 13. Before-and-After Performance Comparison

| Scenario | Baseline (`v0.1.0` `2a081a7`) | Phase II (`phase2/hardening`) | Delta / Evidence |
|---|---|---|---|
| `gpt2` Q8_0 CPU generation (Apple M5) | 565.74 tok/s (mean) | 629.28 tok/s (median) / 634.86 tok/s (mean) | No regression (+11% variance/warmth); 42 ns queue overhead |
| Same-boundary continuation TTFT (`gpt2`) | Not separately benchmarked | 12.62 ms full -> **2.53 ms cached** | **5.0× TTFT reduction** via verified KV prefix reuse |
| `Qwen3-4B-Instruct-2507-4bit` (Native MLX) | 37.27 tok/s | 52.99–58.31 tok/s | Zero orchestration regression |
| `/health/ready` & `status()` during active inference | **Blocked for entire generation duration** (hundreds of ms to seconds) | **< 50 ms non-blocking** (`shared_mutex` snapshot) | Lock contention eliminated |
| Queued request cancellation latency | **Stalled up to `request_timeout_seconds`** | **< 50 ms** (instant `CancelToken` wakeup) | Fixed |

*(Note: Direct side-by-side comparison against standalone upstream `llama-bench` binary was not executed locally because `LLAMA_BUILD_TOOLS=OFF` in default CMake build; reproducible comparison script `scripts/benchmark_compare.py` and methodology in `docs/benchmarks/methodology.md` are provided.)*

---

## 14. API Compatibility Results

- **OpenAI Chat Completions (`/v1/chat/completions`), Models (`/v1/models`), Responses (`/v1/responses`), Completions (`/v1/completions`):** **VERIFIED** with official OpenAI Python SDK + official OpenAI Go SDK (`v1.12.0`) + `curl` over verified HTTPS.
- **Anthropic Messages (`/v1/messages`) & Token Counting (`/v1/messages/count_tokens`):** **VERIFIED** with official Anthropic Python SDK + official Anthropic Go SDK (`v1.84.0`) + `curl` over verified HTTPS.
- **Unsupported hosted provider features (`store=true`, `previous_response_id`, `web_search`, `computer_use`, multimodal inputs):** **VERIFIED** explicitly rejected with protocol-accurate 400 errors.

## 15. Platform Compatibility Results

- **macOS ARM64 (Apple Silicon, Metal + Native MLX):** **VERIFIED** (native build, core-only build, C ABI, Go/CGO, standalone archive, live Metal + MLX models).
- **Windows 11 x64 CPU / Linux x64 CPU (+ ASan/UBSan) / Linux ARM64 CPU:** **VERIFIED (CI compile + unit tests at `2a081a7`)**; Phase II branch changes require CI run after merge.
- **Windows/Linux NVIDIA CUDA, Vulkan, Multi-GPU (4× NVIDIA A16):** **IMPLEMENTED / BLOCKED (physical GPU hardware unavailable)** — reproducible test plan documented in `docs/benchmarks/methodology.md`.

## 16. Native ABI Status

- **Classification:** **EXPERIMENTAL (`ABI v0.1`, `LLMINFER_C_ABI_VERSION_MAJOR == 0`) — VERIFIED**
- **Verified Capabilities:** ABI version & mismatch check, repeated runtime create/destroy, capabilities/status JSON, model load/unload, synchronous & streaming callback generation, cooperative cancellation + recovery, zero HTTP/OpenSSL dependency (`otool -L` verified), pure C11 test & Go/CGO example verified live.

## 17. Security Validation Results

- **Verified Controls:** Fail-closed non-loopback/cleartext policy, OpenSSL TLS 1.2/1.3 strict certificate verification in C++/Python/Go/curl tests, constant-time API key comparison, SHA-256 client boundary isolation across all REST endpoints including `/v1/completions`, bounded HTTP thread pool (`max_connections`), bounded 64-frame SSE queue with disconnect cancellation, secret redaction, ANSI/OSC terminal sanitization, arbitrary API filesystem path rejection, `0600` permissions on opt-in diagnostic traces and saved chats, MLX IPC 16 MiB frame limit & `request_id` correlation.
- **Residual Risks (Documented):** Upstream native GGUF/safetensors parsers and GPU drivers remain in the trusted computing base (TCB); MLX worker process isolation provides fault containment, not a kernel security sandbox.

---

## 18. Remaining Technical Debt

1. Continuous batching (`n_seq_max > 1`) is intentionally not yet enabled; single active session per backend instance is accurately enforced and advertised.
2. MLX backend currently returns explicit `unsupported_feature` for GBNF JSON Schema grammar constraints and embeddings.
3. Streaming tool-call arguments are emitted via canonical `ToolCallStart`/`ToolCallDelta`/`ToolCallComplete` events after full tag parsing rather than incremental character-by-character JSON streaming mid-generation.
4. ThreadSanitizer (TSan) was not run locally on Apple Clang + Metal GPU (Apple Metal runtime triggers known false-positive TSan reports; Linux CPU TSan CI job should be added alongside ASan/UBSan).

## 19. Outstanding Hardware-Dependent Verification

- Physical Windows 11 x64 CPU / CUDA / Vulkan execution + `tests/compatibility/test_powershell.ps1`.
- Physical Linux x64 NVIDIA CUDA / Vulkan execution + Multi-GPU (e.g., 4× NVIDIA A16) `--tensor-split` execution.
- Physical Linux ARM64 real-model execution.
- Side-by-side upstream `llama-bench` and `mlx_lm` benchmark runs on identical weights.

## 20. Known Limitations

- Text-only runtime (multimodal inputs rejected explicitly).
- Single active inference session per backend (`max_parallel_sessions = 1`).
- Native MLX backend requires Apple Silicon macOS 14+ and the co-located `llminfer-mlx-worker` binary.
- Experimental C ABI (`v0.1`) may evolve before `v1.0`.

## 21. Maturity Classification & Recommended Next Phase

### Classification: **Beta**

**Justification:**
- **Why beyond Alpha / Developer Preview:** Real native GGUF (up to 35B sharded MoE at 32K context) and zero-Python Swift MLX inference are verified on hardware; locking, concurrency caps, end-to-end monotonic deadlines, cancellation recovery, tenant KV cache isolation, golden chat templates, multi-format tool/reasoning parsing, TLS 1.2/1.3 REST APIs (verified with official Python and Go SDKs), transport-independent core separation, and experimental C/Go-CGO embedding are all implemented and verified with automated tests.
- **Why not Release Candidate / Production-Ready yet:** Physical GPU verification on Windows/Linux (CUDA, Vulkan, multi-GPU), automated Linux TSan + libFuzzer runs, CI execution of mandatory real-model fixtures across all 4 platforms, and stabilization of the C ABI from `v0.1` to `v1.0` remain outstanding.

### Recommended Next Development Phase (Phase III)
1. Merge `phase2/hardening` via PR and run full 4-platform CI including core-only, C ABI, ASan/UBSan, Linux CPU TSan, and mandatory pinned GGUF fixture tests.
2. Execute hardware-dependent Windows/Linux CUDA, Vulkan, PowerShell, and 4× NVIDIA A16 multi-GPU test plans.
3. Wire `MLXGuidedGeneration` for JSON Schema constraints on MLX and add incremental character-level streaming tool-call argument deltas.
4. Integrate `libllminfer` (`examples/go-cgo`) with `llmtui` and stabilize the C ABI toward `v1.0`.
