# Final Engineering Report — `llminfer` v0.1.0

**Date:** 2026-12-16  
**Target Environment Verified:** Apple Silicon macOS 27.2.1 (ARM64, Apple M5, 10 cores, 32 GiB unified memory, Xcode 27.3 / Apple Clang 21.0.0 / Apple Swift 6.4.4 / CMake 4.5.1 / Ninja 1.13.2 / OpenSSL 3.5.10)

---

## 1. Implemented Architecture

`llminfer` is implemented as a unified native C++20 static core library (`llminfer_core`) consumed directly by both the native CLI / interactive REPL (`src/cli/main.cpp`) and the embedded HTTP/HTTPS REST & SSE server (`src/api/server.cpp`). Neither interface depends on the other; the CLI never launches a local HTTP server.

Key architectural layers:
- **Canonical Internal Representation (`include/llminfer/types.hpp`, `error.hpp`)**: Protocol-independent representations for messages, content blocks, tool definitions/choices/calls, sampling parameters, context budgets, token usage, monotonic performance metrics, generation events, finish reasons, and lock-free `CancelToken`.
- **Backend Abstraction (`include/llminfer/backend.hpp`)**: `InferenceBackend` and `InferenceSession` interfaces with RAII ownership and explicit capability reporting (`BackendCapabilities`).
- **GGUF Backend (`src/backends/gguf/gguf_backend.cpp`)**: Directly links pinned `llama.cpp` `v1.1.1` using modern non-deprecated C APIs (`llama_model_load_from_file`, `llama_init_from_model`, `llama_batch_ext_*`, `llama_process`, `llama_memory_*`, `llama_sampler_*`, `gguf_init_from_file`).
- **Native MLX Backend (`src/backends/mlx/mlx_backend.cpp` + `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`)**: Lazy-launched native Swift worker built on `mlx-swift-lm` `3.33.0` + `mlx-swift` `0.33.1` + `swift-transformers` `1.4.0` communicating over private inherited POSIX pipes using length-prefixed `[uint32_be][UTF-8 JSON]` IPC protocol v1 (zero Python, zero local TCP socket).
- **Protocol Adapters (`src/api/openai/*`, `src/api/anthropic/*`)**: Strictly separated from the core runtime. OpenAI Responses API (`/v1/responses`) is implemented as a distinct semantic event adapter rather than an alias of Chat Completions.
- **Security & Resource Control (`src/security/`, `src/scheduler/`, `src/runtime/context_manager.cpp`, `src/telemetry/logging.cpp`)**: Fail-closed listener policy, OpenSSL TLS 1.2/1.3, `CRYPTO_memcmp` constant-time auth, rate limiter, bounded scheduler queue, bounded 64-frame SSE queue with disconnect cancellation, checked context budget arithmetic, cross-client KV cache boundary isolation, and secret-redacted stderr logging.

---

## 2. Technology Decisions & Rationale

Recorded in Architecture Decision Records:
- [ADR-0001](docs/architecture/ADR-0001-core-and-backends.md): C++20 core + direct `llama.cpp` C API + native Swift MLX worker over private pipes.
- [ADR-0002](docs/architecture/ADR-0002-http-and-protocol-adapters.md): Embedded `cpp-httplib` + OpenSSL 3 TLS 1.2/1.3 with separated OpenAI, Responses, and Anthropic adapters.
- [ADR-0003](docs/architecture/ADR-0003-mlx-ipc-protocol.md): Versioned length-prefixed JSON IPC over inherited pipes with lazy start, cooperative cancellation, and `SIGTERM`->`SIGKILL` cleanup.

---

## 3. Pinned Dependencies & Commits

All dependencies are pinned in `cmake/Dependencies.cmake`, `workers/mlx/Package.swift`, and `dependencies/deps.lock.json` (and emitted into `dist/llminfer-0.1.0-sbom.cdx.json`):

| Dependency | Version | Pinned Commit / Tag | License |
|---|---|---|---|
| `ggml-org/llama.cpp` | `v1.1.1` | `731c011799cf4944c5655e333ff055c5b6a29902` | MIT |
| `ml-explore/mlx-swift` | `0.33.1` | `exact: "0.33.1"` | MIT |
| `ml-explore/mlx-swift-lm` | `3.33.0` | `ca661dc6885f8603e911746838b60d312439a368` | MIT |
| `huggingface/swift-transformers` | `1.4.0` | `402a8a1105f52038b0949d9596981fc9e32bed17` | Apache-2.0 |
| `CLIUtils/CLI11` | `v2.7.2` | `919ce47dad39520a6e9a695d3e2d222c6920a445` | BSD-3-Clause |
| `nlohmann/json` | `v3.12.0` | `65ee68451d8eb2b5f3a30b410476ab83deb3289b` | MIT |
| `gabime/spdlog` | `v1.17.0` | `79524ddd08a4ec981b7fea76afd08ee05f83755d` | MIT |
| `marzer/tomlplusplus` | `v3.5.1` | `efd80e03356af65c7d4e61c56ffb326b34f8d0f4` | MIT |
| `yhirose/cpp-httplib` | `v0.71.0` | `82d0e2ba0960a0dca6c419d5ca532247c0ce5c07` | MIT |
| `catchorg/Catch2` (tests) | `v3.16.1` | `5010924c4d8e912e64fd64a11819eecacf572c06` | BSL-1.0 |
| `OpenSSL` (system) | `3.5.10` (>= 3.0) | system-provided | Apache-2.0 |

---

## 4. Actual Repository Structure

```text
llminfer/
├── CMakeLists.txt, CMakePresets.json, LICENSE, README.md, SECURITY.md, CHANGELOG.md, CONTRIBUTING.md, THIRD_PARTY_NOTICES.md
├── IMPLEMENTATION_STATUS.md, FINAL_ENGINEERING_REPORT.md
├── .github/workflows/{ci.yml, release.yml}
├── cmake/Dependencies.cmake
├── configs/{default.toml, server-tls.toml}
├── dependencies/deps.lock.json
├── docs/
│   ├── api/compatibility-matrix.md
│   ├── architecture/{ADR-0001..0003, architecture.md}
│   └── security/threat-model.md
├── include/llminfer/{backend,chat_template,config,context_manager,error,hardware,logging,model_manager,runtime,scheduler,security,server,tool_parser,types,utf8,version}.hpp
├── scripts/{package_macos.sh, generate_sbom.py}
├── src/
│   ├── api/{server.cpp, openai/openai_adapter.{hpp,cpp}, anthropic/anthropic_adapter.{hpp,cpp}}
│   ├── backends/{gguf/gguf_backend.{hpp,cpp}, mlx/mlx_backend.{hpp,cpp}}
│   ├── cli/main.cpp
│   ├── config/config.cpp
│   ├── core/utf8.cpp
│   ├── hardware/hardware.cpp
│   ├── models/model_manager.cpp
│   ├── runtime/{context_manager.cpp, runtime.cpp}
│   ├── scheduler/scheduler.cpp
│   ├── security/security.cpp
│   ├── telemetry/logging.cpp
│   ├── templates/chat_template.cpp
│   └── tools/tool_parser.cpp
├── tests/
│   ├── CMakeLists.txt
│   ├── unit/test_core.cpp
│   ├── integration/{test_runtime_integration.cpp, test_api_server.cpp, test_mlx_integration.cpp}
│   └── compatibility/test_sdk_interop.py
└── workers/mlx/{Package.swift, Package.resolved, Sources/llminfer-mlx-worker/WorkerMain.swift}
```

---

## 5. Verified Build & Packaging Results

- `cmake --preset macos-arm64-mlx-release` + `cmake --build --preset macos-arm64-mlx-release -j 10`: **Succeeded** with zero compiler warnings in `llminfer` targets.
- `xcodebuild -scheme llminfer-mlx-worker -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode build`: **Succeeded** (compiled native Swift MLX worker + Metal kernel bundle `mlx-swift_Cmlx.bundle`).
- `./scripts/package_macos.sh`: Produced:
  - `dist/llminfer-0.1.0-macos-arm64.tar.gz` (12 MiB, SHA-256 `23efa07796e9d17a9a9330b9eee5b207591acc9c10e8106fe89ea3735110bd24`)
  - `dist/llminfer-0.1.0-sbom.cdx.json` (CycloneDX 1.5, 11 components, SHA-256 `33213c199f09471e61f5937c77d8694d51249939a2e77d0ae096786a92fd0c1b`)
  - `dist/SHA256SUMS.txt`

---

## 6. Tested Platforms & Model Architectures

### Verified Live on Hardware
- **Platform:** macOS 27.2.1 ARM64, Apple M5 (10 cores, 32 GiB unified memory, Metal GPU + Accelerate CPU).
- **Real Models Executed & Inspected:**
  - `ggml-czech-gpt2-oscar-q8_0.gguf` (`gpt2`, Q8_0, 124M params, 130.36 MiB) — real CPU & Metal GPU generation, streaming, GBNF JSON Schema constraint, context overflow rejection, cancellation recovery, interactive REPL, HTTP & HTTPS REST APIs.
  - `mlx-community/Qwen3-4B-Instruct-2507-4bit` (`qwen3`, 4-bit gs=64, 2.11 GiB) — real native Swift MLX generation, streaming, tool-call preservation (`get_weather`), OpenAI & Anthropic official Python SDK interop over HTTPS, benchmark, zero orphan workers.
  - `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf` (`qwen4exp`, 2 shards, 21.55 GiB) — real sharded GGUF validation & metadata inspection (`2 shards verified`, `split.count` cross-checked).
  - `gemma-4-26B-A4B-it-Q4_0.gguf` — discovered via offline HF cache scanner.

---

## 7. Automated Test Execution Results (Verified)

### Catch2 Automated Suite (`ctest --preset macos-arm64-mlx-release --output-on-failure`)
- **Result: 15 / 15 PASSED (100%) in 2.56s**
  1. `ChatTemplateEngine formats distinct architectures and rejects unknown overrides` — **PASS**
  2. `Configuration parser rejects unknown keys and out-of-range values` — **PASS**
  3. `ContextManager enforces reject policy, checked arithmetic, and boundary isolation` — **PASS**
  4. `GGUF real model: generation, streaming, GBNF JSON constraint, context overflow, cancellation recovery` — **PASS**
  5. `Hardware discovery reports sensible host values` — **PASS**
  6. `MLX real model: native Swift worker generation, streaming, tool call preservation, and teardown` — **PASS**
  7. `ModelManager forbids arbitrary filesystem paths for API clients` — **PASS**
  8. `REST API server: Auth, OpenAI Chat/Responses/Models, Anthropic Messages/CountTokens, SSE streaming, security limits` — **PASS**
  9. `REST API server: HTTPS TLS 1.2/1.3 with OpenSSL certificate verification` — **PASS**
  10. `RequestScheduler enforces concurrency, bounded queue, and cancellation` — **PASS**
  11. `Security policies enforce fail-closed listener defaults and redact secrets` — **PASS**
  12. `Sharded GGUF validation rejects missing and corrupted shards` — **PASS**
  13. `Streaming UTF-8 decoder handles split multibyte sequences and invalid bytes` — **PASS**
  14. `Terminal sanitizer strips ANSI CSI and OSC escape sequences` — **PASS**
  15. `ToolCallParser distinguishes valid, multiple, incomplete, invalid, unknown, and Unicode tool calls` — **PASS**

### Official Client SDK Interoperability Suite (`tests/compatibility/test_sdk_interop.py` over live HTTPS TLS 1.2/1.3 + MLX `Qwen3-4B-Instruct-2507-4bit`)
- **Result: ALL 10 END-TO-END SDK CHECKS PASSED + Zero orphan MLX workers verified**
  - OpenAI Python SDK: `models.list()`, `chat.completions.create()` (non-stream, stream with usage, required tool call `get_weather`), `responses.create()` (non-stream & semantic SSE stream).
  - Anthropic Python SDK: `messages.count_tokens()`, `messages.create()` (non-stream & `tool_use`), `messages.stream()` (SSE).

---

## 8. Actual Measured Performance (Apple M5, 32 GiB Unified Memory)

All values below are direct monotonic-clock measurements produced by `llminfer benchmark` (never simulated or extrapolated):

| Model | Backend | Device | Load (ms) | Prompt Toks | Gen Toks | Avg Prompt Speed | Avg Gen Speed | Avg TTFT |
|---|---|---|---|---|---|---|---|---|
| `ggml-czech-gpt2-oscar-q8_0` (124M Q8_0) | `gguf` | Apple M5 Metal | 25.75 ms | 64 | 32 | 56,443.77 tok/s | 458.03 tok/s | 6.72 ms |
| `ggml-czech-gpt2-oscar-q8_0` (124M Q8_0) | `gguf` | Apple M5 CPU + Accelerate | 71.65 ms | 64 | 32 | 5,131.83 tok/s | 565.74 tok/s | 13.08 ms |
| `Qwen3-4B-Instruct-2507-4bit` (4B 4-bit) | `mlx` | Apple M5 Metal (Swift MLX) | 359.44 ms | 57 | 32 | 624.85 tok/s | 37.27 tok/s | 95.11 ms |

---

## 9. Security Assessment

- **Verified Controls:**
  - Fail-closed listener policy verified via both Catch2 unit tests and packaged CLI execution (`0.0.0.0` rejected without auth and without TLS).
  - Constant-time API key checks (`CRYPTO_memcmp`), 401 enforcement on OpenAI & Anthropic endpoints, 403 rejection on arbitrary filesystem paths, 413 rejection on oversized request bodies, 400 rejection on unsupported hosted features (`store=true`, `web_search`, `previous_response_id`).
  - OpenSSL TLS 1.2+ / 1.3 verified end-to-end with verified X.509 certificate in both `httplib::SSLClient` and `httplib`/`httpx` SDK suites.
  - Secret redaction verified for registered keys, Bearer tokens, `x-api-key`, and `sk-*` patterns.
  - ANSI/OSC escape-sequence sanitization verified.
- **No critical known security defects remain unresolved within the reviewed scope.**

---

## 10. Known Limitations, Remaining Risks & Unverified / Hardware-Dependent Items

### Known Limitations
1. Single active inference slot by default (`max_parallel_requests = 1`); continuous batching is not yet enabled.
2. Text-only inference (multimodal image/audio inputs are explicitly rejected).
3. MLX backend does not currently support GBNF grammar constraints, KV quantization flags, or embeddings (explicit `unsupported_feature` errors returned).
4. Streaming tool-call arguments are currently emitted cleanly on completion of parsed tool calls rather than incremental character-by-character JSON argument deltas during token generation.

### Unverified / Outstanding Hardware-Dependent Tests (Not Executed Locally)
The following targets have build presets and CI jobs authored, but were **NOT** executed on physical target hardware during this macOS ARM64 session and are explicitly recorded as outstanding:
- Windows 11 x64 CPU / NVIDIA CUDA / Vulkan build & execution + PowerShell `Invoke-RestMethod` verification.
- Linux x64 CPU / NVIDIA CUDA / Vulkan / AMD HIP / Intel SYCL build & execution + ASan/UBSan Linux CI run.
- Multi-GPU `tensor_split` execution on multi-GPU hardware.
- Go OpenAI & Go Anthropic SDK automated test execution (Python official OpenAI & Anthropic SDKs were executed and passed).
- Standalone fuzzing harness execution (`libFuzzer`) against GGUF metadata, TOML config, and tool-call JSON parsers.

---

## 11. Recommended Next Milestones

1. **Multi-Platform CI Execution**: Run `.github/workflows/ci.yml` on GitHub-hosted/self-hosted Windows CUDA/Vulkan and Linux CUDA/Vulkan runners and verify GPU execution.
2. **Continuous Batching & Multi-Slot Isolation**: Enable `n_seq_max > 1` on `llama.cpp` with per-slot KV isolation and fairness scheduling.
3. **Incremental Streaming Tool-Call Deltas & Guided MLX Generation**: Wire `MLXGuidedGeneration` from `mlx-swift-lm` 3.33.0 for JSON Schema constraints on MLX and stream `arguments` deltas token-by-token.
4. **Hardened GGUF Subprocess Isolation & Optional mTLS**: Add opt-in process-isolated GGUF worker mode and client-certificate mTLS verification.
5. **Go SDK Interop Suite & libFuzzer Targets**: Add Go SDK test runner and continuous fuzz targets for parser boundaries.
