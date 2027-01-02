# llminfer

**Native Cross-Platform Local LLM Inference Runtime**

`llminfer` is a lightweight, offline-first, native C++20 LLM inference runtime with an optional native Swift MLX worker for Apple Silicon. It provides both a terminal CLI / interactive chat REPL and a secure OpenAI- & Anthropic-compatible REST/SSE server sharing a single underlying inference runtime—with **no mandatory Python, Node.js, Java, or Docker runtime**.

## Architecture

```mermaid
flowchart TD
    CLI["CLI & Interactive Chat REPL<br/>(src/cli/main.cpp)"]
    API["Secure HTTP/HTTPS REST & SSE Server<br/>(OpenAI + Responses + Anthropic)"]
    RT["Unified InferenceRuntime<br/>(src/runtime/runtime.cpp)"]
    MM["ModelManager & Shard Validator"]
    CM["ContextManager & Cache Isolation"]
    TP["ChatTemplateEngine & ToolCallParser / GBNF"]
    SC["Bounded RequestScheduler"]
    GGUF["GGUF Backend<br/>(llama.cpp v1.1.1 Native C API)"]
    MLX["MLX Backend<br/>(Private Pipe IPC Client)"]
    WORKER["llminfer-mlx-worker<br/>(Swift + mlx-swift-lm 3.33.0)"]
    HW["CPU / Metal / CUDA / Vulkan / HIP / SYCL"]
    AS["Apple Silicon Unified Memory / Metal"]

    CLI --> RT
    API --> RT
    RT --> MM
    RT --> CM
    RT --> TP
    RT --> SC
    RT --> GGUF
    RT --> MLX
    GGUF --> HW
    MLX <-->|"Length-Prefixed JSON over Inherited Pipes"| WORKER
    WORKER --> AS
```

## Feature Status & Evidence Matrix

| Category | Feature | Status |
|---|---|---|
| **Verified** | Transport-independent C++20 `llminfer_core` (zero HTTP/OpenSSL dependency when `LLMINFER_BUILD_SERVER=OFF`) | **VERIFIED** |
| **Verified** | Native GGUF inference (`llama.cpp` v1.1.1) on Apple M5 Metal & CPU/Accelerate (small dense, Gemma 4 26B-A4B MoE, 2-shard Qwen4-35B-A3B up to 32K ctx) | **VERIFIED** |
| **Verified** | Native Swift MLX inference (`mlx-swift-lm` 3.33.0, zero Python) on Apple M5 (`Qwen3-4B-Instruct-2507-4bit` up to 16K ctx) | **VERIFIED** |
| **Verified** | Non-blocking operational status, backend-clamped concurrency, unified monotonic deadlines, cooperative cancel-recovery (GGUF & MLX), SHA-256 tenant KV cache isolation | **VERIFIED** |
| **Verified** | Golden chat templates (Qwen/ChatML, Llama 3, Gemma, Mistral, GPT-OSS) & multi-format tool-call parsing (XML, Mistral `[TOOL_CALLS]`, Gemma `<\|call:...>`, JSON) + Gemma 4 `<\|channel>thought` separation | **VERIFIED** |
| **Verified** | OpenAI (`models`, `chat/completions`, distinct `responses`, `completions`) & Anthropic (`messages`, `count_tokens`) REST/SSE over OpenSSL TLS 1.2/1.3 — verified with official **OpenAI & Anthropic Python SDKs**, **OpenAI & Anthropic Go SDKs**, and `curl` | **VERIFIED** |
| **Verified** | Statistical Benchmark v2 (`min`/`max`/`mean`/`median`/`stddev`/`p95`, `--cached-prefix`) & standalone macOS package execution outside build directory | **VERIFIED** |
| **Verified** | **Multi-model serving & LRU eviction** (`[[models]]` TOML registry, RAII `ModelLease`, single-flight lazy loading, memory-aware idle eviction) | **VERIFIED** |
| **Verified** | **Native GGUF Vision (`libmtmd`) & Media Security** (`--mmproj`, `--image`, OpenAI `image_url`/`input_image`, Anthropic `image`, decompression-bomb & SSRF guards — live verified on Gemma 4 26B GGUF + mmproj on Apple M5 Metal) | **VERIFIED** |
| **Verified** | **True GGUF Continuous Batching** (`--parallel` / `n_seq_max > 1` up to 16 concurrent sequences, unified batched `llama_process`, greedy parity & isolated cancellation) | **VERIFIED** |
| **Verified** | **Native GGUF Speculative Decoding** (`--draft-model`, `--draft-max-tokens`, target-authoritative verification, exact KV rollback & adaptive disable) | **VERIFIED** |
| **Verified** | **Explicit Verified Model Acquisition** (`llminfer models pull` & `llminfer models verify`: immutable HF revision resolution, streaming SHA-256, redirect credential stripping, `--strict` mode, atomic publish) | **VERIFIED** |
| **Verified** | **Ollama-Compatible REST API** (`/api/chat`, `/api/generate` NDJSON streaming, `/api/tags`, `/api/ps`, `/api/version`, `/api/show`, `/api/embed` under full auth/TLS security middleware; remote mutation endpoints rejected with 403) | **VERIFIED** |
| **Compiled (Weights Pending)** | Native MLX Vision (`MLXVLM` linked and wired in `llminfer-mlx-worker`) | **COMPILED (NO LOCAL MLX VLM WEIGHTS)** |
| **Available (CI Compiled)** | Windows x86_64 CPU, Linux x86_64 CPU + ASan/UBSan, Linux ARM64 CPU binaries & unit suites | **CI VERIFIED** |
| **Available (Hardware Pending)** | NVIDIA CUDA (Windows/Linux), Vulkan (Windows/Linux), Multi-GPU `--tensor-split`, PowerShell `Invoke-RestMethod` live execution | **IMPLEMENTED (GPU HW UNVERIFIED)** |
| **Experimental** | Native versioned C ABI (`include/llminfer/c_api.h`, `libllminfer.dylib`/`.so`/`.dll`) + pure C11 test & Go/CGO embedding example (`examples/go-cgo/`) | **EXPERIMENTAL (VERIFIED)** |
| **Unsupported** | Audio/video inputs, hosted provider tools (`web_search`, `computer_use`, `store=true`, `previous_response_id`), built-in agent/MCP/shell tool execution | **UNSUPPORTED (EXPLICITLY REJECTED)** |

## Implemented Capabilities

- **Dual Native Backends**:
  - **GGUF (`llama.cpp` v1.1.1)**: Single-file and sharded GGUF validation (`-00001-of-NNNNN.gguf`), FP32/FP16/BF16/K-quant/I-quant weights, Apple Metal, CPU/Accelerate, CUDA, Vulkan, multi-GPU tensor splitting, mmap/mlock, Flash Attention, quantized KV caches (`f16`, `bf16`, `q8_0`, `q4_0`, etc.), GBNF grammar-constrained JSON Schema output, embeddings.
  - **Native MLX (`mlx-swift-lm` 3.33.0, Apple Silicon)**: Native Swift worker (`llminfer-mlx-worker`) communicating over private inherited pipes with lazy startup, cooperative cancellation, crash detection, and zero Python requirement.
- **Unified CLI & Interactive REPL**:
  - `llminfer version`, `doctor`, `devices`, `models list`, `models inspect`, `models pull`, `models verify`, `run`, `chat`, `benchmark`, `serve`.
  - Plain text, `--json`, and `--jsonl` streaming output; stdin and `--prompt-file`; ANSI terminal output sanitization; Ctrl+C cancellation without session corruption; `/help`, `/exit`, `/clear`, `/reset`, `/system`, `/status`, `/context`, `/stats`, `/save`, `/load`.
- **Secure REST API Server (`llminfer serve`)**:
  - Default bind `127.0.0.1:8080`, fail-closed non-loopback & cleartext checks, OpenSSL TLS 1.2/1.3, constant-time Bearer / `x-api-key` authentication, bounded payloads/headers/queues, per-client rate limiting, CORS disabled by default, redacted structured logging.
  - **OpenAI-compatible**: `GET /v1/models`, `GET /v1/models/{model}`, `POST /v1/chat/completions` (SSE + non-streaming + tools + JSON Schema), distinct `POST /v1/responses` (semantic SSE + non-streaming), `POST /v1/completions`, `POST /v1/embeddings`.
  - **Anthropic-compatible**: `POST /v1/messages` (protocol-correct Anthropic SSE + non-streaming + `tool_use`/`tool_result` + base64 `image`), `POST /v1/messages/count_tokens`.
  - **Ollama-compatible**: `POST /api/chat` & `POST /api/generate` (`application/x-ndjson` streaming + non-streaming + `keep_alive` on unauthenticated loopback only), `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, `POST /api/embed`.
  - **Operational**: `GET /health/live`, `GET /health/ready`, optional auth-protected `GET /metrics` (Prometheus format).

## Building from Source

### Prerequisites

- CMake >= 3.25, Ninja, C++20 compiler (Apple Clang / GCC / MSVC), OpenSSL >= 3.0
- macOS MLX worker additionally requires Xcode / Swift 6 toolchain on Apple Silicon (macOS 14+).

### macOS ARM64 (Metal + Native MLX)

```bash
cmake --preset macos-arm64-mlx-release
cmake --build --preset macos-arm64-mlx-release -j

# Build native Swift MLX worker + Metal shaders
cd workers/mlx
xcodebuild -scheme llminfer-mlx-worker -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode build
cp -R .build/xcode/Build/Products/Release/llminfer-mlx-worker .build/xcode/Build/Products/Release/*.bundle ../../build/macos-arm64-mlx-release/
cd ../..

# Run automated tests
ctest --preset macos-arm64-mlx-release --output-on-failure
```

### Linux x64 / Windows x64 (GGUF without MLX)

```bash
# Linux CPU / CUDA / Vulkan:
cmake --preset linux-x64-cpu-release   # or linux-x64-cuda-release / linux-x64-vulkan-release
cmake --build --preset linux-x64-cpu-release -j
ctest --preset linux-x64-cpu-release --output-on-failure

# Windows CPU / CUDA / Vulkan:
cmake --preset windows-x64-cpu-release # or windows-x64-cuda-release / windows-x64-vulkan-release
cmake --build --preset windows-x64-cpu-release -j
ctest --preset windows-x64-cpu-release --output-on-failure
```

### Core-Only & Experimental C ABI Build (Zero HTTP Server / Zero OpenSSL)

```bash
cmake --preset macos-arm64-core-only-release   # or linux-x64-core-only-release
cmake --build --preset macos-arm64-core-only-release -j
ctest --preset macos-arm64-core-only-release --output-on-failure
```

See [docs/integration/native-c-abi.md](docs/integration/native-c-abi.md) and [examples/go-cgo/](examples/go-cgo/) for embedding `libllminfer` in C or Go via CGO without launching an HTTP server.

## Quick Start

```bash
# Inspect system hardware and available backends
llminfer doctor
llminfer devices

# List and inspect local models (aliases, search dirs, offline Hugging Face cache)
llminfer models list
llminfer models inspect /path/to/model.gguf

# One-shot inference (GGUF or MLX)
llminfer run --model /path/to/model.gguf --prompt "Explain TCP/IP concisely."
llminfer run --model /path/to/mlx-model --backend mlx --prompt "Explain MLX vs GGUF."

# Interactive multi-turn chat
llminfer chat --model /path/to/model.gguf --ctx-size 8192

# Benchmark prompt processing and token generation speed
llminfer benchmark --model /path/to/model.gguf --prompt-len 128 --gen-len 64

# Start secure HTTPS API server
export LLMINFER_API_KEY="replace-with-a-long-random-secret-key"
llminfer serve --model /path/to/model.gguf --host 127.0.0.1 --port 8443 \
  --tls-cert /path/to/fullchain.pem --tls-key /path/to/privkey.pem
```

## Verifying model downloads

Use `models pull hf://org/repo@COMMIT --file NAME --strict --sha256 HEX` with an independently obtained digest for a single file. To explicitly accept the Hub as the source of checksums, use `--strict --trust-upstream-lfs`. Every selected file then needs an LFS SHA-256. The CLI sends `HF_TOKEN` only for Hub pulls. The default total download limit is 100 GiB. Set `--max-download-bytes` to adjust it.

`models verify DIR` checks local consistency, including unlisted model weights and configuration files. If a pull conflicts with an existing installation, use a different `--dir`. Keep the original pins separately because anyone able to replace both the files and their manifest can change the recorded digests.

## Explicit Limitations

- **Single active inference slot by default (`max_parallel_requests = 1`)**: Parallel continuous batching is intentionally deferred until per-backend multi-sequence isolation is proven race-free.
- **Text-only runtime**: Multimodal image/audio input blocks return explicit `unsupported_feature` errors rather than being silently ignored.
- **Offline local inference only**: Hosted provider tools (`web_search`, `file_search`, `code_interpreter`, `computer_use`) and stateful server-side `store=true` / `previous_response_id` are explicitly rejected.
- **MLX backend limitations**: Available only on Apple Silicon macOS; GBNF grammar constraints, KV quantization flags, and embeddings are currently supported on GGUF only and return structured `unsupported_feature` errors on MLX.
- **Platform verification scope**: Verified live on Apple Silicon macOS (M5 Metal + MLX + CPU). Linux/Windows presets and CI workflows are authored and ready for runner execution; non-macOS GPU runtime execution is tracked in `FINAL_ENGINEERING_REPORT.md`.

## Documentation

- [Architecture & Sequence Diagrams](docs/architecture/architecture.md)
- [Architecture Decision Records (ADRs)](docs/architecture/)
- [OpenAI & Anthropic API Compatibility Matrix](docs/api/compatibility-matrix.md)
- [Security Policy](SECURITY.md) & [Threat Model](docs/security/threat-model.md)
- [Final Engineering Report](FINAL_ENGINEERING_REPORT.md)
- [Third-Party Notices](THIRD_PARTY_NOTICES.md)
