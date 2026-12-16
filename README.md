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

## Implemented Capabilities

- **Dual Native Backends**:
  - **GGUF (`llama.cpp` v1.1.1)**: Single-file and sharded GGUF validation (`-00001-of-NNNNN.gguf`), FP32/FP16/BF16/K-quant/I-quant weights, Apple Metal, CPU/Accelerate, CUDA, Vulkan, multi-GPU tensor splitting, mmap/mlock, Flash Attention, quantized KV caches (`f16`, `bf16`, `q8_0`, `q4_0`, etc.), GBNF grammar-constrained JSON Schema output, embeddings.
  - **Native MLX (`mlx-swift-lm` 3.33.0, Apple Silicon)**: Native Swift worker (`llminfer-mlx-worker`) communicating over private inherited pipes with lazy startup, cooperative cancellation, crash detection, and zero Python requirement.
- **Unified CLI & Interactive REPL**:
  - `llminfer version`, `doctor`, `devices`, `models list`, `models inspect`, `run`, `chat`, `benchmark`, `serve`.
  - Plain text, `--json`, and `--jsonl` streaming output; stdin and `--prompt-file`; ANSI terminal output sanitization; Ctrl+C cancellation without session corruption; `/help`, `/exit`, `/clear`, `/reset`, `/system`, `/status`, `/context`, `/stats`, `/save`, `/load`.
- **Secure REST API Server (`llminfer serve`)**:
  - Default bind `127.0.0.1:8080`, fail-closed non-loopback & cleartext checks, OpenSSL TLS 1.2/1.3, constant-time Bearer / `x-api-key` authentication, bounded payloads/headers/queues, per-client rate limiting, CORS disabled by default, redacted structured logging.
  - **OpenAI-compatible**: `GET /v1/models`, `GET /v1/models/{model}`, `POST /v1/chat/completions` (SSE + non-streaming + tools + JSON Schema), distinct `POST /v1/responses` (semantic SSE + non-streaming), `POST /v1/completions`, `POST /v1/embeddings`.
  - **Anthropic-compatible**: `POST /v1/messages` (protocol-correct Anthropic SSE + non-streaming + `tool_use`/`tool_result`), `POST /v1/messages/count_tokens`.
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
