# Changelog

## [0.1.0] - 2026-12-16

### Added
- Unified C++20 inference runtime (`llminfer_core`) with backend abstraction (`InferenceBackend` / `InferenceSession`).
- Native `llama.cpp` v1.1.1 GGUF backend supporting single and sharded GGUF validation, CPU/Accelerate/Metal/CUDA/Vulkan, Flash Attention, KV cache quantization, GBNF JSON Schema grammar constraints, embeddings, and cooperative cancellation.
- Native Swift MLX worker (`llminfer-mlx-worker`) built on `mlx-swift-lm` 3.33.0 & `mlx-swift` 0.33.1 communicating via private inherited POSIX pipes using length-prefixed JSON IPC v1, with lazy startup, tool-call preservation, streaming, cancellation, and orphan-free teardown.
- CLI (`llminfer`) with `version`, `doctor`, `devices`, `models list/inspect`, `run`, interactive multi-turn `chat` REPL, `benchmark`, and `serve`.
- Secure embedded HTTP/HTTPS (OpenSSL 3 TLS 1.2/1.3) REST server with OpenAI (`/v1/models`, `/v1/chat/completions`, distinct `/v1/responses`, `/v1/completions`, `/v1/embeddings`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), SSE streaming, authentication, rate limiting, and `/health/*`, `/metrics`.
- Comprehensive Catch2 unit/integration/TLS/MLX tests, official OpenAI & Anthropic Python SDK interoperability suite, GitHub Actions CI/CD, macOS packaging script, and CycloneDX 1.5 SBOM generator.
