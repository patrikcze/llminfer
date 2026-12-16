# ADR-0001: Unified C++20 Core with Dual Native Backends (GGUF via llama.cpp, MLX via Swift Worker)

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

`llminfer` must deliver native, offline, cross-platform LLM inference without requiring Python, Node.js, Java, or Docker, while supporting both GGUF models (macOS/Windows/Linux, CPU/Metal/CUDA/Vulkan/HIP/SYCL) and native Apple Silicon MLX models.

## Decision

1. **Core Language:** C++20 for the runtime, CLI, model management, templates, tool parser, scheduler, security layer, and REST API server.
2. **GGUF Backend:** Directly link upstream `ggml-org/llama.cpp` (`v1.1.1`, commit `731c011799cf4944c5655e333ff055c5b6a29902`) using its modern public C API (`llama_model_load_from_file`, `llama_init_from_model`, `llama_batch_ext_*`, `llama_process`, `llama_memory_*`, `llama_sampler_*`, `gguf_init_from_file`). Subprocess invocation of `llama-cli`/`llama-server` is rejected.
3. **MLX Backend (Apple Silicon):** Implement a dedicated native Swift worker (`workers/mlx`) using upstream `ml-explore/mlx-swift-lm` (`3.33.0`, commit `ca661dc6885f8603e911746838b60d312439a368`) communicating with the C++ core over private inherited POSIX pipes using a versioned, bounded, length-prefixed JSON IPC protocol.
4. **Backend Abstraction:** Both backends implement `llminfer::InferenceBackend` and `llminfer::InferenceSession`, decoupling the core runtime, CLI, and HTTP adapters from engine-specific types.

## Consequences

- Zero Python or external service requirement for either GGUF or MLX inference.
- Upstream model architecture support is inherited directly from `llama.cpp` and `mlx-swift-lm`.
- Process isolation contains MLX worker crashes and Metal memory lifecycle cleanly without leaving a local TCP socket open.
- Non-Apple platforms compile cleanly without Swift or MLX dependencies (`LLMINFER_ENABLE_MLX=OFF`).
