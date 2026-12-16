# llminfer Architecture

## Component Architecture

```mermaid
flowchart LR
    subgraph Interfaces
        CLI["CLI / Interactive REPL"]
        HTTP["HTTP / HTTPS REST & SSE Server"]
    end

    subgraph ProtocolAdapters["Protocol Adapters"]
        OAI["OpenAI Adapter<br/>Chat / Models / Completions / Embeddings"]
        RESP["OpenAI Responses Adapter<br/>Semantic Event Stream"]
        ANTH["Anthropic Adapter<br/>Messages / CountTokens"]
    end

    subgraph Core["Unified Inference Runtime (Protocol-Agnostic)"]
        RT["InferenceRuntime"]
        SCH["Bounded RequestScheduler"]
        CTX["ContextManager<br/>Checked Budget + Boundary Isolation"]
        TPL["ChatTemplateEngine"]
        TOOL["ToolCallParser + JSON->GBNF"]
        MDL["ModelManager + Shard Validator"]
        SEC["Security / Auth / RateLimiter / Redactor"]
    end

    subgraph Backends
        GGUF["GgufBackend (llama.cpp C API)"]
        MLX["MlxBackend (Pipe IPC Client)"]
        SW["llminfer-mlx-worker (Swift mlx-swift-lm)"]
    end

    CLI --> RT
    HTTP --> SEC --> OAI & RESP & ANTH --> RT
    RT --> SCH & CTX & TPL & TOOL & MDL
    RT --> GGUF
    RT --> MLX <-->|"Private Pipes [u32_be len][JSON]"| SW
```

## Native MLX Private Pipe IPC Sequence

```mermaid
sequenceDiagram
    participant Core as C++ InferenceRuntime
    participant Client as MlxBackend (PipeIpcClient)
    participant Worker as llminfer-mlx-worker (Swift)

    Note over Client,Worker: Worker starts lazily ONLY on first MLX operation
    Core->>Client: load_model(path)
    Client->>Worker: fork() + execv() with inherited stdin/stdout pipes
    Client->>Worker: [len][{"op":"hello","protocol_version":1}]
    Worker-->>Client: [len][{"op":"hello_ack","protocol_version":1,"worker_version":"..."}]
    Client->>Worker: [len][{"op":"load_model","path":"..."}]
    Worker-->>Client: [len][{"op":"load_ack","active_memory_bytes":...}]
    Core->>Client: generate_prompt(prompt, sampling, cancel)
    Client->>Worker: [len][{"op":"generate","request_id":N,...}]
    loop Streaming tokens
        Worker-->>Client: [len][{"op":"token","text":"..."}]
        Client-->>Core: StreamCallback(TextDelta)
    end
    opt Client cancels or disconnects
        Client->>Worker: [len][{"op":"cancel","request_id":N}]
        Worker-->>Client: [len][{"op":"cancelled","request_id":N}]
    end
    Worker-->>Client: [len][{"op":"done","prompt_tokens":...,"completion_tokens":...}]
    Core->>Client: shutdown()
    Client->>Worker: [len][{"op":"shutdown"}]
    Worker-->>Client: [len][{"op":"shutdown_ack"}] + clean exit
```

## Ownership & Threading Guarantees

- **`InferenceRuntime`**: Synchronizes backend loading/unloading and session execution via `state_mu_` plus bounded `RequestScheduler` (`max_parallel_requests = 1` default).
- **`InferenceSession`**: Single-request active ownership; `CancelToken` (`std::atomic<bool>`) is lock-free and safe to trigger from signal handlers (`SIGINT`) or HTTP disconnect callbacks on any thread.
- **SSE Backpressure**: `BoundedSseQueue` caps buffered SSE frames at 64 items per stream; a slow/disconnected HTTP client immediately cancels token generation via `CancelToken`.
- **RAII**: All native `llama_model`, `llama_context`, `llama_batch_ext`, `llama_sampler`, OpenSSL contexts, and POSIX file descriptors/worker PIDs are managed via RAII guards.
