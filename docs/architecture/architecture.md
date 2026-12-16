# LLMinfer Architecture (Phase II)

## 1. Transport-Independent Target Dependency Graph

`llminfer_core` has **zero** dependency on HTTP, HTTPS, `cpp-httplib`, OpenSSL, OpenAI, or Anthropic protocol adapters. Both the CLI and the optional embedded REST server consume `llminfer_core` directly.

```mermaid
flowchart TD
    CLI["llminfer (CLI / REPL Executable)"] --> CORE["llminfer_core (Transport-Independent Static Lib)"]
    CLI -. "Optional: LLMINFER_BUILD_SERVER=ON" .-> SRV["llminfer_server (HTTP/HTTPS/TLS/SSE)"]
    SRV --> API["llminfer_api (OpenAI / Responses / Anthropic Adapters)"]
    API --> CORE
    CAPI["llminfer_c (Experimental C ABI: libllminfer)"] --> CORE
    GOCGO["External App (e.g. Go / CGO / C)"] --> CAPI
    CORE --> GGUF["GGUF Backend (Direct llama.cpp v1.1.1 C API)"]
    CORE --> MLX["MLX Backend (POSIX Pipe IPC v1)"]
    MLX --> WORKER["llminfer-mlx-worker (Native Swift mlx-swift-lm 3.33.0)"]
```

## 2. Concurrency & Lock Hierarchy

To prevent read-only operational probes (`/health/ready`, `status()`, `/metrics`) from blocking on long-running generation and to guarantee zero use-after-free during `unload_model()` / `shutdown()`, locks follow a strict total order:

1. `lifecycle_mu_` — serializes `initialize()`, `load_model()`, `unload_model()`, and `shutdown()`.
2. `meta_mu_` (`std::shared_mutex`) — guards atomic swap/snapshot of `std::shared_ptr<LoadedModelState>` (nanosecond critical section).
3. `LoadedModelState::session_exec_mu` — serializes execution against a single `InferenceSession` without blocking `status()` / `is_ready()` / `prometheus_metrics()`.

`RequestScheduler` clamps effective execution concurrency to `min(configured_max_parallel, active_backend.max_parallel_sessions)` so `active_requests` always reflects real backend execution rather than threads parked on a mutex.

## 3. End-to-End Request Lifecycle & Unified Monotonic Deadline

```mermaid
sequenceDiagram
    participant Client
    participant Server as ApiServer / CLI
    participant Sched as RequestScheduler
    participant RT as InferenceRuntime
    participant Backend as GGUF / MLX Session

    Client->>Server: Request (optional timeout_ms)
    Server->>RT: generate(req with unified monotonic deadline)
    RT->>Sched: execute(req_id, cancel, deadline)
    Note over Sched: Instant CancelToken wakeup if cancelled while queued<br/>QueueTimeout if deadline expires in queue
    Sched->>RT: Slot acquired (queue_wait_ms, unified_deadline)
    RT->>RT: Snapshot shared_ptr<LoadedModelState>, lock session_exec_mu
    RT->>RT: ContextManager overflow check & ChatTemplateEngine render
    RT->>Backend: generate_prompt(..., unified_deadline)
    loop Token Generation
        Backend-->>RT: TextDelta / ReasoningDelta
        RT-->>Server: Canonical GenerationEvent
        Server-->>Client: SSE chunk / Terminal output
    end
    RT-->>Server: ToolCallStart -> ToolCallDelta -> ToolCallComplete -> Completed
```

## 4. Cooperative Cancellation Sequence

```mermaid
sequenceDiagram
    participant Trigger as Ctrl+C / Client Disconnect / Deadline
    participant Token as CancelToken
    participant Sched as RequestScheduler
    participant Backend as GGUF / MLX Backend

    Trigger->>Token: cancel(client_disconnected)
    Token->>Sched: Listener wakes cv_.notify_all() immediately
    Token->>Backend: GGUF llama_set_abort_callback() / MLX IPC {"op":"cancel"}
    Backend->>Backend: Abort decode loop & reset KV/batch state
    Backend-->>Trigger: ErrorCode::Cancelled / ClientDisconnected / InferenceTimeout
    Note over Backend: Session remains clean and ready for subsequent requests
```

## 5. Cache Isolation Policy

KV cache prefix reuse in the GGUF backend requires an exact match on:
- `model_id`
- `tokenizer_id` (vocab size)
- `effective_template` (resolved template ID / override)
- `boundary_id` (SHA-256 keyed authenticated client/session boundary; empty boundary disables reuse)
- `context_size`
- `kv_cache_config` (`kv_cache_type_k / kv_cache_type_v`)
- `session_id`

Cross-client cache sharing is disabled by default. Context shifting, cancellation, and timeouts invalidate cached prefix state cleanly so stale positions are never reused.
