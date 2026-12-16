# ADR-0003: Private Pipe IPC Protocol for Native MLX Worker

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

The native MLX inference backend runs in Swift (`mlx-swift-lm`) while the core runtime is C++20. We need a secure, fast, zero-port, cross-process IPC channel with strict lifecycle guarantees and lazy initialization.

## Decision

1. Spawn `llminfer-mlx-worker` lazily only on first MLX request (or explicit `doctor --probe-mlx`).
2. Communicate via two private inherited anonymous pipes (parent-to-child stdin / dedicated fd, child-to-parent stdout / dedicated fd), keeping worker diagnostic logs strictly on stderr so stdout/data pipe is never corrupted.
3. Frame every message as `[uint32_be length][UTF-8 JSON payload]` with a strict hard maximum frame size (`16 MiB` default, `1 MiB` for control messages).
4. Negotiate protocol version (`protocol_version = 1`) and capabilities via `hello` / `hello_ack` within a bounded startup timeout before accepting inference requests.
5. Correlate all requests via monotonic `request_id`, support cooperative `cancel` frames, detect unexpected EOF/SIGPIPE/exit, send graceful `shutdown` on teardown, and issue `SIGTERM` -> `SIGKILL` after deadline so no orphan worker processes survive.

## Consequences

- No local TCP/UDP ports opened; immune to local port-stealing or unauthorized local HTTP clients.
- Note (Security Model): Process isolation improves fault containment and memory reclamation, but is NOT claimed to be a full OS sandbox against malicious model weights or Metal driver bugs.
