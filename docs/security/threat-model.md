# Security Model & Threat Model

## Assets Protected

1. **API Keys & Authentication Credentials**: Stored in owner-only files (`0600`) or environment variables; compared as fixed-size SHA-256 digests; registered with the log redactor so they are never written to stderr/logs.
2. **Host Filesystem & Execution Environment**: Protected against API-driven path traversal (API model identifiers always exclude filesystem paths), arbitrary code execution (zero Python/pickle/remote-code loaders; zero built-in shell/FS tool execution).
3. **User Prompts & Conversation Isolation**: Prompt logging disabled by default (`runtime.log_prompts = false`); KV cache prefix reuse strictly scoped by `(model_id, tokenizer_id, chat_template, boundary_id, context_size)` so Client A can never reuse Client B's cached context.
4. **System Availability (Memory / CPU / Sockets)**: Enforced via `max_request_bytes`, `max_header_bytes`, `request_timeout_seconds`, `idle_timeout_seconds`, `RateLimiter`, `RequestScheduler` bounded queue, `BoundedSseQueue` (64 frames), and checked integer arithmetic.

## Threat Matrix

| Threat | Mitigation Implemented | Residual Risk / TCB Note |
|---|---|---|
| Unauthenticated network exposure | Default `127.0.0.1:8080`; startup fails if non-loopback lacks auth or TLS | Remote cleartext listeners accept only direct peers listed in `trusted_proxies`. Restrict access to this port at the firewall as well. |
| Credential leakage in logs / process list | No `--api-key` CLI flag; redaction of registered keys, `Bearer`, `x-api-key`, `sk-*` | Operators must protect key file permissions (`0600`). |
| Timing side-channel on API key check | Compare all digests with `CRYPTO_memcmp` in TLS builds and a fixed-length comparison otherwise | Standard network jitter remains outside application control. |
| Malicious/corrupted GGUF or sharded model | Magic header check, bounded metadata read, full shard completeness & `split.count` validation | Native GGUF/safetensors parsers and GPU drivers remain in the TCB. |
| Arbitrary local file probing via API `model` field | Rejects `/` `\` `..` paths unless matching loaded model ID | Local CLI explicitly permits local paths as intended. |
| Terminal escape-sequence injection from untrusted model output | `sanitize_for_terminal()` strips ANSI CSI/OSC/DCS/C0/C1 sequences | Plain JSON output preserves raw UTF-8 strings for programmatic callers. |
| MLX worker crash / hang / orphan process | Private inherited pipes (no TCP port), 32 MiB frame cap, startup & poll timeouts, `SIGTERM`->`SIGKILL` cleanup | Process isolation is fault containment, **not** an OS security sandbox. |
| Cross-client KV cache leakage | `CacheCompatibilityKey` includes authenticated client boundary; mismatched keys clear KV cache | None within single-slot session boundary. |

## HTTPS Deployment Checklist

1. Obtain or generate a PEM certificate chain (`fullchain.pem`) and private key (`privkey.pem`, `chmod 0600`).
2. Create an API key file (`openssl rand -hex 32 > /etc/llminfer/api.key && chmod 0600 /etc/llminfer/api.key`).
3. Configure `[tls]` (`enabled = true`, `min_version = "1.2"` or `"1.3"`) and `[security]` (`authentication = "required"`).
4. Start `llminfer serve --config /etc/llminfer/server-tls.toml`.
5. Future enterprise roadmap: Optional mTLS client-certificate verification (`ca_chain_file` with `SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT`) and optional subprocess isolation for GGUF loading.
