# ADR-0002: Embedded HTTP/HTTPS Server and Protocol Adapter Separation

- **Status:** Accepted
- **Date:** 2026-12-16

## Context

`llminfer` must expose OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`) and Anthropic-compatible (`/v1/messages`, `/v1/messages/count_tokens`) REST/SSE endpoints plus health and optional metrics endpoints, with TLS 1.2/1.3, authentication, rate limiting, and bounded request handling.

## Decision

1. Use `yhirose/cpp-httplib` (`v0.71.0`) compiled with OpenSSL 3 (`CPPHTTPLIB_OPENSSL_SUPPORT`) for HTTP/HTTPS transport and chunked SSE streaming.
2. Strictly enforce TLS >= 1.2 (preferring TLS 1.3 via OpenSSL `SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION)` and disabling deprecated ciphers).
3. Enforce fail-closed startup checks: default bind is `127.0.0.1:8080`; non-loopback bind requires authentication and either TLS or explicit `allow_cleartext_behind_trusted_proxy = true` with trusted proxy CIDRs/IPs.
4. Keep protocol adapters (`src/api/openai/*` and `src/api/anthropic/*`) strictly separated from `llminfer::InferenceRuntime` via canonical internal request/event/response types (`include/llminfer/types.hpp`).
5. Implement `POST /v1/responses` as a distinct semantic protocol adapter rather than aliasing `/v1/chat/completions`.

## Consequences

- CLI and REST server share one runtime with identical tokenization, templates, tool parsing, context enforcement, and metrics.
- Anthropic SSE events (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`) and OpenAI Responses SSE events (`response.created`, `response.output_text.delta`, `response.completed`, etc.) remain strictly protocol-compliant.
