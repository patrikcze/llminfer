# API Compatibility Matrix

Every endpoint and parameter is classified honestly as **Supported**, **Partially Supported**, **Unsupported** (rejected with an explicit protocol-compatible error), or **Planned**.

## OpenAI-Compatible Endpoints

| Endpoint / Feature | Status | Notes |
|---|---|---|
| `GET /v1/models` | **Supported** | Returns active loaded model alias/ID without exposing local filesystem paths. |
| `GET /v1/models/{model}` | **Supported** | Returns model metadata or OpenAI 404 `not_found_error`. |
| `POST /v1/chat/completions` | **Supported** | Non-streaming and SSE streaming (`data: [DONE]`), `stream_options.include_usage`. |
| `chat/completions`: `messages` (`system`, `developer`, `user`, `assistant`, `tool`) | **Supported** | String content, `text` parts, and `image_url` (base64 data URI) parts when a vision model is loaded. |
| `chat/completions`: `tools` (`type: "function"`) & `tool_choice` (`auto`/`none`/`required`/specific) | **Supported** | Verified with official OpenAI Python SDK. Specific `tool_choice` validates against declared tools; streaming SSE emits `delta.tool_calls` without duplication. |
| `chat/completions`: `response_format` (`text`, `json_object`, `json_schema`) | **Supported (GGUF & MLX)** | GGUF compiles schemas to GBNF grammar constraints (`ToolCallParser::json_schema_to_gbnf`); MLX enforces schemas natively via `MLXGuidedGeneration` (`GrammarConstraint` / `GuidedGenerationLoop`). Raw `gbnf_grammar` remains GGUF-only. Invalid schemas are rejected with `400 invalid_request_error`. |
| `chat/completions`: `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `stop`, `seed`, `frequency_penalty`, `presence_penalty` | **Supported** | Validated ranges; explicit 400 errors on invalid values. |
| `chat/completions`: `n > 1`, `logprobs`, `audio`, `web_search_options`, `store: true` | **Unsupported** | Explicitly rejected with OpenAI `invalid_request_error`. |
| `POST /v1/responses` | **Supported** | Distinct semantic adapter: `input` (string or non-empty item array; empty `input: []` without `instructions` returns 400 `invalid_request_error`), `function_call_output.output` (string or text-part array), `instructions`, `tools`, `max_output_tokens`, `text.format` (`text`, `json_object`, `json_schema` on GGUF & MLX), semantic SSE (`response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.completed`). |
| `responses`: `previous_response_id`, `store: true`, `background: true`, hosted tools | **Unsupported** | Explicitly rejected with OpenAI `invalid_request_error`. |
| `POST /v1/completions` | **Supported** | Non-streaming and SSE streaming (`object: "text_completion"`, `choices: [{text, index: 0, logprobs: null, finish_reason}]`, `stream_options.include_usage`, ending with `data: [DONE]`). Supports `seed`, `top_k`, `frequency_penalty`, `presence_penalty`; rejects `echo: true`, `n > 1`, and `logprobs` with 400 `invalid_request_error`. |
| `POST /v1/embeddings` | **Supported (GGUF)** / **Unsupported (MLX)** | Requires `--embeddings` when loading an embedding-capable GGUF model. |
| Multimodal image content parts (`image_url`, `input_image`, Anthropic `image`, Ollama `images`) | **Supported (GGUF `libmtmd`)** / **Compiled (MLX `MLXVLM`)** | Supported on vision-enabled GGUF models (`--mmproj`); explicitly rejected with `UnsupportedFeature` on text-only models. Audio/video remain unsupported. |

## Anthropic-Compatible Endpoints

| Endpoint / Feature | Status | Notes |
|---|---|---|
| `POST /v1/messages` | **Supported** | Non-streaming and protocol-correct Anthropic SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`; never `[DONE]`) with strict `thinking` -> `text` -> `tool_use` block ordering. |
| `POST /v1/messages/count_tokens` | **Supported** | Exact tokenization using the active model tokenizer. |
| `messages`: `system` (string or text blocks), `messages` (`user`/`assistant`), `text`, `thinking`, `tool_use`, `tool_result` (`is_error`) | **Supported** | Verified with official Anthropic Python SDK. `tool_result.is_error` is preserved in rendered templates. |
| `messages`: `tools` (custom) & `tool_choice` (`auto`/`any`/`none`/`tool`) | **Supported** | Verified with official Anthropic Python SDK (`stop_reason: "tool_use"`). Specific `tool_choice` validates against declared tools; streaming `tool_use` blocks use `input_json_delta` without duplication. |
| `messages`: `thinking` (`type: "enabled"` / `"disabled"`) | **Partially Supported** | Exposes genuine model-generated `<think>`/`<thought>` reasoning in both non-streaming (`{"type":"thinking","thinking":...}`) and SSE (`thinking_delta`); never fabricates cryptographic signatures. Invalid `thinking` payloads are rejected with 400 `invalid_request_error`. |
| `messages`: `anthropic-version` header & `x-api-key` auth | **Supported** | Constant-time key verification; Anthropic error JSON (`{"type":"error","error":{...}}`). |
| `messages`: built-in hosted tools (`computer_use`, `bash`, `text_editor`, `web_search`), PDF/audio blocks | **Unsupported** | Explicitly rejected with Anthropic `invalid_request_error`. Base64 `image` blocks are supported when a vision model is loaded. |

## Ollama-Compatible Endpoints

| Endpoint / Feature | Status | Notes |
|---|---|---|
| `POST /api/chat` & `POST /api/generate` | **Supported** | Native `application/x-ndjson` streaming (`stream: true` default) and non-streaming, nanosecond durations, `options`, `format` (`json`/JSON Schema), `images`, `tools`, `think`, and `keep_alive` (ignored on authenticated servers to protect shared models. On unauthenticated loopback servers `0` = immediate unload on lease release; positive durations clamped to admin idle ceiling; malformed durations return HTTP 400). |
| `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show` | **Supported** | Lists registered and resident models without exposing filesystem paths. |
| `POST /api/embed`, `POST /api/embeddings` | **Supported (GGUF)** | Routes to registered or active embedding-capable GGUF model. |
| `POST /api/pull`, `POST /api/create`, `DELETE /api/delete`, `POST /api/copy`, `POST /api/push` | **Unsupported (Rejected 403)** | Intentionally disabled over HTTP for security; use explicit `llminfer models pull` / `verify` CLI. |

## Prefix Cache Isolation & Opt-In Session Header

- **Default (`[server].enable_prefix_cache = false`):** Every HTTP inference request uses `PrefixCachePolicy::Off` and a unique per-request nonce boundary. KV prefix state is never reused across HTTP requests by default.
- **Explicit Opt-In (`[server].enable_prefix_cache = true` + `X-LLMinfer-Cache-Session`):** When server prefix caching is explicitly enabled and the request supplies a valid `X-LLMinfer-Cache-Session` header (`1..128` ASCII `[A-Za-z0-9_.-]` characters), the server enables `PrefixCachePolicy::SessionScoped` with a SHA-256 boundary keyed by protocol prefix + client IP + API key hash + session ID, preventing cross-principal cache reuse. Requests missing the header or sending an invalid value fall back to `PrefixCachePolicy::Off` with a per-request nonce boundary.

## Operational Endpoints

| Endpoint | Status | Auth |
|---|---|---|
| `GET /health/live` | **Supported** | Unauthenticated (returns `{"status":"live"}`). |
| `GET /health/ready` | **Supported** | Unauthenticated and rate limited. Returns only status with HTTP 200 when ready or 503 when no model is loaded. |
| `GET /metrics` | **Supported** | Disabled by default (`--metrics` / `server.metrics_enabled = true`); requires authentication when auth is enabled. |
