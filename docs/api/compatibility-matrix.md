# API Compatibility Matrix

Every endpoint and parameter is classified honestly as **Supported**, **Partially Supported**, **Unsupported** (rejected with an explicit protocol-compatible error), or **Planned**.

## OpenAI-Compatible Endpoints

| Endpoint / Feature | Status | Notes |
|---|---|---|
| `GET /v1/models` | **Supported** | Returns active loaded model alias/ID without exposing local filesystem paths. |
| `GET /v1/models/{model}` | **Supported** | Returns model metadata or OpenAI 404 `not_found_error`. |
| `POST /v1/chat/completions` | **Supported** | Non-streaming and SSE streaming (`data: [DONE]`), `stream_options.include_usage`. |
| `chat/completions`: `messages` (`system`, `developer`, `user`, `assistant`, `tool`) | **Supported** | String content and `text` content parts. |
| `chat/completions`: `tools` (`type: "function"`) & `tool_choice` (`auto`/`none`/`required`/specific) | **Supported** | Verified with official OpenAI Python SDK. |
| `chat/completions`: `response_format` (`text`, `json_object`, `json_schema`) | **Supported (GGUF)** / **Unsupported (MLX)** | GGUF uses compiled GBNF grammar constraints; MLX returns explicit `unsupported_feature` for `json_schema`. |
| `chat/completions`: `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `stop`, `seed`, `frequency_penalty`, `presence_penalty` | **Supported** | Validated ranges; explicit 400 errors on invalid values. |
| `chat/completions`: `n > 1`, `logprobs`, `audio`, `web_search_options`, `store: true` | **Unsupported** | Explicitly rejected with OpenAI `invalid_request_error`. |
| `POST /v1/responses` | **Supported** | Distinct semantic adapter: `input` (string or item array), `instructions`, `tools`, `max_output_tokens`, `text.format`, semantic SSE (`response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.completed`). |
| `responses`: `previous_response_id`, `store: true`, `background: true`, hosted tools | **Unsupported** | Explicitly rejected with OpenAI `invalid_request_error`. |
| `POST /v1/completions` | **Supported** | Non-streaming raw prompt completions. |
| `POST /v1/embeddings` | **Supported (GGUF)** / **Unsupported (MLX)** | Requires `--embeddings` when loading an embedding-capable GGUF model. |
| Multimodal image/audio content parts | **Unsupported** | Explicitly rejected (text-only runtime). |

## Anthropic-Compatible Endpoints

| Endpoint / Feature | Status | Notes |
|---|---|---|
| `POST /v1/messages` | **Supported** | Non-streaming and protocol-correct Anthropic SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`; never `[DONE]`). |
| `POST /v1/messages/count_tokens` | **Supported** | Exact tokenization using the active model tokenizer. |
| `messages`: `system` (string or text blocks), `messages` (`user`/`assistant`), `text`, `tool_use`, `tool_result` | **Supported** | Verified with official Anthropic Python SDK. |
| `messages`: `tools` (custom) & `tool_choice` (`auto`/`any`/`none`/`tool`) | **Supported** | Verified with official Anthropic Python SDK (`stop_reason: "tool_use"`). |
| `messages`: `thinking` (`type: "enabled"`) | **Partially Supported** | Exposes genuine model-generated `<think>`/`<thought>` text when present; never fabricates cryptographic signatures. |
| `messages`: `anthropic-version` header & `x-api-key` auth | **Supported** | Constant-time key verification; Anthropic error JSON (`{"type":"error","error":{...}}`). |
| `messages`: built-in hosted tools (`computer_use`, `bash`, `text_editor`, `web_search`), image/PDF blocks | **Unsupported** | Explicitly rejected with Anthropic `invalid_request_error`. |

## Operational Endpoints

| Endpoint | Status | Auth |
|---|---|---|
| `GET /health/live` | **Supported** | Unauthenticated (returns `{"status":"live"}`). |
| `GET /health/ready` | **Supported** | Unauthenticated (200 ready with alias/backend, 503 if no model loaded; zero paths exposed). |
| `GET /metrics` | **Supported** | Disabled by default (`--metrics` / `server.metrics_enabled = true`); requires authentication when auth is enabled. |
