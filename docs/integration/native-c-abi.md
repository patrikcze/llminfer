# Native C ABI & Go/CGO Integration Guide (Experimental v0.1)

> **Status: EXPERIMENTAL** — While `LLMINFER_C_ABI_VERSION_MAJOR == 0`, ABI compatibility across minor updates is not permanently guaranteed. Always check `llminfer_abi_version()` and initialize option structs via `llminfer_*_options_default()`.

## 1. Purpose & Separation of Concerns

`libllminfer` (`include/llminfer/c_api.h`) allows host applications — including Go applications such as [LLMTUI](https://github.com/patrikcze/llmtui) — to embed LLMinfer's transport-independent `llminfer_core` directly **without launching a local HTTP server**.

| Responsibility | Host Application (e.g. LLMTUI) | LLMinfer (`libllminfer` / REST) |
|---|---|---|
| Agent loop, planning, memory orchestration | Owned by host | Not implemented |
| Tool execution, MCP servers, shell/FS access | Owned by host | Explicitly excluded |
| Model loading, tokenization, templates, KV cache, GPU inference, streaming, tool-call parsing | Delegates to LLMinfer | Owned by LLMinfer |

Two supported integration paths exist:
1. **HTTP/HTTPS REST Interface** (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages) — recommended for process isolation and standard SDK interoperability.
2. **Experimental Native C ABI via CGO** — lowest overhead, zero HTTP server, direct in-process GGUF execution (native MLX execution still launches the isolated `llminfer-mlx-worker` subprocess lazily when an MLX model is loaded).

## 2. Building `libllminfer` (Core-Only, Zero HTTP/OpenSSL)

```bash
cmake --preset macos-arm64-core-only-release
cmake --build --preset macos-arm64-core-only-release -j
```

Produces:
- macOS: `build/macos-arm64-core-only-release/libllminfer.0.1.0.dylib` (and `libllminfer_static.a`)
- Linux (`linux-x64-core-only-release`): `libllminfer.so.0.1.0` (and `libllminfer_static.a`)
- Windows (`-DLLMINFER_BUILD_C_API=ON`): `llminfer.dll`

## 3. Ownership, Thread Safety, and Callback Guarantees

- **Exception boundary:** No C++ exception ever crosses `extern "C"`. All errors return a fixed-width `llminfer_status_t` and optional `llminfer_error_t*`.
- **Memory ownership:** Every allocated return value has an explicit destructor:
  - `llminfer_runtime_t*` -> `llminfer_runtime_destroy()`
  - `llminfer_cancel_token_t*` -> `llminfer_cancel_token_destroy()`
  - `llminfer_generation_result_t*` -> `llminfer_result_free()`
  - `llminfer_error_t*` -> `llminfer_error_free()`
  - `char*` JSON outputs -> `llminfer_string_free()`
- **Thread safety:**
  - `llminfer_cancel_token_cancel()` is thread-safe and idempotent from any goroutine or thread.
  - `llminfer_runtime_is_ready()` and `llminfer_runtime_status_json()` are non-blocking and safe to call while `llminfer_generate()` is executing.
  - `llminfer_event_callback_t` executes **synchronously on the thread calling `llminfer_generate()`** (safe for `cgo.Handle`).
  - **Callback restriction:** Callbacks MUST NOT re-enter `llminfer_generate()`, `llminfer_model_unload()`, or `llminfer_runtime_destroy()` on the same runtime. Returning `false` or calling `llminfer_cancel_token_cancel()` from the callback is safe and triggers immediate cooperative cancellation.
  - Strings inside `llminfer_event_t` are valid **only** for the duration of the callback; copy them if needed afterward.

## 4. Reference Examples

- **Pure C11 integration test:** [tests/c_api/test_c_api.c](../../tests/c_api/test_c_api.c)
- **Minimal Go/CGO embedding example:** [examples/go-cgo/main.go](../../examples/go-cgo/main.go)

## 5. Additive ABI v0.1 Extensions (`v0.3.0` Roadmap)

All `ABI v0.1` (`LLMINFER_C_ABI_VERSION_MAJOR == 0U`, `LLMINFER_C_ABI_VERSION_MINOR == 1U`) structs, enum values, `struct_size` checks, and function signatures remain 100% unchanged. New capabilities are provided via strictly additive C11 functions and structs:

- **Prefix cache policy (`llminfer_prefix_cache_policy_t`):**
  - `LLMINFER_PREFIX_CACHE_OFF = 0` (default for `llminfer_generate_ex`): bypasses/clears KV prefix reuse.
  - `LLMINFER_PREFIX_CACHE_SESSION_SCOPED = 1`: enables session-scoped KV prefix reuse when `session_boundary_id` is non-empty and the compatibility key matches.
- **Extended generation options (`llminfer_generate_v2_options_t` / `llminfer_generate_v2_options_default()` / `llminfer_generate_ex()`):**
  - Preserves all `llminfer_generate_options_t` fields in identical order, plus:
    - `prefix_cache_policy` (default `LLMINFER_PREFIX_CACHE_OFF`)
    - `response_format_json` (default `false`; enforces JSON object output on GGUF & MLX)
    - `json_schema_utf8` (optional JSON Schema string; enforced natively on MLX via `MLXGuidedGeneration` or compiled to GBNF on GGUF)
    - `tool_choice_json_utf8` (optional `"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`; validated strictly against declared tools)
    - `chat_template_override` (optional built-in template override name for chat requests)
- **Token counting (`llminfer_runtime_count_tokens_json()`):**
  - Counts rendered prompt tokens for `messages_json_utf8` and optional `tools_json_utf8` without running generation.
- **Prefix cache result accessors:**
  - `llminfer_result_cached_tokens(res)` returns the number of reused prefix tokens.
  - `llminfer_result_prefix_cache_reused(res)` returns `true` when KV prefix state was reused.
- **Backend capabilities JSON (`llminfer_runtime_capabilities_json()`):**
  - Includes additive boolean fields `supports_prefix_cache`, `supports_structured_output`, `supports_native_json_schema`, and `supports_grammar` per backend.

## 6. Additive ABI v3 Extensions (`Phase IV / V`)

All v1/v2 structs and functions remain 100% unchanged and binary-compatible:

- **Multi-model registration & lifecycle:**
  - `llminfer_model_register_json(rt, config_json_utf8, out_err)` registers named models (aliases, GGUF/MLX backend, context size, GPU layers, `mmproj_path`, `draft_model_path`, `max_parallel_sequences`, `embeddings`, `pinned`, `idle_timeout_seconds`).
  - `llminfer_models_list_json(rt, out_json, out_err)` returns resident and registered model states as JSON (freed via `llminfer_string_free()`).
  - `llminfer_model_load_named(rt, id_or_alias, out_err)` and `llminfer_model_unload_named(rt, id_or_alias, out_err)` manage named residency.
- **Per-request model selection & multimodal inputs (`llminfer_generate_v3_options_t` / `llminfer_generate_v3()`):**
  - Size-versioned struct initialized via `llminfer_generate_v3_options_default()`, adding `model_id` and `images_json_utf8` (never reinterprets v1/v2 structs).
- **Direct in-process embeddings (`llminfer_embed_json()`):**
  - Computes embeddings on a named or active embedding model and returns JSON `{"embeddings":[...], "prompt_tokens": N, "total_ms": ...}` (freed via `llminfer_string_free()`).
