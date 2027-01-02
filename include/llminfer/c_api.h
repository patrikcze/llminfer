#ifndef LLMINFER_C_API_H
#define LLMINFER_C_API_H

/*
 * LLMinfer Experimental Native C ABI (v0.1)
 *
 * STATUS: EXPERIMENTAL — ABI stability is not permanently guaranteed while
 * LLMINFER_C_ABI_VERSION_MAJOR == 0. Callers MUST verify llminfer_abi_version()
 * and populate struct_size / abi_version fields (via the *_default() helpers).
 *
 * GUARANTEES:
 *   - Pure C11 public interface (no C++ headers, STL types, or exceptions).
 *   - No C++ exception ever crosses the C ABI boundary.
 *   - Transport-independent: embeds llminfer_core directly with ZERO HTTP server.
 *   - Explicit ownership: every returned handle or string has a matching _free / _destroy call.
 *
 * THREAD-SAFETY & CALLBACK RULES:
 *   - Runtime destruction closes admission and waits for active calls to finish.
 *     Stop submitting new calls before destroy and never reuse a destroyed handle.
 *   - llminfer_cancel_token_cancel() is thread-safe and idempotent from any thread.
 *   - llminfer_runtime_is_ready() and llminfer_runtime_status_json() are safe to call
 *     concurrently while llminfer_generate() is running (non-blocking).
 *   - llminfer_event_callback_t is invoked synchronously on the thread calling
 *     llminfer_generate(). Callbacks MUST NOT re-enter llminfer_generate(),
 *     llminfer_model_unload(), or llminfer_runtime_destroy() on the same runtime.
 *     Returning false or calling llminfer_cancel_token_cancel() from the callback
 *     is safe and requests immediate cooperative cancellation.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(LLMINFER_C_API_STATIC)
#    define LLMINFER_API
#  elif defined(LLMINFER_C_API_BUILD)
#    define LLMINFER_API __declspec(dllexport)
#  else
#    define LLMINFER_API __declspec(dllimport)
#  endif
#else
#  if defined(LLMINFER_C_API_BUILD)
#    define LLMINFER_API __attribute__((visibility("default")))
#  else
#    define LLMINFER_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LLMINFER_C_ABI_VERSION_MAJOR 0U
#define LLMINFER_C_ABI_VERSION_MINOR 1U
#define LLMINFER_C_ABI_VERSION_PACKED ((LLMINFER_C_ABI_VERSION_MAJOR << 16U) | LLMINFER_C_ABI_VERSION_MINOR)

typedef enum llminfer_status {
    LLMINFER_STATUS_OK = 0,
    LLMINFER_STATUS_INVALID_ARGUMENT = 1,
    LLMINFER_STATUS_ABI_MISMATCH = 2,
    LLMINFER_STATUS_MODEL_NOT_FOUND = 3,
    LLMINFER_STATUS_MODEL_LOAD_FAILED = 4,
    LLMINFER_STATUS_CONTEXT_OVERFLOW = 5,
    LLMINFER_STATUS_OUT_OF_MEMORY = 6,
    LLMINFER_STATUS_CANCELLED = 7,
    LLMINFER_STATUS_TIMEOUT = 8,
    LLMINFER_STATUS_QUEUE_FULL = 9,
    LLMINFER_STATUS_UNSUPPORTED = 10,
    LLMINFER_STATUS_WORKER_CRASHED = 11,
    LLMINFER_STATUS_INFERENCE_FAILED = 12,
    LLMINFER_STATUS_INTERNAL_ERROR = 100
} llminfer_status_t;

typedef enum llminfer_event_type {
    LLMINFER_EVENT_TEXT_DELTA = 0,
    LLMINFER_EVENT_REASONING_DELTA = 1,
    LLMINFER_EVENT_TOOL_CALL_START = 2,
    LLMINFER_EVENT_TOOL_CALL_DELTA = 3,
    LLMINFER_EVENT_TOOL_CALL_COMPLETE = 4,
    LLMINFER_EVENT_COMPLETED = 5,
    LLMINFER_EVENT_CANCELLED = 6,
    LLMINFER_EVENT_ERROR = 7
} llminfer_event_type_t;

typedef enum llminfer_prefix_cache_policy {
    LLMINFER_PREFIX_CACHE_OFF = 0,
    LLMINFER_PREFIX_CACHE_SESSION_SCOPED = 1
} llminfer_prefix_cache_policy_t;

typedef struct llminfer_runtime llminfer_runtime_t;
typedef struct llminfer_cancel_token llminfer_cancel_token_t;
typedef struct llminfer_error llminfer_error_t;
typedef struct llminfer_generation_result llminfer_generation_result_t;

typedef struct llminfer_runtime_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_parallel_requests;
    uint32_t max_queued_requests;
    uint32_t default_timeout_seconds;
    const char* log_level;        /* "error", "warn", "info", "debug" (nullable) */
    const char* mlx_worker_path;  /* optional explicit path to llminfer-mlx-worker (nullable) */
} llminfer_runtime_options_t;

typedef struct llminfer_model_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* backend;               /* "auto", "gguf", "mlx" (nullable -> "auto") */
    const char* device;                /* optional device ID (nullable) */
    const char* chat_template_override;/* optional template override (nullable) */
    int32_t gpu_layers;                /* -1 = all layers, 0 = CPU only */
    uint32_t context_size;             /* 0 = model/runtime default */
    uint32_t batch_size;               /* 0 = default (512) */
    uint32_t microbatch_size;          /* 0 = default (256) */
    int32_t threads;                   /* 0 = auto */
    bool use_mmap;
    bool use_mlock;
} llminfer_model_options_t;

typedef struct llminfer_generate_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* prompt_utf8;           /* raw prompt (when is_raw_completion=true) or single user message */
    size_t prompt_len;                 /* byte length (0 -> strlen(prompt_utf8)) */
    const char* system_prompt_utf8;    /* optional system prompt for chat mode (nullable) */
    const char* messages_json_utf8;    /* optional JSON array [{"role":...,"content":...}] overriding prompt_utf8 */
    const char* tools_json_utf8;       /* optional JSON array of tool definitions (nullable) */
    const char* session_boundary_id;   /* optional KV cache isolation boundary (nullable) */
    bool is_raw_completion;
    bool expose_reasoning;
    int32_t max_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    uint32_t timeout_ms;               /* 0 = runtime default */
    bool has_seed;
    uint32_t seed;
} llminfer_generate_options_t;

typedef struct llminfer_generate_v2_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* prompt_utf8;           /* raw prompt (when is_raw_completion=true) or single user message */
    size_t prompt_len;                 /* byte length (0 -> strlen(prompt_utf8)) */
    const char* system_prompt_utf8;    /* optional system prompt for chat mode (nullable) */
    const char* messages_json_utf8;    /* optional JSON array [{"role":...,"content":...}] overriding prompt_utf8 */
    const char* tools_json_utf8;       /* optional JSON array of tool definitions (nullable) */
    const char* session_boundary_id;   /* optional KV cache isolation boundary (nullable) */
    bool is_raw_completion;
    bool expose_reasoning;
    int32_t max_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    uint32_t timeout_ms;               /* 0 = runtime default */
    bool has_seed;
    uint32_t seed;
    llminfer_prefix_cache_policy_t prefix_cache_policy; /* default: LLMINFER_PREFIX_CACHE_OFF */
    bool response_format_json;         /* default: false */
    const char* json_schema_utf8;      /* optional JSON Schema string (nullable) */
    const char* tool_choice_json_utf8; /* optional "auto"|"none"|"required"|{"type":"function","function":{"name":"..."}} (nullable) */
    const char* chat_template_override;/* optional per-request template override (nullable) */
} llminfer_generate_v2_options_t;

typedef struct llminfer_event {
    llminfer_event_type_t type;
    const char* text_utf8;             /* valid ONLY for the duration of the callback */
    size_t text_len;
    uint32_t tool_call_index;
    const char* tool_call_id;          /* nullable; valid ONLY during callback */
    const char* tool_call_name;        /* nullable; valid ONLY during callback */
    const char* arguments_delta_utf8;  /* nullable; valid ONLY during callback */
} llminfer_event_t;

typedef bool (*llminfer_event_callback_t)(const llminfer_event_t* event, void* user_data);

/* Version queries */
LLMINFER_API uint32_t llminfer_abi_version(void);
LLMINFER_API const char* llminfer_library_version(void);

/* Error inspection & memory management */
LLMINFER_API llminfer_status_t llminfer_error_code(const llminfer_error_t* err);
LLMINFER_API const char* llminfer_error_message(const llminfer_error_t* err);
LLMINFER_API void llminfer_error_free(llminfer_error_t* err);
LLMINFER_API void llminfer_string_free(char* str);

/* Default option builders (always initialize struct_size and abi_version) */
LLMINFER_API llminfer_runtime_options_t llminfer_runtime_options_default(void);
LLMINFER_API llminfer_model_options_t llminfer_model_options_default(void);
LLMINFER_API llminfer_generate_options_t llminfer_generate_options_default(void);
LLMINFER_API llminfer_generate_v2_options_t llminfer_generate_v2_options_default(void);

/* Runtime lifecycle */
LLMINFER_API llminfer_status_t llminfer_runtime_create(
    const llminfer_runtime_options_t* opts,
    llminfer_runtime_t** out_rt,
    llminfer_error_t** out_err);
LLMINFER_API void llminfer_runtime_destroy(llminfer_runtime_t* rt);

/* Capabilities, inspection, status */
LLMINFER_API llminfer_status_t llminfer_runtime_capabilities_json(
    llminfer_runtime_t* rt,
    bool probe_mlx,
    char** out_json,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_runtime_inspect_model_json(
    llminfer_runtime_t* rt,
    const char* model_path,
    char** out_json,
    llminfer_error_t** out_err);
LLMINFER_API bool llminfer_runtime_is_ready(const llminfer_runtime_t* rt);
LLMINFER_API llminfer_status_t llminfer_runtime_status_json(
    const llminfer_runtime_t* rt,
    char** out_json,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_runtime_count_tokens_json(
    llminfer_runtime_t* rt,
    const char* messages_json_utf8,
    const char* tools_json_utf8,
    uint32_t* out_tokens,
    llminfer_error_t** out_err);

/* Model & session lifecycle */
LLMINFER_API llminfer_status_t llminfer_model_load(
    llminfer_runtime_t* rt,
    const char* model_path,
    const llminfer_model_options_t* opts,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_model_unload(
    llminfer_runtime_t* rt,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_session_reset(
    llminfer_runtime_t* rt,
    llminfer_error_t** out_err);

/* Cooperative cancellation */
LLMINFER_API llminfer_cancel_token_t* llminfer_cancel_token_create(void);
LLMINFER_API void llminfer_cancel_token_cancel(llminfer_cancel_token_t* tok);
LLMINFER_API bool llminfer_cancel_token_is_cancelled(const llminfer_cancel_token_t* tok);
LLMINFER_API void llminfer_cancel_token_destroy(llminfer_cancel_token_t* tok);

/* Synchronous / streaming generation */
LLMINFER_API llminfer_status_t llminfer_generate(
    llminfer_runtime_t* rt,
    const llminfer_generate_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_generate_ex(
    llminfer_runtime_t* rt,
    const llminfer_generate_v2_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err);

/* Generation result accessors & destruction */
LLMINFER_API const char* llminfer_result_text(const llminfer_generation_result_t* res);
LLMINFER_API const char* llminfer_result_json(const llminfer_generation_result_t* res);
LLMINFER_API uint32_t llminfer_result_prompt_tokens(const llminfer_generation_result_t* res);
LLMINFER_API uint32_t llminfer_result_completion_tokens(const llminfer_generation_result_t* res);
LLMINFER_API uint32_t llminfer_result_cached_tokens(const llminfer_generation_result_t* res);
LLMINFER_API bool llminfer_result_prefix_cache_reused(const llminfer_generation_result_t* res);
LLMINFER_API double llminfer_result_gen_tok_per_sec(const llminfer_generation_result_t* res);
LLMINFER_API void llminfer_result_free(llminfer_generation_result_t* res);

/* Multi-model registry & lifecycle extensions (Phase IV, strictly additive) */
LLMINFER_API llminfer_status_t llminfer_models_list_json(
    llminfer_runtime_t* rt,
    char** out_json,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_model_load_named(
    llminfer_runtime_t* rt,
    const char* id_or_alias,
    llminfer_error_t** out_err);
LLMINFER_API llminfer_status_t llminfer_model_unload_named(
    llminfer_runtime_t* rt,
    const char* id_or_alias,
    llminfer_error_t** out_err);

/* ============================================================================
 * Phase V Additive C ABI v3 Extensions (strictly additive; v1/v2 unchanged)
 *   - Multi-model registration via JSON
 *   - Explicit per-request model_id selection & multimodal images in v3 options
 *   - Native embeddings via JSON
 * ============================================================================ */
typedef struct llminfer_generate_v3_options {
    uint32_t struct_size;
    const char* model_id;                /* optional named model ID or alias; NULL = active model */
    const char* prompt_utf8;
    size_t prompt_len;
    const char* system_prompt_utf8;
    const char* messages_json_utf8;
    const char* tools_json_utf8;
    const char* tool_choice_json_utf8;
    const char* images_json_utf8;        /* optional JSON array of data URIs or {media_type,data} */
    const char* session_boundary_id;
    const char* chat_template_override;
    const char* json_schema_utf8;
    int32_t max_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    uint32_t seed;
    bool has_seed;
    bool is_raw_completion;
    bool stream;
    bool expose_reasoning;
    bool response_format_json;
    uint32_t timeout_ms;
    llminfer_prefix_cache_policy_t prefix_cache_policy;
} llminfer_generate_v3_options_t;

LLMINFER_API llminfer_generate_v3_options_t llminfer_generate_v3_options_default(void);

LLMINFER_API llminfer_status_t llminfer_model_register_json(
    llminfer_runtime_t* rt,
    const char* config_json_utf8,
    llminfer_error_t** out_err);

LLMINFER_API llminfer_status_t llminfer_generate_v3(
    llminfer_runtime_t* rt,
    const llminfer_generate_v3_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err);

LLMINFER_API llminfer_status_t llminfer_embed_json(
    llminfer_runtime_t* rt,
    const char* model_id,
    const char* inputs_json_utf8,
    llminfer_cancel_token_t* cancel,
    char** out_json,
    llminfer_error_t** out_err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LLMINFER_C_API_H */
