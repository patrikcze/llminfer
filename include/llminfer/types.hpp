#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "llminfer/error.hpp"

namespace llminfer {

enum class BackendType {
    Auto,
    GGUF,
    MLX,
};

inline const char* backend_type_name(BackendType b) noexcept {
    switch (b) {
        case BackendType::Auto: return "auto";
        case BackendType::GGUF: return "gguf";
        case BackendType::MLX: return "mlx";
    }
    return "unknown";
}

enum class ModelFormat {
    Unknown,
    GGUF,
    MLX,
};

inline const char* model_format_name(ModelFormat f) noexcept {
    switch (f) {
        case ModelFormat::Unknown: return "unknown";
        case ModelFormat::GGUF: return "gguf";
        case ModelFormat::MLX: return "mlx";
    }
    return "unknown";
}

enum class Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

inline const char* role_name(Role r) noexcept {
    switch (r) {
        case Role::System: return "system";
        case Role::Developer: return "developer";
        case Role::User: return "user";
        case Role::Assistant: return "assistant";
        case Role::Tool: return "tool";
    }
    return "user";
}

enum class ToolCallStatus {
    Valid,
    Incomplete,
    InvalidJson,
    UnknownTool,
    UnsupportedSyntax,
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
    ToolCallStatus status = ToolCallStatus::Valid;
    std::string parse_error;
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON Schema object string
};

enum class ToolChoiceMode {
    Auto,
    None,
    Required,
    Specific,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string specific_name;
};

enum class ContentBlockType {
    Text,
    Image,
    Thinking,
    ToolUse,
    ToolResult,
};

struct ImagePayload {
    std::vector<uint8_t> bytes;
    std::string media_type; // "image/png", "image/jpeg", "image/webp", "image/gif"
    uint32_t width = 0;
    uint32_t height = 0;
    std::string detail;     // "auto" | "low" | "high"
    std::string sha256_hex; // computed upon validation
};

struct ContentBlock {
    ContentBlockType type = ContentBlockType::Text;
    std::string text;
    // For ToolUse / ToolResult
    std::string tool_call_id;
    std::string tool_name;
    std::string tool_input_json;
    bool is_error = false;
    // For Image (placed at end to preserve aggregate-init compatibility)
    std::shared_ptr<const ImagePayload> image;
};

enum class ModelResidencyState {
    Registered,
    Unloaded,
    Loading,
    Ready,
    Unloading,
    Failed,
};

inline const char* model_residency_state_name(ModelResidencyState s) noexcept {
    switch (s) {
        case ModelResidencyState::Registered: return "registered";
        case ModelResidencyState::Unloaded: return "unloaded";
        case ModelResidencyState::Loading: return "loading";
        case ModelResidencyState::Ready: return "ready";
        case ModelResidencyState::Unloading: return "unloading";
        case ModelResidencyState::Failed: return "failed";
    }
    return "unknown";
}

struct Message {
    Role role = Role::User;
    std::string content;
    std::vector<ContentBlock> blocks;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
};

enum class ContextOverflowPolicy {
    Reject,
    TruncateOldest,
    Shift,
};

enum class FlashAttentionMode {
    Auto,
    Enabled,
    Disabled,
};

enum class PrefixCachePolicy {
    Off,           // Never reuse KV prefix state across requests; clear/prefill cold every run.
    SessionScoped, // Explicit opt-in reuse ONLY when boundary_id is non-empty and CacheCompatibilityKey matches.
};

inline const char* prefix_cache_policy_name(PrefixCachePolicy p) noexcept {
    switch (p) {
        case PrefixCachePolicy::Off: return "off";
        case PrefixCachePolicy::SessionScoped: return "session";
    }
    return "off";
}

struct SamplingParams {
    float temperature = 0.7f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.1f;
    int32_t repeat_last_n = 64;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::optional<uint32_t> seed;
    int32_t max_tokens = 1024;
    std::vector<std::string> stop_sequences;
    bool response_format_json = false;
    std::string json_schema;
    std::string gbnf_grammar;
};

struct ModelLoadOptions {
    BackendType backend = BackendType::Auto;
    std::string device;
    int32_t gpu_layers = -1; // -1 = all layers
    std::vector<float> tensor_split;
    uint32_t context_size = 0; // 0 = default / capped model limit
    uint32_t batch_size = 512;
    uint32_t microbatch_size = 256;
    int32_t threads = 0; // 0 = auto
    int32_t threads_batch = 0;
    FlashAttentionMode flash_attention = FlashAttentionMode::Auto;
    bool use_mmap = true;
    bool use_mlock = false;
    std::string kv_cache_type_k = "f16";
    std::string kv_cache_type_v = "f16";
    bool embeddings = false;
    bool allow_context_shift = false;
    ContextOverflowPolicy overflow_policy = ContextOverflowPolicy::Reject;
    std::string chat_template_override;
    PrefixCachePolicy prefix_cache_policy = PrefixCachePolicy::SessionScoped;
    // Phase IV: Multimodal projector, speculative decoding, and continuous batching
    std::string mmproj_path;
    bool mmproj_use_gpu = true;
    std::string draft_model_path;
    int32_t draft_max_tokens = 5;
    int32_t draft_min_tokens = 1;
    int32_t draft_gpu_layers = -1;
    uint32_t max_parallel_sequences = 1;
};

enum class FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
    Error,
};

inline const char* finish_reason_openai(FinishReason r) noexcept {
    switch (r) {
        case FinishReason::Stop: return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::Cancelled: return "stop";
        case FinishReason::Error: return "stop";
    }
    return "stop";
}

inline const char* finish_reason_anthropic(FinishReason r) noexcept {
    switch (r) {
        case FinishReason::Stop: return "end_turn";
        case FinishReason::Length: return "max_tokens";
        case FinishReason::ToolCalls: return "tool_use";
        case FinishReason::Cancelled: return "end_turn";
        case FinishReason::Error: return "end_turn";
    }
    return "end_turn";
}

struct TokenUsage {
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t total_tokens = 0;
    uint32_t cached_tokens = 0;
};

struct PerformanceMetrics {
    double model_load_ms = 0.0;
    double queue_wait_ms = 0.0;
    double ttft_ms = 0.0;
    double prompt_eval_ms = 0.0;
    double generation_ms = 0.0;
    double total_ms = 0.0;
    double cancel_latency_ms = 0.0;
    double prompt_tok_per_sec = 0.0;
    double gen_tok_per_sec = 0.0;
    uint64_t rss_bytes = 0;
    uint64_t vram_bytes = 0;
    bool prefix_cache_reused = false;
    std::string full_prefill_reason;
    // Phase IV: Vision & speculative decoding telemetry
    double image_preprocess_ms = 0.0;
    bool speculative_active = false;
    uint32_t draft_proposed_tokens = 0;
    uint32_t draft_accepted_tokens = 0;
};

struct BackendCapabilities {
    std::string backend_name;
    std::string backend_version;
    bool available = false;
    bool supports_streaming = true;
    bool supports_gpu_offload = false;
    bool supports_multi_gpu = false;
    bool supports_mmap = false;
    bool supports_mlock = false;
    bool supports_flash_attention = false;
    bool supports_kv_quantization = false;
    bool supports_context_shift = false;
    bool supports_prefix_cache = false;
    bool supports_structured_output = false;
    bool supports_native_json_schema = false;
    bool supports_grammar = false;
    bool supports_tool_calling = true;
    bool supports_embeddings = false;
    bool supports_vision = false;
    bool supports_speculative_decoding = false;
    bool supports_cancellation = true;
    // Explicit concurrency & session capabilities (never conflated with HTTP connection count)
    uint32_t max_parallel_sessions = 1;
    bool supports_simultaneous_generation = false;
    bool supports_multiple_contexts = false;
    bool supports_continuous_batching = false;
    uint32_t continuous_batching_capacity = 1;
    bool requires_serialized_execution = true;
    std::vector<std::string> supported_devices;
};

struct ModelMetadata {
    std::string id;
    std::string alias;
    ModelFormat format = ModelFormat::Unknown;
    std::string path;
    std::vector<std::string> shard_paths;
    bool is_sharded = false;
    uint32_t shard_count = 1;
    std::string architecture;
    std::string quantization;
    uint64_t parameter_count = 0;
    uint64_t file_size_bytes = 0;
    uint32_t context_length = 0;
    uint32_t embedding_length = 0;
    uint32_t layer_count = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    uint32_t vocab_size = 0;
    std::string chat_template;
    bool has_chat_template = false;
    bool supports_embeddings = false;
    bool supports_vision = false;
    std::string mmproj_path;
    std::string draft_model_path;
    std::map<std::string, std::string> extra;
};

struct MemoryEstimate {
    uint64_t weights_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t compute_buffer_bytes = 0;
    uint64_t runtime_overhead_bytes = 0;
    uint64_t total_bytes = 0;
    bool is_estimate = true;
};

class CancelToken {
public:
    using SteadyClock = std::chrono::steady_clock;

    CancelToken() : state_(std::make_shared<State>()) {}

    // Idempotent, thread-safe cancellation with immediate listener notification.
    void cancel(bool client_disconnected = false) const {
        if (client_disconnected) {
            state_->client_disconnected.store(true, std::memory_order_release);
        }
        bool expected = false;
        if (!state_->cancelled.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }
        std::vector<std::function<void()>> cbs;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            state_->cancelled_at = SteadyClock::now();
            cbs.reserve(state_->listeners.size());
            for (auto& kv : state_->listeners) {
                cbs.push_back(kv.second);
            }
            state_->listeners.clear();
        }
        for (auto& cb : cbs) {
            if (cb) cb();
        }
    }

    bool is_cancelled() const noexcept {
        return state_->cancelled.load(std::memory_order_acquire);
    }

    bool is_client_disconnected() const noexcept {
        return state_->client_disconnected.load(std::memory_order_acquire);
    }

    std::optional<SteadyClock::time_point> cancelled_at() const {
        std::lock_guard<std::mutex> lk(state_->mu);
        return state_->cancelled_at;
    }

    uint64_t add_listener(std::function<void()> cb) const {
        if (!cb) return 0;
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            if (!state_->cancelled.load(std::memory_order_acquire)) {
                const uint64_t id = ++state_->next_listener_id;
                state_->listeners.emplace(id, std::move(cb));
                return id;
            }
        }
        cb();
        return 0;
    }

    void remove_listener(uint64_t id) const {
        if (id == 0) return;
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->listeners.erase(id);
    }

    std::atomic<bool>* raw() const noexcept { return &state_->cancelled; }

private:
    struct State {
        std::atomic<bool> cancelled{false};
        std::atomic<bool> client_disconnected{false};
        mutable std::mutex mu;
        std::optional<SteadyClock::time_point> cancelled_at;
        uint64_t next_listener_id = 0;
        std::map<uint64_t, std::function<void()>> listeners;
    };

    std::shared_ptr<State> state_;
};

enum class GenerationEventType {
    TextDelta,
    ReasoningDelta,
    ToolCallStart,
    ToolCallDelta,
    ToolCallComplete,
    Completed,
    Cancelled,
    Error,
};

struct GenerationEvent {
    GenerationEventType type = GenerationEventType::TextDelta;
    std::string text;
    uint32_t tool_call_index = 0;
    std::string tool_call_id;
    std::string tool_call_name;
    std::string arguments_delta;
    std::optional<ToolCall> tool_call;
    FinishReason finish_reason = FinishReason::Stop;
    std::string stop_sequence_matched;
    TokenUsage usage;
    PerformanceMetrics metrics;
    std::optional<Error> error;
};

using StreamCallback = std::function<bool(const GenerationEvent&)>;

struct GenerationRequest {
    std::string request_id;
    std::string model;
    std::vector<Message> messages;
    std::string raw_prompt; // non-empty for raw completion mode
    bool is_raw_completion = false;
    std::vector<ToolDefinition> tools;
    ToolChoice tool_choice;
    SamplingParams sampling;
    bool stream = false;
    bool expose_reasoning = false;
    std::string session_boundary_id; // prevents cross-client KV cache reuse
    std::optional<PrefixCachePolicy> prefix_cache_policy; // optional per-request override
    std::optional<std::chrono::steady_clock::time_point> deadline; // unified monotonic end-to-end deadline
    std::optional<uint32_t> timeout_ms; // optional per-request timeout override
    bool diagnostic_trace = false; // explicit opt-in diagnostic trace (disabled by default)
    CancelToken cancel;
};

struct GenerationResult {
    std::string request_id;
    std::string model;
    std::string backend_name;
    std::string template_used;
    std::string template_selection_reason;
    std::string text;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    FinishReason finish_reason = FinishReason::Stop;
    std::string stop_sequence_matched;
    TokenUsage usage;
    PerformanceMetrics metrics;
    std::vector<int32_t> prompt_token_ids;
    std::vector<int32_t> completion_token_ids;
};

struct EmbeddingResult {
    std::vector<std::vector<float>> embeddings;
    TokenUsage usage;
    PerformanceMetrics metrics;
    std::vector<int32_t> prompt_token_ids;
    std::vector<int32_t> completion_token_ids;
};

} // namespace llminfer
