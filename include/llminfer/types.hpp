#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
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
    Thinking,
    ToolUse,
    ToolResult,
};

struct ContentBlock {
    ContentBlockType type = ContentBlockType::Text;
    std::string text;
    // For ToolUse / ToolResult
    std::string tool_call_id;
    std::string tool_name;
    std::string tool_input_json;
    bool is_error = false;
};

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
    double prompt_tok_per_sec = 0.0;
    double gen_tok_per_sec = 0.0;
    uint64_t rss_bytes = 0;
    uint64_t vram_bytes = 0;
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
    bool supports_grammar = false;
    bool supports_tool_calling = true;
    bool supports_embeddings = false;
    bool supports_cancellation = true;
    uint32_t max_parallel_sessions = 1;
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
    CancelToken() : flag_(std::make_shared<std::atomic<bool>>(false)) {}
    void cancel() const noexcept { flag_->store(true, std::memory_order_release); }
    bool is_cancelled() const noexcept { return flag_->load(std::memory_order_acquire); }
    std::atomic<bool>* raw() const noexcept { return flag_.get(); }

private:
    std::shared_ptr<std::atomic<bool>> flag_;
};

enum class GenerationEventType {
    TextDelta,
    ReasoningDelta,
    ToolCallComplete,
    Completed,
    Cancelled,
    Error,
};

struct GenerationEvent {
    GenerationEventType type = GenerationEventType::TextDelta;
    std::string text;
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
    CancelToken cancel;
};

struct GenerationResult {
    std::string request_id;
    std::string model;
    std::string backend_name;
    std::string text;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    FinishReason finish_reason = FinishReason::Stop;
    std::string stop_sequence_matched;
    TokenUsage usage;
    PerformanceMetrics metrics;
};

struct EmbeddingResult {
    std::vector<std::vector<float>> embeddings;
    TokenUsage usage;
    PerformanceMetrics metrics;
};

} // namespace llminfer
