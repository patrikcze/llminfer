#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct DeviceInfo {
    std::string id;
    std::string name;
    std::string vendor;
    std::string backend;
    std::string type; // "cpu", "gpu", "igpu", "accel"
    uint64_t memory_total_bytes = 0;
    uint64_t memory_free_bytes = 0;
    bool unified_memory = false;
};

struct SessionMemoryStats {
    uint64_t model_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t total_rss_bytes = 0;
    uint64_t device_vram_bytes = 0;
    uint32_t context_used_tokens = 0;
    uint32_t context_capacity_tokens = 0;
};

struct SessionGenerateOptions {
    std::string boundary_id;
    std::string template_id;
    bool add_bos = true;
    PrefixCachePolicy prefix_cache_policy = PrefixCachePolicy::SessionScoped;
    std::optional<std::chrono::steady_clock::time_point> deadline;
    std::vector<std::shared_ptr<const ImagePayload>> images;
};

// Thread-safety: Each InferenceSession instance is owned by a single active request
// at a time. Callers MUST NOT invoke generate()/reset() concurrently on the same session;
// cancel() via CancelToken IS thread-safe from any thread.
class InferenceSession {
public:
    virtual ~InferenceSession() = default;

    virtual Result<std::vector<int32_t>> tokenize(const std::string& text, bool add_special, bool parse_special) = 0;
    virtual Result<std::string> detokenize(const std::vector<int32_t>& tokens, bool remove_special) = 0;
    virtual Result<std::string> apply_chat_template(
        const std::vector<Message>& messages,
        bool add_generation_prompt,
        const std::string& override_template) = 0;

    virtual Result<GenerationResult> generate_prompt(
        const std::string& formatted_prompt,
        const SamplingParams& sampling,
        const CancelToken& cancel,
        const StreamCallback& on_event,
        const SessionGenerateOptions& gen_opts) = 0;

    virtual Result<EmbeddingResult> embed(
        const std::vector<std::string>& inputs,
        const CancelToken& cancel,
        std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt) = 0;

    virtual Result<void> reset_context() = 0;
    virtual bool is_healthy() const { return true; }
    virtual uint32_t context_capacity() const = 0;
    virtual uint32_t context_used() const = 0;
    virtual SessionMemoryStats memory_stats() const = 0;
};

// Thread-safety: InferenceBackend lifecycle (initialize/shutdown/load/unload) is
// synchronized by InferenceRuntime. inspect_model() and capabilities() are const/safe.
class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;

    virtual BackendType type() const noexcept = 0;
    virtual std::string name() const = 0;
    virtual Result<void> initialize() = 0;
    virtual void shutdown() = 0;

    virtual std::vector<DeviceInfo> discover_devices() const = 0;
    virtual BackendCapabilities capabilities() const = 0;

    virtual Result<ModelMetadata> inspect_model(const std::string& path) const = 0;
    virtual Result<MemoryEstimate> estimate_memory(
        const ModelMetadata& meta,
        const ModelLoadOptions& opts,
        uint32_t parallel_sessions) const = 0;

    virtual Result<ModelMetadata> load_model(
        const std::string& path,
        const ModelLoadOptions& opts) = 0;
    virtual Result<void> unload_model() = 0;
    virtual bool is_model_loaded() const = 0;
    virtual const ModelMetadata* loaded_model_metadata() const = 0;
    virtual double last_model_load_ms() const = 0;

    virtual Result<std::unique_ptr<InferenceSession>> create_session(
        const ModelLoadOptions& opts) = 0;
};

} // namespace llminfer
