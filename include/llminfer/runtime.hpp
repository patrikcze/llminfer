#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "llminfer/backend.hpp"
#include "llminfer/config.hpp"
#include "llminfer/error.hpp"
#include "llminfer/hardware.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/scheduler.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct ResidentModelInfo {
    std::string id;
    std::string alias;
    std::string backend;
    std::string architecture;
    std::string quantization;
    uint32_t context_capacity = 0;
    uint64_t reserved_memory_bytes = 0;
    uint64_t measured_memory_bytes = 0;
    uint32_t active_leases = 0;
    bool pinned = false;
    bool supports_vision = false;
    bool supports_embeddings = false;
    uint32_t idle_timeout_seconds = 0;
    double model_load_ms = 0.0;
};

struct RuntimeStatus {
    bool model_loaded = false;
    bool session_healthy = false;
    std::string active_backend;
    std::string active_model_id;
    std::string active_model_alias;
    std::string active_model_path;
    ModelMetadata model_metadata;
    BackendCapabilities backend_capabilities;
    uint32_t context_capacity = 0;
    uint32_t context_used = 0;
    uint32_t active_sessions = 0;
    double model_load_ms = 0.0;
    uint64_t process_rss_bytes = 0;
    SchedulerStats scheduler;
};

// Unified inference runtime shared by both CLI/REPL and REST API server.
class InferenceRuntime {
public:
    explicit InferenceRuntime(const AppConfig& config);
    ~InferenceRuntime();

    // Non-copyable
    InferenceRuntime(const InferenceRuntime&) = delete;
    InferenceRuntime& operator=(const InferenceRuntime&) = delete;

    // Initializes registered backends (GGUF eagerly; MLX lazily unless probe_mlx == true).
    Result<void> initialize(bool probe_mlx = false);
    void shutdown();

    // Hardware & capability reporting.
    HardwareInfo hardware_info() const;
    std::vector<BackendCapabilities> backend_capabilities(bool probe_mlx = false);

    // Model discovery & inspection.
    ModelManager& model_manager() { return model_manager_; }
    const ModelManager& model_manager() const { return model_manager_; }
    Result<ModelMetadata> inspect_model(const std::string& identifier, bool allow_filesystem_path) const;

    // Model lifecycle (single-model default + multi-model Phase IV registry).
    Result<void> register_model(const RegisteredModelConfig& cfg);
    Result<ModelMetadata> load_model(
        const std::string& identifier,
        const ModelLoadOptions& opts,
        bool allow_filesystem_path = true);
    Result<ModelMetadata> load_model_named(const std::string& id_or_alias);
    Result<void> unload_model();
    Result<void> unload_model_named(const std::string& id_or_alias);
    size_t evict_idle_models();
    void set_model_keep_alive(const std::string& id_or_alias, uint32_t idle_timeout_seconds);
    std::vector<ResidentModelInfo> list_resident_models() const;
    bool is_ready() const;
    RuntimeStatus status() const;

    // Token counting (used by CLI, context checks, and Anthropic /v1/messages/count_tokens).
    Result<uint32_t> count_tokens(
        const std::vector<Message>& messages,
        const std::vector<ToolDefinition>& tools = {},
        const ToolChoice& tool_choice = {},
        const std::string& template_override = {},
        const std::string& model_id = {});

    Result<uint32_t> count_raw_tokens(const std::string& text, const std::string& model_id = {});

    // Unified generation entry point for both CLI and REST APIs.
    Result<GenerationResult> generate(
        const GenerationRequest& req,
        const StreamCallback& on_event = nullptr);

    // Embeddings (only when loaded model & backend support embeddings).
    Result<EmbeddingResult> embed(
        const std::vector<std::string>& inputs,
        const CancelToken& cancel = {},
        const std::string& model_id = {});

    // Explicit context reset (e.g., interactive /reset or /clear).
    Result<void> reset_session_context();

    // Metrics summary in Prometheus text format.
    std::string prometheus_metrics() const;

private:
    struct LoadedModelState {
        std::unique_ptr<InferenceBackend> owned_backend;
        InferenceBackend* backend = nullptr;
        std::unique_ptr<InferenceSession> session;
        ModelMetadata metadata;
        ModelLoadOptions load_opts;
        BackendCapabilities backend_caps;
        std::string backend_name;
        std::string model_id;
        std::string model_alias;
        uint32_t context_capacity = 0;
        double model_load_ms = 0.0;
        uint64_t reserved_memory_bytes = 0;
        bool pinned = false;
        // All mutable fields accessed concurrently from leases / eviction / status are atomic.
        std::atomic<uint32_t> idle_timeout_seconds{0};
        std::atomic<bool> unload_after_use{false};
        std::atomic<int64_t> last_access_ns{
            std::chrono::steady_clock::now().time_since_epoch().count()};
        std::atomic<uint32_t> context_used{0};
        std::atomic<uint32_t> active_executions{0};
        std::atomic<bool> unloading{false};
        std::atomic<bool> unhealthy{false};
        // Serializes access to the underlying InferenceSession when serial execution is required,
        // without blocking read-only status()/is_ready()/metrics queries.
        std::mutex session_exec_mu;
    };

    struct ModelLease {
        InferenceRuntime* owner = nullptr;
        std::shared_ptr<LoadedModelState> state;
        ModelLease() = default;
        ModelLease(InferenceRuntime* o, std::shared_ptr<LoadedModelState> s) : owner(o), state(std::move(s)) {}
        ModelLease(const ModelLease&) = delete;
        ModelLease& operator=(const ModelLease&) = delete;
        ModelLease(ModelLease&& other) noexcept : owner(other.owner), state(std::move(other.state)) { other.owner = nullptr; }
        ModelLease& operator=(ModelLease&& other) noexcept {
            if (this != &other) {
                release();
                owner = other.owner;
                state = std::move(other.state);
                other.owner = nullptr;
            }
            return *this;
        }
        ~ModelLease() { release(); }
        void release();
    };

    struct InFlightLoad {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        Result<ModelMetadata> result = Error::make(ErrorCode::InternalError, "Load not completed");
    };

    Result<InferenceBackend*> select_backend_locked(BackendType requested, ModelFormat format);
    Result<std::unique_ptr<InferenceBackend>> create_and_init_backend(BackendType requested, ModelFormat format);
    std::shared_ptr<LoadedModelState> snapshot_active_state() const;
    Result<ModelLease> acquire_model_lease(const std::string& requested_model_id);
    uint64_t effective_memory_budget_bytes() const;
    Result<void> evict_to_fit_locked(uint64_t needed_bytes, const std::string& exclude_id);

    AppConfig config_;
    ModelManager model_manager_;
    std::unique_ptr<InferenceBackend> gguf_backend_;
    std::unique_ptr<InferenceBackend> mlx_backend_;
    std::atomic<bool> gguf_initialized_{false};
    std::atomic<bool> mlx_initialized_{false};

    // Lock hierarchy (strictly ordered to prevent deadlocks):
    //   1. lifecycle_mu_ (load_model / unload_model / shutdown / initialize / eviction)
    //   2. meta_mu_ (short shared_mutex guarding active_state_ & resident_models_ map)
    //   3. LoadedModelState::session_exec_mu (per-session execution)
    std::mutex lifecycle_mu_;
    mutable std::shared_mutex meta_mu_;
    std::shared_ptr<LoadedModelState> active_state_;
    std::unordered_map<std::string, std::shared_ptr<LoadedModelState>> resident_models_;
    std::mutex inflight_mu_;
    std::unordered_map<std::string, std::shared_ptr<InFlightLoad>> inflight_loads_;
    std::atomic<uint64_t> inflight_reserved_bytes_{0};

    std::unique_ptr<RequestScheduler> scheduler_;
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_completion_tokens_{0};
    std::atomic<uint64_t> total_cancelled_requests_{0};
    std::atomic<uint64_t> total_timed_out_requests_{0};
};

} // namespace llminfer
