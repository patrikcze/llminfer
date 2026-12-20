#pragma once

#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "llminfer/config.hpp"
#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct DiscoveredModel {
    std::string id;
    std::string alias;
    std::string path;
    ModelFormat format = ModelFormat::Unknown;
    uint64_t size_bytes = 0;
    bool is_sharded = false;
    uint32_t shard_count = 1;
    std::string source; // "registry", "alias", "search_dir", "hf_cache", "explicit"
};

struct ModelRegistryEntry {
    std::string id;
    std::vector<std::string> aliases;
    BackendType backend = BackendType::Auto;
    std::string canonical_path;
    ModelFormat format = ModelFormat::Unknown;
    std::string architecture;
    std::string quantization;
    ModelLoadOptions load_options;
    bool pinned = false;
    bool preload = false;
    uint32_t idle_timeout_seconds = 0; // 0 = inherit runtime default
    // Memory accounting (clearly distinguishing estimated, reserved, and measured)
    uint64_t estimated_memory_bytes = 0;
    uint64_t reserved_memory_bytes = 0;
    uint64_t measured_memory_bytes = 0;
    // Lifecycle state machine & residency telemetry
    ModelResidencyState state = ModelResidencyState::Registered;
    std::chrono::steady_clock::time_point last_access{};
    uint32_t active_leases = 0;
    uint64_t load_count = 0;
    uint64_t failure_count = 0;
    double last_load_ms = 0.0;
    std::string last_error;
};

struct ShardValidationResult {
    bool is_sharded = false;
    uint32_t shard_index = 1;
    uint32_t shard_count = 1;
    std::string prefix;
    std::vector<std::string> shard_paths;
    uint64_t total_size_bytes = 0;
};

// Detects and validates GGUF split shard files matching `<prefix>-NNNNN-of-MMMMM.gguf`.
// Verifies every shard 1..M exists, is readable, has valid GGUF magic, and non-zero size.
Result<ShardValidationResult> validate_gguf_shards(const std::string& file_path);

// Inspects a GGUF file (or sharded GGUF) using bounded metadata parsing (without allocating weights).
Result<ModelMetadata> inspect_gguf_file(const std::string& file_path);

// Inspects an MLX model directory (config.json, tokenizer files, safetensors weights) with bounded parsing.
Result<ModelMetadata> inspect_mlx_directory(const std::string& dir_path);

// Inspects either GGUF or MLX path based on actual file/directory content (not extension alone).
Result<ModelMetadata> inspect_model_path(const std::string& path);

class ModelManager {
public:
    ModelManager() = default;

    void set_search_dirs(std::vector<std::string> dirs);
    void set_aliases(std::map<std::string, std::string> aliases);
    void add_alias(const std::string& alias, const std::string& path);
    void enable_hf_cache_discovery(bool enabled) { discover_hf_cache_ = enabled; }

    // Lists all discovered local models (aliases, search dirs, HF cache snapshots).
    std::vector<DiscoveredModel> list_models() const;

    // Resolves a model identifier (alias, discovered ID, or explicit path if allowed).
    // When allow_filesystem_path == false (e.g., REST API clients), rejects arbitrary paths
    // and only resolves registered aliases/loaded/discovered model IDs.
    Result<DiscoveredModel> resolve_model(
        const std::string& identifier,
        bool allow_filesystem_path) const;

    // Inspects metadata for a resolved model identifier.
    Result<ModelMetadata> inspect(const std::string& identifier, bool allow_filesystem_path) const;

    // Thread-safe multi-model registry operations (Phase IV).
    Result<void> register_model(const RegisteredModelConfig& cfg, const ModelLoadOptions& base_opts = {});
    bool unregister_model(const std::string& id);
    std::optional<ModelRegistryEntry> find_registered(const std::string& id_or_alias) const;
    std::vector<ModelRegistryEntry> list_registered() const;
    void set_entry_state(
        const std::string& id,
        ModelResidencyState state,
        uint64_t reserved_bytes = 0,
        uint64_t measured_bytes = 0,
        double load_ms = 0.0,
        const std::string& error_msg = {});
    void update_entry_leases(const std::string& id, uint32_t active_leases, bool touch_access = true);
    void set_entry_idle_timeout(const std::string& id, uint32_t idle_timeout_seconds);
    std::vector<std::string> select_lru_eviction_candidates(const std::string& exclude_id = {}) const;

private:
    mutable std::mutex registry_mu_;
    std::vector<std::string> search_dirs_;
    std::map<std::string, std::string> aliases_;
    std::map<std::string, ModelRegistryEntry> registry_;
    std::map<std::string, std::string> alias_to_id_;
    bool discover_hf_cache_ = true;
};

} // namespace llminfer
