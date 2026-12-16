#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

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
    std::string source; // "alias", "search_dir", "hf_cache", "explicit"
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

private:
    std::vector<std::string> search_dirs_;
    std::map<std::string, std::string> aliases_;
    bool discover_hf_cache_ = true;
};

} // namespace llminfer
