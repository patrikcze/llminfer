#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct RegisteredModelConfig {
    std::string id;
    std::vector<std::string> aliases;
    std::string path;
    BackendType backend = BackendType::Auto;
    std::string mmproj_path;
    bool mmproj_use_gpu = true;
    std::string draft_model_path;
    int32_t draft_max_tokens = 5;
    uint32_t context_size = 0;
    int32_t gpu_layers = -1;
    uint32_t max_parallel_sequences = 1;
    bool embeddings = false;
    bool pinned = false;
    bool preload = false;
    uint32_t idle_timeout_seconds = 0; // 0 = inherit runtime default
};

struct RuntimeConfig {
    BackendType backend = BackendType::Auto;
    uint32_t max_parallel_requests = 1;
    uint32_t max_queued_requests = 16;
    std::string log_level = "info";
    bool log_prompts = false; // MUST default to false
    std::vector<std::string> model_search_dirs;
    std::map<std::string, std::string> model_aliases;
    std::string mlx_worker_path;
    // Phase IV: Multi-model residency & memory budgeting
    uint32_t max_resident_models = 4;
    uint64_t memory_budget_bytes = 0; // 0 = conservative auto (75% of system/unified RAM)
    uint32_t model_idle_timeout_seconds = 600;
    uint32_t max_concurrent_loads = 1;
    uint32_t model_load_timeout_seconds = 300;
    std::string default_model_id;
    std::vector<RegisteredModelConfig> registered_models;
    // Phase IV: Media security (remote image URL fetching MUST default to false)
    bool allow_remote_image_urls = false;
};

struct ModelConfig {
    std::string alias;
    std::string path;
    uint32_t context_size = 0; // 0 = model/runtime default
    int32_t gpu_layers = -1;
    std::string device;
    std::vector<float> tensor_split;
    uint32_t batch_size = 512;
    uint32_t microbatch_size = 256;
    int32_t threads = 0;
    int32_t threads_batch = 0;
    FlashAttentionMode flash_attention = FlashAttentionMode::Auto;
    bool use_mmap = true;
    bool use_mlock = false;
    std::string kv_cache_type_k = "f16";
    std::string kv_cache_type_v = "f16";
    bool allow_context_shift = false;
    ContextOverflowPolicy overflow_policy = ContextOverflowPolicy::Reject;
    std::string chat_template;
    bool embeddings = false;
    PrefixCachePolicy prefix_cache_policy = PrefixCachePolicy::SessionScoped;
    std::string mmproj_path;
    bool mmproj_use_gpu = true;
    std::string draft_model_path;
    int32_t draft_max_tokens = 5;
    int32_t draft_min_tokens = 1;
    int32_t draft_gpu_layers = -1;
    uint32_t max_parallel_sequences = 1;
};

struct ServerConfig {
    bool enabled = false;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    size_t max_request_bytes = 1048576; // 1 MiB
    size_t max_header_bytes = 16384;    // 16 KiB
    uint32_t max_connections = 64;
    uint32_t request_timeout_seconds = 300;
    uint32_t idle_timeout_seconds = 60;
    uint32_t rate_limit_rpm = 120;
    uint32_t rate_limit_burst = 20;
    bool metrics_enabled = false;
    bool cors_enabled = false;
    std::vector<std::string> cors_allowed_origins;
    bool allow_cleartext_behind_trusted_proxy = false;
    std::vector<std::string> trusted_proxies;
    bool enable_prefix_cache = false;
};

enum class AuthMode { Required, None };
Result<AuthMode> parse_auth_mode(const std::string& value);

struct SecurityConfig {
    std::string authentication = "required"; // "required" | "none" (loopback-only)
    std::string api_key_file;
    std::string api_key_env = "LLMINFER_API_KEY";
};

struct TlsConfig {
    bool enabled = false;
    std::string certificate_file;
    std::string private_key_file;
    std::string ca_chain_file;
    std::string min_version = "1.2"; // "1.2" | "1.3"
};

struct AppConfig {
    RuntimeConfig runtime;
    ModelConfig model;
    SamplingParams sampling;
    ServerConfig server;
    SecurityConfig security;
    TlsConfig tls;

    ModelLoadOptions to_load_options() const;
};

// Loads TOML config file with strict unknown-key rejection and range validation.
Result<AppConfig> load_config_file(const std::string& path);

// Applies environment variables (precedence: CLI > env > file > defaults).
Result<void> apply_env_overrides(AppConfig& cfg);

// Validates all ranges, types, and cross-field constraints.
Result<void> validate_config(const AppConfig& cfg);

// Validates sampling parameters independently (for per-request API/CLI checks).
Result<void> validate_sampling_params(const SamplingParams& sp);

// Parses string enums with strict error reporting.
Result<BackendType> parse_backend_type(const std::string& s);
Result<FlashAttentionMode> parse_flash_attention(const std::string& s);
Result<ContextOverflowPolicy> parse_overflow_policy(const std::string& s);
Result<PrefixCachePolicy> parse_prefix_cache_policy(const std::string& s);

} // namespace llminfer
