#include "llminfer/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#include <toml++/toml.hpp>

namespace llminfer {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

Result<void> check_unknown_keys(
    const toml::table& tbl,
    const std::string& section,
    const std::set<std::string>& allowed) {
    for (const auto& [k, _] : tbl) {
        std::string key(k.str());
        if (allowed.find(key) == allowed.end()) {
            return Error::make(
                ErrorCode::InvalidConfig,
                "Unknown configuration key '" + (section.empty() ? key : section + "." + key) + "'",
                "Remove or correct the unrecognized configuration key");
        }
    }
    return Result<void>::success();
}

const char* safe_getenv(const char* name) {
    return std::getenv(name);
}

} // namespace

ModelLoadOptions AppConfig::to_load_options() const {
    ModelLoadOptions opts;
    opts.backend = runtime.backend;
    opts.device = model.device;
    opts.gpu_layers = model.gpu_layers;
    opts.tensor_split = model.tensor_split;
    opts.context_size = model.context_size;
    opts.batch_size = model.batch_size;
    opts.microbatch_size = model.microbatch_size;
    opts.threads = model.threads;
    opts.threads_batch = model.threads_batch;
    opts.flash_attention = model.flash_attention;
    opts.use_mmap = model.use_mmap;
    opts.use_mlock = model.use_mlock;
    opts.kv_cache_type_k = model.kv_cache_type_k;
    opts.kv_cache_type_v = model.kv_cache_type_v;
    opts.embeddings = model.embeddings;
    opts.allow_context_shift = model.allow_context_shift;
    opts.overflow_policy = model.overflow_policy;
    opts.chat_template_override = model.chat_template;
    opts.prefix_cache_policy = model.prefix_cache_policy;
    opts.mmproj_path = model.mmproj_path;
    opts.mmproj_use_gpu = model.mmproj_use_gpu;
    opts.draft_model_path = model.draft_model_path;
    opts.draft_max_tokens = model.draft_max_tokens;
    opts.draft_min_tokens = model.draft_min_tokens;
    opts.draft_gpu_layers = model.draft_gpu_layers;
    opts.max_parallel_sequences = model.max_parallel_sequences;
    return opts;
}

Result<BackendType> parse_backend_type(const std::string& s) {
    const auto l = to_lower(s);
    if (l == "auto") return BackendType::Auto;
    if (l == "gguf" || l == "llama" || l == "llama.cpp") return BackendType::GGUF;
    if (l == "mlx") return BackendType::MLX;
    return Error::make(ErrorCode::InvalidArgument,
                       "Unsupported backend '" + s + "'",
                       "Valid values are: auto, gguf, mlx", "backend");
}

Result<FlashAttentionMode> parse_flash_attention(const std::string& s) {
    const auto l = to_lower(s);
    if (l == "auto") return FlashAttentionMode::Auto;
    if (l == "on" || l == "true" || l == "enabled" || l == "1") return FlashAttentionMode::Enabled;
    if (l == "off" || l == "false" || l == "disabled" || l == "0") return FlashAttentionMode::Disabled;
    return Error::make(ErrorCode::InvalidArgument,
                       "Invalid flash_attention value '" + s + "'",
                       "Valid values are: auto, on, off", "flash_attention");
}

Result<ContextOverflowPolicy> parse_overflow_policy(const std::string& s) {
    const auto l = to_lower(s);
    if (l == "reject") return ContextOverflowPolicy::Reject;
    if (l == "truncate" || l == "truncate_oldest") return ContextOverflowPolicy::TruncateOldest;
    if (l == "shift") return ContextOverflowPolicy::Shift;
    return Error::make(ErrorCode::InvalidArgument,
                       "Invalid overflow_policy value '" + s + "'",
                       "Valid values are: reject, truncate, shift", "overflow_policy");
}

Result<PrefixCachePolicy> parse_prefix_cache_policy(const std::string& s) {
    const auto l = to_lower(s);
    if (l == "off" || l == "disabled" || l == "none") return PrefixCachePolicy::Off;
    if (l == "session" || l == "session_scoped" || l == "opt_in") return PrefixCachePolicy::SessionScoped;
    return Error::make(ErrorCode::InvalidArgument,
                       "Invalid prefix_cache_policy value '" + s + "'",
                       "Valid values are: off, session", "prefix_cache_policy");
}

Result<AppConfig> load_config_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return Error::make(ErrorCode::InvalidConfig,
                           "Cannot open configuration file: " + path);
    }
    // Bound config file size to 1 MiB to guard against malformed inputs.
    ifs.seekg(0, std::ios::end);
    const auto sz = ifs.tellg();
    if (sz < 0 || sz > 1024 * 1024) {
        return Error::make(ErrorCode::InvalidConfig,
                           "Configuration file exceeds 1 MiB size limit: " + path);
    }
    ifs.seekg(0, std::ios::beg);

    toml::table root;
    try {
        root = toml::parse(ifs, path);
    } catch (const toml::parse_error& e) {
        return Error::make(ErrorCode::InvalidConfig,
                           "Failed to parse TOML configuration",
                           e.what());
    }

    auto chk = check_unknown_keys(root, "", {
        "runtime", "model", "models", "sampling", "server", "security", "tls"
    });
    if (!chk.ok()) return chk.error();

    AppConfig cfg;

    if (auto* tbl = root["runtime"].as_table()) {
        auto r = check_unknown_keys(*tbl, "runtime", {
            "backend", "max_parallel_requests", "max_queued_requests",
            "log_level", "log_prompts", "model_search_dirs", "model_aliases", "mlx_worker_path",
            "max_resident_models", "memory_budget_bytes", "model_idle_timeout_seconds",
            "max_concurrent_loads", "model_load_timeout_seconds", "default_model_id",
            "allow_remote_image_urls"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["backend"].value<std::string>()) {
            auto b = parse_backend_type(*v);
            if (!b.ok()) return b.error();
            cfg.runtime.backend = b.value();
        }
        if (auto v = (*tbl)["max_parallel_requests"].value<int64_t>()) {
            if (*v < 1 || *v > 64) {
                return Error::make(ErrorCode::InvalidConfig, "runtime.max_parallel_requests must be in [1, 64]");
            }
            cfg.runtime.max_parallel_requests = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["max_queued_requests"].value<int64_t>()) {
            if (*v < 0 || *v > 10000) {
                return Error::make(ErrorCode::InvalidConfig, "runtime.max_queued_requests must be in [0, 10000]");
            }
            cfg.runtime.max_queued_requests = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["log_level"].value<std::string>()) cfg.runtime.log_level = *v;
        if (auto v = (*tbl)["log_prompts"].value<bool>()) cfg.runtime.log_prompts = *v;
        if (auto v = (*tbl)["mlx_worker_path"].value<std::string>()) cfg.runtime.mlx_worker_path = *v;
        if (auto* arr = (*tbl)["model_search_dirs"].as_array()) {
            for (const auto& elem : *arr) {
                if (auto s = elem.value<std::string>()) cfg.runtime.model_search_dirs.push_back(*s);
            }
        }
        if (auto* aliases = (*tbl)["model_aliases"].as_table()) {
            for (const auto& [k, v] : *aliases) {
                if (auto s = v.value<std::string>()) {
                    cfg.runtime.model_aliases[std::string(k.str())] = *s;
                }
            }
        }
        if (auto v = (*tbl)["max_resident_models"].value<int64_t>()) {
            if (*v < 1 || *v > 64) {
                return Error::make(ErrorCode::InvalidConfig, "runtime.max_resident_models must be in [1, 64]");
            }
            cfg.runtime.max_resident_models = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["memory_budget_bytes"].value<int64_t>()) {
            if (*v < 0) return Error::make(ErrorCode::InvalidConfig, "runtime.memory_budget_bytes must be >= 0");
            cfg.runtime.memory_budget_bytes = static_cast<uint64_t>(*v);
        }
        if (auto v = (*tbl)["model_idle_timeout_seconds"].value<int64_t>()) {
            if (*v < 0 || *v > 86400) {
                return Error::make(ErrorCode::InvalidConfig, "runtime.model_idle_timeout_seconds must be in [0, 86400]");
            }
            cfg.runtime.model_idle_timeout_seconds = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["max_concurrent_loads"].value<int64_t>()) {
            if (*v < 1 || *v > 8) return Error::make(ErrorCode::InvalidConfig, "runtime.max_concurrent_loads must be in [1, 8]");
            cfg.runtime.max_concurrent_loads = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["model_load_timeout_seconds"].value<int64_t>()) {
            if (*v < 5 || *v > 3600) return Error::make(ErrorCode::InvalidConfig, "runtime.model_load_timeout_seconds must be in [5, 3600]");
            cfg.runtime.model_load_timeout_seconds = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["default_model_id"].value<std::string>()) cfg.runtime.default_model_id = *v;
        if (auto v = (*tbl)["allow_remote_image_urls"].value<bool>()) cfg.runtime.allow_remote_image_urls = *v;
    }

    if (auto* arr = root["models"].as_array()) {
        for (const auto& elem : *arr) {
            auto* mt = elem.as_table();
            if (!mt) return Error::make(ErrorCode::InvalidConfig, "Each [[models]] entry must be a TOML table");
            auto mr = check_unknown_keys(*mt, "models", {
                "id", "aliases", "path", "backend", "mmproj_path", "mmproj_use_gpu",
                "draft_model_path", "draft_max_tokens", "context_size", "gpu_layers",
                "max_parallel_sequences", "embeddings", "pinned", "preload", "idle_timeout_seconds"
            });
            if (!mr.ok()) return mr.error();
            RegisteredModelConfig rmc;
            if (auto v = (*mt)["id"].value<std::string>()) rmc.id = *v;
            if (auto v = (*mt)["path"].value<std::string>()) rmc.path = *v;
            if (rmc.id.empty() || rmc.path.empty()) {
                return Error::make(ErrorCode::InvalidConfig, "Each [[models]] entry requires non-empty 'id' and 'path'");
            }
            if (auto* a = (*mt)["aliases"].as_array()) {
                for (const auto& ae : *a) {
                    if (auto s = ae.value<std::string>()) rmc.aliases.push_back(*s);
                }
            }
            if (auto v = (*mt)["backend"].value<std::string>()) {
                auto b = parse_backend_type(*v);
                if (!b.ok()) return b.error();
                rmc.backend = b.value();
            }
            if (auto v = (*mt)["mmproj_path"].value<std::string>()) rmc.mmproj_path = *v;
            if (auto v = (*mt)["mmproj_use_gpu"].value<bool>()) rmc.mmproj_use_gpu = *v;
            if (auto v = (*mt)["draft_model_path"].value<std::string>()) rmc.draft_model_path = *v;
            if (auto v = (*mt)["draft_max_tokens"].value<int64_t>()) rmc.draft_max_tokens = static_cast<int32_t>(std::clamp<int64_t>(*v, 1, 32));
            if (auto v = (*mt)["context_size"].value<int64_t>()) rmc.context_size = static_cast<uint32_t>(std::clamp<int64_t>(*v, 0, 1048576));
            if (auto v = (*mt)["gpu_layers"].value<int64_t>()) rmc.gpu_layers = static_cast<int32_t>(*v);
            if (auto v = (*mt)["max_parallel_sequences"].value<int64_t>()) rmc.max_parallel_sequences = static_cast<uint32_t>(std::clamp<int64_t>(*v, 1, 16));
            if (auto v = (*mt)["embeddings"].value<bool>()) rmc.embeddings = *v;
            if (auto v = (*mt)["pinned"].value<bool>()) rmc.pinned = *v;
            if (auto v = (*mt)["preload"].value<bool>()) rmc.preload = *v;
            if (auto v = (*mt)["idle_timeout_seconds"].value<int64_t>()) rmc.idle_timeout_seconds = static_cast<uint32_t>(std::clamp<int64_t>(*v, 0, 86400));
            cfg.runtime.registered_models.push_back(std::move(rmc));
        }
    }

    if (auto* tbl = root["model"].as_table()) {
        auto r = check_unknown_keys(*tbl, "model", {
            "alias", "path", "context_size", "gpu_layers", "device", "tensor_split",
            "batch_size", "microbatch_size", "threads", "threads_batch",
            "flash_attention", "use_mmap", "use_mlock", "kv_cache_type_k", "kv_cache_type_v",
            "allow_context_shift", "overflow_policy", "chat_template", "embeddings", "prefix_cache_policy",
            "mmproj_path", "mmproj_use_gpu", "draft_model_path", "draft_max_tokens", "draft_min_tokens",
            "draft_gpu_layers", "max_parallel_sequences"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["alias"].value<std::string>()) cfg.model.alias = *v;
        if (auto v = (*tbl)["path"].value<std::string>()) cfg.model.path = *v;
        if (auto v = (*tbl)["device"].value<std::string>()) cfg.model.device = *v;
        if (auto v = (*tbl)["context_size"].value<int64_t>()) {
            if (*v < 0 || *v > 1048576) {
                return Error::make(ErrorCode::InvalidConfig, "model.context_size must be in [0, 1048576]");
            }
            cfg.model.context_size = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["gpu_layers"].value<int64_t>()) {
            if (*v < -1 || *v > 10000) {
                return Error::make(ErrorCode::InvalidConfig, "model.gpu_layers must be >= -1");
            }
            cfg.model.gpu_layers = static_cast<int32_t>(*v);
        }
        if (auto* arr = (*tbl)["tensor_split"].as_array()) {
            for (const auto& elem : *arr) {
                if (auto d = elem.value<double>()) cfg.model.tensor_split.push_back(static_cast<float>(*d));
            }
        }
        if (auto v = (*tbl)["batch_size"].value<int64_t>()) {
            if (*v < 1 || *v > 65536) return Error::make(ErrorCode::InvalidConfig, "model.batch_size out of range");
            cfg.model.batch_size = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["microbatch_size"].value<int64_t>()) {
            if (*v < 1 || *v > 65536) return Error::make(ErrorCode::InvalidConfig, "model.microbatch_size out of range");
            cfg.model.microbatch_size = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["threads"].value<int64_t>()) {
            if (*v < 0 || *v > 1024) return Error::make(ErrorCode::InvalidConfig, "model.threads out of range");
            cfg.model.threads = static_cast<int32_t>(*v);
        }
        if (auto v = (*tbl)["threads_batch"].value<int64_t>()) {
            if (*v < 0 || *v > 1024) return Error::make(ErrorCode::InvalidConfig, "model.threads_batch out of range");
            cfg.model.threads_batch = static_cast<int32_t>(*v);
        }
        if (auto v = (*tbl)["flash_attention"].value<std::string>()) {
            auto fa = parse_flash_attention(*v);
            if (!fa.ok()) return fa.error();
            cfg.model.flash_attention = fa.value();
        } else if (auto vb = (*tbl)["flash_attention"].value<bool>()) {
            cfg.model.flash_attention = *vb ? FlashAttentionMode::Enabled : FlashAttentionMode::Disabled;
        }
        if (auto v = (*tbl)["use_mmap"].value<bool>()) cfg.model.use_mmap = *v;
        if (auto v = (*tbl)["use_mlock"].value<bool>()) cfg.model.use_mlock = *v;
        if (auto v = (*tbl)["kv_cache_type_k"].value<std::string>()) cfg.model.kv_cache_type_k = *v;
        if (auto v = (*tbl)["kv_cache_type_v"].value<std::string>()) cfg.model.kv_cache_type_v = *v;
        if (auto v = (*tbl)["allow_context_shift"].value<bool>()) cfg.model.allow_context_shift = *v;
        if (auto v = (*tbl)["overflow_policy"].value<std::string>()) {
            auto p = parse_overflow_policy(*v);
            if (!p.ok()) return p.error();
            cfg.model.overflow_policy = p.value();
        }
        if (auto v = (*tbl)["chat_template"].value<std::string>()) cfg.model.chat_template = *v;
        if (auto v = (*tbl)["embeddings"].value<bool>()) cfg.model.embeddings = *v;
        if (auto v = (*tbl)["prefix_cache_policy"].value<std::string>()) {
            auto p = parse_prefix_cache_policy(*v);
            if (!p.ok()) {
                return Error::make(ErrorCode::InvalidConfig, p.error().message, p.error().detail, p.error().param);
            }
            cfg.model.prefix_cache_policy = p.value();
        } else if ((*tbl).contains("prefix_cache_policy")) {
            return Error::make(ErrorCode::InvalidConfig,
                               "model.prefix_cache_policy must be a string ('off' or 'session')");
        }
    }

    if (auto* tbl = root["sampling"].as_table()) {
        auto r = check_unknown_keys(*tbl, "sampling", {
            "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n",
            "frequency_penalty", "presence_penalty", "seed", "max_tokens", "stop_sequences"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["temperature"].value<double>()) cfg.sampling.temperature = static_cast<float>(*v);
        if (auto v = (*tbl)["top_k"].value<int64_t>()) cfg.sampling.top_k = static_cast<int32_t>(*v);
        if (auto v = (*tbl)["top_p"].value<double>()) cfg.sampling.top_p = static_cast<float>(*v);
        if (auto v = (*tbl)["min_p"].value<double>()) cfg.sampling.min_p = static_cast<float>(*v);
        if (auto v = (*tbl)["repeat_penalty"].value<double>()) cfg.sampling.repeat_penalty = static_cast<float>(*v);
        if (auto v = (*tbl)["repeat_last_n"].value<int64_t>()) cfg.sampling.repeat_last_n = static_cast<int32_t>(*v);
        if (auto v = (*tbl)["frequency_penalty"].value<double>()) cfg.sampling.frequency_penalty = static_cast<float>(*v);
        if (auto v = (*tbl)["presence_penalty"].value<double>()) cfg.sampling.presence_penalty = static_cast<float>(*v);
        if (auto v = (*tbl)["seed"].value<int64_t>()) {
            if (*v >= 0) cfg.sampling.seed = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["max_tokens"].value<int64_t>()) cfg.sampling.max_tokens = static_cast<int32_t>(*v);
        if (auto* arr = (*tbl)["stop_sequences"].as_array()) {
            for (const auto& elem : *arr) {
                if (auto s = elem.value<std::string>()) cfg.sampling.stop_sequences.push_back(*s);
            }
        }
    }

    if (auto* tbl = root["server"].as_table()) {
        auto r = check_unknown_keys(*tbl, "server", {
            "enabled", "host", "port", "max_request_bytes", "max_header_bytes",
            "max_connections", "request_timeout_seconds", "idle_timeout_seconds",
            "rate_limit_rpm", "rate_limit_burst", "metrics_enabled",
            "cors_enabled", "cors_allowed_origins",
            "allow_cleartext_behind_trusted_proxy", "trusted_proxies", "enable_prefix_cache"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["enabled"].value<bool>()) cfg.server.enabled = *v;
        if (auto v = (*tbl)["host"].value<std::string>()) cfg.server.host = *v;
        if (auto v = (*tbl)["port"].value<int64_t>()) {
            if (*v < 0 || *v > 65535) return Error::make(ErrorCode::InvalidConfig, "server.port must be in [0, 65535]");
            cfg.server.port = static_cast<uint16_t>(*v);
        }
        if (auto v = (*tbl)["max_request_bytes"].value<int64_t>()) {
            if (*v < 1024 || *v > 64 * 1024 * 1024) {
                return Error::make(ErrorCode::InvalidConfig, "server.max_request_bytes must be in [1024, 67108864]");
            }
            cfg.server.max_request_bytes = static_cast<size_t>(*v);
        }
        if (auto v = (*tbl)["max_header_bytes"].value<int64_t>()) {
            if (*v < 1024 || *v > 1024 * 1024) {
                return Error::make(ErrorCode::InvalidConfig, "server.max_header_bytes out of range");
            }
            cfg.server.max_header_bytes = static_cast<size_t>(*v);
        }
        if (auto v = (*tbl)["max_connections"].value<int64_t>()) {
            if (*v < 1 || *v > 4096) return Error::make(ErrorCode::InvalidConfig, "server.max_connections out of range");
            cfg.server.max_connections = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["request_timeout_seconds"].value<int64_t>()) {
            if (*v < 1 || *v > 86400) return Error::make(ErrorCode::InvalidConfig, "server.request_timeout_seconds out of range");
            cfg.server.request_timeout_seconds = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["idle_timeout_seconds"].value<int64_t>()) {
            if (*v < 1 || *v > 3600) return Error::make(ErrorCode::InvalidConfig, "server.idle_timeout_seconds out of range");
            cfg.server.idle_timeout_seconds = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["rate_limit_rpm"].value<int64_t>()) {
            if (*v < 0 || *v > 1000000) return Error::make(ErrorCode::InvalidConfig, "server.rate_limit_rpm out of range");
            cfg.server.rate_limit_rpm = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["rate_limit_burst"].value<int64_t>()) {
            if (*v < 1 || *v > 100000) return Error::make(ErrorCode::InvalidConfig, "server.rate_limit_burst out of range");
            cfg.server.rate_limit_burst = static_cast<uint32_t>(*v);
        }
        if (auto v = (*tbl)["metrics_enabled"].value<bool>()) cfg.server.metrics_enabled = *v;
        if (auto v = (*tbl)["cors_enabled"].value<bool>()) cfg.server.cors_enabled = *v;
        if (auto* arr = (*tbl)["cors_allowed_origins"].as_array()) {
            for (const auto& elem : *arr) {
                if (auto s = elem.value<std::string>()) cfg.server.cors_allowed_origins.push_back(*s);
            }
        }
        if (auto v = (*tbl)["allow_cleartext_behind_trusted_proxy"].value<bool>()) {
            cfg.server.allow_cleartext_behind_trusted_proxy = *v;
        }
        if (auto* arr = (*tbl)["trusted_proxies"].as_array()) {
            for (const auto& elem : *arr) {
                if (auto s = elem.value<std::string>()) cfg.server.trusted_proxies.push_back(*s);
            }
        }
        if (auto v = (*tbl)["enable_prefix_cache"].value<bool>()) {
            cfg.server.enable_prefix_cache = *v;
        } else if ((*tbl).contains("enable_prefix_cache")) {
            return Error::make(ErrorCode::InvalidConfig, "server.enable_prefix_cache must be a boolean");
        }
    }

    if (auto* tbl = root["security"].as_table()) {
        auto r = check_unknown_keys(*tbl, "security", {
            "authentication", "api_key_file", "api_key_env", "allow_model_path_in_api"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["authentication"].value<std::string>()) {
            cfg.security.authentication = to_lower(*v);
        } else if (tbl->contains("authentication")) {
            return Error::make(ErrorCode::InvalidConfig, "security.authentication must be a string");
        }
        if (auto v = (*tbl)["api_key_file"].value<std::string>()) cfg.security.api_key_file = *v;
        if (auto v = (*tbl)["api_key_env"].value<std::string>()) cfg.security.api_key_env = *v;
        // Older configs explicitly disabled paths. Accept that safe setting only.
        if (tbl->contains("allow_model_path_in_api") &&
            (*tbl)["allow_model_path_in_api"].value<bool>().value_or(true)) {
            return Error::make(ErrorCode::InvalidConfig, "API model paths cannot be enabled");
        }
    }

    if (auto* tbl = root["tls"].as_table()) {
        auto r = check_unknown_keys(*tbl, "tls", {
            "enabled", "certificate_file", "private_key_file", "ca_chain_file", "min_version"
        });
        if (!r.ok()) return r.error();

        if (auto v = (*tbl)["enabled"].value<bool>()) cfg.tls.enabled = *v;
        if (auto v = (*tbl)["certificate_file"].value<std::string>()) cfg.tls.certificate_file = *v;
        if (auto v = (*tbl)["private_key_file"].value<std::string>()) cfg.tls.private_key_file = *v;
        if (auto v = (*tbl)["ca_chain_file"].value<std::string>()) cfg.tls.ca_chain_file = *v;
        if (auto v = (*tbl)["min_version"].value<std::string>()) cfg.tls.min_version = *v;
    }

    if (!cfg.model.alias.empty() && !cfg.model.path.empty()) {
        cfg.runtime.model_aliases[cfg.model.alias] = cfg.model.path;
    }

    auto val = validate_config(cfg);
    if (!val.ok()) return val.error();
    return cfg;
}

Result<void> apply_env_overrides(AppConfig& cfg) {
    if (const char* v = safe_getenv("LLMINFER_BACKEND")) {
        auto b = parse_backend_type(v);
        if (!b.ok()) return b.error();
        cfg.runtime.backend = b.value();
    }
    if (const char* v = safe_getenv("LLMINFER_LOG_LEVEL")) {
        cfg.runtime.log_level = v;
    }
    if (const char* v = safe_getenv("LLMINFER_MODEL")) {
        cfg.model.path = v;
    }
    if (const char* v = safe_getenv("LLMINFER_HOST")) {
        cfg.server.host = v;
    }
    if (const char* v = safe_getenv("LLMINFER_PORT")) {
        try {
            int p = std::stoi(v);
            if (p < 0 || p > 65535) {
                return Error::make(ErrorCode::InvalidConfig, "LLMINFER_PORT out of range [0, 65535]");
            }
            cfg.server.port = static_cast<uint16_t>(p);
        } catch (...) {
            return Error::make(ErrorCode::InvalidConfig, "LLMINFER_PORT must be an integer");
        }
    }
    if (const char* v = safe_getenv("LLMINFER_API_KEY_FILE")) {
        cfg.security.api_key_file = v;
    }
    if (const char* v = safe_getenv("LLMINFER_MLX_WORKER")) {
        cfg.runtime.mlx_worker_path = v;
    }
    if (const char* v = safe_getenv("LLMINFER_PREFIX_CACHE_POLICY")) {
        auto p = parse_prefix_cache_policy(v);
        if (!p.ok()) return Error::make(ErrorCode::InvalidConfig, p.error().message, p.error().detail, p.error().param);
        cfg.model.prefix_cache_policy = p.value();
    }
    if (const char* v = safe_getenv("LLMINFER_ENABLE_PREFIX_CACHE")) {
        const auto l = to_lower(v);
        if (l == "1" || l == "true" || l == "on" || l == "yes") {
            cfg.server.enable_prefix_cache = true;
        } else if (l == "0" || l == "false" || l == "off" || l == "no") {
            cfg.server.enable_prefix_cache = false;
        } else {
            return Error::make(ErrorCode::InvalidConfig, "LLMINFER_ENABLE_PREFIX_CACHE must be a boolean");
        }
    }
    if (const char* v = safe_getenv("LLMINFER_MODEL_DIRS")) {
        std::stringstream ss(v);
        std::string item;
        while (std::getline(ss, item, ':')) {
            if (!item.empty()) cfg.runtime.model_search_dirs.push_back(item);
        }
    }
    return Result<void>::success();
}

Result<void> validate_sampling_params(const SamplingParams& sp) {
    if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f || sp.temperature > 5.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "temperature must be in [0.0, 5.0]", {}, "temperature");
    }
    if (sp.top_k < 0 || sp.top_k > 1000000) {
        return Error::make(ErrorCode::InvalidArgument,
                           "top_k must be >= 0", {}, "top_k");
    }
    if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "top_p must be in (0.0, 1.0]", {}, "top_p");
    }
    if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "min_p must be in [0.0, 1.0]", {}, "min_p");
    }
    if (!std::isfinite(sp.repeat_penalty) || sp.repeat_penalty <= 0.0f || sp.repeat_penalty > 10.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "repeat_penalty must be in (0.0, 10.0]", {}, "repeat_penalty");
    }
    if (sp.repeat_last_n < -1 || sp.repeat_last_n > 1048576) {
        return Error::make(ErrorCode::InvalidArgument,
                           "repeat_last_n out of range", {}, "repeat_last_n");
    }
    if (!std::isfinite(sp.frequency_penalty) || sp.frequency_penalty < -2.0f || sp.frequency_penalty > 2.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "frequency_penalty must be in [-2.0, 2.0]", {}, "frequency_penalty");
    }
    if (!std::isfinite(sp.presence_penalty) || sp.presence_penalty < -2.0f || sp.presence_penalty > 2.0f) {
        return Error::make(ErrorCode::InvalidArgument,
                           "presence_penalty must be in [-2.0, 2.0]", {}, "presence_penalty");
    }
    if (sp.max_tokens < 1 || sp.max_tokens > 1048576) {
        return Error::make(ErrorCode::InvalidArgument,
                           "max_tokens must be in [1, 1048576]", {}, "max_tokens");
    }
    if (sp.stop_sequences.size() > 32) {
        return Error::make(ErrorCode::InvalidArgument,
                           "At most 32 stop sequences are supported", {}, "stop");
    }
    return Result<void>::success();
}

Result<AuthMode> parse_auth_mode(const std::string& value) {
    const auto mode = to_lower(value);
    if (mode == "required") return AuthMode::Required;
    if (mode == "none") return AuthMode::None;
    return Error::make(ErrorCode::InvalidConfig, "security.authentication must be 'required' or 'none'");
}

Result<void> validate_config(const AppConfig& cfg) {
    auto sp = validate_sampling_params(cfg.sampling);
    if (!sp.ok()) return sp;

    if (cfg.model.microbatch_size > cfg.model.batch_size) {
        return Error::make(ErrorCode::InvalidConfig,
                           "model.microbatch_size (" + std::to_string(cfg.model.microbatch_size) +
                           ") cannot exceed model.batch_size (" + std::to_string(cfg.model.batch_size) + ")");
    }
    auto auth = parse_auth_mode(cfg.security.authentication);
    if (!auth.ok()) return auth.error();
    if (cfg.tls.min_version != "1.2" && cfg.tls.min_version != "1.3") {
        return Error::make(ErrorCode::InvalidConfig,
                           "tls.min_version must be '1.2' or '1.3'");
    }
    static const std::set<std::string> kValidKvTypes = {"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"};
    if (kValidKvTypes.find(to_lower(cfg.model.kv_cache_type_k)) == kValidKvTypes.end()) {
        return Error::make(ErrorCode::InvalidConfig,
                           "Unsupported kv_cache_type_k: " + cfg.model.kv_cache_type_k);
    }
    if (kValidKvTypes.find(to_lower(cfg.model.kv_cache_type_v)) == kValidKvTypes.end()) {
        return Error::make(ErrorCode::InvalidConfig,
                           "Unsupported kv_cache_type_v: " + cfg.model.kv_cache_type_v);
    }
    return Result<void>::success();
}

} // namespace llminfer
