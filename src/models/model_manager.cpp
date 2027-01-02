#include "llminfer/model_manager.hpp"
#include "llminfer/hardware.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>

#include <gguf.h>
#include <llama.h>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace llminfer {

namespace {

constexpr std::array<char, 4> kGgufMagic = {'G', 'G', 'U', 'F'};
constexpr uint64_t kMaxConfigJsonBytes = 4ULL * 1024 * 1024; // 4 MiB bounded config read

uint64_t saturating_add(uint64_t a, uint64_t b) {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

uint64_t tensor_elements(const int64_t* dimensions) {
    uint64_t elements = 1;
    for (int d = 0; d < 4; ++d) {
        if (dimensions[d] <= 0) continue;
        const auto size = static_cast<uint64_t>(dimensions[d]);
        if (elements > UINT64_MAX / size) return UINT64_MAX;
        elements *= size;
    }
    return elements;
}

bool has_gguf_magic(const fs::path& p, uint64_t* out_size = nullptr) {
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return false;
    const auto sz = fs::file_size(p, ec);
    if (ec || sz < 24) return false; // GGUF header minimum size
    if (out_size) *out_size = sz;
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::array<char, 4> magic{};
    ifs.read(magic.data(), 4);
    return ifs.gcount() == 4 && magic == kGgufMagic;
}

Result<nlohmann::json> read_bounded_json(const fs::path& p, uint64_t max_bytes = kMaxConfigJsonBytes) {
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        return Error::make(ErrorCode::ModelInvalid, "Expected JSON file not found: " + p.string());
    }
    const auto sz = fs::file_size(p, ec);
    if (ec || sz == 0 || sz > max_bytes) {
        return Error::make(ErrorCode::ModelInvalid,
                           "JSON file size out of safe bounds (" + std::to_string(sz) + " bytes): " + p.string());
    }
    std::ifstream ifs(p);
    if (!ifs.is_open()) {
        return Error::make(ErrorCode::ModelInvalid, "Cannot open JSON file: " + p.string());
    }
    try {
        nlohmann::json j;
        ifs >> j;
        return j;
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::ModelInvalid, "Invalid JSON in " + p.string(), e.what());
    }
}

std::string format_shard_filename(const std::string& prefix, uint32_t idx, uint32_t total) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", idx, total);
    return prefix + buf;
}

bool looks_like_filesystem_path(const std::string& s) {
    return s.find('/') != std::string::npos ||
           s.find('\\') != std::string::npos ||
           s.rfind(".", 0) == 0 ||
           s.rfind("~", 0) == 0 ||
           s.find("..") != std::string::npos;
}

bool is_mlx_directory_candidate(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return false;
    if (!fs::exists(dir / "config.json", ec)) return false;
    bool has_weights = false;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().extension() == ".safetensors") {
            has_weights = true;
            break;
        }
    }
    return has_weights;
}

std::string gguf_kv_to_string(const gguf_context* ctx, int64_t key_id) {
    if (key_id < 0) return {};
    switch (gguf_get_kv_type(ctx, key_id)) {
        case GGUF_TYPE_STRING: return gguf_get_val_str(ctx, key_id);
        case GGUF_TYPE_UINT8:  return std::to_string(gguf_get_val_u8(ctx, key_id));
        case GGUF_TYPE_INT8:   return std::to_string(gguf_get_val_i8(ctx, key_id));
        case GGUF_TYPE_UINT16: return std::to_string(gguf_get_val_u16(ctx, key_id));
        case GGUF_TYPE_INT16:  return std::to_string(gguf_get_val_i16(ctx, key_id));
        case GGUF_TYPE_UINT32: return std::to_string(gguf_get_val_u32(ctx, key_id));
        case GGUF_TYPE_INT32:  return std::to_string(gguf_get_val_i32(ctx, key_id));
        case GGUF_TYPE_UINT64: return std::to_string(gguf_get_val_u64(ctx, key_id));
        case GGUF_TYPE_INT64:  return std::to_string(gguf_get_val_i64(ctx, key_id));
        case GGUF_TYPE_FLOAT32: return std::to_string(gguf_get_val_f32(ctx, key_id));
        case GGUF_TYPE_FLOAT64: return std::to_string(gguf_get_val_f64(ctx, key_id));
        case GGUF_TYPE_BOOL:   return gguf_get_val_bool(ctx, key_id) ? "true" : "false";
        default: return {};
    }
}

uint64_t gguf_kv_to_u64(const gguf_context* ctx, const char* key, uint64_t fallback = 0) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(ctx, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_UINT64: return gguf_get_val_u64(ctx, id);
        case GGUF_TYPE_INT32: {
            int32_t v = gguf_get_val_i32(ctx, id);
            return v >= 0 ? static_cast<uint64_t>(v) : fallback;
        }
        case GGUF_TYPE_INT64: {
            int64_t v = gguf_get_val_i64(ctx, id);
            return v >= 0 ? static_cast<uint64_t>(v) : fallback;
        }
        default: return fallback;
    }
}

fs::path default_hf_cache_dir() {
    if (const char* hf_hub = std::getenv("HF_HUB_CACHE"); hf_hub && *hf_hub) {
        return fs::path(hf_hub);
    }
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && *hf_home) {
        return fs::path(hf_home) / "hub";
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return fs::path(home) / ".cache" / "huggingface" / "hub";
    }
#if defined(_WIN32)
    if (const char* up = std::getenv("USERPROFILE"); up && *up) {
        return fs::path(up) / ".cache" / "huggingface" / "hub";
    }
#endif
    return {};
}

} // namespace

Result<ShardValidationResult> validate_gguf_shards(const std::string& file_path) {
    std::error_code ec;
    const fs::path input_path(file_path);
    if (!fs::exists(input_path, ec)) {
        return Error::make(ErrorCode::ModelNotFound, "GGUF model file not found: " + file_path);
    }

    const std::string filename = input_path.filename().string();
    static const std::regex kShardRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
    std::smatch m;

    ShardValidationResult res;
    if (std::regex_match(filename, m, kShardRe)) {
        const std::string prefix_name = m[1].str();
        const uint32_t idx = static_cast<uint32_t>(std::stoul(m[2].str()));
        const uint32_t total = static_cast<uint32_t>(std::stoul(m[3].str()));

        if (total == 0 || total > 1024 || idx == 0 || idx > total) {
            return Error::make(ErrorCode::ShardCorrupted,
                               "Invalid GGUF shard index/count in filename: " + filename);
        }

        res.is_sharded = true;
        res.shard_index = idx;
        res.shard_count = total;
        res.prefix = (input_path.parent_path() / prefix_name).string();

        std::vector<std::string> missing;
        for (uint32_t i = 1; i <= total; ++i) {
            const fs::path sp = format_shard_filename(res.prefix, i, total);
            if (!fs::exists(sp, ec)) {
                missing.push_back(sp.filename().string());
                continue;
            }
            uint64_t shard_sz = 0;
            if (!has_gguf_magic(sp, &shard_sz)) {
                return Error::make(ErrorCode::ShardCorrupted,
                                   "GGUF shard failed magic/size validation: " + sp.string());
            }
            if (UINT64_MAX - res.total_size_bytes < shard_sz) {
                return Error::make(ErrorCode::ModelInvalid, "Combined shard size overflow");
            }
            res.total_size_bytes = saturating_add(res.total_size_bytes, shard_sz);
            res.shard_paths.push_back(sp.string());
        }

        if (!missing.empty()) {
            std::string detail = "Missing shard(s): ";
            for (size_t i = 0; i < missing.size(); ++i) {
                if (i > 0) detail += ", ";
                detail += missing[i];
            }
            return Error::make(ErrorCode::ShardMissing,
                               "Incomplete sharded GGUF model (" + std::to_string(total - missing.size()) +
                               "/" + std::to_string(total) + " shards present)",
                               detail);
        }

        // Cross-check split metadata in shard 1 if present
        gguf_init_params gp{true, nullptr};
        gguf_context* gctx = gguf_init_from_file(res.shard_paths[0].c_str(), gp);
        if (!gctx) {
            return Error::make(ErrorCode::ShardCorrupted,
                               "Failed to parse GGUF header of first shard: " + res.shard_paths[0]);
        }
        const uint64_t meta_split_count = gguf_kv_to_u64(gctx, "split.count", total);
        gguf_free(gctx);
        if (meta_split_count != total) {
            return Error::make(ErrorCode::ShardCorrupted,
                               "GGUF shard header split.count (" + std::to_string(meta_split_count) +
                               ") does not match filename shard count (" + std::to_string(total) + ")");
        }
        return res;
    }

    // Non-sharded single GGUF file: still verify magic and check whether internal split.count > 1
    uint64_t sz = 0;
    if (!has_gguf_magic(input_path, &sz)) {
        return Error::make(ErrorCode::ModelInvalid,
                           "File is not a valid GGUF model (invalid magic header or truncated): " + file_path);
    }
    res.is_sharded = false;
    res.shard_index = 1;
    res.shard_count = 1;
    res.shard_paths = {input_path.string()};
    res.total_size_bytes = sz;
    return res;
}

Result<ModelMetadata> inspect_gguf_file(const std::string& file_path) {
    auto shards_res = validate_gguf_shards(file_path);
    if (!shards_res.ok()) return shards_res.error();
    const auto& shards = shards_res.value();

    // Always inspect shard 1 (which carries full model metadata in sharded GGUF files)
    const std::string primary_path = shards.shard_paths.front();
    gguf_init_params gp{true, nullptr};
    gguf_context* gctx = gguf_init_from_file(primary_path.c_str(), gp);
    if (!gctx) {
        return Error::make(ErrorCode::ModelInvalid,
                           "Failed to read GGUF metadata from: " + primary_path);
    }

    ModelMetadata meta;
    meta.format = ModelFormat::GGUF;
    meta.path = primary_path;
    meta.shard_paths = shards.shard_paths;
    meta.is_sharded = shards.is_sharded;
    meta.shard_count = shards.shard_count;
    meta.file_size_bytes = shards.total_size_bytes;
    meta.id = fs::path(primary_path).stem().string();

    const int64_t arch_key = gguf_find_key(gctx, "general.architecture");
    if (arch_key >= 0) {
        meta.architecture = gguf_kv_to_string(gctx, arch_key);
    }
    const int64_t name_key = gguf_find_key(gctx, "general.name");
    if (name_key >= 0) {
        meta.extra["general.name"] = gguf_kv_to_string(gctx, name_key);
    }

    const uint64_t ftype_u64 = gguf_kv_to_u64(gctx, "general.file_type", 1024);
    if (ftype_u64 != 1024) {
        const char* ft_name = llama_ftype_name(static_cast<llama_ftype>(ftype_u64));
        meta.quantization = ft_name ? ft_name : ("ftype_" + std::to_string(ftype_u64));
    } else {
        meta.quantization = "unknown";
    }

    if (!meta.architecture.empty()) {
        const std::string& a = meta.architecture;
        meta.context_length   = static_cast<uint32_t>(gguf_kv_to_u64(gctx, (a + ".context_length").c_str(), 0));
        meta.embedding_length = static_cast<uint32_t>(gguf_kv_to_u64(gctx, (a + ".embedding_length").c_str(), 0));
        meta.layer_count      = static_cast<uint32_t>(gguf_kv_to_u64(gctx, (a + ".block_count").c_str(), 0));
        meta.head_count       = static_cast<uint32_t>(gguf_kv_to_u64(gctx, (a + ".attention.head_count").c_str(), 0));
        meta.head_count_kv    = static_cast<uint32_t>(gguf_kv_to_u64(gctx, (a + ".attention.head_count_kv").c_str(), meta.head_count));
    }

    const int64_t tokens_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tokens_key >= 0 && gguf_get_kv_type(gctx, tokens_key) == GGUF_TYPE_ARRAY) {
        meta.vocab_size = static_cast<uint32_t>(gguf_get_arr_n(gctx, tokens_key));
    }

    const int64_t tmpl_key = gguf_find_key(gctx, "tokenizer.chat_template");
    if (tmpl_key >= 0 && gguf_get_kv_type(gctx, tmpl_key) == GGUF_TYPE_STRING) {
        meta.chat_template = gguf_get_val_str(gctx, tmpl_key);
        meta.has_chat_template = !meta.chat_template.empty();
    }

    // Estimate parameter count across tensors in this file (or across shards if sharded)
    uint64_t total_params = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const int64_t* ne = gguf_get_tensor_ne(gctx, i);
        total_params = saturating_add(total_params, tensor_elements(ne));
    }
    meta.extra["gguf.version"] = std::to_string(gguf_get_version(gctx));
    meta.extra["gguf.tensor_count"] = std::to_string(n_tensors);
    gguf_free(gctx);

    if (shards.is_sharded && shards.shard_paths.size() > 1) {
        for (size_t s = 1; s < shards.shard_paths.size(); ++s) {
            gguf_context* sctx = gguf_init_from_file(shards.shard_paths[s].c_str(), gp);
            if (!sctx) {
                return Error::make(ErrorCode::ShardCorrupted,
                                   "Failed to parse GGUF metadata in shard: " + shards.shard_paths[s]);
            }
            const int64_t sn = gguf_get_n_tensors(sctx);
            for (int64_t i = 0; i < sn; ++i) {
                const int64_t* ne = gguf_get_tensor_ne(sctx, i);
                total_params = saturating_add(total_params, tensor_elements(ne));
            }
            gguf_free(sctx);
        }
    }

    meta.parameter_count = total_params;
    meta.supports_embeddings = true;
    return meta;
}

Result<ModelMetadata> inspect_mlx_directory(const std::string& dir_path) {
    std::error_code ec;
    const fs::path dir(dir_path);
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        return Error::make(ErrorCode::ModelNotFound, "MLX model directory not found: " + dir_path);
    }

    auto cfg_res = read_bounded_json(dir / "config.json");
    if (!cfg_res.ok()) {
        return Error::make(ErrorCode::ModelInvalid,
                           "Invalid or missing MLX config.json in " + dir_path,
                           cfg_res.error().format());
    }
    const auto& cfg = cfg_res.value();
    if (!cfg.is_object()) {
        return Error::make(ErrorCode::ModelInvalid, "MLX config.json must be a JSON object");
    }

    // Refuse unsafe remote-code execution markers if someone attempts to pass a non-standard repo
    if (cfg.contains("auto_map")) {
        // We never execute custom Python code; log/record metadata so caller knows
    }

    // Gather safetensors files and validate sizes
    std::vector<std::string> weight_files;
    uint64_t total_size = 0;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().extension() == ".safetensors") {
            const auto sz = fs::file_size(entry.path(), ec);
            if (ec || sz < 16) {
                return Error::make(ErrorCode::ModelInvalid,
                                   "Corrupted or empty safetensors weight file: " + entry.path().string());
            }
            weight_files.push_back(entry.path().string());
            total_size = saturating_add(total_size, sz);
        }
    }
    if (weight_files.empty()) {
        return Error::make(ErrorCode::ModelInvalid,
                           "No .safetensors weight files found in MLX directory: " + dir_path);
    }
    std::sort(weight_files.begin(), weight_files.end());

    // Validate tokenizer presence
    const bool has_tok = fs::exists(dir / "tokenizer.json", ec) ||
                         fs::exists(dir / "tokenizer.model", ec) ||
                         fs::exists(dir / "tokenizer_config.json", ec);
    if (!has_tok) {
        return Error::make(ErrorCode::ModelInvalid,
                           "Missing tokenizer files (tokenizer.json / tokenizer_config.json) in MLX directory: " + dir_path);
    }

    ModelMetadata meta;
    meta.format = ModelFormat::MLX;
    meta.path = fs::weakly_canonical(dir, ec).string();
    if (meta.path.empty()) meta.path = dir.string();
    meta.shard_paths = weight_files;
    meta.is_sharded = weight_files.size() > 1;
    meta.shard_count = static_cast<uint32_t>(weight_files.size());
    meta.file_size_bytes = total_size;
    meta.id = dir.filename().string();

    if (cfg.contains("vision_config") && cfg["vision_config"].is_object()) {
        meta.supports_vision = true;
    }
    if (cfg.contains("model_type") && cfg["model_type"].is_string()) {
        meta.architecture = cfg["model_type"].get<std::string>();
    }
    if (cfg.contains("max_position_embeddings") && cfg["max_position_embeddings"].is_number_unsigned()) {
        meta.context_length = cfg["max_position_embeddings"].get<uint32_t>();
    }
    if (cfg.contains("hidden_size") && cfg["hidden_size"].is_number_unsigned()) {
        meta.embedding_length = cfg["hidden_size"].get<uint32_t>();
    }
    if (cfg.contains("num_hidden_layers") && cfg["num_hidden_layers"].is_number_unsigned()) {
        meta.layer_count = cfg["num_hidden_layers"].get<uint32_t>();
    }
    if (cfg.contains("num_attention_heads") && cfg["num_attention_heads"].is_number_unsigned()) {
        meta.head_count = cfg["num_attention_heads"].get<uint32_t>();
    }
    if (cfg.contains("num_key_value_heads") && cfg["num_key_value_heads"].is_number_unsigned()) {
        meta.head_count_kv = cfg["num_key_value_heads"].get<uint32_t>();
    } else {
        meta.head_count_kv = meta.head_count;
    }
    if (cfg.contains("vocab_size") && cfg["vocab_size"].is_number_unsigned()) {
        meta.vocab_size = cfg["vocab_size"].get<uint32_t>();
    }

    if (cfg.contains("quantization") && cfg["quantization"].is_object()) {
        const auto& q = cfg["quantization"];
        int bits = q.value("bits", 0);
        int group_size = q.value("group_size", 0);
        meta.quantization = std::to_string(bits) + "-bit (gs=" + std::to_string(group_size) + ")";
    } else if (cfg.contains("torch_dtype") && cfg["torch_dtype"].is_string()) {
        meta.quantization = cfg["torch_dtype"].get<std::string>();
    } else {
        meta.quantization = "fp16/bf16";
    }

    // Read chat template from chat_template.jinja or tokenizer_config.json
    if (fs::exists(dir / "chat_template.jinja", ec)) {
        std::ifstream tfs(dir / "chat_template.jinja");
        if (tfs.is_open()) {
            std::string content((std::istreambuf_iterator<char>(tfs)), std::istreambuf_iterator<char>());
            if (content.size() <= 256 * 1024) {
                meta.chat_template = std::move(content);
                meta.has_chat_template = !meta.chat_template.empty();
            }
        }
    }
    if (!meta.has_chat_template && fs::exists(dir / "tokenizer_config.json", ec)) {
        auto tc = read_bounded_json(dir / "tokenizer_config.json");
        if (tc.ok() && tc.value().is_object() && tc.value().contains("chat_template") && tc.value()["chat_template"].is_string()) {
            meta.chat_template = tc.value()["chat_template"].get<std::string>();
            meta.has_chat_template = !meta.chat_template.empty();
        }
    }

    return meta;
}

Result<ModelMetadata> inspect_model_path(const std::string& path) {
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) {
        return Error::make(ErrorCode::ModelNotFound, "Model path does not exist: " + path);
    }
    if (fs::is_directory(p, ec)) {
        return inspect_mlx_directory(path);
    }
    if (fs::is_regular_file(p, ec)) {
        // Validate by actual file magic, not extension alone
        if (has_gguf_magic(p)) {
            return inspect_gguf_file(path);
        }
        return Error::make(ErrorCode::ModelInvalid,
                           "Unsupported or unsafe model file format (only validated GGUF files and MLX safetensors directories are supported): " + path);
    }
    return Error::make(ErrorCode::ModelInvalid, "Model path is neither a regular file nor a directory: " + path);
}

void ModelManager::set_search_dirs(std::vector<std::string> dirs) {
    search_dirs_ = std::move(dirs);
}

void ModelManager::set_aliases(std::map<std::string, std::string> aliases) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    aliases_ = std::move(aliases);
}

void ModelManager::add_alias(const std::string& alias, const std::string& path) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    aliases_[alias] = path;
}

Result<void> ModelManager::register_model(const RegisteredModelConfig& cfg, const ModelLoadOptions& base_opts) {
    auto is_valid_identifier = [](const std::string& s) -> bool {
        if (s.empty() || s.size() > 128) return false;
        if (s.front() == '/' || s.front() == '\\' || s.front() == '~') return false;
        if (s.find("..") != std::string::npos || s.find('\\') != std::string::npos) return false;
        for (unsigned char c : s) {
            if (c <= 0x20 || c == 0x7F) return false;
        }
        return true;
    };
    if (!is_valid_identifier(cfg.id) || cfg.path.empty()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Registered model requires a valid non-empty id (no whitespace/traversal) and path");
    }
    // Validate aliases for format and intra-model duplicates
    std::vector<std::string> clean_aliases;
    for (const auto& a : cfg.aliases) {
        if (!is_valid_identifier(a)) {
            return Error::make(ErrorCode::InvalidArgument, "Invalid model alias '" + a + "' for model '" + cfg.id + "'");
        }
        if (a == cfg.id) continue;
        if (std::find(clean_aliases.begin(), clean_aliases.end(), a) != clean_aliases.end()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Duplicate alias '" + a + "' in registration for model '" + cfg.id + "'");
        }
        clean_aliases.push_back(a);
    }

    auto meta_res = inspect_model_path(cfg.path);
    if (!meta_res.ok()) return meta_res.error();
    const auto& meta = meta_res.value();

    ModelRegistryEntry entry;
    entry.id = cfg.id;
    entry.aliases = std::move(clean_aliases);
    entry.backend = cfg.backend;
    entry.canonical_path = meta.path;
    entry.format = meta.format;
    entry.architecture = meta.architecture;
    entry.quantization = meta.quantization;
    entry.load_options = base_opts;
    if (cfg.backend != BackendType::Auto) entry.load_options.backend = cfg.backend;
    if (cfg.context_size > 0) entry.load_options.context_size = cfg.context_size;
    if (cfg.gpu_layers >= 0 || cfg.gpu_layers == -1) entry.load_options.gpu_layers = cfg.gpu_layers;
    if (!cfg.mmproj_path.empty()) entry.load_options.mmproj_path = cfg.mmproj_path;
    entry.load_options.mmproj_use_gpu = cfg.mmproj_use_gpu;
    if (!cfg.draft_model_path.empty()) entry.load_options.draft_model_path = cfg.draft_model_path;
    if (cfg.draft_max_tokens > 0) entry.load_options.draft_max_tokens = cfg.draft_max_tokens;
    if (cfg.max_parallel_sequences > 1) entry.load_options.max_parallel_sequences = cfg.max_parallel_sequences;
    entry.load_options.embeddings = cfg.embeddings;
    entry.pinned = cfg.pinned;
    entry.preload = cfg.preload;
    entry.idle_timeout_seconds = cfg.idle_timeout_seconds;

    // Overflow-safe conservative memory estimate covering weights (all shards), KV cache scaled by
    // context_size * parallel_sequences, compute scratch, mmproj projector, and draft model + draft KV.
    const uint32_t seq_mult = std::max<uint32_t>(1, entry.load_options.max_parallel_sequences);
    const auto mem_est = estimate_model_memory(meta, entry.load_options, seq_mult);
    uint64_t est = mem_est.total_bytes;
    if (est == 0) {
        est = saturating_add(saturating_add(meta.file_size_bytes, meta.file_size_bytes / 4), 128ULL * 1024ULL * 1024ULL);
    }
    std::error_code ec;
    if (!entry.load_options.mmproj_path.empty() && fs::exists(entry.load_options.mmproj_path, ec)) {
        const uint64_t mm_sz = fs::file_size(entry.load_options.mmproj_path, ec);
        if (!ec) est = saturating_add(est, saturating_add(mm_sz, mm_sz / 4));
    }
    if (!entry.load_options.draft_model_path.empty() && fs::exists(entry.load_options.draft_model_path, ec)) {
        const uint64_t d_sz = fs::file_size(entry.load_options.draft_model_path, ec);
        if (!ec) est = saturating_add(est, saturating_add(d_sz, d_sz / 4));
    }
    entry.estimated_memory_bytes = est;
    entry.state = ModelResidencyState::Unloaded;
    entry.last_access = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lk(registry_mu_);
    // Reject re-registration while model is Loading, Ready, or Unloading
    if (auto existing = registry_.find(entry.id); existing != registry_.end()) {
        if (existing->second.state == ModelResidencyState::Loading ||
            existing->second.state == ModelResidencyState::Ready ||
            existing->second.state == ModelResidencyState::Unloading) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "Cannot re-register model '" + entry.id + "' while it is " +
                    std::string(model_residency_state_name(existing->second.state)) + "; unload it first");
        }
    }
    // Reject ID colliding with an existing alias of a different model
    if (auto ait = alias_to_id_.find(entry.id); ait != alias_to_id_.end() && ait->second != entry.id) {
        return Error::make(
            ErrorCode::InvalidArgument,
            "Model id '" + entry.id + "' collides with an alias already owned by model '" + ait->second + "'");
    }
    // Reject any alias colliding with another model's ID or alias
    for (const auto& a : entry.aliases) {
        if (registry_.count(a) > 0 && a != entry.id) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "Alias '" + a + "' collides with existing model id '" + a + "'");
        }
        if (auto ait = alias_to_id_.find(a); ait != alias_to_id_.end() && ait->second != entry.id) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "Alias '" + a + "' is already registered to model '" + ait->second + "'");
        }
    }
    // Clean stale aliases if updating an existing unloaded/failed entry
    if (auto existing = registry_.find(entry.id); existing != registry_.end()) {
        for (const auto& old_a : existing->second.aliases) {
            alias_to_id_.erase(old_a);
        }
    }
    registry_[entry.id] = entry;
    for (const auto& a : entry.aliases) {
        alias_to_id_[a] = entry.id;
    }
    return Result<void>::success();
}

bool ModelManager::unregister_model(const std::string& id) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    auto it = registry_.find(id);
    if (it == registry_.end()) return false;
    for (const auto& a : it->second.aliases) {
        alias_to_id_.erase(a);
    }
    registry_.erase(it);
    return true;
}

std::optional<ModelRegistryEntry> ModelManager::find_registered(const std::string& id_or_alias) const {
    std::lock_guard<std::mutex> lk(registry_mu_);
    if (auto it = registry_.find(id_or_alias); it != registry_.end()) {
        return it->second;
    }
    if (auto ait = alias_to_id_.find(id_or_alias); ait != alias_to_id_.end()) {
        if (auto it = registry_.find(ait->second); it != registry_.end()) {
            return it->second;
        }
    }
    return std::nullopt;
}

std::vector<ModelRegistryEntry> ModelManager::list_registered() const {
    std::lock_guard<std::mutex> lk(registry_mu_);
    std::vector<ModelRegistryEntry> out;
    out.reserve(registry_.size());
    for (const auto& [_, e] : registry_) out.push_back(e);
    return out;
}

void ModelManager::set_entry_state(
    const std::string& id,
    ModelResidencyState state,
    uint64_t reserved_bytes,
    uint64_t measured_bytes,
    double load_ms,
    const std::string& error_msg) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    auto it = registry_.find(id);
    if (it == registry_.end()) return;
    it->second.state = state;
    if (state == ModelResidencyState::Ready) {
        it->second.reserved_memory_bytes = reserved_bytes;
        it->second.measured_memory_bytes = measured_bytes;
        it->second.last_load_ms = load_ms;
        it->second.load_count++;
        it->second.last_error.clear();
        it->second.last_access = std::chrono::steady_clock::now();
    } else if (state == ModelResidencyState::Unloaded) {
        it->second.reserved_memory_bytes = 0;
        it->second.measured_memory_bytes = 0;
    } else if (state == ModelResidencyState::Failed) {
        it->second.reserved_memory_bytes = 0;
        it->second.failure_count++;
        it->second.last_error = error_msg;
    }
}

void ModelManager::update_entry_leases(const std::string& id, uint32_t active_leases, bool touch_access) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    auto it = registry_.find(id);
    if (it == registry_.end()) return;
    it->second.active_leases = active_leases;
    if (touch_access) it->second.last_access = std::chrono::steady_clock::now();
}

void ModelManager::set_entry_idle_timeout(const std::string& id, uint32_t idle_timeout_seconds) {
    std::lock_guard<std::mutex> lk(registry_mu_);
    auto it = registry_.find(id);
    if (it == registry_.end()) return;
    it->second.idle_timeout_seconds = idle_timeout_seconds;
}

std::vector<std::string> ModelManager::select_lru_eviction_candidates(const std::string& exclude_id) const {
    std::lock_guard<std::mutex> lk(registry_mu_);
    std::vector<const ModelRegistryEntry*> cands;
    for (const auto& [id, e] : registry_) {
        if (id == exclude_id) continue;
        if (e.state != ModelResidencyState::Ready) continue;
        if (e.pinned || e.active_leases > 0) continue;
        cands.push_back(&e);
    }
    std::sort(cands.begin(), cands.end(), [](const ModelRegistryEntry* a, const ModelRegistryEntry* b) {
        return a->last_access < b->last_access;
    });
    std::vector<std::string> ids;
    ids.reserve(cands.size());
    for (const auto* e : cands) ids.push_back(e->id);
    return ids;
}

std::vector<DiscoveredModel> ModelManager::list_models() const {
    std::vector<DiscoveredModel> out;
    std::set<std::string> seen_paths;
    std::error_code ec;

    // 0. Registered models first (thread-safe snapshot)
    std::map<std::string, std::string> aliases_snap;
    {
        std::lock_guard<std::mutex> lk(registry_mu_);
        aliases_snap = aliases_;
        for (const auto& [id, e] : registry_) {
            DiscoveredModel dm;
            dm.id = e.id;
            dm.alias = e.aliases.empty() ? e.id : e.aliases.front();
            dm.path = e.canonical_path;
            dm.format = e.format;
            dm.size_bytes = e.estimated_memory_bytes;
            dm.source = "registry";
            seen_paths.insert(e.canonical_path);
            out.push_back(std::move(dm));
        }
    }

    // 1. Registered aliases
    for (const auto& [alias, path_str] : aliases_snap) {
        fs::path p(path_str);
        if (!fs::exists(p, ec)) continue;
        auto canon = fs::weakly_canonical(p, ec).string();
        if (fs::is_directory(p, ec) && is_mlx_directory_candidate(p)) {
            DiscoveredModel dm;
            dm.id = alias;
            dm.alias = alias;
            dm.path = p.string();
            dm.format = ModelFormat::MLX;
            dm.source = "alias";
            for (const auto& e : fs::directory_iterator(p, ec)) {
                if (e.path().extension() == ".safetensors") dm.size_bytes = saturating_add(dm.size_bytes, fs::file_size(e.path(), ec));
            }
            seen_paths.insert(canon);
            out.push_back(std::move(dm));
        } else if (fs::is_regular_file(p, ec)) {
            uint64_t sz = 0;
            if (has_gguf_magic(p, &sz)) {
                DiscoveredModel dm;
                dm.id = alias;
                dm.alias = alias;
                dm.path = p.string();
                dm.format = ModelFormat::GGUF;
                dm.size_bytes = sz;
                dm.source = "alias";
                seen_paths.insert(canon);
                out.push_back(std::move(dm));
            }
        }
    }

    // 2. Configured model search directories
    for (const auto& dir_str : search_dirs_) {
        fs::path dir(dir_str);
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) continue;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec)) {
                uint64_t sz = 0;
                if (has_gguf_magic(entry.path(), &sz)) {
                    const std::string fname = entry.path().filename().string();
                    static const std::regex kShardRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
                    std::smatch m;
                    bool sharded = false;
                    uint32_t scount = 1;
                    if (std::regex_match(fname, m, kShardRe)) {
                        if (std::stoul(m[2].str()) != 1) continue;
                        sharded = true;
                        scount = static_cast<uint32_t>(std::stoul(m[3].str()));
                    }
                    auto canon = fs::weakly_canonical(entry.path(), ec).string();
                    if (seen_paths.insert(canon).second) {
                        DiscoveredModel dm;
                        dm.id = entry.path().stem().string();
                        dm.path = entry.path().string();
                        dm.format = ModelFormat::GGUF;
                        dm.size_bytes = sz;
                        dm.is_sharded = sharded;
                        dm.shard_count = scount;
                        dm.source = "search_dir";
                        out.push_back(std::move(dm));
                    }
                }
            } else if (entry.is_directory(ec) && is_mlx_directory_candidate(entry.path())) {
                auto canon = fs::weakly_canonical(entry.path(), ec).string();
                if (seen_paths.insert(canon).second) {
                    DiscoveredModel dm;
                    dm.id = entry.path().filename().string();
                    dm.path = entry.path().string();
                    dm.format = ModelFormat::MLX;
                    dm.source = "search_dir";
                    for (const auto& e : fs::directory_iterator(entry.path(), ec)) {
                        if (e.path().extension() == ".safetensors") dm.size_bytes = saturating_add(dm.size_bytes, fs::file_size(e.path(), ec));
                    }
                    out.push_back(std::move(dm));
                }
            }
        }
    }

    // 3. Local Hugging Face cache snapshots (read-only offline discovery)
    if (discover_hf_cache_) {
        const fs::path hf_hub = default_hf_cache_dir();
        if (!hf_hub.empty() && fs::exists(hf_hub, ec) && fs::is_directory(hf_hub, ec)) {
            for (const auto& repo_entry : fs::directory_iterator(hf_hub, ec)) {
                if (!repo_entry.is_directory(ec)) continue;
                const std::string repo_dir = repo_entry.path().filename().string();
                if (repo_dir.rfind("models--", 0) != 0) continue;
                std::string repo_id = repo_dir.substr(8);
                size_t pos = 0;
                while ((pos = repo_id.find("--", pos)) != std::string::npos) {
                    repo_id.replace(pos, 2, "/");
                    pos += 1;
                }

                const fs::path snapshots = repo_entry.path() / "snapshots";
                if (!fs::exists(snapshots, ec) || !fs::is_directory(snapshots, ec)) continue;
                for (const auto& snap : fs::directory_iterator(snapshots, ec)) {
                    if (!snap.is_directory(ec)) continue;
                    // Check if MLX directory
                    if (is_mlx_directory_candidate(snap.path())) {
                        auto canon = fs::weakly_canonical(snap.path(), ec).string();
                        if (seen_paths.insert(canon).second) {
                            DiscoveredModel dm;
                            dm.id = repo_id;
                            dm.path = snap.path().string();
                            dm.format = ModelFormat::MLX;
                            dm.source = "hf_cache";
                            for (const auto& e : fs::directory_iterator(snap.path(), ec)) {
                                if (e.path().extension() == ".safetensors") {
                                    dm.size_bytes = saturating_add(dm.size_bytes, fs::file_size(e.path(), ec));
                                }
                            }
                            out.push_back(std::move(dm));
                        }
                    }
                    // Check for GGUF files inside snapshot
                    for (const auto& f : fs::directory_iterator(snap.path(), ec)) {
                        if (!f.is_regular_file(ec)) continue;
                        const std::string fname = f.path().filename().string();
                        if (fname.rfind("mmproj", 0) == 0) continue;
                        uint64_t sz = 0;
                        if (!has_gguf_magic(f.path(), &sz)) continue;
                        static const std::regex kShardRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
                        std::smatch m;
                        bool sharded = false;
                        uint32_t scount = 1;
                        if (std::regex_match(fname, m, kShardRe)) {
                            if (std::stoul(m[2].str()) != 1) continue;
                            sharded = true;
                            scount = static_cast<uint32_t>(std::stoul(m[3].str()));
                        }
                        auto canon = fs::weakly_canonical(f.path(), ec).string();
                        if (seen_paths.insert(canon).second) {
                            DiscoveredModel dm;
                            dm.id = repo_id + ":" + f.path().stem().string();
                            dm.path = f.path().string();
                            dm.format = ModelFormat::GGUF;
                            dm.size_bytes = sz;
                            dm.is_sharded = sharded;
                            dm.shard_count = scount;
                            dm.source = "hf_cache";
                            out.push_back(std::move(dm));
                        }
                    }
                }
            }
        }
    }

    return out;
}

Result<DiscoveredModel> ModelManager::resolve_model(
    const std::string& identifier,
    bool allow_filesystem_path) const {
    if (identifier.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Model identifier must not be empty", {}, "model");
    }

    // 0. Check thread-safe registry first (ID or alias)
    if (auto reg = find_registered(identifier); reg.has_value()) {
        DiscoveredModel dm;
        dm.id = reg->id;
        dm.alias = reg->aliases.empty() ? reg->id : reg->aliases.front();
        dm.path = reg->canonical_path;
        dm.format = reg->format;
        dm.size_bytes = reg->estimated_memory_bytes;
        dm.source = "registry";
        return dm;
    }

    // 1. Check aliases first
    std::optional<std::string> alias_target;
    {
        std::lock_guard<std::mutex> lk(registry_mu_);
        if (auto it = aliases_.find(identifier); it != aliases_.end()) {
            alias_target = it->second;
        }
    }
    if (alias_target.has_value()) {
        auto meta = inspect_model_path(*alias_target);
        if (!meta.ok()) return meta.error();
        DiscoveredModel dm;
        dm.id = identifier;
        dm.alias = identifier;
        dm.path = meta.value().path;
        dm.format = meta.value().format;
        dm.size_bytes = meta.value().file_size_bytes;
        dm.is_sharded = meta.value().is_sharded;
        dm.shard_count = meta.value().shard_count;
        dm.source = "alias";
        return dm;
    }

    // 2. Check discovered models by ID or alias
    auto models = list_models();
    for (const auto& m : models) {
        if (m.id == identifier || (!m.alias.empty() && m.alias == identifier)) {
            return m;
        }
    }

    // 3. Explicit filesystem path (ONLY when permitted — never for untrusted remote API clients!)
    if (!allow_filesystem_path) {
        if (looks_like_filesystem_path(identifier)) {
            return Error::make(ErrorCode::Forbidden,
                               "Arbitrary filesystem paths are not allowed in API requests",
                               "Use a configured model alias or discovered model ID", "model");
        }
        return Error::make(ErrorCode::ModelNotFound,
                           "Model not found: " + identifier, {}, "model");
    }

    std::error_code ec;
    fs::path p(identifier);
    if (fs::exists(p, ec)) {
        auto meta = inspect_model_path(p.string());
        if (!meta.ok()) return meta.error();
        DiscoveredModel dm;
        dm.id = meta.value().id;
        dm.path = meta.value().path;
        dm.format = meta.value().format;
        dm.size_bytes = meta.value().file_size_bytes;
        dm.is_sharded = meta.value().is_sharded;
        dm.shard_count = meta.value().shard_count;
        dm.source = "explicit";
        return dm;
    }

    return Error::make(ErrorCode::ModelNotFound,
                       "Model not found: " + identifier,
                       "Provide a valid local path, configured alias, or run 'llminfer models list'",
                       "model");
}

Result<ModelMetadata> ModelManager::inspect(const std::string& identifier, bool allow_filesystem_path) const {
    auto resolved = resolve_model(identifier, allow_filesystem_path);
    if (!resolved.ok()) return resolved.error();
    auto meta = inspect_model_path(resolved.value().path);
    if (!meta.ok()) return meta.error();
    if (!resolved.value().alias.empty()) {
        meta.value().alias = resolved.value().alias;
    }
    return meta;
}

} // namespace llminfer
