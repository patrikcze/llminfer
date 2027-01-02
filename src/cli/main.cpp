#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include "llminfer/chat_template.hpp"
#include "llminfer/config.hpp"
#include "llminfer/hardware.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/media.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/security.hpp"
#include "llminfer/model_downloader.hpp"
#if defined(LLMINFER_ENABLE_SERVER) && LLMINFER_ENABLE_SERVER
#include "llminfer/server.hpp"
#endif
#include "llminfer/utf8.hpp"
#include "llminfer/version.hpp"

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

using namespace llminfer;

namespace {

std::atomic<bool> g_sigint_received{false};
std::atomic<std::atomic<bool>*> g_active_cancel_flag{nullptr};
#if defined(LLMINFER_ENABLE_SERVER) && LLMINFER_ENABLE_SERVER
std::atomic<ApiServer*> g_active_server{nullptr};
#endif

void handle_signal(int /*sig*/) {
    g_sigint_received.store(true, std::memory_order_release);
    if (auto* f = g_active_cancel_flag.load(std::memory_order_acquire)) {
        f->store(true, std::memory_order_release);
    }
#if defined(LLMINFER_ENABLE_SERVER) && LLMINFER_ENABLE_SERVER
    if (auto* srv = g_active_server.load(std::memory_order_acquire)) {
        srv->stop();
    }
#endif
}

void install_signal_handlers() {
    std::signal(SIGINT, handle_signal);
#if !defined(_WIN32)
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

struct CommonCliOpts {
    std::string config_path;
    std::string model;
    std::string backend = "auto";
    std::string device;
    int32_t gpu_layers = -1;
    std::vector<float> tensor_split;
    uint32_t ctx_size = 0;
    int32_t max_tokens = 1024;
    uint32_t batch_size = 512;
    uint32_t microbatch_size = 256;
    int32_t threads = 0;
    float temperature = 0.7f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.1f;
    int64_t seed = -1;
    std::vector<std::string> stop_sequences;
    std::string system_prompt;
    std::string chat_template;
    std::string kv_type_k = "f16";
    std::string kv_type_v = "f16";
    std::string flash_attention = "auto";
    std::string overflow_policy = "reject";
    std::string prefix_cache;
    bool no_mmap = false;
    bool mlock = false;
    bool allow_context_shift = false;
    bool embeddings = false;
    bool json_output = false;
    bool jsonl_stream = false;
    bool raw_mode = false;
    bool show_reasoning = false;
    std::string log_level = "warn";
    std::string mlx_worker;
    std::vector<std::string> model_dirs;
    std::string mmproj_path;
    bool mmproj_no_gpu = false;
    std::vector<std::string> image_files;
    std::string draft_model_path;
    int32_t draft_max_tokens = 5;
    uint32_t max_parallel_sequences = 1;
};

void add_model_cli_options(CLI::App* sub, CommonCliOpts& o) {
    sub->add_option("-c,--config", o.config_path, "Path to TOML configuration file");
    sub->add_option("-m,--model", o.model, "Model path, alias, or discovered model ID");
    sub->add_option("--backend", o.backend, "Inference backend: auto, gguf, mlx");
    sub->add_option("--device", o.device, "Target compute device (run 'llminfer devices')");
    sub->add_option("--gpu-layers,--ngl", o.gpu_layers, "Number of layers to offload to GPU (-1 = all)");
    sub->add_option("--tensor-split", o.tensor_split, "Multi-GPU layer split proportions")->delimiter(',');
    sub->add_option("--ctx-size,-n", o.ctx_size, "Context window size in tokens (0 = model/runtime default)");
    sub->add_option("--max-tokens", o.max_tokens, "Maximum tokens to generate");
    sub->add_option("--batch-size", o.batch_size, "Logical batch size");
    sub->add_option("--ubatch-size,--microbatch-size", o.microbatch_size, "Physical microbatch size");
    sub->add_option("-t,--threads", o.threads, "CPU generation threads (0 = auto)");
    sub->add_option("--temp,--temperature", o.temperature, "Sampling temperature [0.0..5.0]");
    sub->add_option("--top-k", o.top_k, "Top-K sampling");
    sub->add_option("--top-p", o.top_p, "Top-P nucleus sampling");
    sub->add_option("--min-p", o.min_p, "Min-P sampling");
    sub->add_option("--repeat-penalty", o.repeat_penalty, "Repetition penalty");
    sub->add_option("--seed", o.seed, "Deterministic RNG seed (>= 0)");
    sub->add_option("--stop", o.stop_sequences, "Stop sequence (repeatable)");
    sub->add_option("--system,-s", o.system_prompt, "System instruction prompt");
    sub->add_option("--chat-template", o.chat_template, "Explicit chat template override");
    sub->add_option("--kv-type-k", o.kv_type_k, "KV cache K quantization (f32, f16, bf16, q8_0, q4_0)");
    sub->add_option("--kv-type-v", o.kv_type_v, "KV cache V quantization (f32, f16, bf16, q8_0, q4_0)");
    sub->add_option("--flash-attn", o.flash_attention, "Flash Attention mode: auto, on, off");
    sub->add_option("--overflow-policy", o.overflow_policy, "Context overflow policy: reject, truncate, shift");
    sub->add_option("--prefix-cache", o.prefix_cache, "Prefix KV cache policy: off, session");
    sub->add_flag("--no-mmap", o.no_mmap, "Disable memory-mapped model loading");
    sub->add_flag("--mlock", o.mlock, "Lock model weights in RAM");
    sub->add_flag("--context-shift", o.allow_context_shift, "Allow KV context shifting when supported");
    sub->add_flag("--embeddings", o.embeddings, "Enable embedding extraction mode");
    sub->add_flag("--json", o.json_output, "Emit structured JSON output");
    sub->add_flag("--jsonl", o.jsonl_stream, "Emit JSON Lines streaming events");
    sub->add_flag("--raw", o.raw_mode, "Raw prompt completion mode (skip chat template)");
    sub->add_flag("--show-reasoning", o.show_reasoning, "Expose model-generated reasoning blocks");
    sub->add_option("--log-level", o.log_level, "Log level: trace, debug, info, warn, error, off");
    sub->add_option("--mlx-worker", o.mlx_worker, "Explicit path to llminfer-mlx-worker executable");
    sub->add_option("--model-dir", o.model_dirs, "Additional local model search directory (repeatable)");
    sub->add_option("--mmproj", o.mmproj_path, "Path to GGUF multimodal vision projector (mmproj.gguf)");
    sub->add_flag("--mmproj-no-gpu", o.mmproj_no_gpu, "Run multimodal vision projector on CPU");
    sub->add_option("--image", o.image_files, "Local image file path for multimodal inference (repeatable)");
    sub->add_option("--draft-model", o.draft_model_path, "Draft GGUF model path for native speculative decoding");
    sub->add_option("--draft-max-tokens", o.draft_max_tokens, "Max draft tokens per speculative verification step");
    sub->add_option("--parallel", o.max_parallel_sequences, "GGUF continuous batching parallel sequence slots (1..16)");
}

Result<AppConfig> build_effective_config(const CLI::App* sub, const CommonCliOpts& o) {
    AppConfig cfg;
    if (!o.config_path.empty()) {
        auto r = load_config_file(o.config_path);
        if (!r.ok()) return r.error();
        cfg = std::move(r.value());
    }
    auto er = apply_env_overrides(cfg);
    if (!er.ok()) return er.error();

    // CLI precedence (1 > env > file > defaults)
    auto set_if_passed = [&](const char* opt_name, auto&& fn) {
        if (sub && sub->count(opt_name) > 0) fn();
    };

    set_if_passed("--model", [&] { cfg.model.path = o.model; });
    set_if_passed("--mmproj", [&] { cfg.model.mmproj_path = o.mmproj_path; });
    set_if_passed("--mmproj-no-gpu", [&] { cfg.model.mmproj_use_gpu = !o.mmproj_no_gpu; });
    set_if_passed("--draft-model", [&] { cfg.model.draft_model_path = o.draft_model_path; });
    set_if_passed("--draft-max-tokens", [&] { cfg.model.draft_max_tokens = o.draft_max_tokens; });
    set_if_passed("--parallel", [&] {
        cfg.model.max_parallel_sequences = std::clamp<uint32_t>(o.max_parallel_sequences, 1, 16);
        cfg.runtime.max_parallel_requests = std::max(cfg.runtime.max_parallel_requests, cfg.model.max_parallel_sequences);
    });
    set_if_passed("--backend", [&] {
        auto b = parse_backend_type(o.backend);
        if (b.ok()) cfg.runtime.backend = b.value();
    });
    if (sub && sub->count("--backend") > 0) {
        auto b = parse_backend_type(o.backend);
        if (!b.ok()) return b.error();
        cfg.runtime.backend = b.value();
    }
    set_if_passed("--device", [&] { cfg.model.device = o.device; });
    set_if_passed("--gpu-layers", [&] { cfg.model.gpu_layers = o.gpu_layers; });
    set_if_passed("--tensor-split", [&] { cfg.model.tensor_split = o.tensor_split; });
    set_if_passed("--ctx-size", [&] { cfg.model.context_size = o.ctx_size; });
    set_if_passed("--max-tokens", [&] { cfg.sampling.max_tokens = o.max_tokens; });
    set_if_passed("--batch-size", [&] { cfg.model.batch_size = o.batch_size; });
    set_if_passed("--ubatch-size", [&] { cfg.model.microbatch_size = o.microbatch_size; });
    set_if_passed("--threads", [&] { cfg.model.threads = o.threads; });
    set_if_passed("--temp", [&] { cfg.sampling.temperature = o.temperature; });
    set_if_passed("--top-k", [&] { cfg.sampling.top_k = o.top_k; });
    set_if_passed("--top-p", [&] { cfg.sampling.top_p = o.top_p; });
    set_if_passed("--min-p", [&] { cfg.sampling.min_p = o.min_p; });
    set_if_passed("--repeat-penalty", [&] { cfg.sampling.repeat_penalty = o.repeat_penalty; });
    if (sub && sub->count("--seed") > 0 && o.seed >= 0) {
        cfg.sampling.seed = static_cast<uint32_t>(o.seed);
    }
    set_if_passed("--stop", [&] { cfg.sampling.stop_sequences = o.stop_sequences; });
    set_if_passed("--chat-template", [&] { cfg.model.chat_template = o.chat_template; });
    set_if_passed("--kv-type-k", [&] { cfg.model.kv_cache_type_k = o.kv_type_k; });
    set_if_passed("--kv-type-v", [&] { cfg.model.kv_cache_type_v = o.kv_type_v; });
    if (sub && sub->count("--flash-attn") > 0) {
        auto fa = parse_flash_attention(o.flash_attention);
        if (!fa.ok()) return fa.error();
        cfg.model.flash_attention = fa.value();
    }
    if (sub && sub->count("--overflow-policy") > 0) {
        auto op = parse_overflow_policy(o.overflow_policy);
        if (!op.ok()) return op.error();
        cfg.model.overflow_policy = op.value();
    }
    if (sub && sub->count("--prefix-cache") > 0) {
        auto pcp = parse_prefix_cache_policy(o.prefix_cache);
        if (!pcp.ok()) return pcp.error();
        cfg.model.prefix_cache_policy = pcp.value();
    }
    if (o.no_mmap) cfg.model.use_mmap = false;
    if (o.mlock) cfg.model.use_mlock = true;
    if (o.allow_context_shift) cfg.model.allow_context_shift = true;
    if (o.embeddings) cfg.model.embeddings = true;
    set_if_passed("--log-level", [&] { cfg.runtime.log_level = o.log_level; });
    set_if_passed("--mlx-worker", [&] { cfg.runtime.mlx_worker_path = o.mlx_worker; });
    for (const auto& d : o.model_dirs) cfg.runtime.model_search_dirs.push_back(d);

    auto vr = validate_config(cfg);
    if (!vr.ok()) return vr.error();
    return cfg;
}

int cmd_version(bool json_out) {
    if (json_out) {
        nlohmann::json j = {
            {"name", kAppName},
            {"version", kAppVersion},
            {"mlx_support", kHasMlxSupport},
            {"tls_support", kHasTlsSupport},
            {"mlx_ipc_protocol_version", kMlxIpcProtocolVersion}
        };
        std::cout << j.dump(2) << "\n";
    } else {
        std::cout << kAppName << " " << kAppVersion
                  << " (GGUF: enabled, MLX: " << (kHasMlxSupport ? "enabled" : "disabled")
                  << ", TLS: " << (kHasTlsSupport ? "enabled" : "disabled") << ")\n";
    }
    return 0;
}

int cmd_devices(const AppConfig& cfg, bool json_out, bool probe_mlx) {
    InferenceRuntime rt(cfg);
    auto r = rt.initialize(probe_mlx);
    if (!r.ok()) {
        std::cerr << "Error initializing runtime: " << sanitize_for_terminal(r.error().format()) << "\n";
        return 1;
    }
    const auto hw = rt.hardware_info();
    if (json_out) {
        nlohmann::json devs = nlohmann::json::array();
        for (const auto& d : hw.gpu_devices) {
            devs.push_back({
                {"id", d.id}, {"name", d.name}, {"vendor", d.vendor},
                {"backend", d.backend}, {"type", d.type},
                {"memory_total_bytes", d.memory_total_bytes},
                {"memory_free_bytes", d.memory_free_bytes},
                {"unified_memory", d.unified_memory}
            });
        }
        nlohmann::json j = {
            {"os", hw.os_name + " " + hw.os_version},
            {"cpu_arch", hw.cpu_arch},
            {"cpu_brand", hw.cpu_brand},
            {"physical_cores", hw.physical_cores},
            {"logical_cores", hw.logical_cores},
            {"cpu_features", hw.cpu_features},
            {"total_ram_bytes", hw.total_ram_bytes},
            {"available_ram_bytes", hw.available_ram_bytes},
            {"unified_memory", hw.unified_memory},
            {"devices", devs}
        };
        std::cout << j.dump(2) << "\n";
    } else {
        std::cout << "Host System:\n"
                  << "  OS:             " << hw.os_name << " " << hw.os_version << "\n"
                  << "  CPU:            " << (hw.cpu_brand.empty() ? hw.cpu_arch : hw.cpu_brand)
                  << " (" << hw.physical_cores << " physical / " << hw.logical_cores << " logical cores)\n"
                  << "  Memory:         " << format_bytes(hw.total_ram_bytes)
                  << " total, " << format_bytes(hw.available_ram_bytes) << " available"
                  << (hw.unified_memory ? " [Unified Memory]" : "") << "\n\n";
        std::cout << "Accelerated Devices:\n";
        if (hw.gpu_devices.empty()) {
            std::cout << "  (none detected — CPU-only execution available)\n";
        } else {
            for (const auto& d : hw.gpu_devices) {
                std::cout << "  - " << d.id << " | " << d.name
                          << " | Backend: " << d.backend
                          << " | Type: " << d.type;
                if (d.unified_memory) {
                    std::cout << " | Unified RAM: " << format_bytes(d.memory_total_bytes);
                } else if (d.memory_total_bytes > 0) {
                    std::cout << " | VRAM: " << format_bytes(d.memory_free_bytes)
                              << " free / " << format_bytes(d.memory_total_bytes) << " total";
                }
                std::cout << "\n";
            }
        }
    }
    return 0;
}

int cmd_doctor(const AppConfig& cfg, bool json_out, bool probe_mlx) {
    InferenceRuntime rt(cfg);
    auto r = rt.initialize(probe_mlx);
    if (!r.ok()) {
        std::cerr << "Error: " << sanitize_for_terminal(r.error().format()) << "\n";
        return 1;
    }
    const auto hw = rt.hardware_info();
    const auto caps = rt.backend_capabilities(probe_mlx);
    const auto models = rt.model_manager().list_models();

    if (json_out) {
        nlohmann::json bcaps = nlohmann::json::array();
        for (const auto& c : caps) {
            bcaps.push_back({
                {"backend", c.backend_name},
                {"version", c.backend_version},
                {"available", c.available},
                {"gpu_offload", c.supports_gpu_offload},
                {"multi_gpu", c.supports_multi_gpu},
                {"flash_attention", c.supports_flash_attention},
                {"kv_quantization", c.supports_kv_quantization},
                {"grammar", c.supports_grammar},
                {"embeddings", c.supports_embeddings},
                {"devices", c.supported_devices}
            });
        }
        nlohmann::json j = {
            {"version", kAppVersion},
            {"os", hw.os_name + " " + hw.os_version},
            {"arch", hw.cpu_arch},
            {"cpu", hw.cpu_brand},
            {"ram_bytes", hw.total_ram_bytes},
            {"unified_memory", hw.unified_memory},
            {"tls_support", kHasTlsSupport},
            {"mlx_compiled", kHasMlxSupport},
            {"backends", bcaps},
            {"discovered_models", models.size()}
        };
        std::cout << j.dump(2) << "\n";
    } else {
        std::cout << "llminfer doctor (" << kAppVersion << ")\n"
                  << "====================================\n"
                  << "Platform:       " << hw.os_name << " " << hw.os_version << " (" << hw.cpu_arch << ")\n"
                  << "CPU:            " << hw.cpu_brand << " (" << hw.physical_cores << " cores)\n"
                  << "System Memory:  " << format_bytes(hw.total_ram_bytes)
                  << (hw.unified_memory ? " (Apple Silicon Unified Memory)" : "") << "\n"
                  << "TLS Support:    " << (kHasTlsSupport ? "OpenSSL 3 enabled" : "disabled") << "\n"
                  << "Models Found:   " << models.size() << "\n\n"
                  << "Backends:\n";
        for (const auto& c : caps) {
            std::cout << "  * " << c.backend_name << " [" << (c.available ? "AVAILABLE" : "UNAVAILABLE")
                      << "] version=" << c.backend_version << "\n"
                      << "    GPU offload=" << (c.supports_gpu_offload ? "yes" : "no")
                      << ", FlashAttn=" << (c.supports_flash_attention ? "yes" : "no")
                      << ", KV-Quant=" << (c.supports_kv_quantization ? "yes" : "no")
                      << ", Grammar=" << (c.supports_grammar ? "yes" : "no")
                      << ", Embeddings=" << (c.supports_embeddings ? "yes" : "no") << "\n";
        }
        if (kHasMlxSupport && !probe_mlx) {
            std::cout << "\nNote: MLX worker starts lazily. Pass --probe-mlx to actively launch and verify the MLX worker.\n";
        }
    }
    return 0;
}

int cmd_models_list(const AppConfig& cfg, bool json_out) {
    ModelManager mm;
    mm.set_search_dirs(cfg.runtime.model_search_dirs);
    mm.set_aliases(cfg.runtime.model_aliases);
    auto models = mm.list_models();
    if (json_out) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& m : models) {
            arr.push_back({
                {"id", m.id}, {"alias", m.alias}, {"format", model_format_name(m.format)},
                {"size_bytes", m.size_bytes}, {"is_sharded", m.is_sharded},
                {"shard_count", m.shard_count}, {"source", m.source}, {"path", m.path}
            });
        }
        std::cout << arr.dump(2) << "\n";
    } else {
        if (models.empty()) {
            std::cout << "No local models discovered. Pass --model <path> or configure runtime.model_search_dirs.\n";
            return 0;
        }
        std::cout << std::left << std::setw(42) << "MODEL ID"
                  << std::setw(8) << "FORMAT"
                  << std::setw(12) << "SIZE"
                  << std::setw(10) << "SOURCE"
                  << "PATH\n";
        for (const auto& m : models) {
            std::string label = sanitize_for_terminal(m.id);
            if (label.size() > 40) label = label.substr(0, streamable_utf8_prefix(label, label.size() - 37 + 1)) + "...";
            std::cout << std::left << std::setw(42) << label
                      << std::setw(8) << model_format_name(m.format)
                      << std::setw(12) << format_bytes(m.size_bytes)
                      << std::setw(10) << sanitize_for_terminal(m.source)
                      << sanitize_for_terminal(m.path) << "\n";
        }
    }
    return 0;
}

int cmd_models_inspect(const AppConfig& cfg, const std::string& target, bool json_out) {
    ModelManager mm;
    mm.set_search_dirs(cfg.runtime.model_search_dirs);
    mm.set_aliases(cfg.runtime.model_aliases);
    auto res = mm.inspect(target, true);
    if (!res.ok()) {
        std::cerr << "Error inspecting model: " << sanitize_for_terminal(res.error().format()) << "\n";
        return 1;
    }
    const auto& m = res.value();
    const auto est = estimate_model_memory(m, cfg.to_load_options(), 1);
    if (json_out) {
        nlohmann::json j = {
            {"id", m.id}, {"alias", m.alias}, {"format", model_format_name(m.format)},
            {"path", m.path}, {"architecture", m.architecture}, {"quantization", m.quantization},
            {"parameter_count", m.parameter_count}, {"file_size_bytes", m.file_size_bytes},
            {"is_sharded", m.is_sharded}, {"shard_count", m.shard_count}, {"shard_paths", m.shard_paths},
            {"context_length", m.context_length}, {"embedding_length", m.embedding_length},
            {"layer_count", m.layer_count}, {"head_count", m.head_count}, {"head_count_kv", m.head_count_kv},
            {"vocab_size", m.vocab_size}, {"has_chat_template", m.has_chat_template},
            {"detected_template_family", ChatTemplateEngine::detect_template_family(m)},
            {"estimated_memory", {
                {"is_estimate", true},
                {"weights_bytes", est.weights_bytes},
                {"kv_cache_bytes", est.kv_cache_bytes},
                {"compute_buffer_bytes", est.compute_buffer_bytes},
                {"runtime_overhead_bytes", est.runtime_overhead_bytes},
                {"total_bytes", est.total_bytes}
            }}
        };
        std::cout << j.dump(2) << "\n";
    } else {
        std::cout << "Model Inspection:\n"
                  << "  ID:              " << sanitize_for_terminal(m.id) << "\n"
                  << "  Format:          " << model_format_name(m.format)
                  << (m.is_sharded ? (" (" + std::to_string(m.shard_count) + " shards verified)") : "") << "\n"
                  << "  Path:            " << sanitize_for_terminal(m.path) << "\n"
                  << "  Architecture:    " << (m.architecture.empty() ? "unknown" : sanitize_for_terminal(m.architecture)) << "\n"
                  << "  Quantization:    " << sanitize_for_terminal(m.quantization) << "\n"
                  << "  Parameters:      " << m.parameter_count << "\n"
                  << "  Weight Size:     " << format_bytes(m.file_size_bytes) << "\n"
                  << "  Context Limit:   " << m.context_length << " tokens (declared by model)\n"
                  << "  Layers / Heads:  " << m.layer_count << " layers, "
                  << m.head_count << " Q-heads / " << m.head_count_kv << " KV-heads\n"
                  << "  Embedding Dim:   " << m.embedding_length << "\n"
                  << "  Vocab Size:      " << m.vocab_size << "\n"
                  << "  Chat Template:   " << (m.has_chat_template ? "embedded" : "none")
                  << " (family: " << sanitize_for_terminal(ChatTemplateEngine::detect_template_family(m)) << ")\n"
                  << "  Est. Memory:     " << format_bytes(est.total_bytes)
                  << " (weights " << format_bytes(est.weights_bytes)
                  << " + KV " << format_bytes(est.kv_cache_bytes)
                  << " + scratch/overhead " << format_bytes(est.compute_buffer_bytes) << " + " << format_bytes(est.runtime_overhead_bytes)
                  << ") [estimate]\n";
    }
    return 0;
}

int cmd_run(const AppConfig& cfg, const CommonCliOpts& o, const std::string& prompt_arg, const std::string& prompt_file) {
    if (cfg.model.path.empty()) {
        std::cerr << "Error: --model is required\n";
        return 2;
    }

    std::string prompt = prompt_arg;
    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs.is_open()) {
            std::cerr << "Error: cannot open prompt file: " << prompt_file << "\n";
            return 2;
        }
        prompt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    } else if (prompt.empty()) {
        // Read from stdin
        prompt.assign((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    }
    if (prompt.empty()) {
        std::cerr << "Error: empty prompt (provide --prompt, --prompt-file, or stdin)\n";
        return 2;
    }

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model(cfg.model.path, cfg.to_load_options(), true);
    if (!lr.ok()) {
        std::cerr << "Error loading model: " << sanitize_for_terminal(lr.error().format()) << "\n";
        return 1;
    }

    GenerationRequest req;
    req.model = cfg.model.path;
    req.sampling = cfg.sampling;
    req.stream = !o.json_output;
    req.expose_reasoning = o.show_reasoning;
    req.is_raw_completion = o.raw_mode;
    req.session_boundary_id = "cli-run";
    req.prefix_cache_policy = o.prefix_cache.empty() ? PrefixCachePolicy::Off : cfg.model.prefix_cache_policy;

    if (o.raw_mode) {
        req.raw_prompt = prompt;
    } else {
        if (!o.system_prompt.empty()) {
            req.messages.push_back(Message{Role::System, o.system_prompt, {}, {}, {}, {}});
        }
        Message user_msg;
        user_msg.role = Role::User;
        if (o.image_files.empty()) {
            user_msg.content = prompt;
        } else {
            for (const auto& img_path : o.image_files) {
                auto img_res = load_local_image_file(img_path);
                if (!img_res.ok()) {
                    std::cerr << "Error loading image '" << img_path << "': " << sanitize_for_terminal(img_res.error().format()) << "\n";
                    return 2;
                }
                ContentBlock ib;
                ib.type = ContentBlockType::Image;
                ib.image = std::move(img_res.value());
                user_msg.blocks.push_back(std::move(ib));
            }
            ContentBlock tb;
            tb.type = ContentBlockType::Text;
            tb.text = prompt;
            user_msg.blocks.push_back(std::move(tb));
        }
        req.messages.push_back(std::move(user_msg));
    }

    g_sigint_received.store(false);
    g_active_cancel_flag.store(req.cancel.raw(), std::memory_order_release);

    bool reasoning_header_printed = false;
    bool answer_header_printed = false;
    StreamCallback cb = nullptr;
    if (o.jsonl_stream) {
        cb = [](const GenerationEvent& ev) -> bool {
            if (ev.type == GenerationEventType::ReasoningDelta) {
                nlohmann::json j = {{"event", "reasoning"}, {"text", ev.text}};
                std::cout << j.dump() << "\n" << std::flush;
            } else if (ev.type == GenerationEventType::TextDelta) {
                nlohmann::json j = {{"event", "delta"}, {"text", ev.text}};
                std::cout << j.dump() << "\n" << std::flush;
            } else if (ev.type == GenerationEventType::Completed) {
                nlohmann::json j = {
                    {"event", "completed"},
                    {"finish_reason", finish_reason_openai(ev.finish_reason)},
                    {"usage", {
                        {"prompt_tokens", ev.usage.prompt_tokens},
                        {"completion_tokens", ev.usage.completion_tokens},
                        {"total_tokens", ev.usage.total_tokens}
                    }},
                    {"metrics", {
                        {"ttft_ms", ev.metrics.ttft_ms},
                        {"prompt_eval_ms", ev.metrics.prompt_eval_ms},
                        {"generation_ms", ev.metrics.generation_ms},
                        {"prompt_tok_per_sec", ev.metrics.prompt_tok_per_sec},
                        {"gen_tok_per_sec", ev.metrics.gen_tok_per_sec}
                    }}
                };
                std::cout << j.dump() << "\n" << std::flush;
            }
            return true;
        };
    } else if (!o.json_output) {
        cb = [&](const GenerationEvent& ev) -> bool {
            if (ev.type == GenerationEventType::ReasoningDelta && o.show_reasoning) {
                if (!reasoning_header_printed) {
                    std::cout << "[Thinking]\n";
                    reasoning_header_printed = true;
                }
                std::cout << sanitize_for_terminal(ev.text) << std::flush;
            } else if (ev.type == GenerationEventType::TextDelta) {
                if (reasoning_header_printed && !answer_header_printed) {
                    std::cout << "\n[/Thinking]\n\n";
                    answer_header_printed = true;
                }
                std::cout << sanitize_for_terminal(ev.text) << std::flush;
            }
            return true;
        };
    }

    auto res = rt.generate(req, cb);
    g_active_cancel_flag.store(nullptr, std::memory_order_release);

    if (!res.ok()) {
        if (res.error().code == ErrorCode::Cancelled) {
            std::cerr << "\n[Interrupted]\n";
            return res.error().cli_exit_code();
        }
        std::cerr << "Error: " << sanitize_for_terminal(res.error().format()) << "\n";
        return res.error().cli_exit_code();
    }

    const auto& out = res.value();
    if (o.json_output) {
        nlohmann::json j = {
            {"request_id", out.request_id},
            {"model", out.model},
            {"backend", out.backend_name},
            {"template_used", out.template_used},
            {"template_selection_reason", out.template_selection_reason},
            {"text", out.text},
            {"finish_reason", finish_reason_openai(out.finish_reason)},
            {"usage", {
                {"prompt_tokens", out.usage.prompt_tokens},
                {"completion_tokens", out.usage.completion_tokens},
                {"total_tokens", out.usage.total_tokens},
                {"cached_tokens", out.usage.cached_tokens}
            }},
            {"metrics", {
                {"model_load_ms", out.metrics.model_load_ms},
                {"queue_wait_ms", out.metrics.queue_wait_ms},
                {"ttft_ms", out.metrics.ttft_ms},
                {"prompt_eval_ms", out.metrics.prompt_eval_ms},
                {"generation_ms", out.metrics.generation_ms},
                {"total_ms", out.metrics.total_ms},
                {"prompt_tok_per_sec", out.metrics.prompt_tok_per_sec},
                {"gen_tok_per_sec", out.metrics.gen_tok_per_sec},
                {"prefix_cache_reused", out.metrics.prefix_cache_reused},
                {"full_prefill_reason", out.metrics.full_prefill_reason},
                {"rss_bytes", out.metrics.rss_bytes}
            }}
        };
        if (o.show_reasoning && !out.reasoning.empty()) j["reasoning"] = out.reasoning;
        std::cout << j.dump(2) << "\n";
    } else if (!o.jsonl_stream) {
        std::cout << "\n";
    }
    return 0;
}

int cmd_chat(const AppConfig& cfg, const CommonCliOpts& o) {
    if (cfg.model.path.empty()) {
        std::cerr << "Error: --model is required\n";
        return 2;
    }

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model(cfg.model.path, cfg.to_load_options(), true);
    if (!lr.ok()) {
        std::cerr << "Error loading model: " << sanitize_for_terminal(lr.error().format()) << "\n";
        return 1;
    }

    const auto st = rt.status();
    const auto hw = rt.hardware_info();
    std::string device_label = "CPU";
    if (!hw.gpu_devices.empty() && cfg.model.gpu_layers != 0) {
        device_label = hw.gpu_devices.front().backend + " (" + hw.gpu_devices.front().name + ")";
    }

    std::cout << "\nModel:   " << sanitize_for_terminal(st.active_model_alias) << "\n"
              << "Backend: " << sanitize_for_terminal(st.active_backend) << "\n"
              << "Device:  " << device_label << "\n"
              << "Context: " << st.context_capacity << " tokens\n"
              << "Status:  Ready (loaded in " << std::fixed << std::setprecision(1) << st.model_load_ms << " ms)\n"
              << "Type /help for interactive commands, /exit to quit.\n\n";

    std::vector<Message> history;
    std::string sys_prompt = o.system_prompt;
    if (!sys_prompt.empty()) {
        history.push_back(Message{Role::System, sys_prompt, {}, {}, {}, {}});
    }

    PerformanceMetrics last_metrics{};
    TokenUsage last_usage{};
    const std::string boundary_id = RequestScheduler::generate_request_id();

    std::string line;
    while (true) {
        g_sigint_received.store(false);
        std::cout << "You > " << std::flush;
        if (!std::getline(std::cin, line)) {
            if (g_sigint_received.load()) {
                std::cin.clear();
                std::cout << "\n";
                continue;
            }
            break;
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;

        if (line == "/exit" || line == "/quit") {
            break;
        }
        if (line == "/help") {
            std::cout << "Commands:\n"
                      << "  /help            Show this help message\n"
                      << "  /exit            Exit interactive chat\n"
                      << "  /clear           Clear conversation messages (keep system prompt)\n"
                      << "  /reset           Clear conversation and reset KV cache\n"
                      << "  /system <text>   Set or show system prompt\n"
                      << "  /status          Show active model/runtime status\n"
                      << "  /context         Show current context utilization\n"
                      << "  /stats           Show last turn performance metrics\n"
                      << "  /save <path>     Save conversation to JSON file (0600 permissions)\n"
                      << "  /load <path>     Load conversation from JSON file\n\n";
            continue;
        }
        if (line == "/clear" || line == "/reset") {
            history.clear();
            if (!sys_prompt.empty()) {
                history.push_back(Message{Role::System, sys_prompt, {}, {}, {}, {}});
            }
            rt.reset_session_context();
            std::cout << "[Conversation and context reset]\n\n";
            continue;
        }
        if (line == "/system" || line.rfind("/system ", 0) == 0) {
            if (line.size() <= 8) {
                std::cout << "System prompt: " << (sys_prompt.empty() ? "(none)" : sys_prompt) << "\n\n";
            } else {
                sys_prompt = line.substr(8);
                if (!history.empty() && history.front().role == Role::System) {
                    history.front().content = sys_prompt;
                } else {
                    history.insert(history.begin(), Message{Role::System, sys_prompt, {}, {}, {}, {}});
                }
                rt.reset_session_context();
                std::cout << "[System prompt updated]\n\n";
            }
            continue;
        }
        if (line == "/status") {
            auto cur = rt.status();
            std::cout << "Model:   " << cur.active_model_alias << " (" << cur.active_backend << ")\n"
                      << "Context: " << cur.context_used << " / " << cur.context_capacity << " tokens\n"
                      << "RSS:     " << format_bytes(cur.process_rss_bytes) << "\n"
                      << "Turns:   " << history.size() << " messages\n\n";
            continue;
        }
        if (line == "/context") {
            auto cur = rt.status();
            auto cnt = rt.count_tokens(history);
            std::cout << "Configured Context: " << cur.context_capacity
                      << " | Model Max: " << cur.model_metadata.context_length
                      << " | History Tokens: " << (cnt.ok() ? std::to_string(cnt.value()) : "n/a") << "\n\n";
            continue;
        }
        if (line == "/stats") {
            std::cout << std::fixed << std::setprecision(1)
                      << "Last turn: Prompt=" << last_usage.prompt_tokens
                      << " tok (" << last_metrics.prompt_tok_per_sec << " tok/s)"
                      << " | Generated=" << last_usage.completion_tokens
                      << " tok (" << last_metrics.gen_tok_per_sec << " tok/s)"
                      << " | TTFT=" << last_metrics.ttft_ms << " ms"
                      << " | RSS=" << format_bytes(last_metrics.rss_bytes) << "\n\n";
            continue;
        }
        if (line.rfind("/save ", 0) == 0) {
            std::string path = line.substr(6);
            nlohmann::json arr = nlohmann::json::array();
            for (const auto& m : history) {
                arr.push_back({{"role", role_name(m.role)}, {"content", m.content}});
            }
            const auto payload = nlohmann::json{{"model", st.active_model_alias}, {"messages", arr}}.dump(2) + "\n";
            auto saved = save_private_file(path, payload);
            if (!saved.ok()) {
                std::cerr << "Error: " << saved.error().format() << ": " << sanitize_for_terminal(path) << "\n";
            } else {
                std::cout << "[Saved conversation (" << history.size() << " messages) to "
                          << sanitize_for_terminal(path) << " with owner-only permissions]\n\n";
            }
            continue;
        }
        if (line.rfind("/load ", 0) == 0) {
            std::string path = line.substr(6);
            std::ifstream ifs(path);
            if (!ifs.is_open()) {
                std::cerr << "Error: cannot open file: " << path << "\n";
                continue;
            }
            try {
                nlohmann::json j;
                ifs >> j;
                std::vector<Message> loaded;
                for (const auto& item : j.at("messages")) {
                    std::string r = item.at("role").get<std::string>();
                    Role role = Role::User;
                    if (r == "system") role = Role::System;
                    else if (r == "assistant") role = Role::Assistant;
                    else if (r == "tool") role = Role::Tool;
                    loaded.push_back(Message{role, item.at("content").get<std::string>(), {}, {}, {}, {}});
                }
                history = std::move(loaded);
                rt.reset_session_context();
                std::cout << "[Loaded " << history.size() << " messages from " << path << "]\n\n";
            } catch (const std::exception& e) {
                std::cerr << "Error loading conversation: " << e.what() << "\n";
            }
            continue;
        }

        history.push_back(Message{Role::User, line, {}, {}, {}, {}});

        GenerationRequest req;
        req.model = cfg.model.path;
        req.messages = history;
        req.sampling = cfg.sampling;
        req.stream = true;
        req.expose_reasoning = o.show_reasoning;
        req.session_boundary_id = boundary_id;
        req.prefix_cache_policy = o.prefix_cache.empty() ? PrefixCachePolicy::SessionScoped : cfg.model.prefix_cache_policy;

        g_sigint_received.store(false);
        g_active_cancel_flag.store(req.cancel.raw(), std::memory_order_release);

        std::cout << "\nAssistant > " << std::flush;
        bool chat_think_started = false;
        bool chat_ans_started = false;
        auto res = rt.generate(req, [&](const GenerationEvent& ev) -> bool {
            if (ev.type == GenerationEventType::ReasoningDelta && o.show_reasoning) {
                if (!chat_think_started) {
                    std::cout << "\n[Thinking]\n";
                    chat_think_started = true;
                }
                std::cout << sanitize_for_terminal(ev.text) << std::flush;
            } else if (ev.type == GenerationEventType::TextDelta) {
                if (chat_think_started && !chat_ans_started) {
                    std::cout << "\n[/Thinking]\n\n";
                    chat_ans_started = true;
                }
                std::cout << sanitize_for_terminal(ev.text) << std::flush;
            }
            return true;
        });
        g_active_cancel_flag.store(nullptr, std::memory_order_release);

        if (!res.ok()) {
            if (res.error().code == ErrorCode::Cancelled) {
                std::cout << "\n[Generation interrupted by Ctrl+C — session remains intact]\n\n";
                history.pop_back(); // remove interrupted turn cleanly
            } else {
                std::cerr << "\n[Error: " << sanitize_for_terminal(res.error().format()) << "]\n\n";
                history.pop_back();
            }
            continue;
        }

        const auto& out = res.value();
        history.push_back(Message{Role::Assistant, out.text, {}, {}, {}, {}});
        last_usage = out.usage;
        last_metrics = out.metrics;

        std::cout << "\n\n[Prompt: " << out.usage.prompt_tokens
                  << " tokens | Generated: " << out.usage.completion_tokens
                  << " tokens | " << std::fixed << std::setprecision(1)
                  << out.metrics.gen_tok_per_sec << " tok/s]\n\n";
    }
    return 0;
}

struct MetricStats {
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double stddev = 0.0;
    double p95 = 0.0;
};

MetricStats compute_stats(std::vector<double> vals) {
    MetricStats s;
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    s.min = vals.front();
    s.max = vals.back();
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / static_cast<double>(vals.size());
    const size_t n = vals.size();
    s.median = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    double var = 0.0;
    for (double v : vals) {
        const double d = v - s.mean;
        var += d * d;
    }
    s.stddev = (n > 1) ? std::sqrt(var / static_cast<double>(n - 1)) : 0.0;
    const size_t p95_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
    s.p95 = vals[p95_idx];
    return s;
}

nlohmann::json stats_to_json(const MetricStats& s) {
    return {
        {"min", s.min},
        {"max", s.max},
        {"mean", s.mean},
        {"median", s.median},
        {"stddev", s.stddev},
        {"p95", s.p95}
    };
}

int cmd_benchmark(const AppConfig& cfg, const CommonCliOpts& o, uint32_t prompt_len, uint32_t gen_len, uint32_t warmup, uint32_t repeats, bool cached_prefix_bench) {
    if (cfg.model.path.empty()) {
        std::cerr << "Error: --model is required\n";
        return 2;
    }

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model(cfg.model.path, cfg.to_load_options(), true);
    if (!lr.ok()) {
        std::cerr << "Error loading model: " << sanitize_for_terminal(lr.error().format()) << "\n";
        return 1;
    }
    const auto st = rt.status();
    const auto hw = rt.hardware_info();

    // Construct deterministic synthetic prompt of approximately prompt_len tokens
    std::string prompt;
    const std::string seed_phrase = "The quick brown fox jumps over the lazy dog near the river bank. ";
    while (prompt.size() < static_cast<size_t>(prompt_len) * 4) {
        prompt += seed_phrase;
    }
    auto cur_toks = rt.count_raw_tokens(prompt);
    if (cur_toks.ok() && cur_toks.value() > prompt_len && prompt_len > 4) {
        double ratio = static_cast<double>(prompt_len) / static_cast<double>(cur_toks.value());
        prompt.resize(static_cast<size_t>(prompt.size() * ratio));
    }

    SamplingParams sp = cfg.sampling;
    sp.max_tokens = static_cast<int32_t>(gen_len);
    sp.temperature = 0.0f; // deterministic benchmark

    for (uint32_t w = 0; w < warmup; ++w) {
        rt.reset_session_context();
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = prompt;
        req.sampling = sp;
        req.sampling.max_tokens = std::min<int32_t>(16, sp.max_tokens);
        req.prefix_cache_policy = PrefixCachePolicy::Off;
        auto r = rt.generate(req);
        if (!r.ok()) {
            std::cerr << "Warmup failed: " << sanitize_for_terminal(r.error().format()) << "\n";
            return 1;
        }
    }

    std::vector<GenerationResult> runs;
    std::vector<double> pp_vals, tg_vals, ttft_vals, total_vals, queue_vals;
    uint64_t peak_rss = current_process_rss_bytes();
    uint64_t peak_vram = 0;

    for (uint32_t i = 0; i < repeats; ++i) {
        rt.reset_session_context();
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = prompt;
        req.sampling = sp;
        req.prefix_cache_policy = PrefixCachePolicy::Off;
        auto r = rt.generate(req);
        if (!r.ok()) {
            std::cerr << "Benchmark run " << (i + 1) << " failed: " << sanitize_for_terminal(r.error().format()) << "\n";
            return 1;
        }
        pp_vals.push_back(r.value().metrics.prompt_tok_per_sec);
        tg_vals.push_back(r.value().metrics.gen_tok_per_sec);
        ttft_vals.push_back(r.value().metrics.ttft_ms);
        total_vals.push_back(r.value().metrics.total_ms);
        queue_vals.push_back(r.value().metrics.queue_wait_ms);
        peak_rss = std::max(peak_rss, r.value().metrics.rss_bytes);
        peak_vram = std::max(peak_vram, r.value().metrics.vram_bytes);
        runs.push_back(std::move(r.value()));
    }

    // Optional cached-prefix benchmark: reproducible cold-vs-warm comparison on the exact same full prompt
    struct CachedPrefixBenchReport {
        double cold_ttft_ms = 0.0;
        MetricStats warm_ttft_stats{};
        double ttft_speedup_ratio = 0.0;
        uint32_t cold_cached_tokens = 0;
        uint32_t warm_cached_tokens = 0;
        bool token_id_parity = false;
        uint32_t prompt_tokens = 0;
        uint32_t gen_tokens = 0;
    };
    std::optional<CachedPrefixBenchReport> cached_report;
    if (cached_prefix_bench) {
        std::string prefix_prompt = prompt;
        while (prefix_prompt.size() > 1 && prefix_prompt.back() == ' ') {
            prefix_prompt.pop_back();
        }
        const std::string full_prompt = prefix_prompt + " Continuation benchmark suffix.";
        SamplingParams sp_bench = sp;
        sp_bench.temperature = 0.0f;
        if (!sp_bench.seed.has_value()) {
            sp_bench.seed = 42U;
        }

        // Cold run on the exact full prompt with prefix cache disabled
        rt.reset_session_context();
        GenerationRequest cold_req;
        cold_req.is_raw_completion = true;
        cold_req.raw_prompt = full_prompt;
        cold_req.sampling = sp_bench;
        cold_req.prefix_cache_policy = PrefixCachePolicy::Off;
        auto r_cold = rt.generate(cold_req);
        if (!r_cold.ok()) {
            std::cerr << "Cached-prefix cold run failed: " << sanitize_for_terminal(r_cold.error().format()) << "\n";
            return 1;
        }

        const std::string cache_boundary = "bench-cache-boundary";
        auto run_warm_once = [&](GenerationResult& out_res) -> bool {
            GenerationRequest seed_req;
            seed_req.is_raw_completion = true;
            seed_req.raw_prompt = prefix_prompt;
            seed_req.sampling = sp_bench;
            seed_req.sampling.max_tokens = 1;
            seed_req.session_boundary_id = cache_boundary;
            seed_req.prefix_cache_policy = PrefixCachePolicy::SessionScoped;
            auto r_seed = rt.generate(seed_req);
            if (!r_seed.ok()) {
                std::cerr << "Cached-prefix seed run failed: " << sanitize_for_terminal(r_seed.error().format()) << "\n";
                return false;
            }

            GenerationRequest follow_req;
            follow_req.is_raw_completion = true;
            follow_req.raw_prompt = full_prompt;
            follow_req.sampling = sp_bench;
            follow_req.session_boundary_id = cache_boundary;
            follow_req.prefix_cache_policy = PrefixCachePolicy::SessionScoped;
            auto r_warm = rt.generate(follow_req);
            if (!r_warm.ok()) {
                std::cerr << "Cached-prefix warm run failed: " << sanitize_for_terminal(r_warm.error().format()) << "\n";
                return false;
            }
            out_res = std::move(r_warm.value());
            return true;
        };

        rt.reset_session_context();
        for (uint32_t w = 0; w < warmup; ++w) {
            GenerationResult warm_warmup_res;
            if (!run_warm_once(warm_warmup_res)) return 1;
        }

        std::vector<double> warm_ttft_vals;
        warm_ttft_vals.reserve(repeats);
        const auto& cold_ids = r_cold.value().completion_token_ids;
        bool parity = (repeats > 0) && (gen_len == 0 || !cold_ids.empty());
        uint32_t warm_cached_tokens = 0;
        for (uint32_t i = 0; i < repeats; ++i) {
            GenerationResult warm_res;
            if (!run_warm_once(warm_res)) return 1;
            warm_ttft_vals.push_back(warm_res.metrics.ttft_ms);
            if (i == 0) {
                warm_cached_tokens = warm_res.usage.cached_tokens;
            } else {
                warm_cached_tokens = std::min(warm_cached_tokens, warm_res.usage.cached_tokens);
            }
            if (warm_res.completion_token_ids != cold_ids) {
                parity = false;
            }
        }

        CachedPrefixBenchReport rep;
        rep.cold_ttft_ms = r_cold.value().metrics.ttft_ms;
        rep.warm_ttft_stats = compute_stats(warm_ttft_vals);
        rep.ttft_speedup_ratio = (rep.warm_ttft_stats.median > 0.0)
                                     ? (rep.cold_ttft_ms / rep.warm_ttft_stats.median)
                                     : 0.0;
        rep.cold_cached_tokens = r_cold.value().usage.cached_tokens;
        rep.warm_cached_tokens = warm_cached_tokens;
        rep.token_id_parity = parity;
        rep.prompt_tokens = r_cold.value().usage.prompt_tokens;
        rep.gen_tokens = r_cold.value().usage.completion_tokens;
        cached_report = std::move(rep);
    }

    const MetricStats pp_stats = compute_stats(pp_vals);
    const MetricStats tg_stats = compute_stats(tg_vals);
    const MetricStats ttft_stats = compute_stats(ttft_vals);
    const MetricStats total_stats = compute_stats(total_vals);
    const MetricStats queue_stats = compute_stats(queue_vals);

    if (o.json_output) {
        nlohmann::json run_arr = nlohmann::json::array();
        for (const auto& r : runs) {
            run_arr.push_back({
                {"prompt_tokens", r.usage.prompt_tokens},
                {"completion_tokens", r.usage.completion_tokens},
                {"cached_tokens", r.usage.cached_tokens},
                {"prefix_cache_reused", r.metrics.prefix_cache_reused},
                {"queue_wait_ms", r.metrics.queue_wait_ms},
                {"prompt_eval_ms", r.metrics.prompt_eval_ms},
                {"generation_ms", r.metrics.generation_ms},
                {"total_ms", r.metrics.total_ms},
                {"ttft_ms", r.metrics.ttft_ms},
                {"prompt_tok_per_sec", r.metrics.prompt_tok_per_sec},
                {"gen_tok_per_sec", r.metrics.gen_tok_per_sec},
                {"rss_bytes", r.metrics.rss_bytes},
                {"vram_bytes", r.metrics.vram_bytes}
            });
        }
        nlohmann::json j = {
            {"schema_version", 2},
            {"llminfer_version", std::string(kAppVersion)},
            {"model", st.active_model_alias},
            {"architecture", st.model_metadata.architecture},
            {"quantization", st.model_metadata.quantization},
            {"backend", st.active_backend},
            {"backend_version", st.backend_capabilities.backend_version},
            {"context_capacity", st.context_capacity},
            {"model_load_ms", st.model_load_ms},
            {"effective_config", {
                {"gpu_layers", cfg.model.gpu_layers},
                {"batch_size", cfg.model.batch_size},
                {"microbatch_size", cfg.model.microbatch_size},
                {"threads", cfg.model.threads},
                {"kv_cache_type_k", cfg.model.kv_cache_type_k},
                {"kv_cache_type_v", cfg.model.kv_cache_type_v},
                {"use_mmap", cfg.model.use_mmap},
                {"max_parallel_sessions", st.backend_capabilities.max_parallel_sessions}
            }},
            {"hardware", {
                {"os", hw.os_name + " " + hw.os_version},
                {"arch", hw.cpu_arch},
                {"cpu", hw.cpu_brand},
                {"cores", hw.physical_cores},
                {"ram_bytes", hw.total_ram_bytes},
                {"unified_memory", hw.unified_memory}
            }},
            {"memory", {
                {"peak_rss_bytes", peak_rss},
                {"peak_vram_bytes", peak_vram}
            }},
            {"summary", {
                {"warmup", warmup},
                {"repeats", repeats},
                {"avg_prompt_tok_per_sec", pp_stats.mean},
                {"avg_gen_tok_per_sec", tg_stats.mean},
                {"avg_ttft_ms", ttft_stats.mean},
                {"prompt_tok_per_sec", stats_to_json(pp_stats)},
                {"gen_tok_per_sec", stats_to_json(tg_stats)},
                {"ttft_ms", stats_to_json(ttft_stats)},
                {"total_ms", stats_to_json(total_stats)},
                {"queue_wait_ms", stats_to_json(queue_stats)}
            }},
            {"runs", run_arr}
        };
        if (cached_report.has_value()) {
            j["cached_prefix_run"] = {
                {"cold_ttft_ms", cached_report->cold_ttft_ms},
                {"warm_ttft_ms", cached_report->warm_ttft_stats.median},
                {"warm_ttft_stats", {
                    {"min_ms", cached_report->warm_ttft_stats.min},
                    {"median_ms", cached_report->warm_ttft_stats.median},
                    {"p95_ms", cached_report->warm_ttft_stats.p95},
                    {"max_ms", cached_report->warm_ttft_stats.max}
                }},
                {"ttft_speedup_ratio", cached_report->ttft_speedup_ratio},
                {"cold_cached_tokens", cached_report->cold_cached_tokens},
                {"warm_cached_tokens", cached_report->warm_cached_tokens},
                {"token_id_parity", cached_report->token_id_parity},
                {"prompt_tokens", cached_report->prompt_tokens},
                {"gen_tokens", cached_report->gen_tokens}
            };
        }
        std::cout << j.dump(2) << "\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "Benchmark Results (schema v2)\n"
                  << "====================================\n"
                  << "Model:           " << sanitize_for_terminal(st.active_model_alias)
                  << " (" << st.model_metadata.architecture << ", " << st.model_metadata.quantization << ")\n"
                  << "Backend:         " << sanitize_for_terminal(st.active_backend) << " (" << st.backend_capabilities.backend_version << ")\n"
                  << "Hardware:        " << hw.cpu_brand << " (" << format_bytes(hw.total_ram_bytes) << ")\n"
                  << "Model Load:      " << st.model_load_ms << " ms\n"
                  << "Runs:            " << repeats << " (warmup: " << warmup << ")\n"
                  << "Prompt Tokens:   " << (runs.empty() ? 0 : runs[0].usage.prompt_tokens) << "\n"
                  << "Gen Tokens:      " << (runs.empty() ? 0 : runs[0].usage.completion_tokens) << "\n"
                  << "Prompt Speed:    mean=" << pp_stats.mean << " median=" << pp_stats.median
                  << " min=" << pp_stats.min << " max=" << pp_stats.max << " stddev=" << pp_stats.stddev << " tok/s\n"
                  << "Gen Speed:       mean=" << tg_stats.mean << " median=" << tg_stats.median
                  << " min=" << tg_stats.min << " max=" << tg_stats.max << " stddev=" << tg_stats.stddev << " tok/s\n"
                  << "TTFT:            mean=" << ttft_stats.mean << " median=" << ttft_stats.median
                  << " p95=" << ttft_stats.p95 << " ms\n"
                  << "Peak RSS:        " << format_bytes(peak_rss) << "\n";
        if (cached_report.has_value()) {
            std::cout << "Cached Prefix:   reused=" << cached_report->warm_cached_tokens << "/"
                      << cached_report->prompt_tokens << " tokens | cold_ttft=" << cached_report->cold_ttft_ms
                      << " ms | warm_ttft=" << cached_report->warm_ttft_stats.median
                      << " ms | speedup=" << cached_report->ttft_speedup_ratio
                      << "x | parity=" << (cached_report->token_id_parity ? "true" : "false") << "\n";
        }
    }
    return 0;
}

int cmd_serve(AppConfig cfg, const std::string& host_opt, uint16_t port_opt, bool host_set, bool port_set,
              const std::string& auth_opt, bool auth_set, const std::string& key_file_opt,
              const std::string& tls_cert, const std::string& tls_key, bool metrics_flag) {
#if !defined(LLMINFER_ENABLE_SERVER) || !LLMINFER_ENABLE_SERVER
    (void)cfg; (void)host_opt; (void)port_opt; (void)host_set; (void)port_set;
    (void)auth_opt; (void)auth_set; (void)key_file_opt; (void)tls_cert; (void)tls_key; (void)metrics_flag;
    std::cerr << "Error: REST API server was disabled at build time (-DLLMINFER_BUILD_SERVER=OFF)\n";
    return 2;
#else
    if (host_set) cfg.server.host = host_opt;
    if (port_set) cfg.server.port = port_opt;
    if (auth_set) cfg.security.authentication = auth_opt;
    if (!key_file_opt.empty()) cfg.security.api_key_file = key_file_opt;
    if (!tls_cert.empty() || !tls_key.empty()) {
        cfg.tls.enabled = true;
        cfg.tls.certificate_file = tls_cert;
        cfg.tls.private_key_file = tls_key;
    }
    if (metrics_flag) cfg.server.metrics_enabled = true;
    cfg.server.enabled = true;
    if (auto valid = validate_config(cfg); !valid.ok()) {
        std::cerr << "Invalid server configuration: " << sanitize_for_terminal(valid.error().format()) << "\n";
        return 2;
    }

    InferenceRuntime rt(cfg);
    if (!cfg.model.path.empty()) {
        auto lr = rt.load_model(cfg.model.path, cfg.to_load_options(), true);
        if (!lr.ok()) {
            std::cerr << "Error loading model: " << sanitize_for_terminal(lr.error().format()) << "\n";
            return 1;
        }
    } else {
        auto ir = rt.initialize(false);
        if (!ir.ok()) {
            std::cerr << "Error initializing runtime: " << sanitize_for_terminal(ir.error().format()) << "\n";
            return 1;
        }
    }

    ApiServer server(rt, cfg);
    g_active_server.store(&server, std::memory_order_release);
    auto sr = server.start();
    g_active_server.store(nullptr, std::memory_order_release);
    if (!sr.ok()) {
        std::cerr << "Server error: " << sanitize_for_terminal(sr.error().format()) << "\n";
        return 1;
    }
    return 0;
#endif
}

} // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    install_signal_handlers();

    CLI::App app{"llminfer — Native Cross-Platform LLM Inference Runtime", "llminfer"};
    app.require_subcommand(1);

    CommonCliOpts opts;

    // 1. version
    auto* sub_version = app.add_subcommand("version", "Print version and compiled backend features");
    bool ver_json = false;
    sub_version->add_flag("--json", ver_json, "Output as JSON");

    // 2. doctor
    auto* sub_doctor = app.add_subcommand("doctor", "Diagnose hardware, backends, and discovered models");
    bool doc_json = false;
    bool doc_probe_mlx = false;
    std::string doc_config;
    sub_doctor->add_option("-c,--config", doc_config, "Path to TOML configuration file");
    sub_doctor->add_flag("--json", doc_json, "Output as JSON");
    sub_doctor->add_flag("--probe-mlx", doc_probe_mlx, "Actively launch and probe the native MLX worker");

    // 3. devices
    auto* sub_devices = app.add_subcommand("devices", "List available CPU and GPU inference devices");
    bool dev_json = false;
    bool dev_probe_mlx = false;
    sub_devices->add_flag("--json", dev_json, "Output as JSON");
    sub_devices->add_flag("--probe-mlx", dev_probe_mlx, "Probe MLX worker devices");

    // 4. models
    auto* sub_models = app.add_subcommand("models", "Discover and inspect local models");
    sub_models->require_subcommand(1);
    auto* sub_models_list = sub_models->add_subcommand("list", "List locally available GGUF and MLX models");
    bool ml_json = false;
    std::string ml_config;
    std::vector<std::string> ml_dirs;
    sub_models_list->add_option("-c,--config", ml_config, "Configuration file");
    sub_models_list->add_option("--model-dir", ml_dirs, "Model search directory");
    sub_models_list->add_flag("--json", ml_json, "Output as JSON");

    auto* sub_models_inspect = sub_models->add_subcommand("inspect", "Inspect model metadata, shards, and estimated memory");
    std::string mi_target;
    bool mi_json = false;
    std::string mi_config;
    sub_models_inspect->add_option("target", mi_target, "Model path, alias, or discovered ID")->required();
    sub_models_inspect->add_option("-c,--config", mi_config, "Configuration file");
    sub_models_inspect->add_flag("--json", mi_json, "Output as JSON");

    auto* sub_models_pull = sub_models->add_subcommand("pull", "Explicitly download and SHA-256 verify a model");
    std::string mp_source;
    std::string mp_dest;
    std::string mp_revision = "main";
    std::string mp_file;
    std::string mp_sha256;
    uint64_t mp_max_bytes = PullOptions{}.max_download_bytes;
    bool mp_strict = false;
    bool mp_trust_lfs = false;
    bool mp_json = false;
    sub_models_pull->add_option("source", mp_source, "Model source (hf://org/repo[@rev] or https://...)")->required();
    sub_models_pull->add_option("--dir", mp_dest, "Destination models directory (default: ~/.llminfer/models)");
    sub_models_pull->add_option("--revision", mp_revision, "Repository branch, tag, or commit SHA");
    sub_models_pull->add_option("--file", mp_file, "Filename or substring filter (e.g. Q4_K_M.gguf)");
    sub_models_pull->add_option("--sha256", mp_sha256, "Expected SHA-256 hex digest");
    sub_models_pull->add_flag("--trust-upstream-lfs", mp_trust_lfs, "Trust Hub LFS digests in strict mode");
    sub_models_pull->add_option("--max-download-bytes", mp_max_bytes, "Total download limit (default 100 GiB)")
        ->check(CLI::PositiveNumber);
    sub_models_pull->add_flag("--strict", mp_strict, "Require trusted expected SHA-256 for every file");
    sub_models_pull->add_flag("--json", mp_json, "Output as JSON");

    auto* sub_models_verify = sub_models->add_subcommand("verify", "Verify local model files against llminfer-manifest.json");
    std::string mv_path;
    bool mv_json = false;
    sub_models_verify->add_option("path", mv_path, "Model directory or path to llminfer-manifest.json")->required();
    sub_models_verify->add_flag("--json", mv_json, "Output as JSON");

    // 5. run
    auto* sub_run = app.add_subcommand("run", "Run non-interactive inference on a prompt");
    add_model_cli_options(sub_run, opts);
    std::string run_prompt;
    std::string run_prompt_file;
    sub_run->add_option("-p,--prompt", run_prompt, "Input prompt text");
    sub_run->add_option("--prompt-file", run_prompt_file, "Read prompt from UTF-8 file");

    // 6. chat
    auto* sub_chat = app.add_subcommand("chat", "Start an interactive multi-turn chat REPL");
    add_model_cli_options(sub_chat, opts);

    // 7. benchmark
    auto* sub_bench = app.add_subcommand("benchmark", "Measure prompt processing and token generation performance");
    add_model_cli_options(sub_bench, opts);
    uint32_t bench_prompt_len = 128;
    uint32_t bench_gen_len = 64;
    uint32_t bench_warmup = 1;
    uint32_t bench_repeats = 3;
    bool bench_cached_prefix = false;
    sub_bench->add_option("--prompt-len", bench_prompt_len, "Target prompt length in tokens");
    sub_bench->add_option("--gen-len", bench_gen_len, "Tokens to generate per run");
    sub_bench->add_option("--warmup", bench_warmup, "Warm-up iterations");
    sub_bench->add_option("--repeats", bench_repeats, "Measured benchmark iterations");
    sub_bench->add_flag("--cached-prefix", bench_cached_prefix, "Also run a cached-prefix vs full-prefill comparison");

    // 8. serve
    auto* sub_serve = app.add_subcommand("serve", "Start the secure OpenAI/Anthropic-compatible REST API server");
    add_model_cli_options(sub_serve, opts);
    std::string srv_host = "127.0.0.1";
    uint16_t srv_port = 8080;
    std::string srv_auth = "required";
    std::string srv_key_file;
    std::string srv_tls_cert;
    std::string srv_tls_key;
    bool srv_metrics = false;
    sub_serve->add_option("--host", srv_host, "Listen host (default: 127.0.0.1)");
    sub_serve->add_option("--port", srv_port, "Listen port (default: 8080)");
    sub_serve->add_option("--auth", srv_auth, "Authentication mode: required, none (loopback-only)");
    sub_serve->add_option("--api-key-file", srv_key_file, "Path to API key file");
    sub_serve->add_option("--tls-cert", srv_tls_cert, "Path to PEM TLS certificate file");
    sub_serve->add_option("--tls-key", srv_tls_key, "Path to PEM TLS private key file");
    sub_serve->add_flag("--metrics", srv_metrics, "Enable /metrics endpoint");

    CLI11_PARSE(app, argc, argv);

    if (*sub_version) {
        return cmd_version(ver_json);
    }
    if (*sub_doctor) {
        AppConfig cfg;
        if (!doc_config.empty()) {
            auto r = load_config_file(doc_config);
            if (!r.ok()) { std::cerr << "Error: " << sanitize_for_terminal(r.error().format()) << "\n"; return 1; }
            cfg = std::move(r.value());
        }
        init_logging(cfg.runtime.log_level);
        return cmd_doctor(cfg, doc_json, doc_probe_mlx);
    }
    if (*sub_devices) {
        AppConfig cfg;
        init_logging("warn");
        return cmd_devices(cfg, dev_json, dev_probe_mlx);
    }
    if (*sub_models_list) {
        AppConfig cfg;
        if (!ml_config.empty()) {
            auto r = load_config_file(ml_config);
            if (!r.ok()) { std::cerr << "Error: " << sanitize_for_terminal(r.error().format()) << "\n"; return 1; }
            cfg = std::move(r.value());
        }
        for (const auto& d : ml_dirs) cfg.runtime.model_search_dirs.push_back(d);
        return cmd_models_list(cfg, ml_json);
    }
    if (*sub_models_inspect) {
        AppConfig cfg;
        if (!mi_config.empty()) {
            auto r = load_config_file(mi_config);
            if (!r.ok()) { std::cerr << "Error: " << sanitize_for_terminal(r.error().format()) << "\n"; return 1; }
            cfg = std::move(r.value());
        }
        return cmd_models_inspect(cfg, mi_target, mi_json);
    }
    if (*sub_models_pull) {
#if defined(LLMINFER_ENABLE_SERVER) && LLMINFER_ENABLE_SERVER
        PullOptions popts;
        popts.source = mp_source;
        popts.revision = mp_revision;
        popts.file_filter = mp_file;
        popts.expected_sha256 = mp_sha256;
        popts.max_download_bytes = mp_max_bytes;
        popts.strict = mp_strict;
        popts.trust_upstream_lfs = mp_trust_lfs;
        if (mp_dest.empty()) {
            const char* home = std::getenv("HOME");
            if (!home) home = std::getenv("USERPROFILE");
            popts.destination_dir = home ? (std::string(home) + "/.llminfer/models") : "./models";
        } else {
            popts.destination_dir = mp_dest;
        }
        if (const char* tok = std::getenv("HF_TOKEN"); mp_source.starts_with("hf://") && tok && *tok) {
            popts.auth_token = tok;
        }
        auto pr = pull_model(popts, [&](const PullProgress& p) {
            if (!mp_json && p.total_bytes > 0) {
                const double pct = 100.0 * static_cast<double>(p.downloaded_bytes) / static_cast<double>(p.total_bytes);
                std::cerr << "\r[" << (p.file_index + 1) << "/" << p.total_files << "] "
                          << sanitize_for_terminal(p.filename) << " " << std::fixed << std::setprecision(1) << pct << "%   " << std::flush;
            }
        });
        if (!mp_json) std::cerr << "\n";
        if (!pr.ok()) {
            std::cerr << "Error: " << sanitize_for_terminal(pr.error().format()) << "\n";
            return 1;
        }
        const auto& r = pr.value();
        if (mp_json) {
            nlohmann::json j;
            j["source"] = r.source;
            j["repo_id"] = r.repo_id;
            j["resolved_revision"] = r.resolved_revision;
            j["model_dir"] = r.model_dir;
            j["manifest_path"] = r.manifest_path;
            j["files"] = nlohmann::json::array();
            for (const auto& f : r.files) {
                j["files"].push_back({{"filename", f.filename}, {"size_bytes", f.size_bytes},
                                      {"sha256", f.sha256}, {"verified", f.verified},
                                      {"verification_source", f.verification_source}});
            }
            std::cout << j.dump(2) << "\n";
        } else {
            std::cout << "Pulled " << r.files.size() << " file(s) from " << sanitize_for_terminal(r.source)
                      << " (revision " << sanitize_for_terminal(r.resolved_revision) << ")\n"
                      << "Directory: " << sanitize_for_terminal(r.model_dir) << "\n"
                      << "Manifest:  " << sanitize_for_terminal(r.manifest_path) << "\n";
        }
        return 0;
#else
        std::cerr << "Error: 'models pull' requires a build with HTTP/TLS networking enabled (LLMINFER_BUILD_SERVER=ON)\n";
        return 1;
#endif
    }
    if (*sub_models_verify) {
#if defined(LLMINFER_ENABLE_SERVER) && LLMINFER_ENABLE_SERVER
        auto vr = verify_model_manifest(mv_path);
        if (!vr.ok()) {
            std::cerr << "Verification FAILED: " << sanitize_for_terminal(vr.error().format()) << "\n";
            return 1;
        }
        if (mv_json) {
            nlohmann::json j;
            j["verified"] = true;
            j["manifest_path"] = vr.value().manifest_path;
            j["resolved_revision"] = vr.value().resolved_revision;
            j["files_checked"] = vr.value().files_checked;
            j["files_verified"] = vr.value().files_verified;
            std::cout << j.dump(2) << "\n";
        } else {
            std::cout << "Verified " << vr.value().files_verified << "/" << vr.value().files_checked
                      << " file(s) OK (" << sanitize_for_terminal(vr.value().manifest_path) << ")\n";
        }
        return 0;
#else
        std::cerr << "Error: 'models verify' requires LLMINFER_BUILD_SERVER=ON\n";
        return 1;
#endif
    }

    CLI::App* active_sub = nullptr;
    if (*sub_run) active_sub = sub_run;
    else if (*sub_chat) active_sub = sub_chat;
    else if (*sub_bench) active_sub = sub_bench;
    else if (*sub_serve) active_sub = sub_serve;

    auto cfg_res = build_effective_config(active_sub, opts);
    if (!cfg_res.ok()) {
        std::cerr << "Configuration error: " << sanitize_for_terminal(cfg_res.error().format()) << "\n";
        return 2;
    }
    auto cfg = std::move(cfg_res.value());
    init_logging(cfg.runtime.log_level);

    if (*sub_run) return cmd_run(cfg, opts, run_prompt, run_prompt_file);
    if (*sub_chat) return cmd_chat(cfg, opts);
    if (*sub_bench) return cmd_benchmark(cfg, opts, bench_prompt_len, bench_gen_len, bench_warmup, bench_repeats, bench_cached_prefix);
    if (*sub_serve) {
        return cmd_serve(
            std::move(cfg),
            srv_host, srv_port,
            sub_serve->count("--host") > 0,
            sub_serve->count("--port") > 0,
            srv_auth, sub_serve->count("--auth") > 0,
            srv_key_file, srv_tls_cert, srv_tls_key, srv_metrics);
    }
    return 0;
}
