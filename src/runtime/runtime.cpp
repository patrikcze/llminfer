#include "llminfer/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

#include "llminfer/chat_template.hpp"
#include "llminfer/context_manager.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/security.hpp"
#include "llminfer/tool_parser.hpp"
#include "backends/gguf/gguf_backend.hpp"
#include "backends/mlx/mlx_backend.hpp"

namespace llminfer {

InferenceRuntime::InferenceRuntime(const AppConfig& config)
    : config_(config),
      scheduler_(std::make_unique<RequestScheduler>(
          config.runtime.max_parallel_requests,
          config.runtime.max_queued_requests)) {
    model_manager_.set_search_dirs(config_.runtime.model_search_dirs);
    model_manager_.set_aliases(config_.runtime.model_aliases);
    if (!config_.model.alias.empty() && !config_.model.path.empty()) {
        model_manager_.add_alias(config_.model.alias, config_.model.path);
    }
    gguf_backend_ = create_gguf_backend();
    mlx_backend_ = create_mlx_backend(config_.runtime.mlx_worker_path);
}

InferenceRuntime::~InferenceRuntime() {
    shutdown();
}

std::shared_ptr<InferenceRuntime::LoadedModelState> InferenceRuntime::snapshot_active_state() const {
    std::shared_lock<std::shared_mutex> lk(meta_mu_);
    return active_state_;
}

Result<void> InferenceRuntime::initialize(bool probe_mlx) {
    std::lock_guard<std::mutex> lk(lifecycle_mu_);
    if (!gguf_initialized_.load(std::memory_order_acquire) && gguf_backend_) {
        auto r = gguf_backend_->initialize();
        if (!r.ok()) return r;
        gguf_initialized_.store(true, std::memory_order_release);
    }
    // MLX worker starts LAZILY — only probed here if explicitly requested (e.g. `doctor --probe-mlx`).
    if (probe_mlx && !mlx_initialized_.load(std::memory_order_acquire) && mlx_backend_) {
        auto r = mlx_backend_->initialize();
        if (r.ok()) {
            mlx_initialized_.store(true, std::memory_order_release);
        } else {
            log_warn("MLX probe reported unavailable: " + r.error().format());
        }
    }
    return Result<void>::success();
}

void InferenceRuntime::shutdown() {
    if (scheduler_) {
        scheduler_->shutdown();
        scheduler_->wait_idle(std::chrono::milliseconds(15000));
    }

    std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
    std::shared_ptr<LoadedModelState> old_state;
    {
        std::unique_lock<std::shared_mutex> mlk(meta_mu_);
        old_state = std::move(active_state_);
    }

    if (old_state) {
        // Wait for any in-flight session execution to finish before freeing backend resources
        std::lock_guard<std::mutex> exec_lk(old_state->session_exec_mu);
        old_state->session.reset();
        if (old_state->backend) {
            old_state->backend->unload_model();
            old_state->backend = nullptr;
        }
    }
    if (mlx_backend_) {
        mlx_backend_->shutdown();
        mlx_initialized_.store(false, std::memory_order_release);
    }
    if (gguf_backend_) {
        gguf_backend_->shutdown();
        gguf_initialized_.store(false, std::memory_order_release);
    }
}

HardwareInfo InferenceRuntime::hardware_info() const {
    std::vector<DeviceInfo> devs;
    if (gguf_backend_ && gguf_initialized_.load(std::memory_order_acquire)) {
        auto gdevs = gguf_backend_->discover_devices();
        devs.insert(devs.end(), gdevs.begin(), gdevs.end());
    }
    if (mlx_backend_ && mlx_initialized_.load(std::memory_order_acquire)) {
        auto mdevs = mlx_backend_->discover_devices();
        devs.insert(devs.end(), mdevs.begin(), mdevs.end());
    }
    return detect_hardware(devs);
}

std::vector<BackendCapabilities> InferenceRuntime::backend_capabilities(bool probe_mlx) {
    std::vector<BackendCapabilities> caps;
    if (gguf_backend_) {
        if (!gguf_initialized_.load(std::memory_order_acquire)) {
            initialize(false);
        }
        caps.push_back(gguf_backend_->capabilities());
    }
    if (mlx_backend_) {
        if (probe_mlx && !mlx_initialized_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(lifecycle_mu_);
            if (!mlx_initialized_.load(std::memory_order_acquire)) {
                auto r = mlx_backend_->initialize();
                if (r.ok()) mlx_initialized_.store(true, std::memory_order_release);
            }
        }
        caps.push_back(mlx_backend_->capabilities());
    }
    return caps;
}

Result<ModelMetadata> InferenceRuntime::inspect_model(
    const std::string& identifier, bool allow_filesystem_path) const {
    return model_manager_.inspect(identifier, allow_filesystem_path);
}

Result<InferenceBackend*> InferenceRuntime::select_backend_locked(BackendType requested, ModelFormat format) {
    if (requested == BackendType::GGUF) {
        if (format != ModelFormat::GGUF) {
            return Error::make(ErrorCode::UnsupportedBackend,
                               "GGUF backend cannot load model format '" + std::string(model_format_name(format)) + "'");
        }
        if (!gguf_initialized_.load(std::memory_order_acquire)) {
            auto r = gguf_backend_->initialize();
            if (!r.ok()) return r.error();
            gguf_initialized_.store(true, std::memory_order_release);
        }
        return gguf_backend_.get();
    }

    if (requested == BackendType::MLX) {
        if (format != ModelFormat::MLX) {
            return Error::make(ErrorCode::UnsupportedBackend,
                               "MLX backend cannot load model format '" + std::string(model_format_name(format)) + "'");
        }
        if (!mlx_backend_) {
            return Error::make(ErrorCode::UnsupportedBackend, "MLX backend is not built into this binary");
        }
        if (!mlx_initialized_.load(std::memory_order_acquire)) {
            auto r = mlx_backend_->initialize();
            if (!r.ok()) return r.error();
            mlx_initialized_.store(true, std::memory_order_release);
        }
        return mlx_backend_.get();
    }

    // BackendType::Auto — pick strictly by validated model format
    if (format == ModelFormat::GGUF) {
        return select_backend_locked(BackendType::GGUF, format);
    }
    if (format == ModelFormat::MLX) {
        return select_backend_locked(BackendType::MLX, format);
    }
    return Error::make(ErrorCode::UnsupportedBackend, "Unable to determine backend for unknown model format");
}

Result<ModelMetadata> InferenceRuntime::load_model(
    const std::string& identifier,
    const ModelLoadOptions& opts,
    bool allow_filesystem_path) {

    auto resolved = model_manager_.resolve_model(identifier, allow_filesystem_path);
    if (!resolved.ok()) return resolved.error();

    std::lock_guard<std::mutex> life_lk(lifecycle_mu_);

    auto backend_res = select_backend_locked(opts.backend, resolved.value().format);
    if (!backend_res.ok()) return backend_res.error();
    InferenceBackend* backend = backend_res.value();

    // Detach any previous active state and wait for in-flight execution before unloading
    std::shared_ptr<LoadedModelState> prev_state;
    {
        std::unique_lock<std::shared_mutex> mlk(meta_mu_);
        prev_state = std::move(active_state_);
    }
    if (prev_state) {
        std::lock_guard<std::mutex> exec_lk(prev_state->session_exec_mu);
        prev_state->session.reset();
        if (prev_state->backend && prev_state->backend != backend) {
            prev_state->backend->unload_model();
        }
    }

    auto meta_res = backend->load_model(resolved.value().path, opts);
    if (!meta_res.ok()) return meta_res.error();

    auto sess_res = backend->create_session(opts);
    if (!sess_res.ok()) {
        backend->unload_model();
        return sess_res.error();
    }

    auto new_state = std::make_shared<LoadedModelState>();
    new_state->backend = backend;
    new_state->session = std::move(sess_res.value());
    new_state->metadata = meta_res.value();
    new_state->load_opts = opts;
    new_state->backend_caps = backend->capabilities();
    new_state->backend_name = backend->name();
    new_state->context_capacity = new_state->session->context_capacity();
    new_state->model_load_ms = backend->last_model_load_ms();
    if (!resolved.value().alias.empty()) {
        new_state->metadata.alias = resolved.value().alias;
        new_state->model_alias = resolved.value().alias;
    } else {
        new_state->model_alias = new_state->metadata.id;
    }

    // Clamp scheduler concurrency to the backend's actual verified session capacity
    // so we never advertise parallel execution when requests would only serialize on a mutex.
    if (scheduler_) {
        scheduler_->set_backend_concurrency_limit(new_state->backend_caps.max_parallel_sessions);
    }

    ModelMetadata out_meta = new_state->metadata;
    {
        std::unique_lock<std::shared_mutex> mlk(meta_mu_);
        active_state_ = std::move(new_state);
    }
    return out_meta;
}

Result<void> InferenceRuntime::unload_model() {
    std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
    std::shared_ptr<LoadedModelState> old_state;
    {
        std::unique_lock<std::shared_mutex> mlk(meta_mu_);
        old_state = std::move(active_state_);
    }
    if (old_state) {
        std::lock_guard<std::mutex> exec_lk(old_state->session_exec_mu);
        old_state->session.reset();
        if (old_state->backend) {
            return old_state->backend->unload_model();
        }
    }
    return Result<void>::success();
}

bool InferenceRuntime::is_ready() const {
    auto st = snapshot_active_state();
    return st != nullptr && st->session != nullptr && !st->unhealthy.load(std::memory_order_acquire) &&
           st->session->is_healthy();
}

RuntimeStatus InferenceRuntime::status() const {
    // Non-blocking snapshot: NEVER waits on generation mutex!
    auto state = snapshot_active_state();
    RuntimeStatus st;
    st.model_loaded = (state != nullptr && state->session != nullptr);
    if (st.model_loaded) {
        st.session_healthy = !state->unhealthy.load(std::memory_order_acquire) && state->session->is_healthy();
        st.active_backend = state->backend_name;
        st.active_model_id = state->metadata.id;
        st.active_model_alias = state->model_alias;
        st.active_model_path = state->metadata.path;
        st.model_metadata = state->metadata;
        st.backend_capabilities = state->backend_caps;
        st.context_capacity = state->context_capacity;
        st.context_used = state->context_used.load(std::memory_order_relaxed);
        st.active_sessions = state->active_executions.load(std::memory_order_relaxed);
        st.model_load_ms = state->model_load_ms;
    }
    st.process_rss_bytes = current_process_rss_bytes();
    if (scheduler_) st.scheduler = scheduler_->stats();
    return st;
}

Result<uint32_t> InferenceRuntime::count_tokens(
    const std::vector<Message>& messages,
    const std::vector<ToolDefinition>& tools,
    const ToolChoice& tool_choice,
    const std::string& template_override) {
    auto state = snapshot_active_state();
    if (!state || !state->session) {
        return Error::make(ErrorCode::ModelNotFound, "No model loaded");
    }
    std::lock_guard<std::mutex> exec_lk(state->session_exec_mu);
    if (!state->session) {
        return Error::make(ErrorCode::ModelNotFound, "Model was unloaded");
    }
    auto rendered = ChatTemplateEngine::render(
        state->metadata, messages, tools, tool_choice,
        template_override.empty() ? state->load_opts.chat_template_override : template_override,
        true,
        [&](const std::vector<Message>& msgs, bool add_gen, const std::string& ov) {
            return state->session->apply_chat_template(msgs, add_gen, ov);
        });
    if (!rendered.ok()) return rendered.error();
    auto toks = state->session->tokenize(rendered.value().prompt, rendered.value().add_bos, true);
    if (!toks.ok()) return toks.error();
    return static_cast<uint32_t>(toks.value().size());
}

Result<uint32_t> InferenceRuntime::count_raw_tokens(const std::string& text) {
    auto state = snapshot_active_state();
    if (!state || !state->session) {
        return Error::make(ErrorCode::ModelNotFound, "No model loaded");
    }
    std::lock_guard<std::mutex> exec_lk(state->session_exec_mu);
    if (!state->session) {
        return Error::make(ErrorCode::ModelNotFound, "Model was unloaded");
    }
    auto toks = state->session->tokenize(text, true, true);
    if (!toks.ok()) return toks.error();
    return static_cast<uint32_t>(toks.value().size());
}

Result<GenerationResult> InferenceRuntime::generate(
    const GenerationRequest& req,
    const StreamCallback& on_event) {

    auto sp_check = validate_sampling_params(req.sampling);
    if (!sp_check.ok()) return sp_check.error();

    const std::string req_id = req.request_id.empty() ? RequestScheduler::generate_request_id() : req.request_id;
    const auto now = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point deadline;
    if (req.deadline.has_value()) {
        deadline = *req.deadline;
    } else if (req.timeout_ms.has_value()) {
        deadline = now + std::chrono::milliseconds(std::max<uint32_t>(1, *req.timeout_ms));
    } else {
        deadline = now + std::chrono::seconds(std::max<uint32_t>(1, config_.server.request_timeout_seconds));
    }

    Result<GenerationResult> final_result = Error::make(ErrorCode::InternalError, "Not executed");

    auto sched_res = scheduler_->execute(
        req_id,
        req.cancel,
        deadline,
        [&](double queue_wait_ms, std::chrono::steady_clock::time_point unified_deadline) -> Result<void> {
            auto state = snapshot_active_state();
            if (!state || !state->session || !state->backend) {
                final_result = Error::make(ErrorCode::ModelNotFound, "No model is currently loaded");
                return final_result.error();
            }

            std::lock_guard<std::mutex> exec_lk(state->session_exec_mu);
            if (!state->session) {
                final_result = Error::make(ErrorCode::ModelNotFound, "Model was unloaded before execution began");
                return final_result.error();
            }
            if (!state->session->is_healthy() || state->unhealthy.load(std::memory_order_acquire)) {
                state->unhealthy.store(true, std::memory_order_release);
                final_result = Error::make(ErrorCode::WorkerCrashed,
                                           "Active inference session is unhealthy (worker terminated); reload model to recover");
                return final_result.error();
            }

            state->active_executions.fetch_add(1, std::memory_order_relaxed);
            struct ActiveExecGuard {
                std::atomic<uint32_t>& counter;
                ~ActiveExecGuard() { counter.fetch_sub(1, std::memory_order_relaxed); }
            } active_guard{state->active_executions};

            if (req.cancel.is_cancelled()) {
                const auto code = req.cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
                final_result = Error::make(code, "Request cancelled before prompt preparation");
                return final_result.error();
            }
            if (std::chrono::steady_clock::now() >= unified_deadline) {
                final_result = Error::make(ErrorCode::InferenceTimeout, "Unified request deadline expired before prompt preparation");
                return final_result.error();
            }

            SamplingParams eff_sampling = req.sampling;

            // Reject raw GBNF grammar explicitly when backend does not support GBNF grammars
            if (!eff_sampling.gbnf_grammar.empty() && !state->backend_caps.supports_grammar) {
                final_result = Error::make(
                    ErrorCode::InvalidArgument,
                    "Raw GBNF grammar is not supported by backend '" + state->backend_name + "'",
                    "Use json_schema or response_format_json instead",
                    "gbnf_grammar");
                return final_result.error();
            }

            // Validate and route JSON Schema / JSON object structured outputs according to backend capabilities
            if (!eff_sampling.json_schema.empty()) {
                auto schema_check = ToolCallParser::validate_json_schema(eff_sampling.json_schema);
                if (!schema_check.ok()) {
                    final_result = schema_check.error();
                    return schema_check.error();
                }
                if (state->backend_caps.supports_native_json_schema) {
                    // Backend natively compiles/enforces json_schema (e.g., MLXGuidedGeneration)
                } else if (state->backend_caps.supports_grammar) {
                    auto gbnf = ToolCallParser::json_schema_to_gbnf(eff_sampling.json_schema);
                    if (!gbnf.ok()) {
                        final_result = gbnf.error();
                        return gbnf.error();
                    }
                    eff_sampling.gbnf_grammar = gbnf.value();
                } else {
                    final_result = Error::make(
                        ErrorCode::UnsupportedFeature,
                        "JSON Schema structured output is not supported by backend '" +
                        state->backend_name + "'");
                    return final_result.error();
                }
            } else if (eff_sampling.response_format_json && eff_sampling.gbnf_grammar.empty()) {
                if (state->backend_caps.supports_native_json_schema) {
                    // Backend natively enforces JSON object output
                } else if (state->backend_caps.supports_grammar) {
                    eff_sampling.gbnf_grammar = ToolCallParser::strict_json_object_gbnf();
                } else {
                    final_result = Error::make(
                        ErrorCode::UnsupportedFeature,
                        "JSON object response_format is not supported by backend '" +
                        state->backend_name + "' (no structured output support)");
                    return final_result.error();
                }
            }

            std::string formatted_prompt;
            std::string template_used = "raw";
            std::string template_reason = "raw_completion_mode";
            bool add_bos = true;

            if (req.is_raw_completion) {
                formatted_prompt = req.raw_prompt;
            } else {
                const auto ctx_cap = state->context_capacity;
                ContextManager ctx_mgr(
                    state->metadata.context_length,
                    ctx_cap,
                    state->load_opts.overflow_policy,
                    state->load_opts.allow_context_shift && state->backend_caps.supports_context_shift);

                auto render_msgs = [&](const std::vector<Message>& msgs) -> Result<RenderedPrompt> {
                    return ChatTemplateEngine::render(
                        state->metadata, msgs, req.tools, req.tool_choice,
                        state->load_opts.chat_template_override, true,
                        [&](const std::vector<Message>& m, bool add_gen, const std::string& ov) {
                            return state->session->apply_chat_template(m, add_gen, ov);
                        });
                };

                auto adjusted_msgs = ctx_mgr.apply_overflow_policy(
                    req.messages,
                    [&](const std::vector<Message>& m) -> Result<uint32_t> {
                        auto rp = render_msgs(m);
                        if (!rp.ok()) return rp.error();
                        auto toks = state->session->tokenize(rp.value().prompt, rp.value().add_bos, true);
                        if (!toks.ok()) return toks.error();
                        return static_cast<uint32_t>(toks.value().size());
                    },
                    static_cast<uint32_t>(eff_sampling.max_tokens));
                if (!adjusted_msgs.ok()) {
                    final_result = adjusted_msgs.error();
                    return adjusted_msgs.error();
                }

                auto rendered = render_msgs(adjusted_msgs.value());
                if (!rendered.ok()) {
                    final_result = rendered.error();
                    return rendered.error();
                }
                formatted_prompt = rendered.value().prompt;
                template_used = rendered.value().template_used;
                template_reason = std::string(template_policy_name(rendered.value().policy)) + ": " +
                                  rendered.value().selection_reason;
                add_bos = rendered.value().add_bos;
                for (const auto& s : rendered.value().default_stop_sequences) {
                    if (std::find(eff_sampling.stop_sequences.begin(), eff_sampling.stop_sequences.end(), s) ==
                        eff_sampling.stop_sequences.end()) {
                        eff_sampling.stop_sequences.push_back(s);
                    }
                }
            }

            if (std::chrono::steady_clock::now() >= unified_deadline) {
                final_result = Error::make(ErrorCode::InferenceTimeout,
                                           "Unified request deadline expired during chat template / tokenization");
                return final_result.error();
            }

            // Wrap stream callback in a zero-latency <think>/<thought> delimiter filter
            // for chat mode so reasoning blocks are separated cleanly from visible text.
            struct ReasoningStreamFilter {
                bool enabled = false;
                bool expose_reasoning = false;
                bool in_thinking = false;
                bool strip_leading_ws = false;
                std::string close_tag = "</think>";
                std::string buf;
                StreamCallback downstream;

                static bool ends_with_partial_tag(const std::string& s, const char* tag) {
                    const size_t tlen = std::strlen(tag);
                    const size_t max_k = std::min(s.size(), tlen - 1);
                    for (size_t k = max_k; k >= 1; --k) {
                        if (s.compare(s.size() - k, k, tag, k) == 0) return true;
                    }
                    return false;
                }

                bool emit_visible(std::string s) {
                    if (strip_leading_ws) {
                        size_t i = 0;
                        while (i < s.size() && (s[i] == '\n' || s[i] == '\r' || s[i] == ' ')) ++i;
                        s.erase(0, i);
                        if (!s.empty()) strip_leading_ws = false;
                    }
                    if (s.empty() || !downstream) return true;
                    GenerationEvent ev;
                    ev.type = GenerationEventType::TextDelta;
                    ev.text = std::move(s);
                    return downstream(ev);
                }

                bool emit_reasoning(std::string s) {
                    if (!expose_reasoning || s.empty() || !downstream) return true;
                    GenerationEvent ev;
                    ev.type = GenerationEventType::ReasoningDelta;
                    ev.text = std::move(s);
                    return downstream(ev);
                }

                bool push(const GenerationEvent& ev) {
                    if (!enabled || ev.type != GenerationEventType::TextDelta) {
                        return downstream ? downstream(ev) : true;
                    }
                    buf += ev.text;
                    while (!buf.empty()) {
                        if (!in_thinking) {
                            size_t p1 = buf.find("<think>");
                            size_t p2 = buf.find("<thought>");
                            size_t p3 = buf.find("<|channel>thought");
                            size_t pos = std::min({p1, p2, p3});
                            if (pos != std::string::npos) {
                                if (!emit_visible(buf.substr(0, pos))) return false;
                                if (pos == p1) {
                                    buf.erase(0, pos + 7);
                                    close_tag = "</think>";
                                } else if (pos == p2) {
                                    buf.erase(0, pos + 9);
                                    close_tag = "</thought>";
                                } else {
                                    buf.erase(0, pos + 17);
                                    close_tag = "<channel|>";
                                }
                                in_thinking = true;
                                continue;
                            }
                            if (ends_with_partial_tag(buf, "<think>") ||
                                ends_with_partial_tag(buf, "<thought>") ||
                                ends_with_partial_tag(buf, "<|channel>thought")) {
                                size_t lt = buf.rfind('<');
                                if (lt != std::string::npos && lt > 0) {
                                    if (!emit_visible(buf.substr(0, lt))) return false;
                                    buf.erase(0, lt);
                                }
                                break;
                            }
                            std::string chunk = std::move(buf);
                            buf.clear();
                            if (!emit_visible(std::move(chunk))) return false;
                        } else {
                            size_t cpos = buf.find(close_tag);
                            if (cpos != std::string::npos) {
                                if (!emit_reasoning(buf.substr(0, cpos))) return false;
                                buf.erase(0, cpos + close_tag.size());
                                in_thinking = false;
                                strip_leading_ws = true;
                                continue;
                            }
                            if (ends_with_partial_tag(buf, close_tag.c_str())) {
                                size_t lt = buf.rfind('<');
                                if (lt != std::string::npos && lt > 0) {
                                    if (!emit_reasoning(buf.substr(0, lt))) return false;
                                    buf.erase(0, lt);
                                }
                                break;
                            }
                            std::string chunk = std::move(buf);
                            buf.clear();
                            if (!emit_reasoning(std::move(chunk))) return false;
                        }
                    }
                    return true;
                }

                void flush() {
                    if (!enabled || buf.empty()) return;
                    if (in_thinking) {
                        emit_reasoning(std::move(buf));
                    } else {
                        emit_visible(std::move(buf));
                    }
                    buf.clear();
                }
            } filter;

            // Wrap callback with exception containment so a faulty callback never crashes the runtime.
            std::atomic<bool> cb_threw{false};
            std::string cb_error_msg;
            auto safe_on_event = [&](const GenerationEvent& ev) -> bool {
                if (!on_event) return true;
                try {
                    return on_event(ev);
                } catch (const std::exception& e) {
                    cb_threw.store(true, std::memory_order_release);
                    cb_error_msg = e.what();
                    req.cancel.cancel();
                    return false;
                } catch (...) {
                    cb_threw.store(true, std::memory_order_release);
                    cb_error_msg = "Unknown exception in generation event callback";
                    req.cancel.cancel();
                    return false;
                }
            };

            filter.enabled = (!req.is_raw_completion && on_event != nullptr);
            filter.expose_reasoning = req.expose_reasoning;
            filter.downstream = safe_on_event;
            if (!req.is_raw_completion) {
                auto ends_with = [](const std::string& s, const std::string& suf) {
                    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
                };
                if (ends_with(formatted_prompt, "<think>") || ends_with(formatted_prompt, "<think>\n")) {
                    filter.in_thinking = true;
                    filter.close_tag = "</think>";
                } else if (ends_with(formatted_prompt, "<thought>") || ends_with(formatted_prompt, "<thought>\n")) {
                    filter.in_thinking = true;
                    filter.close_tag = "</thought>";
                }
            }

            StreamCallback effective_cb = nullptr;
            if (on_event) {
                effective_cb = [&filter](const GenerationEvent& ev) { return filter.push(ev); };
            }

            const PrefixCachePolicy effective_policy =
                req.prefix_cache_policy.value_or(state->load_opts.prefix_cache_policy);

            SessionGenerateOptions s_opts;
            s_opts.boundary_id = (effective_policy == PrefixCachePolicy::Off) ? std::string() : req.session_boundary_id;
            s_opts.template_id = template_used;
            s_opts.add_bos = add_bos;
            s_opts.prefix_cache_policy = effective_policy;
            s_opts.deadline = unified_deadline;

            auto gen_res = state->session->generate_prompt(
                formatted_prompt, eff_sampling, req.cancel, effective_cb, s_opts);
            filter.flush();
            state->context_used.store(state->session->context_used(), std::memory_order_relaxed);

            if (!gen_res.ok()) {
                if (gen_res.error().code == ErrorCode::WorkerCrashed || !state->session->is_healthy()) {
                    state->unhealthy.store(true, std::memory_order_release);
                }
                const Error reported_err = cb_threw.load(std::memory_order_acquire)
                                               ? Error::make(ErrorCode::InternalError,
                                                             "Generation event callback threw an exception",
                                                             cb_error_msg)
                                               : gen_res.error();
                if (on_event && !cb_threw.load(std::memory_order_acquire)) {
                    GenerationEvent term_ev;
                    if (reported_err.code == ErrorCode::Cancelled ||
                        reported_err.code == ErrorCode::ClientDisconnected) {
                        term_ev.type = GenerationEventType::Cancelled;
                        term_ev.finish_reason = FinishReason::Cancelled;
                    } else {
                        term_ev.type = GenerationEventType::Error;
                        term_ev.finish_reason = FinishReason::Error;
                    }
                    term_ev.error = reported_err;
                    (void)safe_on_event(term_ev);
                }
                final_result = reported_err;
                return reported_err;
            }

            auto out = std::move(gen_res.value());
            if (effective_policy == PrefixCachePolicy::Off && !out.metrics.prefix_cache_reused) {
                out.metrics.full_prefill_reason = "prefix_cache_disabled";
            }
            out.request_id = req_id;
            out.template_used = template_used;
            out.template_selection_reason = template_reason;
            out.metrics.queue_wait_ms = queue_wait_ms;
            out.metrics.model_load_ms = state->model_load_ms;

            // Separate reasoning blocks in chat mode & preserve all valid tool calls
            const std::string raw_backend_text = out.text;
            if (!req.is_raw_completion) {
                auto parsed = ToolCallParser::parse(out.text, req.tools, true);
                if (!req.tools.empty() && (parsed.has_valid_tool_calls || !parsed.tool_calls.empty())) {
                    out.text = parsed.visible_text;
                    out.tool_calls = std::move(parsed.tool_calls);
                    if (parsed.has_valid_tool_calls) {
                        out.finish_reason = FinishReason::ToolCalls;
                    }
                } else {
                    out.text = parsed.visible_text;
                }
                if (req.expose_reasoning) {
                    out.reasoning = std::move(parsed.reasoning_text);
                }
            }

            // Explicit opt-in diagnostic trace (disabled by default; warns about sensitive content)
            const char* trace_env = std::getenv("LLMINFER_DIAGNOSTIC_TRACE_FILE");
            if (req.diagnostic_trace || (trace_env && *trace_env)) {
                static std::atomic<bool> warned_once{false};
                if (!warned_once.exchange(true, std::memory_order_relaxed)) {
                    log_warn("DIAGNOSTIC TRACE ENABLED: trace output may contain raw prompts and model outputs; protect destination file.");
                }
                nlohmann::json trace_j = {
                    {"request_id", req_id},
                    {"backend", out.backend_name},
                    {"template_used", template_used},
                    {"template_selection_reason", template_reason},
                    {"prefix_cache_reused", out.metrics.prefix_cache_reused},
                    {"full_prefill_reason", out.metrics.full_prefill_reason},
                    {"raw_output", raw_backend_text},
                    {"visible_text", out.text},
                    {"tool_calls_count", out.tool_calls.size()}
                };
                nlohmann::json tc_diag = nlohmann::json::array();
                for (const auto& tc : out.tool_calls) {
                    tc_diag.push_back({
                        {"id", tc.id},
                        {"name", tc.name},
                        {"status", static_cast<int>(tc.status)},
                        {"parse_error", tc.parse_error}
                    });
                }
                trace_j["tool_parser_decisions"] = std::move(tc_diag);
                if (trace_env && *trace_env) {
                    const std::string line = trace_j.dump() + "\n";
#if !defined(_WIN32)
                    // Create with restrictive 0600 permissions atomically and refuse symlinks (O_NOFOLLOW).
                    const int fd = ::open(trace_env, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0600);
                    if (fd < 0) {
                        log_warn("Failed to safely open diagnostic trace file '" + std::string(trace_env) +
                                 "': " + std::strerror(errno));
                    } else {
                        size_t off = 0;
                        while (off < line.size()) {
                            const ssize_t w = ::write(fd, line.data() + off, line.size() - off);
                            if (w < 0) {
                                if (errno == EINTR) continue;
                                log_warn("Failed writing diagnostic trace file");
                                break;
                            }
                            off += static_cast<size_t>(w);
                        }
                        ::close(fd);
                    }
#else
                    std::ofstream ofs(trace_env, std::ios::app);
                    if (ofs.is_open()) {
                        ofs << line;
                        ofs.close();
                    } else {
                        log_warn("Failed to open diagnostic trace file");
                    }
#endif
                } else {
                    log_debug("[diagnostic_trace] " + trace_j.dump());
                }
            }

            // Never emit Completed after cancellation or callback exception
            if (cb_threw.load(std::memory_order_acquire)) {
                final_result = Error::make(ErrorCode::InternalError,
                                           "Generation event callback threw an exception",
                                           cb_error_msg);
                return final_result.error();
            }
            if (req.cancel.is_cancelled()) {
                const auto code = req.cancel.is_client_disconnected()
                                      ? ErrorCode::ClientDisconnected
                                      : ErrorCode::Cancelled;
                final_result = Error::make(code, "Request cancelled before completion");
                return final_result.error();
            }

            total_prompt_tokens_.fetch_add(out.usage.prompt_tokens, std::memory_order_relaxed);
            total_completion_tokens_.fetch_add(out.usage.completion_tokens, std::memory_order_relaxed);

            // Emit structured canonical tool-call events (Start -> Delta -> Complete) before Completed,
            // strictly respecting every callback return value.
            if (on_event) {
                auto emit_or_cancel = [&](const GenerationEvent& ev) -> bool {
                    if (!safe_on_event(ev)) {
                        req.cancel.cancel();
                        return false;
                    }
                    return true;
                };

                uint32_t tc_idx = 0;
                for (const auto& tc : out.tool_calls) {
                    if (tc.status != ToolCallStatus::Valid) continue;
                    GenerationEvent start_ev;
                    start_ev.type = GenerationEventType::ToolCallStart;
                    start_ev.tool_call_index = tc_idx;
                    start_ev.tool_call_id = tc.id;
                    start_ev.tool_call_name = tc.name;
                    if (!emit_or_cancel(start_ev)) break;

                    GenerationEvent delta_ev;
                    delta_ev.type = GenerationEventType::ToolCallDelta;
                    delta_ev.tool_call_index = tc_idx;
                    delta_ev.tool_call_id = tc.id;
                    delta_ev.tool_call_name = tc.name;
                    delta_ev.arguments_delta = tc.arguments_json;
                    if (!emit_or_cancel(delta_ev)) break;

                    GenerationEvent comp_ev;
                    comp_ev.type = GenerationEventType::ToolCallComplete;
                    comp_ev.tool_call_index = tc_idx;
                    comp_ev.tool_call_id = tc.id;
                    comp_ev.tool_call_name = tc.name;
                    comp_ev.tool_call = tc;
                    if (!emit_or_cancel(comp_ev)) break;
                    ++tc_idx;
                }

                if (cb_threw.load(std::memory_order_acquire)) {
                    final_result = Error::make(ErrorCode::InternalError,
                                               "Generation event callback threw an exception",
                                               cb_error_msg);
                    return final_result.error();
                }
                if (req.cancel.is_cancelled()) {
                    const auto code = req.cancel.is_client_disconnected()
                                          ? ErrorCode::ClientDisconnected
                                          : ErrorCode::Cancelled;
                    final_result = Error::make(code, "Request cancelled during event delivery");
                    return final_result.error();
                }

                GenerationEvent done_ev;
                done_ev.type = GenerationEventType::Completed;
                done_ev.finish_reason = out.finish_reason;
                done_ev.stop_sequence_matched = out.stop_sequence_matched;
                done_ev.usage = out.usage;
                done_ev.metrics = out.metrics;
                (void)emit_or_cancel(done_ev);
                if (cb_threw.load(std::memory_order_acquire)) {
                    final_result = Error::make(ErrorCode::InternalError,
                                               "Generation event callback threw an exception",
                                               cb_error_msg);
                    return final_result.error();
                }
            }

            final_result = std::move(out);
            return Result<void>::success();
        });

    if (!sched_res.ok()) {
        if (sched_res.error().code == ErrorCode::Cancelled ||
            sched_res.error().code == ErrorCode::ClientDisconnected) {
            total_cancelled_requests_.fetch_add(1, std::memory_order_relaxed);
        } else if (sched_res.error().code == ErrorCode::Timeout ||
                   sched_res.error().code == ErrorCode::QueueTimeout ||
                   sched_res.error().code == ErrorCode::InferenceTimeout) {
            total_timed_out_requests_.fetch_add(1, std::memory_order_relaxed);
        }
        if (final_result.ok()) {
            return sched_res.error();
        }
        return final_result.error().code == ErrorCode::InternalError ? sched_res.error() : final_result.error();
    }
    return final_result;
}

Result<EmbeddingResult> InferenceRuntime::embed(
    const std::vector<std::string>& inputs,
    const CancelToken& cancel) {
    const std::string req_id = RequestScheduler::generate_request_id();
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(std::max<uint32_t>(1, config_.server.request_timeout_seconds));
    Result<EmbeddingResult> out = Error::make(ErrorCode::InternalError, "Not executed");
    auto r = scheduler_->execute(
        req_id, cancel, deadline,
        [&](double, std::chrono::steady_clock::time_point unified_deadline) -> Result<void> {
            auto state = snapshot_active_state();
            if (!state || !state->session) {
                out = Error::make(ErrorCode::ModelNotFound, "No model is currently loaded");
                return out.error();
            }
            std::lock_guard<std::mutex> exec_lk(state->session_exec_mu);
            if (!state->session) {
                out = Error::make(ErrorCode::ModelNotFound, "Model was unloaded");
                return out.error();
            }
            out = state->session->embed(inputs, cancel, unified_deadline);
            return out.ok() ? Result<void>::success() : out.error();
        });
    if (!r.ok()) return r.error();
    return out;
}

Result<void> InferenceRuntime::reset_session_context() {
    auto state = snapshot_active_state();
    if (!state || !state->session) return Result<void>::success();
    std::lock_guard<std::mutex> exec_lk(state->session_exec_mu);
    if (!state->session) return Result<void>::success();
    auto r = state->session->reset_context();
    state->context_used.store(state->session->context_used(), std::memory_order_relaxed);
    return r;
}

std::string InferenceRuntime::prometheus_metrics() const {
    const auto st = status();
    std::ostringstream oss;
    oss << "# HELP llminfer_model_loaded Whether a model is currently loaded (1 or 0)\n"
        << "# TYPE llminfer_model_loaded gauge\n"
        << "llminfer_model_loaded " << (st.model_loaded ? 1 : 0) << "\n"
        << "# HELP llminfer_session_healthy Whether the active inference session is healthy (1 or 0)\n"
        << "# TYPE llminfer_session_healthy gauge\n"
        << "llminfer_session_healthy " << (st.session_healthy ? 1 : 0) << "\n"
        << "# HELP llminfer_requests_total Total inference requests by outcome\n"
        << "# TYPE llminfer_requests_total counter\n"
        << "llminfer_requests_total{outcome=\"completed\"} " << st.scheduler.total_completed << "\n"
        << "llminfer_requests_total{outcome=\"failed\"} " << st.scheduler.total_failed << "\n"
        << "llminfer_requests_total{outcome=\"cancelled\"} " << st.scheduler.total_cancelled << "\n"
        << "llminfer_requests_total{outcome=\"timed_out\"} " << st.scheduler.total_timed_out << "\n"
        << "llminfer_requests_total{outcome=\"rejected\"} " << st.scheduler.total_rejected << "\n"
        << "# HELP llminfer_active_requests Currently executing inference requests\n"
        << "# TYPE llminfer_active_requests gauge\n"
        << "llminfer_active_requests " << st.scheduler.active_requests << "\n"
        << "# HELP llminfer_queued_requests Currently queued inference requests\n"
        << "# TYPE llminfer_queued_requests gauge\n"
        << "llminfer_queued_requests " << st.scheduler.queued_requests << "\n"
        << "# HELP llminfer_effective_max_parallel Effective backend-clamped execution concurrency\n"
        << "# TYPE llminfer_effective_max_parallel gauge\n"
        << "llminfer_effective_max_parallel " << st.scheduler.max_parallel << "\n"
        << "# HELP llminfer_tokens_total Total tokens processed\n"
        << "# TYPE llminfer_tokens_total counter\n"
        << "llminfer_tokens_total{direction=\"prompt\"} " << total_prompt_tokens_.load() << "\n"
        << "llminfer_tokens_total{direction=\"completion\"} " << total_completion_tokens_.load() << "\n"
        << "# HELP llminfer_process_rss_bytes Current process resident memory in bytes\n"
        << "# TYPE llminfer_process_rss_bytes gauge\n"
        << "llminfer_process_rss_bytes " << st.process_rss_bytes << "\n";
    return oss.str();
}

} // namespace llminfer
