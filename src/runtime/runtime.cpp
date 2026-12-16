#include "llminfer/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>

#include "llminfer/chat_template.hpp"
#include "llminfer/context_manager.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/tool_parser.hpp"
#include "src/backends/gguf/gguf_backend.hpp"
#include "src/backends/mlx/mlx_backend.hpp"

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

Result<void> InferenceRuntime::initialize(bool probe_mlx) {
    if (!gguf_initialized_ && gguf_backend_) {
        auto r = gguf_backend_->initialize();
        if (!r.ok()) return r;
        gguf_initialized_ = true;
    }
    // MLX worker starts LAZILY — only probed here if explicitly requested (e.g. `doctor --probe-mlx`).
    if (probe_mlx && !mlx_initialized_ && mlx_backend_) {
        auto r = mlx_backend_->initialize();
        if (r.ok()) {
            mlx_initialized_ = true;
        } else {
            log_warn("MLX probe reported unavailable: " + r.error().format());
        }
    }
    return Result<void>::success();
}

void InferenceRuntime::shutdown() {
    if (scheduler_) scheduler_->shutdown();
    std::lock_guard<std::mutex> lock(state_mu_);
    active_session_.reset();
    if (active_backend_) {
        active_backend_->unload_model();
        active_backend_ = nullptr;
    }
    if (mlx_backend_) {
        mlx_backend_->shutdown();
        mlx_initialized_ = false;
    }
    if (gguf_backend_) {
        gguf_backend_->shutdown();
        gguf_initialized_ = false;
    }
}

HardwareInfo InferenceRuntime::hardware_info() const {
    std::vector<DeviceInfo> devs;
    if (gguf_backend_ && gguf_initialized_) {
        auto gdevs = gguf_backend_->discover_devices();
        devs.insert(devs.end(), gdevs.begin(), gdevs.end());
    }
    if (mlx_backend_ && mlx_initialized_) {
        auto mdevs = mlx_backend_->discover_devices();
        devs.insert(devs.end(), mdevs.begin(), mdevs.end());
    }
    return detect_hardware(devs);
}

std::vector<BackendCapabilities> InferenceRuntime::backend_capabilities(bool probe_mlx) {
    std::vector<BackendCapabilities> caps;
    if (gguf_backend_) {
        if (!gguf_initialized_) initialize(false);
        caps.push_back(gguf_backend_->capabilities());
    }
    if (mlx_backend_) {
        if (probe_mlx && !mlx_initialized_) {
            auto r = mlx_backend_->initialize();
            if (r.ok()) mlx_initialized_ = true;
        }
        caps.push_back(mlx_backend_->capabilities());
    }
    return caps;
}

Result<ModelMetadata> InferenceRuntime::inspect_model(
    const std::string& identifier, bool allow_filesystem_path) const {
    return model_manager_.inspect(identifier, allow_filesystem_path);
}

Result<InferenceBackend*> InferenceRuntime::select_backend(BackendType requested, ModelFormat format) {
    if (requested == BackendType::GGUF) {
        if (format != ModelFormat::GGUF) {
            return Error::make(ErrorCode::UnsupportedBackend,
                               "GGUF backend cannot load model format '" + std::string(model_format_name(format)) + "'");
        }
        if (!gguf_initialized_) {
            auto r = gguf_backend_->initialize();
            if (!r.ok()) return r.error();
            gguf_initialized_ = true;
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
        if (!mlx_initialized_) {
            auto r = mlx_backend_->initialize();
            if (!r.ok()) return r.error();
            mlx_initialized_ = true;
        }
        return mlx_backend_.get();
    }

    // BackendType::Auto — pick strictly by validated model format
    if (format == ModelFormat::GGUF) {
        return select_backend(BackendType::GGUF, format);
    }
    if (format == ModelFormat::MLX) {
        return select_backend(BackendType::MLX, format);
    }
    return Error::make(ErrorCode::UnsupportedBackend, "Unable to determine backend for unknown model format");
}

Result<ModelMetadata> InferenceRuntime::load_model(
    const std::string& identifier,
    const ModelLoadOptions& opts,
    bool allow_filesystem_path) {

    auto resolved = model_manager_.resolve_model(identifier, allow_filesystem_path);
    if (!resolved.ok()) return resolved.error();

    std::lock_guard<std::mutex> lock(state_mu_);

    auto backend_res = select_backend(opts.backend, resolved.value().format);
    if (!backend_res.ok()) return backend_res.error();
    InferenceBackend* backend = backend_res.value();

    // Unload previous active session/model cleanly
    active_session_.reset();
    if (active_backend_ && active_backend_ != backend) {
        active_backend_->unload_model();
    }

    auto meta_res = backend->load_model(resolved.value().path, opts);
    if (!meta_res.ok()) return meta_res.error();

    auto sess_res = backend->create_session(opts);
    if (!sess_res.ok()) {
        backend->unload_model();
        return sess_res.error();
    }

    active_backend_ = backend;
    active_session_ = std::move(sess_res.value());
    active_metadata_ = meta_res.value();
    if (!resolved.value().alias.empty()) {
        active_metadata_.alias = resolved.value().alias;
        active_model_alias_ = resolved.value().alias;
    } else {
        active_model_alias_ = active_metadata_.id;
    }
    active_load_opts_ = opts;
    return active_metadata_;
}

Result<void> InferenceRuntime::unload_model() {
    std::lock_guard<std::mutex> lock(state_mu_);
    active_session_.reset();
    if (active_backend_) {
        auto r = active_backend_->unload_model();
        active_backend_ = nullptr;
        active_metadata_ = {};
        active_model_alias_.clear();
        return r;
    }
    return Result<void>::success();
}

bool InferenceRuntime::is_ready() const {
    std::lock_guard<std::mutex> lock(state_mu_);
    return active_backend_ != nullptr && active_session_ != nullptr && active_backend_->is_model_loaded();
}

RuntimeStatus InferenceRuntime::status() const {
    std::lock_guard<std::mutex> lock(state_mu_);
    RuntimeStatus st;
    st.model_loaded = (active_backend_ != nullptr && active_session_ != nullptr);
    if (st.model_loaded) {
        st.active_backend = active_backend_->name();
        st.active_model_id = active_metadata_.id;
        st.active_model_alias = active_model_alias_;
        st.active_model_path = active_metadata_.path;
        st.model_metadata = active_metadata_;
        st.context_capacity = active_session_->context_capacity();
        st.context_used = active_session_->context_used();
        st.model_load_ms = active_backend_->last_model_load_ms();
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
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!active_session_) {
        return Error::make(ErrorCode::ModelNotFound, "No model loaded");
    }
    auto rendered = ChatTemplateEngine::render(
        active_metadata_, messages, tools, tool_choice,
        template_override.empty() ? active_load_opts_.chat_template_override : template_override,
        true,
        [&](const std::vector<Message>& msgs, bool add_gen, const std::string& ov) {
            return active_session_->apply_chat_template(msgs, add_gen, ov);
        });
    if (!rendered.ok()) return rendered.error();
    auto toks = active_session_->tokenize(rendered.value().prompt, rendered.value().add_bos, true);
    if (!toks.ok()) return toks.error();
    return static_cast<uint32_t>(toks.value().size());
}

Result<uint32_t> InferenceRuntime::count_raw_tokens(const std::string& text) {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!active_session_) {
        return Error::make(ErrorCode::ModelNotFound, "No model loaded");
    }
    auto toks = active_session_->tokenize(text, true, true);
    if (!toks.ok()) return toks.error();
    return static_cast<uint32_t>(toks.value().size());
}

Result<GenerationResult> InferenceRuntime::generate(
    const GenerationRequest& req,
    const StreamCallback& on_event) {

    auto sp_check = validate_sampling_params(req.sampling);
    if (!sp_check.ok()) return sp_check.error();

    const std::string req_id = req.request_id.empty() ? RequestScheduler::generate_request_id() : req.request_id;
    const auto timeout = std::chrono::seconds(std::max<uint32_t>(1, config_.server.request_timeout_seconds));

    Result<GenerationResult> final_result = Error::make(ErrorCode::InternalError, "Not executed");

    auto sched_res = scheduler_->execute(
        req_id,
        req.cancel,
        std::chrono::duration_cast<std::chrono::milliseconds>(timeout),
        [&](double queue_wait_ms) -> Result<void> {
            std::lock_guard<std::mutex> lock(state_mu_);
            if (!active_session_ || !active_backend_) {
                final_result = Error::make(ErrorCode::ModelNotFound, "No model is currently loaded");
                return final_result.error();
            }

            SamplingParams eff_sampling = req.sampling;

            // Compile JSON Schema / JSON object constraint into GBNF when backend supports grammar
            if (!eff_sampling.json_schema.empty()) {
                if (!active_backend_->capabilities().supports_grammar) {
                    final_result = Error::make(
                        ErrorCode::UnsupportedFeature,
                        "JSON Schema grammar-constrained generation is not supported by backend '" +
                        active_backend_->name() + "'");
                    return final_result.error();
                }
                auto gbnf = ToolCallParser::json_schema_to_gbnf(eff_sampling.json_schema);
                if (!gbnf.ok()) {
                    final_result = gbnf.error();
                    return gbnf.error();
                }
                eff_sampling.gbnf_grammar = gbnf.value();
            } else if (eff_sampling.response_format_json && eff_sampling.gbnf_grammar.empty()) {
                if (active_backend_->capabilities().supports_grammar) {
                    eff_sampling.gbnf_grammar = ToolCallParser::generic_json_gbnf();
                }
            }

            std::string formatted_prompt;
            if (req.is_raw_completion) {
                formatted_prompt = req.raw_prompt;
            } else {
                // Apply explicit context overflow policy (default: Reject; never silently truncate)
                const auto ctx_cap = active_session_->context_capacity();
                ContextManager ctx_mgr(
                    active_metadata_.context_length,
                    ctx_cap,
                    active_load_opts_.overflow_policy,
                    active_load_opts_.allow_context_shift && active_backend_->capabilities().supports_context_shift);

                auto render_msgs = [&](const std::vector<Message>& msgs) -> Result<RenderedPrompt> {
                    return ChatTemplateEngine::render(
                        active_metadata_, msgs, req.tools, req.tool_choice,
                        active_load_opts_.chat_template_override, true,
                        [&](const std::vector<Message>& m, bool add_gen, const std::string& ov) {
                            return active_session_->apply_chat_template(m, add_gen, ov);
                        });
                };

                auto adjusted_msgs = ctx_mgr.apply_overflow_policy(
                    req.messages,
                    [&](const std::vector<Message>& m) -> Result<uint32_t> {
                        auto rp = render_msgs(m);
                        if (!rp.ok()) return rp.error();
                        auto toks = active_session_->tokenize(rp.value().prompt, rp.value().add_bos, true);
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
                for (const auto& s : rendered.value().default_stop_sequences) {
                    if (std::find(eff_sampling.stop_sequences.begin(), eff_sampling.stop_sequences.end(), s) ==
                        eff_sampling.stop_sequences.end()) {
                        eff_sampling.stop_sequences.push_back(s);
                    }
                }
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
                            size_t pos = std::min(p1, p2);
                            if (pos != std::string::npos) {
                                if (!emit_visible(buf.substr(0, pos))) return false;
                                const bool is_think = (pos == p1);
                                buf.erase(0, pos + (is_think ? 7 : 9));
                                in_thinking = true;
                                close_tag = is_think ? "</think>" : "</thought>";
                                continue;
                            }
                            if (ends_with_partial_tag(buf, "<think>") || ends_with_partial_tag(buf, "<thought>")) {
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

            filter.enabled = (!req.is_raw_completion && on_event != nullptr);
            filter.expose_reasoning = req.expose_reasoning;
            filter.downstream = on_event;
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

            auto gen_res = active_session_->generate_prompt(
                formatted_prompt, eff_sampling, req.cancel, effective_cb, req.session_boundary_id);
            filter.flush();
            if (!gen_res.ok()) {
                final_result = gen_res.error();
                return gen_res.error();
            }

            auto out = std::move(gen_res.value());
            out.request_id = req_id;
            out.metrics.queue_wait_ms = queue_wait_ms;
            out.metrics.model_load_ms = active_backend_->last_model_load_ms();

            // Always separate reasoning blocks in chat mode & preserve all valid tool calls
            if (!req.is_raw_completion) {
                auto parsed = ToolCallParser::parse(out.text, req.tools, true);
                if (!req.tools.empty() && (parsed.has_valid_tool_calls || !parsed.tool_calls.empty())) {
                    out.text = parsed.visible_text;
                    out.tool_calls = std::move(parsed.tool_calls);
                    if (parsed.has_valid_tool_calls) {
                        out.finish_reason = FinishReason::ToolCalls;
                    }
                } else if (!parsed.reasoning_text.empty()) {
                    out.text = parsed.visible_text;
                }
                if (req.expose_reasoning) {
                    out.reasoning = std::move(parsed.reasoning_text);
                }
            }

            total_prompt_tokens_.fetch_add(out.usage.prompt_tokens, std::memory_order_relaxed);
            total_completion_tokens_.fetch_add(out.usage.completion_tokens, std::memory_order_relaxed);

            if (on_event) {
                GenerationEvent done_ev;
                done_ev.type = GenerationEventType::Completed;
                done_ev.finish_reason = out.finish_reason;
                done_ev.stop_sequence_matched = out.stop_sequence_matched;
                done_ev.usage = out.usage;
                done_ev.metrics = out.metrics;
                on_event(done_ev);
            }

            final_result = std::move(out);
            return Result<void>::success();
        });

    if (!sched_res.ok() && final_result.ok()) {
        return sched_res.error();
    }
    if (!sched_res.ok()) {
        return final_result.error().code == ErrorCode::InternalError ? sched_res.error() : final_result.error();
    }
    return final_result;
}

Result<EmbeddingResult> InferenceRuntime::embed(
    const std::vector<std::string>& inputs,
    const CancelToken& cancel) {
    const std::string req_id = RequestScheduler::generate_request_id();
    Result<EmbeddingResult> out = Error::make(ErrorCode::InternalError, "Not executed");
    auto r = scheduler_->execute(
        req_id, cancel, std::chrono::seconds(std::max<uint32_t>(1, config_.server.request_timeout_seconds)),
        [&](double) -> Result<void> {
            std::lock_guard<std::mutex> lock(state_mu_);
            if (!active_session_) {
                out = Error::make(ErrorCode::ModelNotFound, "No model is currently loaded");
                return out.error();
            }
            out = active_session_->embed(inputs, cancel);
            return out.ok() ? Result<void>::success() : out.error();
        });
    if (!r.ok()) return r.error();
    return out;
}

Result<void> InferenceRuntime::reset_session_context() {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (!active_session_) return Result<void>::success();
    return active_session_->reset_context();
}

std::string InferenceRuntime::prometheus_metrics() const {
    const auto st = status();
    std::ostringstream oss;
    oss << "# HELP llminfer_model_loaded Whether a model is currently loaded (1 or 0)\n"
        << "# TYPE llminfer_model_loaded gauge\n"
        << "llminfer_model_loaded " << (st.model_loaded ? 1 : 0) << "\n"
        << "# HELP llminfer_requests_total Total inference requests by outcome\n"
        << "# TYPE llminfer_requests_total counter\n"
        << "llminfer_requests_total{outcome=\"completed\"} " << st.scheduler.total_completed << "\n"
        << "llminfer_requests_total{outcome=\"failed\"} " << st.scheduler.total_failed << "\n"
        << "llminfer_requests_total{outcome=\"cancelled\"} " << st.scheduler.total_cancelled << "\n"
        << "llminfer_requests_total{outcome=\"rejected\"} " << st.scheduler.total_rejected << "\n"
        << "# HELP llminfer_active_requests Currently executing inference requests\n"
        << "# TYPE llminfer_active_requests gauge\n"
        << "llminfer_active_requests " << st.scheduler.active_requests << "\n"
        << "# HELP llminfer_queued_requests Currently queued inference requests\n"
        << "# TYPE llminfer_queued_requests gauge\n"
        << "llminfer_queued_requests " << st.scheduler.queued_requests << "\n"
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
