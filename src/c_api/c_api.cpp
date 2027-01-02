#include "llminfer/c_api.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "llminfer/chat_template.hpp"
#include "llminfer/config.hpp"
#include "llminfer/error.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/media.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/version.hpp"

struct llminfer_runtime {
    std::unique_ptr<llminfer::InferenceRuntime> impl;
    mutable std::condition_variable lifecycle_cv;
    mutable uint64_t active_calls = 0;
};

namespace {
// Admission must not touch the handle until it is known to be live. A lock
// inside the handle could itself be destroyed while another thread enters.
std::mutex handles_mu;
std::unordered_set<const llminfer_runtime_t*> live_handles;

struct RuntimeCallGuard {
    const llminfer_runtime_t* rt;
    bool entered = false;

    explicit RuntimeCallGuard(const llminfer_runtime_t* r) : rt(r) {
        std::lock_guard lock(handles_mu);
        if (live_handles.contains(rt)) {
            ++rt->active_calls;
            entered = true;
        }
    }
    RuntimeCallGuard(const RuntimeCallGuard&) = delete;
    RuntimeCallGuard& operator=(const RuntimeCallGuard&) = delete;
    ~RuntimeCallGuard() {
        if (!entered) return;
        std::lock_guard lock(handles_mu);
        if (--rt->active_calls == 0) rt->lifecycle_cv.notify_all();
    }
};
} // namespace

struct llminfer_cancel_token {
    llminfer::CancelToken token;
};

struct llminfer_error {
    llminfer_status_t code = LLMINFER_STATUS_INTERNAL_ERROR;
    std::string message;
};

struct llminfer_generation_result {
    std::string text;
    std::string json_repr;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_tokens = 0;
    bool prefix_cache_reused = false;
    double gen_tok_per_sec = 0.0;
};

namespace {

llminfer_status_t map_error_code(llminfer::ErrorCode c) noexcept {
    switch (c) {
        case llminfer::ErrorCode::Ok: return LLMINFER_STATUS_OK;
        case llminfer::ErrorCode::InvalidArgument:
        case llminfer::ErrorCode::InvalidConfig:
            return LLMINFER_STATUS_INVALID_ARGUMENT;
        case llminfer::ErrorCode::NotFound:
        case llminfer::ErrorCode::ModelNotFound:
            return LLMINFER_STATUS_MODEL_NOT_FOUND;
        case llminfer::ErrorCode::ModelInvalid:
        case llminfer::ErrorCode::ShardMissing:
        case llminfer::ErrorCode::ShardCorrupted:
        case llminfer::ErrorCode::ModelLoadFailed:
        case llminfer::ErrorCode::BackendInitFailed:
        case llminfer::ErrorCode::SessionCreateFailed:
            return LLMINFER_STATUS_MODEL_LOAD_FAILED;
        case llminfer::ErrorCode::ContextOverflow:
            return LLMINFER_STATUS_CONTEXT_OVERFLOW;
        case llminfer::ErrorCode::OutOfMemory:
            return LLMINFER_STATUS_OUT_OF_MEMORY;
        case llminfer::ErrorCode::Cancelled:
        case llminfer::ErrorCode::ClientDisconnected:
            return LLMINFER_STATUS_CANCELLED;
        case llminfer::ErrorCode::Timeout:
        case llminfer::ErrorCode::QueueTimeout:
        case llminfer::ErrorCode::InferenceTimeout:
            return LLMINFER_STATUS_TIMEOUT;
        case llminfer::ErrorCode::QueueFull:
        case llminfer::ErrorCode::ServerShuttingDown:
        case llminfer::ErrorCode::RateLimited:
            return LLMINFER_STATUS_QUEUE_FULL;
        case llminfer::ErrorCode::UnsupportedBackend:
        case llminfer::ErrorCode::UnsupportedFeature:
        case llminfer::ErrorCode::UnsupportedModelArch:
            return LLMINFER_STATUS_UNSUPPORTED;
        case llminfer::ErrorCode::WorkerCrashed:
        case llminfer::ErrorCode::IpcError:
            return LLMINFER_STATUS_WORKER_CRASHED;
        case llminfer::ErrorCode::InferenceFailed:
            return LLMINFER_STATUS_INFERENCE_FAILED;
        default:
            return LLMINFER_STATUS_INTERNAL_ERROR;
    }
}

llminfer_status_t set_err(llminfer_error_t** out_err, llminfer_status_t code, std::string msg) {
    if (out_err) {
        auto* e = new (std::nothrow) llminfer_error();
        if (e) {
            e->code = code;
            e->message = std::move(msg);
        }
        *out_err = e;
    }
    return code;
}

llminfer_status_t set_err_from(llminfer_error_t** out_err, const llminfer::Error& err) {
    return set_err(out_err, map_error_code(err.code), err.format());
}

char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

llminfer_event_type_t map_event_type(llminfer::GenerationEventType t) noexcept {
    switch (t) {
        case llminfer::GenerationEventType::TextDelta: return LLMINFER_EVENT_TEXT_DELTA;
        case llminfer::GenerationEventType::ReasoningDelta: return LLMINFER_EVENT_REASONING_DELTA;
        case llminfer::GenerationEventType::ToolCallStart: return LLMINFER_EVENT_TOOL_CALL_START;
        case llminfer::GenerationEventType::ToolCallDelta: return LLMINFER_EVENT_TOOL_CALL_DELTA;
        case llminfer::GenerationEventType::ToolCallComplete: return LLMINFER_EVENT_TOOL_CALL_COMPLETE;
        case llminfer::GenerationEventType::Completed: return LLMINFER_EVENT_COMPLETED;
        case llminfer::GenerationEventType::Cancelled: return LLMINFER_EVENT_CANCELLED;
        case llminfer::GenerationEventType::Error: return LLMINFER_EVENT_ERROR;
    }
    return LLMINFER_EVENT_ERROR;
}

llminfer_status_t parse_messages_json(
    const char* messages_json_utf8,
    std::vector<llminfer::Message>& out_msgs,
    llminfer_error_t** out_err) {

    nlohmann::json jmsgs;
    try {
        jmsgs = nlohmann::json::parse(messages_json_utf8);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                       std::string("Invalid messages_json_utf8 JSON: ") + e.what());
    }
    if (!jmsgs.is_array() || jmsgs.empty()) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "messages_json_utf8 must be a non-empty JSON array");
    }
    for (const auto& jm : jmsgs) {
        if (!jm.is_object()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Each message entry must be a JSON object");
        }
        if (!jm.contains("role") || !jm["role"].is_string()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Message entry must include a string 'role' field");
        }
        llminfer::Message m;
        const std::string r = jm["role"].get<std::string>();
        if (r == "system") m.role = llminfer::Role::System;
        else if (r == "developer") m.role = llminfer::Role::Developer;
        else if (r == "assistant") m.role = llminfer::Role::Assistant;
        else if (r == "tool") m.role = llminfer::Role::Tool;
        else if (r == "user") m.role = llminfer::Role::User;
        else {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                           "Unsupported message role '" + r + "' (expected system, developer, user, assistant, or tool)");
        }
        if (jm.contains("content") && !jm["content"].is_null()) {
            if (jm["content"].is_string()) {
                m.content = jm["content"].get<std::string>();
            } else if (jm["content"].is_array()) {
                for (const auto& part : jm["content"]) {
                    if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) {
                        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                                       "Message content array parts must be objects with string 'type'");
                    }
                    const std::string ptype = part["type"].get<std::string>();
                    if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                        if (part.contains("text") && part["text"].is_string()) {
                            m.content += part["text"].get<std::string>();
                        }
                    } else {
                        return set_err(out_err, LLMINFER_STATUS_UNSUPPORTED,
                                       "Unsupported content part type '" + ptype + "'");
                    }
                }
            } else {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                               "Message 'content' must be a string, null, or array of text parts");
            }
        }
        if (jm.contains("name") && jm["name"].is_string()) {
            m.name = jm["name"].get<std::string>();
        }
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) {
            m.tool_call_id = jm["tool_call_id"].get<std::string>();
        }
        if (jm.contains("tool_calls") && !jm["tool_calls"].is_null()) {
            if (!jm["tool_calls"].is_array()) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Message 'tool_calls' must be an array");
            }
            for (const auto& jtc : jm["tool_calls"]) {
                if (!jtc.is_object()) {
                    return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Each tool_call entry must be an object");
                }
                llminfer::ToolCall tc;
                if (jtc.contains("id") && jtc["id"].is_string()) {
                    tc.id = jtc["id"].get<std::string>();
                }
                if (jtc.contains("function") && jtc["function"].is_object()) {
                    const auto& fn = jtc["function"];
                    if (fn.contains("name") && fn["name"].is_string()) {
                        tc.name = fn["name"].get<std::string>();
                    }
                    if (fn.contains("arguments") && !fn["arguments"].is_null()) {
                        if (fn["arguments"].is_string()) {
                            tc.arguments_json = fn["arguments"].get<std::string>();
                        } else if (fn["arguments"].is_object() || fn["arguments"].is_array()) {
                            tc.arguments_json = fn["arguments"].dump();
                        } else {
                            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                                           "tool_call.function.arguments must be a string or JSON object");
                        }
                    }
                } else {
                    if (jtc.contains("name") && jtc["name"].is_string()) {
                        tc.name = jtc["name"].get<std::string>();
                    }
                    if (jtc.contains("arguments_json") && jtc["arguments_json"].is_string()) {
                        tc.arguments_json = jtc["arguments_json"].get<std::string>();
                    } else if (jtc.contains("arguments") && !jtc["arguments"].is_null()) {
                        if (jtc["arguments"].is_string()) {
                            tc.arguments_json = jtc["arguments"].get<std::string>();
                        } else if (jtc["arguments"].is_object() || jtc["arguments"].is_array()) {
                            tc.arguments_json = jtc["arguments"].dump();
                        } else {
                            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                                           "tool_call.arguments must be a string or JSON object");
                        }
                    }
                }
                if (!tc.name.empty()) {
                    tc.status = llminfer::ToolCallStatus::Valid;
                    m.tool_calls.push_back(std::move(tc));
                }
            }
        }
        out_msgs.push_back(std::move(m));
    }
    return LLMINFER_STATUS_OK;
}

llminfer_status_t parse_tools_json(
    const char* tools_json_utf8,
    std::vector<llminfer::ToolDefinition>& out_tools,
    llminfer_error_t** out_err) {

    nlohmann::json jtools;
    try {
        jtools = nlohmann::json::parse(tools_json_utf8);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                       std::string("Invalid tools_json_utf8 JSON: ") + e.what());
    }
    if (!jtools.is_array()) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "tools_json_utf8 must be a JSON array");
    }
    for (const auto& jt : jtools) {
        if (!jt.is_object()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Each tool entry in tools_json_utf8 must be an object");
        }
        const auto& fn = (jt.contains("function") && jt["function"].is_object()) ? jt["function"] : jt;
        if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Each tool definition must include a non-empty string 'name'");
        }
        llminfer::ToolDefinition td;
        td.name = fn["name"].get<std::string>();
        if (fn.contains("description") && !fn["description"].is_null()) {
            if (!fn["description"].is_string()) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Tool 'description' must be a string");
            }
            td.description = fn["description"].get<std::string>();
        }
        if (fn.contains("parameters") && !fn["parameters"].is_null()) {
            if (!fn["parameters"].is_object()) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Tool 'parameters' must be a JSON object");
            }
            td.parameters_json = fn["parameters"].dump();
        } else {
            td.parameters_json = "{}";
        }
        out_tools.push_back(std::move(td));
    }
    return LLMINFER_STATUS_OK;
}

llminfer_status_t parse_tool_choice_json(
    const char* tool_choice_json_utf8,
    const std::vector<llminfer::ToolDefinition>& tools,
    llminfer::ToolChoice& out_choice,
    llminfer_error_t** out_err) {

    if (!tool_choice_json_utf8 || !*tool_choice_json_utf8) {
        out_choice.mode = llminfer::ToolChoiceMode::Auto;
        out_choice.specific_name.clear();
        return LLMINFER_STATUS_OK;
    }

    const std::string raw = tool_choice_json_utf8;
    if (raw == "auto") {
        out_choice.mode = llminfer::ToolChoiceMode::Auto;
        return LLMINFER_STATUS_OK;
    }
    if (raw == "none") {
        out_choice.mode = llminfer::ToolChoiceMode::None;
        return LLMINFER_STATUS_OK;
    }
    if (raw == "required") {
        out_choice.mode = llminfer::ToolChoiceMode::Required;
        return LLMINFER_STATUS_OK;
    }

    nlohmann::json jtc;
    try {
        jtc = nlohmann::json::parse(raw);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                       std::string("Invalid tool_choice_json_utf8: ") + e.what());
    }

    if (jtc.is_string()) {
        const std::string mode = jtc.get<std::string>();
        if (mode == "auto") out_choice.mode = llminfer::ToolChoiceMode::Auto;
        else if (mode == "none") out_choice.mode = llminfer::ToolChoiceMode::None;
        else if (mode == "required") out_choice.mode = llminfer::ToolChoiceMode::Required;
        else {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                           "Unsupported tool_choice mode '" + mode + "'");
        }
        return LLMINFER_STATUS_OK;
    }

    if (jtc.is_object()) {
        if (!jtc.contains("type") || !jtc["type"].is_string() ||
            jtc["type"].get<std::string>() != "function") {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                           "tool_choice object must specify type \"function\"");
        }
        std::string fn_name;
        if (jtc.contains("function") && jtc["function"].is_object() &&
            jtc["function"].contains("name") && jtc["function"]["name"].is_string()) {
            fn_name = jtc["function"]["name"].get<std::string>();
        } else if (jtc.contains("name") && jtc["name"].is_string()) {
            fn_name = jtc["name"].get<std::string>();
        }
        if (fn_name.empty()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                           "tool_choice function object missing non-empty string 'name'");
        }
        bool declared = false;
        for (const auto& td : tools) {
            if (td.name == fn_name) {
                declared = true;
                break;
            }
        }
        if (!declared) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                           "tool_choice specifies undeclared tool '" + fn_name + "'");
        }
        out_choice.mode = llminfer::ToolChoiceMode::Specific;
        out_choice.specific_name = std::move(fn_name);
        return LLMINFER_STATUS_OK;
    }

    return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                   "tool_choice_json_utf8 must be \"auto\", \"none\", \"required\", or a function object");
}

llminfer_status_t execute_generate_request(
    llminfer_runtime_t* rt,
    const llminfer::GenerationRequest& req,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err) {

    llminfer::StreamCallback cb = nullptr;
    if (callback) {
        cb = [callback, user_data](const llminfer::GenerationEvent& ev) -> bool {
            llminfer_event_t cev{};
            cev.type = map_event_type(ev.type);
            cev.text_utf8 = ev.text.c_str();
            cev.text_len = ev.text.size();
            cev.tool_call_index = ev.tool_call_index;
            cev.tool_call_id = ev.tool_call_id.empty() ? nullptr : ev.tool_call_id.c_str();
            cev.tool_call_name = ev.tool_call_name.empty() ? nullptr : ev.tool_call_name.c_str();
            cev.arguments_delta_utf8 = ev.arguments_delta.empty() ? nullptr : ev.arguments_delta.c_str();
            return callback(&cev, user_data);
        };
    }

    auto res = rt->impl->generate(req, cb);
    if (!res.ok()) {
        return set_err_from(out_err, res.error());
    }

    if (out_result) {
        const auto& out = res.value();
        nlohmann::json tcs = nlohmann::json::array();
        for (const auto& tc : out.tool_calls) {
            tcs.push_back({
                {"id", tc.id},
                {"name", tc.name},
                {"arguments_json", tc.arguments_json},
                {"valid", tc.status == llminfer::ToolCallStatus::Valid}
            });
        }
        nlohmann::json j = {
            {"request_id", out.request_id},
            {"model", out.model},
            {"backend", out.backend_name},
            {"template_used", out.template_used},
            {"text", out.text},
            {"reasoning", out.reasoning},
            {"tool_calls", std::move(tcs)},
            {"finish_reason", llminfer::finish_reason_openai(out.finish_reason)},
            {"usage", {
                {"prompt_tokens", out.usage.prompt_tokens},
                {"completion_tokens", out.usage.completion_tokens},
                {"total_tokens", out.usage.total_tokens},
                {"cached_tokens", out.usage.cached_tokens}
            }},
            {"metrics", {
                {"ttft_ms", out.metrics.ttft_ms},
                {"prompt_eval_ms", out.metrics.prompt_eval_ms},
                {"generation_ms", out.metrics.generation_ms},
                {"total_ms", out.metrics.total_ms},
                {"gen_tok_per_sec", out.metrics.gen_tok_per_sec},
                {"prefix_cache_reused", out.metrics.prefix_cache_reused},
                {"full_prefill_reason", out.metrics.full_prefill_reason}
            }}
        };

        auto* r = new llminfer_generation_result();
        r->text = out.text;
        r->json_repr = j.dump();
        r->prompt_tokens = out.usage.prompt_tokens;
        r->completion_tokens = out.usage.completion_tokens;
        r->cached_tokens = out.usage.cached_tokens;
        r->prefix_cache_reused = out.metrics.prefix_cache_reused;
        r->gen_tok_per_sec = out.metrics.gen_tok_per_sec;
        *out_result = r;
    }
    return LLMINFER_STATUS_OK;
}

} // namespace

extern "C" {

uint32_t llminfer_abi_version(void) {
    return LLMINFER_C_ABI_VERSION_PACKED;
}

const char* llminfer_library_version(void) {
    return LLMINFER_VERSION_STR;
}

llminfer_status_t llminfer_error_code(const llminfer_error_t* err) {
    return err ? err->code : LLMINFER_STATUS_OK;
}

const char* llminfer_error_message(const llminfer_error_t* err) {
    return err ? err->message.c_str() : "";
}

void llminfer_error_free(llminfer_error_t* err) {
    delete err;
}

void llminfer_string_free(char* str) {
    std::free(str);
}

llminfer_runtime_options_t llminfer_runtime_options_default(void) {
    llminfer_runtime_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(llminfer_runtime_options_t));
    o.abi_version = LLMINFER_C_ABI_VERSION_PACKED;
    o.max_parallel_requests = 1;
    o.max_queued_requests = 16;
    o.default_timeout_seconds = 300;
    o.log_level = "warn";
    o.mlx_worker_path = nullptr;
    return o;
}

llminfer_model_options_t llminfer_model_options_default(void) {
    llminfer_model_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(llminfer_model_options_t));
    o.abi_version = LLMINFER_C_ABI_VERSION_PACKED;
    o.backend = "auto";
    o.device = nullptr;
    o.chat_template_override = nullptr;
    o.gpu_layers = -1;
    o.context_size = 0;
    o.batch_size = 512;
    o.microbatch_size = 256;
    o.threads = 0;
    o.use_mmap = true;
    o.use_mlock = false;
    return o;
}

llminfer_generate_options_t llminfer_generate_options_default(void) {
    llminfer_generate_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(llminfer_generate_options_t));
    o.abi_version = LLMINFER_C_ABI_VERSION_PACKED;
    o.prompt_utf8 = nullptr;
    o.prompt_len = 0;
    o.system_prompt_utf8 = nullptr;
    o.messages_json_utf8 = nullptr;
    o.tools_json_utf8 = nullptr;
    o.session_boundary_id = nullptr;
    o.is_raw_completion = false;
    o.expose_reasoning = false;
    o.max_tokens = 256;
    o.temperature = 0.7f;
    o.top_p = 0.95f;
    o.top_k = 40;
    o.timeout_ms = 0;
    o.has_seed = false;
    o.seed = 0;
    return o;
}

llminfer_generate_v2_options_t llminfer_generate_v2_options_default(void) {
    llminfer_generate_v2_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(llminfer_generate_v2_options_t));
    o.abi_version = LLMINFER_C_ABI_VERSION_PACKED;
    o.prompt_utf8 = nullptr;
    o.prompt_len = 0;
    o.system_prompt_utf8 = nullptr;
    o.messages_json_utf8 = nullptr;
    o.tools_json_utf8 = nullptr;
    o.session_boundary_id = nullptr;
    o.is_raw_completion = false;
    o.expose_reasoning = false;
    o.max_tokens = 256;
    o.temperature = 0.7f;
    o.top_p = 0.95f;
    o.top_k = 40;
    o.timeout_ms = 0;
    o.has_seed = false;
    o.seed = 0;
    o.prefix_cache_policy = LLMINFER_PREFIX_CACHE_OFF;
    o.response_format_json = false;
    o.json_schema_utf8 = nullptr;
    o.tool_choice_json_utf8 = nullptr;
    o.chat_template_override = nullptr;
    return o;
}

llminfer_status_t llminfer_runtime_create(
    const llminfer_runtime_options_t* opts,
    llminfer_runtime_t** out_rt,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (!out_rt) return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "out_rt must not be NULL");
        *out_rt = nullptr;

        llminfer_runtime_options_t eff = opts ? *opts : llminfer_runtime_options_default();
        if (opts) {
            if (opts->struct_size != sizeof(llminfer_runtime_options_t) ||
                opts->abi_version != LLMINFER_C_ABI_VERSION_PACKED) {
                return set_err(out_err, LLMINFER_STATUS_ABI_MISMATCH,
                               "llminfer_runtime_options_t struct_size or abi_version mismatch");
            }
        }

        llminfer::AppConfig cfg;
        cfg.runtime.max_parallel_requests = eff.max_parallel_requests > 0 ? eff.max_parallel_requests : 1;
        cfg.runtime.max_queued_requests = eff.max_queued_requests;
        cfg.server.request_timeout_seconds = eff.default_timeout_seconds > 0 ? eff.default_timeout_seconds : 300;
        if (eff.log_level && *eff.log_level) cfg.runtime.log_level = eff.log_level;
        if (eff.mlx_worker_path && *eff.mlx_worker_path) cfg.runtime.mlx_worker_path = eff.mlx_worker_path;

        llminfer::init_logging(cfg.runtime.log_level);

        auto rt = std::make_unique<llminfer::InferenceRuntime>(cfg);
        auto init_r = rt->initialize(false);
        if (!init_r.ok()) return set_err_from(out_err, init_r.error());

        auto handle = std::make_unique<llminfer_runtime>();
        handle->impl = std::move(rt);
        {
            std::lock_guard lock(handles_mu);
            live_handles.insert(handle.get());
        }
        *out_rt = handle.release();
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception in llminfer_runtime_create");
    }
}

void llminfer_runtime_destroy(llminfer_runtime_t* rt) {
    try {
        if (!rt) return;
        {
            std::unique_lock lock(handles_mu);
            if (!live_handles.erase(rt)) return;
            rt->lifecycle_cv.wait(lock, [rt] { return rt->active_calls == 0; });
        }
        // InferenceRuntime's destructor shuts down backends after calls drain.
        delete rt;
    } catch (...) {
    }
}

llminfer_status_t llminfer_runtime_capabilities_json(
    llminfer_runtime_t* rt,
    bool probe_mlx,
    char** out_json,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !out_json) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime or out_json");
        }
        *out_json = nullptr;
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& c : rt->impl->backend_capabilities(probe_mlx)) {
            arr.push_back({
                {"backend_name", c.backend_name},
                {"backend_version", c.backend_version},
                {"available", c.available},
                {"supports_streaming", c.supports_streaming},
                {"supports_gpu_offload", c.supports_gpu_offload},
                {"supports_multi_gpu", c.supports_multi_gpu},
                {"supports_prefix_cache", c.supports_prefix_cache},
                {"supports_structured_output", c.supports_structured_output},
                {"supports_native_json_schema", c.supports_native_json_schema},
                {"supports_grammar", c.supports_grammar},
                {"supports_tool_calling", c.supports_tool_calling},
                {"supports_embeddings", c.supports_embeddings},
                {"supports_cancellation", c.supports_cancellation},
                {"max_parallel_sessions", c.max_parallel_sessions},
                {"supports_simultaneous_generation", c.supports_simultaneous_generation},
                {"supports_continuous_batching", c.supports_continuous_batching},
                {"requires_serialized_execution", c.requires_serialized_execution}
            });
        }
        *out_json = dup_cstr(arr.dump());
        return *out_json ? LLMINFER_STATUS_OK : set_err(out_err, LLMINFER_STATUS_OUT_OF_MEMORY, "Out of memory");
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

llminfer_status_t llminfer_runtime_inspect_model_json(
    llminfer_runtime_t* rt,
    const char* model_path,
    char** out_json,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !model_path || !out_json) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid arguments");
        }
        *out_json = nullptr;
        auto r = rt->impl->inspect_model(model_path, true);
        if (!r.ok()) return set_err_from(out_err, r.error());
        const auto& m = r.value();
        nlohmann::json j = {
            {"id", m.id},
            {"format", llminfer::model_format_name(m.format)},
            {"architecture", m.architecture},
            {"quantization", m.quantization},
            {"is_sharded", m.is_sharded},
            {"shard_count", m.shard_count},
            {"file_size_bytes", m.file_size_bytes},
            {"context_length", m.context_length},
            {"has_chat_template", m.has_chat_template}
        };
        *out_json = dup_cstr(j.dump());
        return *out_json ? LLMINFER_STATUS_OK : set_err(out_err, LLMINFER_STATUS_OUT_OF_MEMORY, "Out of memory");
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

bool llminfer_runtime_is_ready(const llminfer_runtime_t* rt) {
    try {
        RuntimeCallGuard guard(rt);
        return guard.entered ? rt->impl->is_ready() : false;
    } catch (...) {
        return false;
    }
}

llminfer_status_t llminfer_runtime_status_json(
    const llminfer_runtime_t* rt,
    char** out_json,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !out_json) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid arguments");
        }
        *out_json = nullptr;
        const auto st = rt->impl->status();
        nlohmann::json j = {
            {"model_loaded", st.model_loaded},
            {"session_healthy", st.session_healthy},
            {"active_backend", st.active_backend},
            {"active_model_alias", st.active_model_alias},
            {"context_capacity", st.context_capacity},
            {"context_used", st.context_used},
            {"model_load_ms", st.model_load_ms},
            {"active_requests", st.scheduler.active_requests},
            {"queued_requests", st.scheduler.queued_requests},
            {"effective_max_parallel", st.scheduler.max_parallel}
        };
        *out_json = dup_cstr(j.dump());
        return *out_json ? LLMINFER_STATUS_OK : set_err(out_err, LLMINFER_STATUS_OUT_OF_MEMORY, "Out of memory");
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

llminfer_status_t llminfer_runtime_count_tokens_json(
    llminfer_runtime_t* rt,
    const char* messages_json_utf8,
    const char* tools_json_utf8,
    uint32_t* out_tokens,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_tokens) *out_tokens = 0;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !messages_json_utf8 || !*messages_json_utf8 || !out_tokens) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid arguments");
        }

        std::vector<llminfer::Message> messages;
        const llminfer_status_t mst = parse_messages_json(messages_json_utf8, messages, out_err);
        if (mst != LLMINFER_STATUS_OK) return mst;

        std::vector<llminfer::ToolDefinition> tools;
        if (tools_json_utf8 && *tools_json_utf8) {
            const llminfer_status_t tst = parse_tools_json(tools_json_utf8, tools, out_err);
            if (tst != LLMINFER_STATUS_OK) return tst;
        }

        auto r = rt->impl->count_tokens(messages, tools);
        if (!r.ok()) return set_err_from(out_err, r.error());
        *out_tokens = r.value();
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception in llminfer_runtime_count_tokens_json");
    }
}

llminfer_status_t llminfer_model_load(
    llminfer_runtime_t* rt,
    const char* model_path,
    const llminfer_model_options_t* opts,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !model_path || !*model_path) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime or model_path");
        }
        llminfer_model_options_t eff = opts ? *opts : llminfer_model_options_default();
        if (opts) {
            if (opts->struct_size != sizeof(llminfer_model_options_t) ||
                opts->abi_version != LLMINFER_C_ABI_VERSION_PACKED) {
                return set_err(out_err, LLMINFER_STATUS_ABI_MISMATCH,
                               "llminfer_model_options_t struct_size or abi_version mismatch");
            }
        }

        llminfer::ModelLoadOptions lo;
        if (eff.backend && *eff.backend) {
            auto b = llminfer::parse_backend_type(eff.backend);
            if (!b.ok()) return set_err_from(out_err, b.error());
            lo.backend = b.value();
        }
        if (eff.device && *eff.device) lo.device = eff.device;
        if (eff.chat_template_override && *eff.chat_template_override) {
            lo.chat_template_override = eff.chat_template_override;
        }
        lo.gpu_layers = eff.gpu_layers;
        lo.context_size = eff.context_size;
        if (eff.batch_size > 0) lo.batch_size = eff.batch_size;
        if (eff.microbatch_size > 0) lo.microbatch_size = eff.microbatch_size;
        lo.threads = eff.threads;
        lo.use_mmap = eff.use_mmap;
        lo.use_mlock = eff.use_mlock;

        auto r = rt->impl->load_model(model_path, lo, true);
        if (!r.ok()) return set_err_from(out_err, r.error());
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

llminfer_status_t llminfer_model_unload(llminfer_runtime_t* rt, llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered) return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime");
        auto r = rt->impl->unload_model();
        return r.ok() ? LLMINFER_STATUS_OK : set_err_from(out_err, r.error());
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

llminfer_status_t llminfer_session_reset(llminfer_runtime_t* rt, llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered) return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime");
        auto r = rt->impl->reset_session_context();
        return r.ok() ? LLMINFER_STATUS_OK : set_err_from(out_err, r.error());
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception");
    }
}

llminfer_cancel_token_t* llminfer_cancel_token_create(void) {
    try {
        return new llminfer_cancel_token{};
    } catch (...) {
        return nullptr;
    }
}

void llminfer_cancel_token_cancel(llminfer_cancel_token_t* tok) {
    try {
        if (tok) tok->token.cancel();
    } catch (...) {
    }
}

bool llminfer_cancel_token_is_cancelled(const llminfer_cancel_token_t* tok) {
    try {
        return tok ? tok->token.is_cancelled() : false;
    } catch (...) {
        return false;
    }
}

void llminfer_cancel_token_destroy(llminfer_cancel_token_t* tok) {
    try {
        delete tok;
    } catch (...) {
    }
}

llminfer_status_t llminfer_generate(
    llminfer_runtime_t* rt,
    const llminfer_generate_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_result) *out_result = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !opts) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime or opts");
        }
        if (opts->struct_size != sizeof(llminfer_generate_options_t) ||
            opts->abi_version != LLMINFER_C_ABI_VERSION_PACKED) {
            return set_err(out_err, LLMINFER_STATUS_ABI_MISMATCH,
                           "llminfer_generate_options_t struct_size or abi_version mismatch");
        }

        llminfer::GenerationRequest req;
        req.is_raw_completion = opts->is_raw_completion;
        req.expose_reasoning = opts->expose_reasoning;
        req.stream = (callback != nullptr);
        if (opts->session_boundary_id && *opts->session_boundary_id) {
            req.session_boundary_id = opts->session_boundary_id;
        }
        if (opts->timeout_ms > 0) {
            req.timeout_ms = opts->timeout_ms;
        }
        if (cancel) {
            req.cancel = cancel->token;
        }

        req.sampling.max_tokens = opts->max_tokens > 0 ? opts->max_tokens : 256;
        req.sampling.temperature = opts->temperature;
        req.sampling.top_p = opts->top_p;
        req.sampling.top_k = opts->top_k;
        if (opts->has_seed) req.sampling.seed = opts->seed;

        if (opts->is_raw_completion) {
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "prompt_utf8 is required for raw completion");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.raw_prompt.assign(opts->prompt_utf8, len);
        } else if (opts->messages_json_utf8 && *opts->messages_json_utf8) {
            const llminfer_status_t mst = parse_messages_json(opts->messages_json_utf8, req.messages, out_err);
            if (mst != LLMINFER_STATUS_OK) return mst;
        } else {
            if (opts->system_prompt_utf8 && *opts->system_prompt_utf8) {
                req.messages.push_back(llminfer::Message{llminfer::Role::System, opts->system_prompt_utf8, {}, {}, {}, {}});
            }
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Either prompt_utf8 or messages_json_utf8 is required");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.messages.push_back(llminfer::Message{llminfer::Role::User, std::string(opts->prompt_utf8, len), {}, {}, {}, {}});
        }

        if (opts->tools_json_utf8 && *opts->tools_json_utf8) {
            const llminfer_status_t tst = parse_tools_json(opts->tools_json_utf8, req.tools, out_err);
            if (tst != LLMINFER_STATUS_OK) return tst;
        }

        return execute_generate_request(rt, req, callback, user_data, out_result, out_err);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception in llminfer_generate");
    }
}

llminfer_status_t llminfer_generate_ex(
    llminfer_runtime_t* rt,
    const llminfer_generate_v2_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_result) *out_result = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !opts) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid runtime or opts");
        }
        if (opts->struct_size != sizeof(llminfer_generate_v2_options_t) ||
            opts->abi_version != LLMINFER_C_ABI_VERSION_PACKED) {
            return set_err(out_err, LLMINFER_STATUS_ABI_MISMATCH,
                           "llminfer_generate_v2_options_t struct_size or abi_version mismatch");
        }
        // Read raw enum representation via memcpy so invalid caller values (e.g. 99) are
        // cleanly rejected without triggering UBSan -fsanitize=enum on load.
        int raw_policy = 0;
        static_assert(sizeof(raw_policy) == sizeof(opts->prefix_cache_policy));
        std::memcpy(&raw_policy, &opts->prefix_cache_policy, sizeof(raw_policy));
        if (raw_policy != static_cast<int>(LLMINFER_PREFIX_CACHE_OFF) &&
            raw_policy != static_cast<int>(LLMINFER_PREFIX_CACHE_SESSION_SCOPED)) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid prefix_cache_policy value");
        }

        llminfer::GenerationRequest req;
        req.is_raw_completion = opts->is_raw_completion;
        req.expose_reasoning = opts->expose_reasoning;
        req.stream = (callback != nullptr);
        if (opts->session_boundary_id && *opts->session_boundary_id) {
            req.session_boundary_id = opts->session_boundary_id;
        }
        req.prefix_cache_policy =
            (raw_policy == static_cast<int>(LLMINFER_PREFIX_CACHE_SESSION_SCOPED))
                ? llminfer::PrefixCachePolicy::SessionScoped
                : llminfer::PrefixCachePolicy::Off;
        if (opts->timeout_ms > 0) {
            req.timeout_ms = opts->timeout_ms;
        }
        if (cancel) {
            req.cancel = cancel->token;
        }

        req.sampling.max_tokens = opts->max_tokens > 0 ? opts->max_tokens : 256;
        req.sampling.temperature = opts->temperature;
        req.sampling.top_p = opts->top_p;
        req.sampling.top_k = opts->top_k;
        if (opts->has_seed) req.sampling.seed = opts->seed;
        req.sampling.response_format_json = opts->response_format_json;
        if (opts->json_schema_utf8 && *opts->json_schema_utf8) {
            req.sampling.json_schema = opts->json_schema_utf8;
            req.sampling.response_format_json = true;
        }

        if (opts->is_raw_completion) {
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "prompt_utf8 is required for raw completion");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.raw_prompt.assign(opts->prompt_utf8, len);
        } else if (opts->messages_json_utf8 && *opts->messages_json_utf8) {
            const llminfer_status_t mst = parse_messages_json(opts->messages_json_utf8, req.messages, out_err);
            if (mst != LLMINFER_STATUS_OK) return mst;
        } else {
            if (opts->system_prompt_utf8 && *opts->system_prompt_utf8) {
                req.messages.push_back(llminfer::Message{llminfer::Role::System, opts->system_prompt_utf8, {}, {}, {}, {}});
            }
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Either prompt_utf8 or messages_json_utf8 is required");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.messages.push_back(llminfer::Message{llminfer::Role::User, std::string(opts->prompt_utf8, len), {}, {}, {}, {}});
        }

        if (opts->tools_json_utf8 && *opts->tools_json_utf8) {
            const llminfer_status_t tst = parse_tools_json(opts->tools_json_utf8, req.tools, out_err);
            if (tst != LLMINFER_STATUS_OK) return tst;
        }

        const llminfer_status_t tcst = parse_tool_choice_json(opts->tool_choice_json_utf8, req.tools, req.tool_choice, out_err);
        if (tcst != LLMINFER_STATUS_OK) return tcst;

        if (opts->chat_template_override && *opts->chat_template_override) {
            const std::string ov = opts->chat_template_override;
            if (req.is_raw_completion) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT,
                               "chat_template_override cannot be combined with is_raw_completion=true");
            }
            if (ov.find("{{") != std::string::npos || !req.tools.empty() || req.expose_reasoning) {
                return set_err(out_err, LLMINFER_STATUS_UNSUPPORTED,
                               "Per-request chat_template_override with Jinja/tools/reasoning requires llminfer_model_options_t.chat_template_override");
            }
            const auto st = rt->impl->status();
            if (!st.model_loaded) {
                return set_err(out_err, LLMINFER_STATUS_MODEL_NOT_FOUND, "No model is currently loaded");
            }
            auto rendered = llminfer::ChatTemplateEngine::render(
                st.model_metadata, req.messages, {}, {}, ov, true, nullptr);
            if (!rendered.ok()) {
                return set_err_from(out_err, rendered.error());
            }
            req.is_raw_completion = true;
            req.raw_prompt = std::move(rendered.value().prompt);
            for (const auto& s : rendered.value().default_stop_sequences) {
                if (std::find(req.sampling.stop_sequences.begin(), req.sampling.stop_sequences.end(), s) ==
                    req.sampling.stop_sequences.end()) {
                    req.sampling.stop_sequences.push_back(s);
                }
            }
        }

        return execute_generate_request(rt, req, callback, user_data, out_result, out_err);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception in llminfer_generate_ex");
    }
}

const char* llminfer_result_text(const llminfer_generation_result_t* res) {
    return res ? res->text.c_str() : "";
}

const char* llminfer_result_json(const llminfer_generation_result_t* res) {
    return res ? res->json_repr.c_str() : "{}";
}

uint32_t llminfer_result_prompt_tokens(const llminfer_generation_result_t* res) {
    return res ? res->prompt_tokens : 0;
}

uint32_t llminfer_result_completion_tokens(const llminfer_generation_result_t* res) {
    return res ? res->completion_tokens : 0;
}

uint32_t llminfer_result_cached_tokens(const llminfer_generation_result_t* res) {
    return res ? res->cached_tokens : 0;
}

bool llminfer_result_prefix_cache_reused(const llminfer_generation_result_t* res) {
    return res ? res->prefix_cache_reused : false;
}

double llminfer_result_gen_tok_per_sec(const llminfer_generation_result_t* res) {
    return res ? res->gen_tok_per_sec : 0.0;
}

void llminfer_result_free(llminfer_generation_result_t* res) {
    delete res;
}

llminfer_status_t llminfer_models_list_json(
    llminfer_runtime_t* rt,
    char** out_json,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_json) *out_json = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !out_json) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt and out_json must not be null");
        }
        nlohmann::json j = nlohmann::json::object();
        nlohmann::json resident = nlohmann::json::array();
        for (const auto& m : rt->impl->list_resident_models()) {
            resident.push_back({
                {"id", m.id},
                {"alias", m.alias},
                {"backend", m.backend},
                {"architecture", m.architecture},
                {"quantization", m.quantization},
                {"context_capacity", m.context_capacity},
                {"measured_memory_bytes", m.measured_memory_bytes},
                {"active_leases", m.active_leases},
                {"supports_vision", m.supports_vision},
                {"supports_embeddings", m.supports_embeddings}
            });
        }
        nlohmann::json registered = nlohmann::json::array();
        for (const auto& r : rt->impl->model_manager().list_registered()) {
            registered.push_back({
                {"id", r.id},
                {"aliases", r.aliases},
                {"state", llminfer::model_residency_state_name(r.state)},
                {"pinned", r.pinned}
            });
        }
        j["resident"] = std::move(resident);
        j["registered"] = std::move(registered);
        const std::string dump = j.dump();
        char* buf = static_cast<char*>(std::malloc(dump.size() + 1));
        if (!buf) {
            return set_err(out_err, LLMINFER_STATUS_OUT_OF_MEMORY, "Out of memory allocating models JSON");
        }
        std::memcpy(buf, dump.data(), dump.size() + 1);
        *out_json = buf;
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown error in llminfer_models_list_json");
    }
}

llminfer_status_t llminfer_model_load_named(
    llminfer_runtime_t* rt,
    const char* id_or_alias,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !id_or_alias || !*id_or_alias) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt and id_or_alias must not be null/empty");
        }
        auto r = rt->impl->load_model_named(id_or_alias);
        if (!r.ok()) return set_err_from(out_err, r.error());
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown error in llminfer_model_load_named");
    }
}

llminfer_status_t llminfer_model_unload_named(
    llminfer_runtime_t* rt,
    const char* id_or_alias,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !id_or_alias || !*id_or_alias) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt and id_or_alias must not be null/empty");
        }
        auto r = rt->impl->unload_model_named(id_or_alias);
        if (!r.ok()) return set_err_from(out_err, r.error());
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown error in llminfer_model_unload_named");
    }
}

llminfer_generate_v3_options_t llminfer_generate_v3_options_default(void) {
    llminfer_generate_v3_options_t o{};
    o.struct_size = static_cast<uint32_t>(sizeof(llminfer_generate_v3_options_t));
    o.max_tokens = 256;
    o.temperature = 0.7f;
    o.top_p = 0.95f;
    o.top_k = 40;
    o.prefix_cache_policy = LLMINFER_PREFIX_CACHE_OFF;
    return o;
}

llminfer_status_t llminfer_model_register_json(
    llminfer_runtime_t* rt,
    const char* config_json_utf8,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !config_json_utf8 || !*config_json_utf8) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt and config_json_utf8 must not be null/empty");
        }
        nlohmann::json j = nlohmann::json::parse(config_json_utf8);
        if (!j.is_object()) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Model registration config must be a JSON object");
        }
        llminfer::RegisteredModelConfig cfg;
        cfg.id = j.value("id", "");
        cfg.path = j.value("path", "");
        if (j.contains("aliases") && j["aliases"].is_array()) {
            for (const auto& a : j["aliases"]) {
                if (a.is_string()) cfg.aliases.push_back(a.get<std::string>());
            }
        }
        const std::string bk = j.value("backend", "auto");
        if (bk == "gguf") cfg.backend = llminfer::BackendType::GGUF;
        else if (bk == "mlx") cfg.backend = llminfer::BackendType::MLX;
        else cfg.backend = llminfer::BackendType::Auto;
        cfg.context_size = j.value("context_size", 0u);
        cfg.gpu_layers = j.value("gpu_layers", -1);
        cfg.mmproj_path = j.value("mmproj_path", "");
        cfg.mmproj_use_gpu = j.value("mmproj_use_gpu", true);
        cfg.draft_model_path = j.value("draft_model_path", "");
        cfg.draft_max_tokens = j.value("draft_max_tokens", 5u);
        cfg.max_parallel_sequences = j.value("max_parallel_sequences", 1u);
        cfg.embeddings = j.value("embeddings", false);
        cfg.pinned = j.value("pinned", false);
        cfg.preload = j.value("preload", false);
        cfg.idle_timeout_seconds = j.value("idle_timeout_seconds", 0u);

        auto r = rt->impl->register_model(cfg);
        if (!r.ok()) return set_err_from(out_err, r.error());
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, std::string("Invalid model config JSON: ") + e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown error in llminfer_model_register_json");
    }
}

llminfer_status_t llminfer_generate_v3(
    llminfer_runtime_t* rt,
    const llminfer_generate_v3_options_t* opts,
    llminfer_cancel_token_t* cancel,
    llminfer_event_callback_t callback,
    void* user_data,
    llminfer_generation_result_t** out_result,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_result) *out_result = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !opts || !out_result) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt, opts, and out_result must not be null");
        }
        if (opts->struct_size != sizeof(llminfer_generate_v3_options_t)) {
            return set_err(out_err, LLMINFER_STATUS_ABI_MISMATCH, "llminfer_generate_v3_options_t.struct_size mismatch");
        }
        int32_t raw_policy = 0;
        std::memcpy(&raw_policy, &opts->prefix_cache_policy, sizeof(raw_policy));
        if (raw_policy != static_cast<int32_t>(LLMINFER_PREFIX_CACHE_OFF) &&
            raw_policy != static_cast<int32_t>(LLMINFER_PREFIX_CACHE_SESSION_SCOPED)) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Invalid prefix_cache_policy value");
        }

        llminfer::GenerationRequest req;
        if (opts->model_id && *opts->model_id) req.model = opts->model_id;
        req.is_raw_completion = opts->is_raw_completion;
        req.stream = opts->stream || (callback != nullptr);
        req.expose_reasoning = opts->expose_reasoning;
        req.prefix_cache_policy = (raw_policy == static_cast<int32_t>(LLMINFER_PREFIX_CACHE_SESSION_SCOPED))
                                      ? llminfer::PrefixCachePolicy::SessionScoped
                                      : llminfer::PrefixCachePolicy::Off;
        if (opts->session_boundary_id && *opts->session_boundary_id) {
            req.session_boundary_id = opts->session_boundary_id;
        }
        if (opts->timeout_ms > 0) req.timeout_ms = opts->timeout_ms;
        if (cancel) req.cancel = cancel->token;

        req.sampling.max_tokens = opts->max_tokens > 0 ? opts->max_tokens : 256;
        req.sampling.temperature = opts->temperature;
        req.sampling.top_p = opts->top_p;
        req.sampling.top_k = opts->top_k;
        if (opts->has_seed) req.sampling.seed = opts->seed;
        req.sampling.response_format_json = opts->response_format_json;
        if (opts->json_schema_utf8 && *opts->json_schema_utf8) {
            req.sampling.json_schema = opts->json_schema_utf8;
            req.sampling.response_format_json = true;
        }

        if (opts->is_raw_completion) {
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "prompt_utf8 is required for raw completion");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.raw_prompt.assign(opts->prompt_utf8, len);
        } else if (opts->messages_json_utf8 && *opts->messages_json_utf8) {
            const llminfer_status_t mst = parse_messages_json(opts->messages_json_utf8, req.messages, out_err);
            if (mst != LLMINFER_STATUS_OK) return mst;
        } else {
            if (opts->system_prompt_utf8 && *opts->system_prompt_utf8) {
                req.messages.push_back(llminfer::Message{llminfer::Role::System, opts->system_prompt_utf8, {}, {}, {}, {}});
            }
            if (!opts->prompt_utf8) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "Either prompt_utf8 or messages_json_utf8 is required");
            }
            const size_t len = (opts->prompt_len > 0) ? opts->prompt_len : std::strlen(opts->prompt_utf8);
            req.messages.push_back(llminfer::Message{llminfer::Role::User, std::string(opts->prompt_utf8, len), {}, {}, {}, {}});
        }

        if (opts->images_json_utf8 && *opts->images_json_utf8) {
            if (req.is_raw_completion || req.messages.empty()) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "images_json_utf8 requires chat message mode");
            }
            nlohmann::json imgs = nlohmann::json::parse(opts->images_json_utf8);
            if (!imgs.is_array()) {
                return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "images_json_utf8 must be a JSON array");
            }
            auto& target_msg = req.messages.back();
            if (target_msg.blocks.empty() && !target_msg.content.empty()) {
                llminfer::ContentBlock tb;
                tb.type = llminfer::ContentBlockType::Text;
                tb.text = target_msg.content;
                target_msg.blocks.push_back(std::move(tb));
            }
            for (const auto& item : imgs) {
                llminfer::Result<std::shared_ptr<const llminfer::ImagePayload>> parsed =
                    llminfer::Error::make(llminfer::ErrorCode::InvalidArgument, "Invalid image entry");
                if (item.is_string()) {
                    const std::string s = item.get<std::string>();
                    parsed = (s.rfind("data:", 0) == 0)
                                 ? llminfer::parse_image_data_uri(s)
                                 : llminfer::parse_image_base64(s, "");
                } else if (item.is_object() && item.contains("data") && item["data"].is_string()) {
                    parsed = llminfer::parse_image_base64(
                        item["data"].get<std::string>(), item.value("media_type", ""));
                }
                if (!parsed.ok()) return set_err_from(out_err, parsed.error());
                llminfer::ContentBlock ib;
                ib.type = llminfer::ContentBlockType::Image;
                ib.image = parsed.value();
                target_msg.blocks.push_back(std::move(ib));
            }
        }

        if (opts->tools_json_utf8 && *opts->tools_json_utf8) {
            const llminfer_status_t tst = parse_tools_json(opts->tools_json_utf8, req.tools, out_err);
            if (tst != LLMINFER_STATUS_OK) return tst;
        }
        const llminfer_status_t tcst = parse_tool_choice_json(opts->tool_choice_json_utf8, req.tools, req.tool_choice, out_err);
        if (tcst != LLMINFER_STATUS_OK) return tcst;

        return execute_generate_request(rt, req, callback, user_data, out_result, out_err);
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown C++ exception in llminfer_generate_v3");
    }
}

llminfer_status_t llminfer_embed_json(
    llminfer_runtime_t* rt,
    const char* model_id,
    const char* inputs_json_utf8,
    llminfer_cancel_token_t* cancel,
    char** out_json,
    llminfer_error_t** out_err) {
    try {
        if (out_err) *out_err = nullptr;
        if (out_json) *out_json = nullptr;
        RuntimeCallGuard guard(rt);
        if (!guard.entered || !inputs_json_utf8 || !out_json) {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "rt, inputs_json_utf8, and out_json must not be null");
        }
        nlohmann::json j = nlohmann::json::parse(inputs_json_utf8);
        std::vector<std::string> inputs;
        if (j.is_string()) {
            inputs.push_back(j.get<std::string>());
        } else if (j.is_array()) {
            for (const auto& s : j) {
                if (!s.is_string()) {
                    return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "All embedding inputs must be strings");
                }
                inputs.push_back(s.get<std::string>());
            }
        } else {
            return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, "inputs_json_utf8 must be a JSON string or array of strings");
        }
        llminfer::CancelToken ctok = cancel ? cancel->token : llminfer::CancelToken{};
        auto r = rt->impl->embed(inputs, ctok, (model_id && *model_id) ? std::string(model_id) : std::string{});
        if (!r.ok()) return set_err_from(out_err, r.error());

        nlohmann::json out = {
            {"embeddings", r.value().embeddings},
            {"prompt_tokens", r.value().usage.prompt_tokens},
            {"total_ms", r.value().metrics.total_ms}
        };
        const std::string dump = out.dump();
        char* buf = static_cast<char*>(std::malloc(dump.size() + 1));
        if (!buf) {
            return set_err(out_err, LLMINFER_STATUS_OUT_OF_MEMORY, "Out of memory allocating embeddings JSON");
        }
        std::memcpy(buf, dump.data(), dump.size() + 1);
        *out_json = buf;
        return LLMINFER_STATUS_OK;
    } catch (const std::exception& e) {
        return set_err(out_err, LLMINFER_STATUS_INVALID_ARGUMENT, std::string("Invalid embeddings JSON: ") + e.what());
    } catch (...) {
        return set_err(out_err, LLMINFER_STATUS_INTERNAL_ERROR, "Unknown error in llminfer_embed_json");
    }
}

} /* extern "C" */
