#include "openai_adapter.hpp"

#include <atomic>
#include <chrono>
#include <iomanip>
#include <set>
#include <sstream>

#include "llminfer/media.hpp"

namespace llminfer::api::openai {

namespace {

std::atomic<uint64_t> g_id_seq{1};

std::string next_prefixed_id(const char* prefix) {
    uint64_t n = g_id_seq.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << prefix << std::hex << std::setw(16) << std::setfill('0') << n;
    return oss.str();
}

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

Result<void> validate_requested_model(const std::string& requested, const InferenceRuntime& runtime) {
    if (requested.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required field 'model'", {}, "model");
    }
    const bool is_registered = runtime.model_manager().find_registered(requested).has_value();
    const auto st = runtime.status();
    const bool matches_active =
        st.model_loaded && (requested == st.active_model_alias || requested == st.active_model_id || requested == "default");

    if (requested.find('/') != std::string::npos || requested.find('\\') != std::string::npos ||
        requested.find("..") != std::string::npos) {
        if (!is_registered && !matches_active) {
            return Error::make(ErrorCode::Forbidden,
                               "Arbitrary filesystem paths are not permitted in API 'model' field",
                               "Query GET /v1/models for available model IDs", "model");
        }
    }
    if (is_registered || matches_active) {
        return Result<void>::success();
    }
    if (!st.model_loaded && runtime.model_manager().list_registered().empty()) {
        return Error::make(ErrorCode::ModelNotFound, "No model is currently loaded on the server");
    }
    return Error::make(ErrorCode::ModelNotFound,
                       "Requested model '" + requested + "' is not loaded or registered",
                       "Query GET /v1/models for available model IDs", "model");
}

Result<void> parse_common_tools(
    const nlohmann::json& body,
    std::vector<ToolDefinition>& out_tools,
    ToolChoice& out_choice) {

    if (body.contains("tools") && !body["tools"].is_null()) {
        if (!body["tools"].is_array()) {
            return Error::make(ErrorCode::InvalidArgument, "'tools' must be an array", {}, "tools");
        }
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "Each tool must be an object", {}, "tools");
            }
            if (!t.contains("type") || !t["type"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "Tool definition missing string 'type'", {}, "tools");
            }
            const std::string type = t["type"].get<std::string>();
            if (type != "function") {
                return Error::make(
                    ErrorCode::UnsupportedFeature,
                    "Unsupported tool type '" + type + "' (only 'function' tools are supported locally; hosted tools are not supported)",
                    {}, "tools");
            }
            const auto& fn = t.contains("function") && t["function"].is_object() ? t["function"] : t;
            if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
                return Error::make(ErrorCode::InvalidArgument, "Tool definition missing non-empty string 'name'", {}, "tools");
            }
            ToolDefinition td;
            td.name = fn["name"].get<std::string>();
            if (fn.contains("description") && !fn["description"].is_null()) {
                if (!fn["description"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Tool 'description' must be a string", {}, "tools");
                }
                td.description = fn["description"].get<std::string>();
            }
            if (fn.contains("parameters") && fn["parameters"].is_object()) {
                td.parameters_json = fn["parameters"].dump();
            } else {
                td.parameters_json = "{}";
            }
            out_tools.push_back(std::move(td));
        }
    }

    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        const auto& tc = body["tool_choice"];
        if (tc.is_string()) {
            const std::string s = tc.get<std::string>();
            if (s == "auto") out_choice.mode = ToolChoiceMode::Auto;
            else if (s == "none") out_choice.mode = ToolChoiceMode::None;
            else if (s == "required") out_choice.mode = ToolChoiceMode::Required;
            else {
                return Error::make(ErrorCode::InvalidArgument,
                                   "Unsupported tool_choice value '" + s + "'", {}, "tool_choice");
            }
        } else if (tc.is_object()) {
            if (!tc.contains("type") || !tc["type"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "tool_choice object missing string 'type'", {}, "tool_choice");
            }
            const std::string ttype = tc["type"].get<std::string>();
            if (ttype == "function") {
                if (tc.contains("function") && tc["function"].is_object() &&
                    tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                    out_choice.mode = ToolChoiceMode::Specific;
                    out_choice.specific_name = tc["function"]["name"].get<std::string>();
                } else if (tc.contains("name") && tc["name"].is_string()) {
                    out_choice.mode = ToolChoiceMode::Specific;
                    out_choice.specific_name = tc["name"].get<std::string>();
                } else {
                    return Error::make(ErrorCode::InvalidArgument, "tool_choice object missing string function name", {}, "tool_choice");
                }
                if (out_choice.specific_name.empty()) {
                    return Error::make(ErrorCode::InvalidArgument, "tool_choice function name must not be empty", {}, "tool_choice");
                }
            } else {
                return Error::make(ErrorCode::UnsupportedFeature, "Unsupported tool_choice type '" + ttype + "'", {}, "tool_choice");
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "tool_choice must be a string or object", {}, "tool_choice");
        }
    }

    if (out_choice.mode == ToolChoiceMode::Specific) {
        bool declared = false;
        for (const auto& td : out_tools) {
            if (td.name == out_choice.specific_name) {
                declared = true;
                break;
            }
        }
        if (!declared) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "tool_choice specifies undeclared tool '" + out_choice.specific_name + "'",
                {}, "tool_choice");
        }
    }
    return Result<void>::success();
}

Result<void> parse_response_format(const nlohmann::json& rf, SamplingParams& sp) {
    if (!rf.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "response_format must be an object", {}, "response_format");
    }
    std::string type = "text";
    if (rf.contains("type") && !rf["type"].is_null()) {
        if (!rf["type"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "response_format.type must be a string", {}, "response_format");
        }
        type = rf["type"].get<std::string>();
    }
    if (type == "text") {
        return Result<void>::success();
    }
    if (type == "json_object") {
        sp.response_format_json = true;
        return Result<void>::success();
    }
    if (type == "json_schema") {
        sp.response_format_json = true;
        if (rf.contains("json_schema") && rf["json_schema"].is_object() &&
            rf["json_schema"].contains("schema") && rf["json_schema"]["schema"].is_object()) {
            sp.json_schema = rf["json_schema"]["schema"].dump();
            return Result<void>::success();
        }
        if (rf.contains("schema") && rf["schema"].is_object()) {
            sp.json_schema = rf["schema"].dump();
            return Result<void>::success();
        }
        return Error::make(ErrorCode::InvalidArgument, "json_schema response_format requires a 'schema' object", {}, "response_format");
    }
    return Error::make(ErrorCode::UnsupportedFeature,
                       "Unsupported response_format type: '" + type + "'", {}, "response_format");
}

Result<void> extract_message_content(const nlohmann::json& content, Message& m) {
    if (content.is_null()) return Result<void>::success();
    if (content.is_string()) {
        m.content = content.get<std::string>();
        return Result<void>::success();
    }
    if (content.is_array()) {
        bool has_image = false;
        std::string plain_text;
        for (const auto& part : content) {
            if (!part.is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "Each content part must be an object", {}, "messages");
            }
            if (!part.contains("type") || !part["type"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "Content part missing string 'type'", {}, "messages");
            }
            const std::string ptype = part["type"].get<std::string>();
            if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                std::string txt;
                if (part.contains("text") && !part["text"].is_null()) {
                    if (!part["text"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "Content part 'text' must be a string", {}, "messages");
                    }
                    txt = part["text"].get<std::string>();
                }
                plain_text += txt;
                ContentBlock cb;
                cb.type = ContentBlockType::Text;
                cb.text = std::move(txt);
                m.blocks.push_back(std::move(cb));
            } else if (ptype == "image_url" || ptype == "input_image") {
                std::string url;
                std::string detail = "auto";
                if (part.contains("image_url") && part["image_url"].is_object()) {
                    const auto& iu = part["image_url"];
                    if (!iu.contains("url") || !iu["url"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "image_url.url must be a string", {}, "messages");
                    }
                    url = iu["url"].get<std::string>();
                    if (iu.contains("detail") && iu["detail"].is_string()) {
                        detail = iu["detail"].get<std::string>();
                    }
                } else if (part.contains("image_url") && part["image_url"].is_string()) {
                    url = part["image_url"].get<std::string>();
                } else {
                    return Error::make(ErrorCode::InvalidArgument, "Image content part requires 'image_url'", {}, "messages");
                }
                if (part.contains("detail") && part["detail"].is_string()) {
                    detail = part["detail"].get<std::string>();
                }
                auto img_res = parse_image_data_uri(url, detail);
                if (!img_res.ok()) return img_res.error();
                ContentBlock cb;
                cb.type = ContentBlockType::Image;
                cb.image = std::move(img_res.value());
                m.blocks.push_back(std::move(cb));
                has_image = true;
            } else {
                return Error::make(ErrorCode::UnsupportedFeature,
                                   "Unsupported content part type '" + ptype + "'",
                                   {}, "messages");
            }
        }
        if (!has_image) {
            m.content = std::move(plain_text);
            m.blocks.clear();
        }
        return Result<void>::success();
    }
    return Error::make(ErrorCode::InvalidArgument, "Message content must be a string or array of content parts", {}, "messages");
}

Result<std::string> extract_message_text(const nlohmann::json& content) {
    Message tmp;
    auto r = extract_message_content(content, tmp);
    if (!r.ok()) return r.error();
    if (!tmp.blocks.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Image content parts are not supported in this field");
    }
    return tmp.content;
}

} // namespace

nlohmann::json format_error(const Error& err) {
    return {
        {"error", {
            {"message", err.format()},
            {"type", err.openai_type()},
            {"param", err.param.empty() ? nlohmann::json(nullptr) : nlohmann::json(err.param)},
            {"code", err.code_str()}
        }}
    };
}

nlohmann::json build_models_list(const InferenceRuntime& runtime) {
    nlohmann::json data = nlohmann::json::array();
    const int64_t now = unix_now();
    std::set<std::string> seen_ids;

    // 1. Registered multi-model entries (never expose local filesystem paths)
    for (const auto& reg : runtime.model_manager().list_registered()) {
        seen_ids.insert(reg.id);
        data.push_back({
            {"id", reg.id},
            {"object", "model"},
            {"created", now},
            {"owned_by", "local"},
            {"backend", backend_type_name(reg.backend)},
            {"residency", model_residency_state_name(reg.state)},
            {"context_window", reg.load_options.context_size}
        });
    }

    // 2. Currently resident models (covers single-model CLI/serve mode)
    for (const auto& res : runtime.list_resident_models()) {
        const std::string disp_id = res.alias.empty() ? res.id : res.alias;
        if (seen_ids.insert(disp_id).second && seen_ids.insert(res.id).second) {
            data.push_back({
                {"id", disp_id},
                {"object", "model"},
                {"created", now},
                {"owned_by", "local"},
                {"backend", res.backend},
                {"residency", "ready"},
                {"context_window", res.context_capacity}
            });
        }
    }
    return {
        {"object", "list"},
        {"data", data}
    };
}

Result<nlohmann::json> build_model_object(const InferenceRuntime& runtime, const std::string& model_id) {
    if (auto reg = runtime.model_manager().find_registered(model_id); reg.has_value()) {
        return nlohmann::json{
            {"id", reg->id},
            {"object", "model"},
            {"created", unix_now()},
            {"owned_by", "local"},
            {"backend", backend_type_name(reg->backend)},
            {"residency", model_residency_state_name(reg->state)},
            {"context_window", reg->load_options.context_size}
        };
    }
    const auto st = runtime.status();
    if (!st.model_loaded || (model_id != st.active_model_alias && model_id != st.active_model_id)) {
        return Error::make(ErrorCode::ModelNotFound, "Model not found: " + model_id, {}, "model");
    }
    return nlohmann::json{
        {"id", st.active_model_alias},
        {"object", "model"},
        {"created", unix_now()},
        {"owned_by", "local"},
        {"backend", st.active_backend},
        {"context_window", st.context_capacity}
    };
}

Result<GenerationRequest> parse_chat_completions_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool* out_include_usage) {

    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }

    // Reject unsupported hosted/provider-specific features explicitly
    if (body.contains("n") && !body["n"].is_null()) {
        if (!body["n"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'n' must be an integer", {}, "n");
        }
        const int n = body["n"].get<int>();
        if (n < 1) {
            return Error::make(ErrorCode::InvalidArgument, "'n' must be >= 1", {}, "n");
        }
        if (n != 1) {
            return Error::make(ErrorCode::UnsupportedFeature, "Only n=1 is currently supported", {}, "n");
        }
    }
    if (body.contains("audio") && !body["audio"].is_null()) {
        return Error::make(ErrorCode::UnsupportedFeature, "Audio output modality is not supported", {}, "audio");
    }
    if (body.contains("web_search_options") && !body["web_search_options"].is_null()) {
        return Error::make(ErrorCode::UnsupportedFeature, "Hosted web_search_options is not supported (offline runtime)", {}, "web_search_options");
    }
    if (body.contains("store") && body["store"].is_boolean() && body["store"].get<bool>()) {
        return Error::make(ErrorCode::UnsupportedFeature, "Hosted conversation storage (store=true) is not supported", {}, "store");
    }
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        if (!body["logprobs"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'logprobs' must be a boolean", {}, "logprobs");
        }
        if (body["logprobs"].get<bool>()) {
            return Error::make(ErrorCode::UnsupportedFeature, "Token logprobs are not currently supported", {}, "logprobs");
        }
    }

    if (!body.contains("model") || !body["model"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required string field 'model'", {}, "model");
    }
    const std::string model = body["model"].get<std::string>();
    auto mchk = validate_requested_model(model, runtime);
    if (!mchk.ok()) return mchk.error();

    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return Error::make(ErrorCode::InvalidArgument, "'messages' must be a non-empty array", {}, "messages");
    }

    GenerationRequest req;
    req.request_id = next_prefixed_id("chatcmpl-");
    req.model = (model == "default") ? runtime.status().active_model_alias : model;
    req.session_boundary_id = client_boundary;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'stream' must be a boolean", {}, "stream");
        }
        req.stream = body["stream"].get<bool>();
    }

    if (out_include_usage) {
        *out_include_usage = false;
        if (body.contains("stream_options") && !body["stream_options"].is_null()) {
            if (!body["stream_options"].is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "'stream_options' must be an object", {}, "stream_options");
            }
            const auto& so = body["stream_options"];
            if (so.contains("include_usage") && !so["include_usage"].is_null()) {
                if (!so["include_usage"].is_boolean()) {
                    return Error::make(ErrorCode::InvalidArgument, "'stream_options.include_usage' must be a boolean", {}, "stream_options");
                }
                *out_include_usage = so["include_usage"].get<bool>();
            }
        }
    }

    for (const auto& jm : body["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "Each message must have a string 'role'", {}, "messages");
        }
        Message m;
        const std::string r = jm["role"].get<std::string>();
        if (r == "system") m.role = Role::System;
        else if (r == "developer") m.role = Role::Developer;
        else if (r == "user") m.role = Role::User;
        else if (r == "assistant") m.role = Role::Assistant;
        else if (r == "tool") m.role = Role::Tool;
        else {
            return Error::make(ErrorCode::InvalidArgument, "Unsupported message role: '" + r + "'", {}, "messages");
        }
        if (jm.contains("content")) {
            auto cr = extract_message_content(jm["content"], m);
            if (!cr.ok()) return cr.error();
        }
        if (jm.contains("name") && !jm["name"].is_null()) {
            if (!jm["name"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "message.name must be a string", {}, "messages");
            }
            m.name = jm["name"].get<std::string>();
        }
        if (jm.contains("tool_call_id") && !jm["tool_call_id"].is_null()) {
            if (!jm["tool_call_id"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "message.tool_call_id must be a string", {}, "messages");
            }
            m.tool_call_id = jm["tool_call_id"].get<std::string>();
        }
        if (jm.contains("tool_calls") && !jm["tool_calls"].is_null()) {
            if (!jm["tool_calls"].is_array()) {
                return Error::make(ErrorCode::InvalidArgument, "message.tool_calls must be an array", {}, "messages");
            }
            for (const auto& jtc : jm["tool_calls"]) {
                if (!jtc.is_object()) {
                    return Error::make(ErrorCode::InvalidArgument, "Each tool_call entry must be an object", {}, "messages");
                }
                ToolCall tc;
                if (jtc.contains("id") && !jtc["id"].is_null()) {
                    if (!jtc["id"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "tool_call.id must be a string", {}, "messages");
                    }
                    tc.id = jtc["id"].get<std::string>();
                }
                if (jtc.contains("function") && !jtc["function"].is_null()) {
                    if (!jtc["function"].is_object()) {
                        return Error::make(ErrorCode::InvalidArgument, "tool_call.function must be an object", {}, "messages");
                    }
                    const auto& fn = jtc["function"];
                    if (fn.contains("name") && !fn["name"].is_null()) {
                        if (!fn["name"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "tool_call.function.name must be a string", {}, "messages");
                        }
                        tc.name = fn["name"].get<std::string>();
                    }
                    if (fn.contains("arguments") && !fn["arguments"].is_null()) {
                        if (fn["arguments"].is_string()) {
                            tc.arguments_json = fn["arguments"].get<std::string>();
                        } else if (fn["arguments"].is_object() || fn["arguments"].is_array()) {
                            tc.arguments_json = fn["arguments"].dump();
                        } else {
                            return Error::make(ErrorCode::InvalidArgument,
                                               "tool_call.function.arguments must be a string or JSON object",
                                               {}, "messages");
                        }
                    } else {
                        tc.arguments_json = "{}";
                    }
                }
                m.tool_calls.push_back(std::move(tc));
            }
        }
        req.messages.push_back(std::move(m));
    }

    auto tr = parse_common_tools(body, req.tools, req.tool_choice);
    if (!tr.ok()) return tr.error();

    if (body.contains("temperature") && !body["temperature"].is_null()) {
        if (!body["temperature"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'temperature' must be a number", {}, "temperature");
        }
        req.sampling.temperature = body["temperature"].get<float>();
    }
    if (body.contains("top_p") && !body["top_p"].is_null()) {
        if (!body["top_p"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'top_p' must be a number", {}, "top_p");
        }
        req.sampling.top_p = body["top_p"].get<float>();
    }
    if (body.contains("top_k") && !body["top_k"].is_null()) {
        if (!body["top_k"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'top_k' must be an integer", {}, "top_k");
        }
        req.sampling.top_k = body["top_k"].get<int32_t>();
    }
    if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
        if (!body["max_completion_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'max_completion_tokens' must be an integer", {}, "max_completion_tokens");
        }
        req.sampling.max_tokens = body["max_completion_tokens"].get<int32_t>();
    } else if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
        if (!body["max_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'max_tokens' must be an integer", {}, "max_tokens");
        }
        req.sampling.max_tokens = body["max_tokens"].get<int32_t>();
    }
    if (body.contains("seed") && !body["seed"].is_null()) {
        if (!body["seed"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'seed' must be an integer", {}, "seed");
        }
        const int64_t s = body["seed"].get<int64_t>();
        if (s < 0) {
            return Error::make(ErrorCode::InvalidArgument, "'seed' must be non-negative", {}, "seed");
        }
        req.sampling.seed = static_cast<uint32_t>(s);
    }
    if (body.contains("frequency_penalty") && !body["frequency_penalty"].is_null()) {
        if (!body["frequency_penalty"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'frequency_penalty' must be a number", {}, "frequency_penalty");
        }
        req.sampling.frequency_penalty = body["frequency_penalty"].get<float>();
    }
    if (body.contains("presence_penalty") && !body["presence_penalty"].is_null()) {
        if (!body["presence_penalty"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'presence_penalty' must be a number", {}, "presence_penalty");
        }
        req.sampling.presence_penalty = body["presence_penalty"].get<float>();
    }
    if (body.contains("stop") && !body["stop"].is_null()) {
        if (body["stop"].is_string()) {
            req.sampling.stop_sequences.push_back(body["stop"].get<std::string>());
        } else if (body["stop"].is_array()) {
            for (const auto& s : body["stop"]) {
                if (!s.is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "'stop' array entries must be strings", {}, "stop");
                }
                req.sampling.stop_sequences.push_back(s.get<std::string>());
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "'stop' must be a string or array of strings", {}, "stop");
        }
    }
    if (body.contains("response_format") && !body["response_format"].is_null()) {
        auto rf = parse_response_format(body["response_format"], req.sampling);
        if (!rf.ok()) return rf.error();
    }

    auto spv = validate_sampling_params(req.sampling);
    if (!spv.ok()) return spv.error();
    return req;
}

nlohmann::json format_chat_completion_response(const GenerationResult& res, int64_t created_ts) {
    nlohmann::json msg = {
        {"role", "assistant"},
        {"content", res.text.empty() && !res.tool_calls.empty() ? nlohmann::json(nullptr) : nlohmann::json(res.text)}
    };

    if (!res.tool_calls.empty()) {
        nlohmann::json tcs = nlohmann::json::array();
        for (const auto& tc : res.tool_calls) {
            if (tc.status == ToolCallStatus::Valid) {
                tcs.push_back({
                    {"id", tc.id},
                    {"type", "function"},
                    {"function", {
                        {"name", tc.name},
                        {"arguments", tc.arguments_json}
                    }}
                });
            }
        }
        if (!tcs.empty()) msg["tool_calls"] = std::move(tcs);
    }

    return {
        {"id", res.request_id},
        {"object", "chat.completion"},
        {"created", created_ts},
        {"model", res.model},
        {"choices", nlohmann::json::array({{
            {"index", 0},
            {"message", std::move(msg)},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason_openai(res.finish_reason)}
        }})},
        {"usage", {
            {"prompt_tokens", res.usage.prompt_tokens},
            {"completion_tokens", res.usage.completion_tokens},
            {"total_tokens", res.usage.total_tokens}
        }}
    };
}

nlohmann::json format_chat_completion_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    const std::optional<std::string>& role,
    const std::optional<std::string>& content_delta,
    const std::optional<std::vector<ToolCall>>& tool_calls,
    const std::optional<std::string>& finish_reason,
    const std::optional<TokenUsage>& usage) {

    nlohmann::json delta = nlohmann::json::object();
    if (role.has_value()) delta["role"] = *role;
    if (content_delta.has_value()) delta["content"] = *content_delta;
    if (tool_calls.has_value() && !tool_calls->empty()) {
        nlohmann::json arr = nlohmann::json::array();
        size_t idx = 0;
        for (const auto& tc : *tool_calls) {
            if (tc.status != ToolCallStatus::Valid) continue;
            arr.push_back({
                {"index", idx++},
                {"id", tc.id},
                {"type", "function"},
                {"function", {
                    {"name", tc.name},
                    {"arguments", tc.arguments_json}
                }}
            });
        }
        if (!arr.empty()) delta["tool_calls"] = std::move(arr);
    }

    nlohmann::json chunk = {
        {"id", id},
        {"object", "chat.completion.chunk"},
        {"created", created_ts},
        {"model", model},
        {"choices", nlohmann::json::array({{
            {"index", 0},
            {"delta", std::move(delta)},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason.has_value() ? nlohmann::json(*finish_reason) : nlohmann::json(nullptr)}
        }})}
    };
    if (usage.has_value()) {
        chunk["usage"] = {
            {"prompt_tokens", usage->prompt_tokens},
            {"completion_tokens", usage->completion_tokens},
            {"total_tokens", usage->total_tokens}
        };
    }
    return chunk;
}

nlohmann::json format_chat_completion_tool_call_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    uint32_t tool_call_index,
    const std::optional<std::string>& tool_call_id,
    const std::optional<std::string>& tool_call_name,
    const std::optional<std::string>& arguments_delta) {

    nlohmann::json fn = nlohmann::json::object();
    if (tool_call_name.has_value()) fn["name"] = *tool_call_name;
    if (arguments_delta.has_value()) fn["arguments"] = *arguments_delta;

    nlohmann::json tc_entry = {
        {"index", tool_call_index},
        {"function", std::move(fn)}
    };
    if (tool_call_id.has_value()) {
        tc_entry["id"] = *tool_call_id;
        tc_entry["type"] = "function";
    }

    return {
        {"id", id},
        {"object", "chat.completion.chunk"},
        {"created", created_ts},
        {"model", model},
        {"choices", nlohmann::json::array({{
            {"index", 0},
            {"delta", {{"tool_calls", nlohmann::json::array({std::move(tc_entry)})}}},
            {"logprobs", nullptr},
            {"finish_reason", nullptr}
        }})}
    };
}

Result<ParsedResponsesRequest> parse_responses_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary) {

    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }

    // Explicitly reject unsupported hosted statefulness features
    if (body.contains("previous_response_id") && !body["previous_response_id"].is_null()) {
        return Error::make(ErrorCode::UnsupportedFeature,
                           "Server-side stateful previous_response_id is not supported (pass conversation items in 'input')",
                           {}, "previous_response_id");
    }
    if (body.contains("store") && body["store"].is_boolean() && body["store"].get<bool>()) {
        return Error::make(ErrorCode::UnsupportedFeature,
                           "Hosted response persistence (store=true) is not supported", {}, "store");
    }
    if (body.contains("background") && body["background"].is_boolean() && body["background"].get<bool>()) {
        return Error::make(ErrorCode::UnsupportedFeature,
                           "Asynchronous background execution is not supported", {}, "background");
    }

    if (!body.contains("model") || !body["model"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required string field 'model'", {}, "model");
    }
    const std::string model = body["model"].get<std::string>();
    auto mchk = validate_requested_model(model, runtime);
    if (!mchk.ok()) return mchk.error();

    ParsedResponsesRequest out;
    out.response_id = next_prefixed_id("resp_");
    out.message_item_id = next_prefixed_id("msg_");
    out.gen_req.request_id = out.response_id;
    out.gen_req.model = (model == "default") ? runtime.status().active_model_alias : model;
    out.gen_req.session_boundary_id = client_boundary;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'stream' must be a boolean", {}, "stream");
        }
        out.gen_req.stream = body["stream"].get<bool>();
    }

    bool has_instructions = false;
    if (body.contains("instructions") && !body["instructions"].is_null()) {
        if (!body["instructions"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "'instructions' must be a string", {}, "instructions");
        }
        const std::string instr = body["instructions"].get<std::string>();
        if (!instr.empty()) {
            has_instructions = true;
            out.gen_req.messages.push_back(Message{Role::System, instr, {}, {}, {}, {}});
        }
    }

    if (!body.contains("input")) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required field 'input'", {}, "input");
    }
    const auto& inp = body["input"];
    if (inp.is_string()) {
        out.gen_req.messages.push_back(Message{Role::User, inp.get<std::string>(), {}, {}, {}, {}});
    } else if (inp.is_array()) {
        if (inp.empty() && !has_instructions) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "'input' array must not be empty when 'instructions' is absent",
                {}, "input");
        }
        for (const auto& item : inp) {
            if (!item.is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "Each item in 'input' must be an object", {}, "input");
            }
            std::string itype = "message";
            if (item.contains("type") && !item["type"].is_null()) {
                if (!item["type"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Input item 'type' must be a string", {}, "input");
                }
                itype = item["type"].get<std::string>();
            }
            if (itype == "function_call_output") {
                Message tm;
                tm.role = Role::Tool;
                if (item.contains("call_id") && !item["call_id"].is_null()) {
                    if (!item["call_id"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "function_call_output.call_id must be a string", {}, "input");
                    }
                    tm.tool_call_id = item["call_id"].get<std::string>();
                }
                if (item.contains("output") && !item["output"].is_null()) {
                    auto out_txt = extract_message_text(item["output"]);
                    if (!out_txt.ok()) return out_txt.error();
                    tm.content = std::move(out_txt.value());
                }
                out.gen_req.messages.push_back(std::move(tm));
            } else if (itype == "function_call") {
                Message am;
                am.role = Role::Assistant;
                ToolCall tc;
                if (item.contains("call_id") && !item["call_id"].is_null()) {
                    if (!item["call_id"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "function_call.call_id must be a string", {}, "input");
                    }
                    tc.id = item["call_id"].get<std::string>();
                }
                if (item.contains("name") && !item["name"].is_null()) {
                    if (!item["name"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "function_call.name must be a string", {}, "input");
                    }
                    tc.name = item["name"].get<std::string>();
                }
                if (item.contains("arguments") && !item["arguments"].is_null()) {
                    if (item["arguments"].is_string()) {
                        tc.arguments_json = item["arguments"].get<std::string>();
                    } else if (item["arguments"].is_object() || item["arguments"].is_array()) {
                        tc.arguments_json = item["arguments"].dump();
                    } else {
                        return Error::make(ErrorCode::InvalidArgument,
                                           "function_call.arguments must be a string or JSON object", {}, "input");
                    }
                } else {
                    tc.arguments_json = "{}";
                }
                am.tool_calls.push_back(std::move(tc));
                out.gen_req.messages.push_back(std::move(am));
            } else {
                Message m;
                std::string r = "user";
                if (item.contains("role") && !item["role"].is_null()) {
                    if (!item["role"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "Input message 'role' must be a string", {}, "input");
                    }
                    r = item["role"].get<std::string>();
                }
                if (r == "system") m.role = Role::System;
                else if (r == "developer") m.role = Role::Developer;
                else if (r == "assistant") m.role = Role::Assistant;
                else if (r == "user") m.role = Role::User;
                else {
                    return Error::make(ErrorCode::InvalidArgument, "Unsupported input message role: '" + r + "'", {}, "input");
                }
                if (item.contains("content")) {
                    auto cr = extract_message_content(item["content"], m);
                    if (!cr.ok()) return cr.error();
                }
                out.gen_req.messages.push_back(std::move(m));
            }
        }
    } else {
        return Error::make(ErrorCode::InvalidArgument, "'input' must be a string or array of input items", {}, "input");
    }

    auto tr = parse_common_tools(body, out.gen_req.tools, out.gen_req.tool_choice);
    if (!tr.ok()) return tr.error();

    if (body.contains("temperature") && !body["temperature"].is_null()) {
        if (!body["temperature"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'temperature' must be a number", {}, "temperature");
        }
        out.gen_req.sampling.temperature = body["temperature"].get<float>();
    }
    if (body.contains("top_p") && !body["top_p"].is_null()) {
        if (!body["top_p"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'top_p' must be a number", {}, "top_p");
        }
        out.gen_req.sampling.top_p = body["top_p"].get<float>();
    }
    if (body.contains("max_output_tokens") && !body["max_output_tokens"].is_null()) {
        if (!body["max_output_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'max_output_tokens' must be an integer", {}, "max_output_tokens");
        }
        out.gen_req.sampling.max_tokens = body["max_output_tokens"].get<int32_t>();
    }
    if (body.contains("text") && !body["text"].is_null()) {
        if (!body["text"].is_object()) {
            return Error::make(ErrorCode::InvalidArgument, "'text' must be an object", {}, "text");
        }
        if (body["text"].contains("format") && !body["text"]["format"].is_null()) {
            auto rf = parse_response_format(body["text"]["format"], out.gen_req.sampling);
            if (!rf.ok()) return rf.error();
        }
    }

    auto spv = validate_sampling_params(out.gen_req.sampling);
    if (!spv.ok()) return spv.error();
    return out;
}

nlohmann::json format_responses_object(
    const ParsedResponsesRequest& parsed,
    const GenerationResult& res,
    int64_t created_ts,
    int64_t completed_ts,
    const std::string& status) {

    nlohmann::json output_items = nlohmann::json::array();

    if (!res.text.empty() || res.tool_calls.empty()) {
        output_items.push_back({
            {"id", parsed.message_item_id},
            {"type", "message"},
            {"status", status},
            {"role", "assistant"},
            {"content", nlohmann::json::array({{
                {"type", "output_text"},
                {"text", res.text},
                {"annotations", nlohmann::json::array()}
            }})}
        });
    }

    for (const auto& tc : res.tool_calls) {
        if (tc.status != ToolCallStatus::Valid) continue;
        output_items.push_back({
            {"id", next_prefixed_id("fc_")},
            {"type", "function_call"},
            {"status", "completed"},
            {"call_id", tc.id},
            {"name", tc.name},
            {"arguments", tc.arguments_json}
        });
    }

    nlohmann::json obj = {
        {"id", parsed.response_id},
        {"object", "response"},
        {"created_at", created_ts},
        {"status", status},
        {"error", nullptr},
        {"incomplete_details", res.finish_reason == FinishReason::Length
                                   ? nlohmann::json({{"reason", "max_output_tokens"}})
                                   : nlohmann::json(nullptr)},
        {"model", res.model},
        {"output", std::move(output_items)},
        {"output_text", res.text},
        {"usage", {
            {"input_tokens", res.usage.prompt_tokens},
            {"output_tokens", res.usage.completion_tokens},
            {"total_tokens", res.usage.total_tokens}
        }}
    };
    if (completed_ts > 0) {
        obj["completed_at"] = completed_ts;
    }
    return obj;
}

Result<GenerationRequest> parse_legacy_completions_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool* out_include_usage) {

    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }

    if (body.contains("echo") && !body["echo"].is_null()) {
        if (!body["echo"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'echo' must be a boolean", {}, "echo");
        }
        if (body["echo"].get<bool>()) {
            return Error::make(ErrorCode::UnsupportedFeature, "echo=true is not supported", {}, "echo");
        }
    }
    if (body.contains("n") && !body["n"].is_null()) {
        if (!body["n"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'n' must be an integer", {}, "n");
        }
        const int n = body["n"].get<int>();
        if (n < 1) {
            return Error::make(ErrorCode::InvalidArgument, "'n' must be >= 1", {}, "n");
        }
        if (n != 1) {
            return Error::make(ErrorCode::UnsupportedFeature, "Only n=1 is currently supported", {}, "n");
        }
    }
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        if (body["logprobs"].is_boolean()) {
            if (body["logprobs"].get<bool>()) {
                return Error::make(ErrorCode::UnsupportedFeature, "Token logprobs are not currently supported", {}, "logprobs");
            }
        } else if (body["logprobs"].is_number_integer()) {
            return Error::make(ErrorCode::UnsupportedFeature, "Token logprobs are not currently supported", {}, "logprobs");
        } else {
            return Error::make(ErrorCode::InvalidArgument, "Invalid 'logprobs' value", {}, "logprobs");
        }
    }

    if (!body.contains("model") || !body["model"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required string field 'model'", {}, "model");
    }
    const std::string model = body["model"].get<std::string>();
    auto mchk = validate_requested_model(model, runtime);
    if (!mchk.ok()) return mchk.error();

    if (!body.contains("prompt") || !body["prompt"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "'prompt' must be a string", {}, "prompt");
    }

    GenerationRequest req;
    req.request_id = next_prefixed_id("cmpl-");
    req.model = (model == "default") ? runtime.status().active_model_alias : model;
    req.is_raw_completion = true;
    req.raw_prompt = body["prompt"].get<std::string>();
    req.session_boundary_id = client_boundary;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'stream' must be a boolean", {}, "stream");
        }
        req.stream = body["stream"].get<bool>();
    }

    if (out_include_usage) {
        *out_include_usage = false;
        if (body.contains("stream_options") && !body["stream_options"].is_null()) {
            if (!body["stream_options"].is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "'stream_options' must be an object", {}, "stream_options");
            }
            const auto& so = body["stream_options"];
            if (so.contains("include_usage") && !so["include_usage"].is_null()) {
                if (!so["include_usage"].is_boolean()) {
                    return Error::make(ErrorCode::InvalidArgument, "'stream_options.include_usage' must be a boolean", {}, "stream_options");
                }
                *out_include_usage = so["include_usage"].get<bool>();
            }
        }
    }

    if (body.contains("temperature") && !body["temperature"].is_null()) {
        if (!body["temperature"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'temperature' must be a number", {}, "temperature");
        }
        req.sampling.temperature = body["temperature"].get<float>();
    }
    if (body.contains("top_p") && !body["top_p"].is_null()) {
        if (!body["top_p"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'top_p' must be a number", {}, "top_p");
        }
        req.sampling.top_p = body["top_p"].get<float>();
    }
    if (body.contains("top_k") && !body["top_k"].is_null()) {
        if (!body["top_k"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'top_k' must be an integer", {}, "top_k");
        }
        req.sampling.top_k = body["top_k"].get<int32_t>();
    }
    if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
        if (!body["max_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'max_tokens' must be an integer", {}, "max_tokens");
        }
        req.sampling.max_tokens = body["max_tokens"].get<int32_t>();
    }
    if (body.contains("seed") && !body["seed"].is_null()) {
        if (!body["seed"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'seed' must be an integer", {}, "seed");
        }
        const int64_t s = body["seed"].get<int64_t>();
        if (s < 0) {
            return Error::make(ErrorCode::InvalidArgument, "'seed' must be non-negative", {}, "seed");
        }
        req.sampling.seed = static_cast<uint32_t>(s);
    }
    if (body.contains("frequency_penalty") && !body["frequency_penalty"].is_null()) {
        if (!body["frequency_penalty"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'frequency_penalty' must be a number", {}, "frequency_penalty");
        }
        req.sampling.frequency_penalty = body["frequency_penalty"].get<float>();
    }
    if (body.contains("presence_penalty") && !body["presence_penalty"].is_null()) {
        if (!body["presence_penalty"].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, "'presence_penalty' must be a number", {}, "presence_penalty");
        }
        req.sampling.presence_penalty = body["presence_penalty"].get<float>();
    }
    if (body.contains("stop") && !body["stop"].is_null()) {
        if (body["stop"].is_string()) {
            req.sampling.stop_sequences.push_back(body["stop"].get<std::string>());
        } else if (body["stop"].is_array()) {
            for (const auto& s : body["stop"]) {
                if (!s.is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "'stop' array entries must be strings", {}, "stop");
                }
                req.sampling.stop_sequences.push_back(s.get<std::string>());
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "'stop' must be a string or array of strings", {}, "stop");
        }
    }

    auto spv = validate_sampling_params(req.sampling);
    if (!spv.ok()) return spv.error();
    return req;
}

nlohmann::json format_legacy_completion_response(const GenerationResult& res, int64_t created_ts) {
    return {
        {"id", res.request_id},
        {"object", "text_completion"},
        {"created", created_ts},
        {"model", res.model},
        {"choices", nlohmann::json::array({{
            {"text", res.text},
            {"index", 0},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason_openai(res.finish_reason)}
        }})},
        {"usage", {
            {"prompt_tokens", res.usage.prompt_tokens},
            {"completion_tokens", res.usage.completion_tokens},
            {"total_tokens", res.usage.total_tokens}
        }}
    };
}

nlohmann::json format_legacy_completion_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    const std::string& text_delta,
    const std::optional<std::string>& finish_reason,
    const std::optional<TokenUsage>& usage) {

    nlohmann::json chunk = {
        {"id", id},
        {"object", "text_completion"},
        {"created", created_ts},
        {"model", model},
        {"choices", nlohmann::json::array({{
            {"text", text_delta},
            {"index", 0},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason.has_value() ? nlohmann::json(*finish_reason) : nlohmann::json(nullptr)}
        }})}
    };
    if (usage.has_value()) {
        chunk["usage"] = {
            {"prompt_tokens", usage->prompt_tokens},
            {"completion_tokens", usage->completion_tokens},
            {"total_tokens", usage->total_tokens}
        };
    }
    return chunk;
}

Result<std::vector<std::string>> parse_embeddings_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    std::string& out_model) {

    if (!body.is_object()) return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    if (!body.contains("model") || !body["model"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required string field 'model'", {}, "model");
    }
    const std::string model = body["model"].get<std::string>();
    auto mchk = validate_requested_model(model, runtime);
    if (!mchk.ok()) return mchk.error();
    out_model = (model == "default") ? runtime.status().active_model_alias : model;

    if (!body.contains("input")) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required field 'input'", {}, "input");
    }
    std::vector<std::string> inputs;
    if (body["input"].is_string()) {
        inputs.push_back(body["input"].get<std::string>());
    } else if (body["input"].is_array()) {
        for (const auto& item : body["input"]) {
            if (!item.is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "Each embedding input must be a string", {}, "input");
            }
            inputs.push_back(item.get<std::string>());
        }
    } else {
        return Error::make(ErrorCode::InvalidArgument, "'input' must be a string or array of strings", {}, "input");
    }
    if (inputs.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "'input' must not be empty", {}, "input");
    }
    return inputs;
}

nlohmann::json format_embeddings_response(
    const std::string& model,
    const EmbeddingResult& res) {
    nlohmann::json data = nlohmann::json::array();
    for (size_t i = 0; i < res.embeddings.size(); ++i) {
        data.push_back({
            {"object", "embedding"},
            {"index", i},
            {"embedding", res.embeddings[i]}
        });
    }
    return {
        {"object", "list"},
        {"data", std::move(data)},
        {"model", model},
        {"usage", {
            {"prompt_tokens", res.usage.prompt_tokens},
            {"total_tokens", res.usage.total_tokens}
        }}
    };
}

} // namespace llminfer::api::openai
