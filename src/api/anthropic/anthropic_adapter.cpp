#include "anthropic_adapter.hpp"

#include <atomic>
#include <iomanip>
#include <sstream>

#include "llminfer/media.hpp"

namespace llminfer::api::anthropic {

namespace {

std::atomic<uint64_t> g_msg_seq{1};

std::string next_msg_id() {
    uint64_t n = g_msg_seq.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "msg_" << std::hex << std::setw(16) << std::setfill('0') << n;
    return oss.str();
}

Result<void> validate_model(const std::string& requested, const InferenceRuntime& runtime) {
    if (requested.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required field 'model'", {}, "model");
    }
    const bool is_registered = runtime.model_manager().find_registered(requested).has_value();
    const auto st = runtime.status();
    const bool matches_active =
        st.model_loaded && (requested == st.active_model_alias || requested == st.active_model_id || requested == "default");

    if ((requested.find('/') != std::string::npos || requested.find('\\') != std::string::npos ||
         requested.find("..") != std::string::npos) &&
        !is_registered && !matches_active) {
        return Error::make(ErrorCode::Forbidden, "Arbitrary filesystem paths are not allowed in 'model'", {}, "model");
    }
    if (is_registered || matches_active) {
        return Result<void>::success();
    }
    if (!st.model_loaded && runtime.model_manager().list_registered().empty()) {
        return Error::make(ErrorCode::ModelNotFound, "No model is currently loaded on the server");
    }
    return Error::make(ErrorCode::ModelNotFound,
                       "Requested model '" + requested + "' is not loaded or registered",
                       {}, "model");
}

} // namespace

nlohmann::json format_error(const Error& err) {
    return {
        {"type", "error"},
        {"error", {
            {"type", err.anthropic_type()},
            {"message", err.format()}
        }}
    };
}

Result<GenerationRequest> parse_messages_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool require_max_tokens) {

    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }

    if (!body.contains("model") || !body["model"].is_string()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required string field 'model'", {}, "model");
    }
    const std::string model = body["model"].get<std::string>();
    auto mchk = validate_model(model, runtime);
    if (!mchk.ok()) return mchk.error();

    if (require_max_tokens) {
        if (!body.contains("max_tokens") || !body["max_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Missing required integer field 'max_tokens'", {}, "max_tokens");
        }
    }

    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return Error::make(ErrorCode::InvalidArgument, "'messages' must be a non-empty array", {}, "messages");
    }

    GenerationRequest req;
    req.request_id = next_msg_id();
    req.model = (model == "default") ? runtime.status().active_model_alias : model;
    req.session_boundary_id = client_boundary;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument, "'stream' must be a boolean", {}, "stream");
        }
        req.stream = body["stream"].get<bool>();
    }

    if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
        if (!body["max_tokens"].is_number_integer()) {
            return Error::make(ErrorCode::InvalidArgument, "'max_tokens' must be an integer", {}, "max_tokens");
        }
        req.sampling.max_tokens = body["max_tokens"].get<int32_t>();
    }

    // Top-level Anthropic system prompt (string or array of text blocks)
    if (body.contains("system") && !body["system"].is_null()) {
        std::string sys_text;
        if (body["system"].is_string()) {
            sys_text = body["system"].get<std::string>();
        } else if (body["system"].is_array()) {
            for (const auto& blk : body["system"]) {
                if (!blk.is_object()) {
                    return Error::make(ErrorCode::InvalidArgument, "Each 'system' block must be an object", {}, "system");
                }
                if (!blk.contains("type") || !blk["type"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Each 'system' block must have string 'type'", {}, "system");
                }
                const std::string btype = blk["type"].get<std::string>();
                if (btype != "text") {
                    return Error::make(ErrorCode::UnsupportedFeature,
                                       "Unsupported system content block type '" + btype + "'", {}, "system");
                }
                if (blk.contains("text") && !blk["text"].is_null()) {
                    if (!blk["text"].is_string()) {
                        return Error::make(ErrorCode::InvalidArgument, "System block 'text' must be a string", {}, "system");
                    }
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += blk["text"].get<std::string>();
                }
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "'system' must be a string or array of text blocks", {}, "system");
        }
        if (!sys_text.empty()) {
            req.messages.push_back(Message{Role::System, std::move(sys_text), {}, {}, {}, {}});
        }
    }

    // Parse Anthropic messages & content blocks
    for (const auto& jm : body["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "Each message must specify string 'role'", {}, "messages");
        }
        const std::string role_str = jm["role"].get<std::string>();
        Message m;
        if (role_str == "user") m.role = Role::User;
        else if (role_str == "assistant") m.role = Role::Assistant;
        else {
            return Error::make(ErrorCode::InvalidArgument,
                               "Anthropic messages role must be 'user' or 'assistant' (use top-level 'system' for system prompts)",
                               {}, "messages");
        }

        if (!jm.contains("content")) {
            return Error::make(ErrorCode::InvalidArgument, "Message missing 'content'", {}, "messages");
        }
        const auto& c = jm["content"];
        if (c.is_string()) {
            m.content = c.get<std::string>();
        } else if (c.is_array()) {
            for (const auto& blk : c) {
                if (!blk.is_object()) {
                    return Error::make(ErrorCode::InvalidArgument, "Each message content block must be an object", {}, "messages");
                }
                if (!blk.contains("type") || !blk["type"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Content block missing string 'type'", {}, "messages");
                }
                const std::string btype = blk["type"].get<std::string>();
                if (btype == "text") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::Text;
                    if (blk.contains("text") && !blk["text"].is_null()) {
                        if (!blk["text"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "Text content block 'text' must be a string", {}, "messages");
                        }
                        cb.text = blk["text"].get<std::string>();
                    }
                    m.blocks.push_back(std::move(cb));
                } else if (btype == "image") {
                    if (!blk.contains("source") || !blk["source"].is_object()) {
                        return Error::make(ErrorCode::InvalidArgument, "Anthropic image block requires 'source' object", {}, "messages");
                    }
                    const auto& src = blk["source"];
                    const std::string stype = src.value("type", "");
                    if (stype == "base64") {
                        if (!src.contains("data") || !src["data"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "Anthropic base64 image source requires string 'data'", {}, "messages");
                        }
                        const std::string mtype = src.value("media_type", "");
                        auto img_res = parse_image_base64(src["data"].get<std::string>(), mtype);
                        if (!img_res.ok()) return img_res.error();
                        ContentBlock cb;
                        cb.type = ContentBlockType::Image;
                        cb.image = std::move(img_res.value());
                        m.blocks.push_back(std::move(cb));
                    } else if (stype == "url") {
                        return Error::make(ErrorCode::Forbidden,
                                           "Remote image URL fetching is disabled by default; supply source.type = \"base64\"",
                                           {}, "messages");
                    } else {
                        return Error::make(ErrorCode::UnsupportedFeature,
                                           "Unsupported Anthropic image source type '" + stype + "'", {}, "messages");
                    }
                } else if (btype == "thinking") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::Thinking;
                    if (blk.contains("thinking") && !blk["thinking"].is_null()) {
                        if (!blk["thinking"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "Thinking block 'thinking' must be a string", {}, "messages");
                        }
                        cb.text = blk["thinking"].get<std::string>();
                    }
                    m.blocks.push_back(std::move(cb));
                } else if (btype == "tool_use") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::ToolUse;
                    if (blk.contains("id") && !blk["id"].is_null()) {
                        if (!blk["id"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "tool_use block 'id' must be a string", {}, "messages");
                        }
                        cb.tool_call_id = blk["id"].get<std::string>();
                    }
                    if (blk.contains("name") && !blk["name"].is_null()) {
                        if (!blk["name"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "tool_use block 'name' must be a string", {}, "messages");
                        }
                        cb.tool_name = blk["name"].get<std::string>();
                    }
                    if (blk.contains("input") && !blk["input"].is_null()) {
                        if (blk["input"].is_object()) {
                            cb.tool_input_json = blk["input"].dump();
                        } else if (blk["input"].is_string()) {
                            cb.tool_input_json = blk["input"].get<std::string>();
                        } else {
                            return Error::make(ErrorCode::InvalidArgument, "tool_use block 'input' must be a JSON object", {}, "messages");
                        }
                    } else {
                        cb.tool_input_json = "{}";
                    }
                    m.blocks.push_back(std::move(cb));
                } else if (btype == "tool_result") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::ToolResult;
                    if (blk.contains("tool_use_id") && !blk["tool_use_id"].is_null()) {
                        if (!blk["tool_use_id"].is_string()) {
                            return Error::make(ErrorCode::InvalidArgument, "tool_result block 'tool_use_id' must be a string", {}, "messages");
                        }
                        cb.tool_call_id = blk["tool_use_id"].get<std::string>();
                    }
                    if (blk.contains("is_error") && !blk["is_error"].is_null()) {
                        if (!blk["is_error"].is_boolean()) {
                            return Error::make(ErrorCode::InvalidArgument, "tool_result block 'is_error' must be a boolean", {}, "messages");
                        }
                        cb.is_error = blk["is_error"].get<bool>();
                    }
                    if (blk.contains("content") && !blk["content"].is_null()) {
                        if (blk["content"].is_string()) {
                            cb.text = blk["content"].get<std::string>();
                        } else if (blk["content"].is_array()) {
                            for (const auto& sub : blk["content"]) {
                                if (!sub.is_object() || !sub.contains("type") || !sub["type"].is_string()) {
                                    return Error::make(ErrorCode::InvalidArgument, "tool_result content part must be an object with string 'type'", {}, "messages");
                                }
                                const std::string stype = sub["type"].get<std::string>();
                                if (stype == "text") {
                                    if (sub.contains("text") && !sub["text"].is_null()) {
                                        if (!sub["text"].is_string()) {
                                            return Error::make(ErrorCode::InvalidArgument, "tool_result text part 'text' must be a string", {}, "messages");
                                        }
                                        cb.text += sub["text"].get<std::string>();
                                    }
                                } else {
                                    return Error::make(ErrorCode::UnsupportedFeature,
                                                       "Unsupported tool_result content part type '" + stype + "'", {}, "messages");
                                }
                            }
                        } else {
                            return Error::make(ErrorCode::InvalidArgument, "tool_result 'content' must be a string or array of text blocks", {}, "messages");
                        }
                    }
                    m.blocks.push_back(std::move(cb));
                } else {
                    return Error::make(ErrorCode::UnsupportedFeature,
                                       "Unsupported Anthropic content block type '" + btype + "'",
                                       {}, "messages");
                }
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "Message 'content' must be string or block array", {}, "messages");
        }
        req.messages.push_back(std::move(m));
    }

    // Tools
    if (body.contains("tools") && !body["tools"].is_null()) {
        if (!body["tools"].is_array()) {
            return Error::make(ErrorCode::InvalidArgument, "'tools' must be an array", {}, "tools");
        }
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) {
                return Error::make(ErrorCode::InvalidArgument, "Each tool entry must be an object", {}, "tools");
            }
            // Reject built-in hosted Anthropic tools (computer_use, bash, text_editor, web_search)
            if (t.contains("type") && !t["type"].is_null()) {
                if (!t["type"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Tool 'type' must be a string", {}, "tools");
                }
                if (t["type"].get<std::string>() != "custom") {
                    return Error::make(ErrorCode::UnsupportedFeature,
                                       "Hosted/built-in tool type '" + t["type"].get<std::string>() + "' is not supported",
                                       {}, "tools");
                }
            }
            if (!t.contains("name") || !t["name"].is_string() || t["name"].get<std::string>().empty()) {
                return Error::make(ErrorCode::InvalidArgument, "Anthropic tool missing non-empty string 'name'", {}, "tools");
            }
            ToolDefinition td;
            td.name = t["name"].get<std::string>();
            if (t.contains("description") && !t["description"].is_null()) {
                if (!t["description"].is_string()) {
                    return Error::make(ErrorCode::InvalidArgument, "Tool 'description' must be a string", {}, "tools");
                }
                td.description = t["description"].get<std::string>();
            }
            td.parameters_json = t.contains("input_schema") && t["input_schema"].is_object()
                                     ? t["input_schema"].dump()
                                     : "{}";
            req.tools.push_back(std::move(td));
        }
    }

    // Tool choice
    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        if (!body["tool_choice"].is_object()) {
            return Error::make(ErrorCode::InvalidArgument, "'tool_choice' must be an object", {}, "tool_choice");
        }
        const auto& tc = body["tool_choice"];
        std::string tct = "auto";
        if (tc.contains("type") && !tc["type"].is_null()) {
            if (!tc["type"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "tool_choice.type must be a string", {}, "tool_choice");
            }
            tct = tc["type"].get<std::string>();
        }
        if (tct == "auto") req.tool_choice.mode = ToolChoiceMode::Auto;
        else if (tct == "any") req.tool_choice.mode = ToolChoiceMode::Required;
        else if (tct == "none") req.tool_choice.mode = ToolChoiceMode::None;
        else if (tct == "tool") {
            if (!tc.contains("name") || !tc["name"].is_string() || tc["name"].get<std::string>().empty()) {
                return Error::make(ErrorCode::InvalidArgument, "tool_choice with type 'tool' requires non-empty string 'name'", {}, "tool_choice");
            }
            req.tool_choice.mode = ToolChoiceMode::Specific;
            req.tool_choice.specific_name = tc["name"].get<std::string>();
            bool declared = false;
            for (const auto& td : req.tools) {
                if (td.name == req.tool_choice.specific_name) {
                    declared = true;
                    break;
                }
            }
            if (!declared) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "tool_choice specifies undeclared tool '" + req.tool_choice.specific_name + "'",
                                   {}, "tool_choice");
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "Unsupported tool_choice.type '" + tct + "'", {}, "tool_choice");
        }
    }

    // Thinking toggle (never fabricate signatures; only expose actual model-generated reasoning)
    if (body.contains("thinking") && !body["thinking"].is_null()) {
        if (!body["thinking"].is_object()) {
            return Error::make(ErrorCode::InvalidArgument, "'thinking' must be an object", {}, "thinking");
        }
        const auto& th = body["thinking"];
        if (!th.contains("type") || !th["type"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "'thinking.type' must be a string ('enabled' or 'disabled')", {}, "thinking");
        }
        const std::string tt = th["type"].get<std::string>();
        if (tt == "enabled") {
            if (th.contains("budget_tokens") && !th["budget_tokens"].is_null()) {
                if (!th["budget_tokens"].is_number_integer() || th["budget_tokens"].get<int64_t>() < 1) {
                    return Error::make(ErrorCode::InvalidArgument, "'thinking.budget_tokens' must be a positive integer", {}, "thinking");
                }
            }
            req.expose_reasoning = true;
        } else if (tt == "disabled") {
            req.expose_reasoning = false;
        } else {
            return Error::make(ErrorCode::InvalidArgument,
                               "Unsupported thinking.type '" + tt + "' (expected 'enabled' or 'disabled')",
                               {}, "thinking");
        }
    }

    // Sampling parameters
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
    if (body.contains("stop_sequences") && !body["stop_sequences"].is_null()) {
        if (!body["stop_sequences"].is_array()) {
            return Error::make(ErrorCode::InvalidArgument, "'stop_sequences' must be an array of strings", {}, "stop_sequences");
        }
        for (const auto& s : body["stop_sequences"]) {
            if (!s.is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "'stop_sequences' entries must be strings", {}, "stop_sequences");
            }
            req.sampling.stop_sequences.push_back(s.get<std::string>());
        }
    }

    auto spv = validate_sampling_params(req.sampling);
    if (!spv.ok()) return spv.error();
    return req;
}

nlohmann::json format_messages_response(const GenerationResult& res) {
    nlohmann::json content = nlohmann::json::array();

    if (!res.reasoning.empty()) {
        // Expose only genuine model-generated reasoning; never fabricate cryptographic signatures
        content.push_back({
            {"type", "thinking"},
            {"thinking", res.reasoning}
        });
    }

    if (!res.text.empty() || res.tool_calls.empty()) {
        content.push_back({
            {"type", "text"},
            {"text", res.text}
        });
    }

    for (const auto& tc : res.tool_calls) {
        if (tc.status != ToolCallStatus::Valid) continue;
        nlohmann::json input_obj = nlohmann::json::object();
        try {
            input_obj = nlohmann::json::parse(tc.arguments_json);
        } catch (...) {}
        content.push_back({
            {"type", "tool_use"},
            {"id", tc.id},
            {"name", tc.name},
            {"input", std::move(input_obj)}
        });
    }

    std::string stop_reason = finish_reason_anthropic(res.finish_reason);
    if (!res.stop_sequence_matched.empty() && res.finish_reason == FinishReason::Stop) {
        stop_reason = "stop_sequence";
    }

    return {
        {"id", res.request_id},
        {"type", "message"},
        {"role", "assistant"},
        {"model", res.model},
        {"content", std::move(content)},
        {"stop_reason", stop_reason},
        {"stop_sequence", res.stop_sequence_matched.empty()
                              ? nlohmann::json(nullptr)
                              : nlohmann::json(res.stop_sequence_matched)},
        {"usage", {
            {"input_tokens", res.usage.prompt_tokens},
            {"output_tokens", res.usage.completion_tokens}
        }}
    };
}

std::string format_sse_event(const std::string& event_name, const nlohmann::json& payload) {
    return "event: " + event_name + "\ndata: " + payload.dump() + "\n\n";
}

} // namespace llminfer::api::anthropic
