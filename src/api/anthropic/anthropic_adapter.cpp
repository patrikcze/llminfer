#include "anthropic_adapter.hpp"

#include <atomic>
#include <iomanip>
#include <sstream>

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
    auto st = runtime.status();
    if (!st.model_loaded) {
        return Error::make(ErrorCode::ModelNotFound, "No model is currently loaded on the server");
    }
    if ((requested.find('/') != std::string::npos || requested.find('\\') != std::string::npos ||
         requested.find("..") != std::string::npos) &&
        requested != st.active_model_alias && requested != st.active_model_id) {
        return Error::make(ErrorCode::Forbidden, "Arbitrary filesystem paths are not allowed in 'model'", {}, "model");
    }
    if (requested != st.active_model_alias && requested != st.active_model_id && requested != "default") {
        return Error::make(ErrorCode::ModelNotFound,
                           "Requested model '" + requested + "' is not loaded (active: '" + st.active_model_alias + "')",
                           {}, "model");
    }
    return Result<void>::success();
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

    const std::string model = body.value("model", "");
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
    req.model = runtime.status().active_model_alias;
    req.session_boundary_id = client_boundary;
    req.stream = body.value("stream", false);

    if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        req.sampling.max_tokens = body["max_tokens"].get<int32_t>();
    }

    // Top-level Anthropic system prompt (string or array of text blocks)
    if (body.contains("system") && !body["system"].is_null()) {
        std::string sys_text;
        if (body["system"].is_string()) {
            sys_text = body["system"].get<std::string>();
        } else if (body["system"].is_array()) {
            for (const auto& blk : body["system"]) {
                if (blk.is_object() && blk.value("type", "") == "text") {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += blk.value("text", "");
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
                if (!blk.is_object()) continue;
                const std::string btype = blk.value("type", "");
                if (btype == "text") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::Text;
                    cb.text = blk.value("text", "");
                    m.blocks.push_back(std::move(cb));
                } else if (btype == "tool_use") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::ToolUse;
                    cb.tool_call_id = blk.value("id", "");
                    cb.tool_name = blk.value("name", "");
                    cb.tool_input_json = blk.contains("input") ? blk["input"].dump() : "{}";
                    m.blocks.push_back(std::move(cb));
                } else if (btype == "tool_result") {
                    ContentBlock cb;
                    cb.type = ContentBlockType::ToolResult;
                    cb.tool_call_id = blk.value("tool_use_id", "");
                    cb.is_error = blk.value("is_error", false);
                    if (blk.contains("content")) {
                        if (blk["content"].is_string()) {
                            cb.text = blk["content"].get<std::string>();
                        } else if (blk["content"].is_array()) {
                            for (const auto& sub : blk["content"]) {
                                if (sub.is_object() && sub.value("type", "") == "text") {
                                    cb.text += sub.value("text", "");
                                }
                            }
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
            if (!t.is_object()) continue;
            // Reject built-in hosted Anthropic tools (computer_use, bash, text_editor, web_search)
            if (t.contains("type") && t["type"].is_string() && t["type"].get<std::string>() != "custom") {
                return Error::make(ErrorCode::UnsupportedFeature,
                                   "Hosted/built-in tool type '" + t["type"].get<std::string>() + "' is not supported",
                                   {}, "tools");
            }
            if (!t.contains("name") || !t["name"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "Anthropic tool missing 'name'", {}, "tools");
            }
            ToolDefinition td;
            td.name = t["name"].get<std::string>();
            td.description = t.value("description", "");
            td.parameters_json = t.contains("input_schema") && t["input_schema"].is_object()
                                     ? t["input_schema"].dump()
                                     : "{}";
            req.tools.push_back(std::move(td));
        }
    }

    // Tool choice
    if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
        const std::string tct = body["tool_choice"].value("type", "auto");
        if (tct == "auto") req.tool_choice.mode = ToolChoiceMode::Auto;
        else if (tct == "any") req.tool_choice.mode = ToolChoiceMode::Required;
        else if (tct == "none") req.tool_choice.mode = ToolChoiceMode::None;
        else if (tct == "tool") {
            req.tool_choice.mode = ToolChoiceMode::Specific;
            req.tool_choice.specific_name = body["tool_choice"].value("name", "");
        } else {
            return Error::make(ErrorCode::InvalidArgument, "Unsupported tool_choice.type '" + tct + "'", {}, "tool_choice");
        }
    }

    // Thinking toggle (never fabricate signatures; only expose actual model-generated reasoning)
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string tt = body["thinking"].value("type", "disabled");
        if (tt == "enabled") {
            req.expose_reasoning = true;
        }
    }

    // Sampling parameters
    if (body.contains("temperature") && body["temperature"].is_number()) {
        req.sampling.temperature = body["temperature"].get<float>();
    }
    if (body.contains("top_p") && body["top_p"].is_number()) {
        req.sampling.top_p = body["top_p"].get<float>();
    }
    if (body.contains("top_k") && body["top_k"].is_number_integer()) {
        req.sampling.top_k = body["top_k"].get<int32_t>();
    }
    if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
        for (const auto& s : body["stop_sequences"]) {
            if (s.is_string()) req.sampling.stop_sequences.push_back(s.get<std::string>());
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
