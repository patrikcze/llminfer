#include "llminfer/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

#include <nlohmann/json.hpp>

namespace llminfer {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string render_tools_instruction(
    const std::vector<ToolDefinition>& tools,
    const ToolChoice& choice) {
    if (tools.empty() || choice.mode == ToolChoiceMode::None) return {};

    nlohmann::json tool_arr = nlohmann::json::array();
    for (const auto& t : tools) {
        nlohmann::json params = nlohmann::json::object();
        if (!t.parameters_json.empty()) {
            try {
                params = nlohmann::json::parse(t.parameters_json);
            } catch (...) {
                params = nlohmann::json::object();
            }
        }
        tool_arr.push_back({
            {"type", "function"},
            {"function", {
                {"name", t.name},
                {"description", t.description},
                {"parameters", params}
            }}
        });
    }

    std::ostringstream oss;
    oss << "\n# Tools\n\n"
        << "You may call one or more functions to assist with the user query.\n"
        << "Available tools (JSON Schema):\n"
        << "<tools>\n" << tool_arr.dump() << "\n</tools>\n\n"
        << "For each function call, return a JSON object with function name and arguments within "
        << "<tool_call></tool_call> XML tags:\n"
        << "<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": {<args-json-object>}}\n</tool_call>\n";

    if (choice.mode == ToolChoiceMode::Required) {
        oss << "You MUST invoke at least one of the available tools in your response.\n";
    } else if (choice.mode == ToolChoiceMode::Specific && !choice.specific_name.empty()) {
        oss << "You MUST invoke the tool named \"" << choice.specific_name << "\" in your response.\n";
    }
    return oss.str();
}

std::string format_message_body(const Message& m) {
    std::ostringstream oss;
    bool has_output = false;
    bool need_newline_before_text = false;
    if (!m.content.empty()) {
        oss << m.content;
        has_output = true;
        need_newline_before_text = true;
    }
    for (const auto& b : m.blocks) {
        if (b.type == ContentBlockType::Thinking) {
            // Never re-inject historical thinking blocks into prompt text;
            // skip cleanly without dropping adjacent blocks.
            continue;
        } else if (b.type == ContentBlockType::Text) {
            if (!b.text.empty()) {
                if (need_newline_before_text) oss << "\n";
                oss << b.text;
                has_output = true;
                need_newline_before_text = false;
            }
        } else if (b.type == ContentBlockType::Image) {
            if (need_newline_before_text) oss << "\n";
            oss << "<__media__>";
            has_output = true;
            need_newline_before_text = false;
        } else if (b.type == ContentBlockType::ToolUse) {
            if (has_output) oss << "\n";
            oss << "<tool_call>\n{\"name\": " << nlohmann::json(b.tool_name).dump()
                << ", \"arguments\": " << (b.tool_input_json.empty() ? "{}" : b.tool_input_json)
                << "}\n</tool_call>\n";
            has_output = true;
            need_newline_before_text = true;
        } else if (b.type == ContentBlockType::ToolResult) {
            if (has_output) oss << "\n";
            oss << "<tool_response";
            if (b.is_error) oss << " error=\"true\"";
            if (!b.tool_call_id.empty()) {
                oss << " tool_call_id=" << nlohmann::json(b.tool_call_id).dump();
            }
            oss << ">\n";
            if (b.is_error && b.text.rfind("Error:", 0) != 0 && b.text.rfind("error:", 0) != 0) {
                oss << "Error: ";
            }
            oss << b.text << "\n</tool_response>";
            has_output = true;
            need_newline_before_text = true;
        }
    }
    for (const auto& tc : m.tool_calls) {
        if (has_output) oss << "\n";
        oss << "<tool_call>\n{\"name\": " << nlohmann::json(tc.name).dump()
            << ", \"arguments\": " << (tc.arguments_json.empty() ? "{}" : tc.arguments_json)
            << "}\n</tool_call>\n";
        has_output = true;
    }
    return oss.str();
}

std::vector<Message> prepare_messages_with_tools(
    const std::vector<Message>& messages,
    const std::vector<ToolDefinition>& tools,
    const ToolChoice& choice) {
    std::vector<Message> out = messages;
    // Materialize structured content blocks / tool_calls into m.content so native backend
    // chat formatters (llama_chat_apply_template & MLX tokenizer.applyChatTemplate)
    // never receive empty strings for Anthropic-style block-array messages.
    // Clear materialized tool_calls/blocks on the local copy so render_*() never duplicates them.
    for (auto& m : out) {
        if (!m.tool_calls.empty() || !m.blocks.empty()) {
            m.content = format_message_body(m);
            m.tool_calls.clear();
            m.blocks.clear();
        }
    }
    const std::string tool_instr = render_tools_instruction(tools, choice);
    if (!tool_instr.empty()) {
        if (!out.empty() && (out.front().role == Role::System || out.front().role == Role::Developer)) {
            out.front().content += "\n" + tool_instr;
        } else {
            Message sys;
            sys.role = Role::System;
            sys.content = "You are a helpful assistant." + tool_instr;
            out.insert(out.begin(), std::move(sys));
        }
    }
    return out;
}

RenderedPrompt render_chatml(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    for (const auto& m : msgs) {
        std::string r = role_name(m.role);
        if (m.role == Role::Developer) r = "system";
        oss << "<|im_start|>" << r << "\n" << format_message_body(m) << "<|im_end|>\n";
    }
    if (add_gen) oss << "<|im_start|>assistant\n";
    return {oss.str(), "chatml", {"<|im_end|>", "<|endoftext|>"}, false, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_llama3(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    oss << "<|begin_of_text|>";
    for (const auto& m : msgs) {
        std::string r = role_name(m.role);
        if (m.role == Role::Developer) r = "system";
        if (m.role == Role::Tool) r = "ipython";
        oss << "<|start_header_id|>" << r << "<|end_header_id|>\n\n"
            << format_message_body(m) << "<|eot_id|>";
    }
    if (add_gen) oss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return {oss.str(), "llama3", {"<|eot_id|>", "<|end_of_text|>"}, false, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_gemma(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    std::string pending_sys;
    for (const auto& m : msgs) {
        if (m.role == Role::System || m.role == Role::Developer) {
            if (!pending_sys.empty()) pending_sys += "\n";
            pending_sys += format_message_body(m);
            continue;
        }
        std::string r = (m.role == Role::Assistant) ? "model" : "user";
        std::string body = format_message_body(m);
        if (!pending_sys.empty() && r == "user") {
            body = pending_sys + "\n\n" + body;
            pending_sys.clear();
        }
        oss << "<start_of_turn>" << r << "\n" << body << "<end_of_turn>\n";
    }
    if (!pending_sys.empty()) {
        oss << "<start_of_turn>user\n" << pending_sys << "<end_of_turn>\n";
    }
    if (add_gen) oss << "<start_of_turn>model\n";
    return {oss.str(), "gemma", {"<end_of_turn>", "<eos>"}, true, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_mistral(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    std::string sys_prefix;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == Role::System || m.role == Role::Developer) {
            if (!sys_prefix.empty()) sys_prefix += "\n";
            sys_prefix += format_message_body(m);
        } else if (m.role == Role::User || m.role == Role::Tool) {
            oss << "[INST] ";
            if (!sys_prefix.empty()) {
                oss << sys_prefix << "\n\n";
                sys_prefix.clear();
            }
            oss << format_message_body(m);
            const bool is_last = (i + 1 == msgs.size());
            if (!is_last || add_gen) {
                oss << " [/INST]";
            }
        } else if (m.role == Role::Assistant) {
            if (!sys_prefix.empty()) {
                oss << "[INST] " << sys_prefix << " [/INST]";
                sys_prefix.clear();
            }
            oss << " " << format_message_body(m) << "</s>";
        }
    }
    if (!sys_prefix.empty()) {
        oss << "[INST] " << sys_prefix << (add_gen ? " [/INST]" : "");
    }
    return {oss.str(), "mistral", {"</s>"}, true, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_deepseek(const std::vector<Message>& msgs, bool add_gen) {
    static constexpr const char* kUserTag = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
    static constexpr const char* kAsstTag = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
    static constexpr const char* kEosTag = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
    std::ostringstream oss;
    std::string sys_prefix;
    for (const auto& m : msgs) {
        if (m.role == Role::System || m.role == Role::Developer) {
            if (!sys_prefix.empty()) sys_prefix += "\n";
            sys_prefix += format_message_body(m);
        } else if (m.role == Role::User || m.role == Role::Tool) {
            if (!sys_prefix.empty()) {
                oss << sys_prefix << "\n";
                sys_prefix.clear();
            }
            oss << kUserTag << format_message_body(m);
        } else if (m.role == Role::Assistant) {
            if (!sys_prefix.empty()) {
                oss << sys_prefix << "\n";
                sys_prefix.clear();
            }
            oss << kAsstTag << format_message_body(m) << kEosTag;
        }
    }
    if (!sys_prefix.empty()) {
        oss << sys_prefix;
    }
    if (add_gen) {
        oss << kAsstTag;
    }
    return {oss.str(), "deepseek", {kEosTag, "<|end_of_sentence|>"}, true, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_gpt_oss(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    for (const auto& m : msgs) {
        std::string r = role_name(m.role);
        oss << "<|start|>" << r << "<|message|>" << format_message_body(m) << "<|end|>";
    }
    if (add_gen) oss << "<|start|>assistant<|channel|>final<|message|>";
    return {oss.str(), "gpt-oss", {"<|return|>", "<|end|>"}, false, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

RenderedPrompt render_plain(const std::vector<Message>& msgs, bool add_gen) {
    std::ostringstream oss;
    for (const auto& m : msgs) {
        if (m.role == Role::System || m.role == Role::Developer) {
            oss << "System: " << format_message_body(m) << "\n";
        } else if (m.role == Role::User) {
            oss << "User: " << format_message_body(m) << "\n";
        } else if (m.role == Role::Assistant) {
            oss << "Assistant: " << format_message_body(m) << "\n";
        } else if (m.role == Role::Tool) {
            oss << "Tool: " << format_message_body(m) << "\n";
        }
    }
    if (add_gen) oss << "Assistant: ";
    return {oss.str(), "plain", {"\nUser:", "\nSystem:"}, true, TemplateSelectionPolicy::VerifiedArchitectureTemplate, ""};
}

} // namespace

std::vector<std::string> ChatTemplateEngine::supported_template_names() {
    return {"chatml", "qwen", "llama3", "gemma", "mistral", "gpt-oss", "deepseek", "plain"};
}

std::string ChatTemplateEngine::detect_template_family(const ModelMetadata& meta) {
    const std::string& tmpl = meta.chat_template;
    const std::string arch = to_lower(meta.architecture);
    const std::string name = to_lower(meta.id);

    if (!tmpl.empty()) {
        if (tmpl.find("<|im_start|>") != std::string::npos) return "chatml";
        if (tmpl.find("<|start_header_id|>") != std::string::npos ||
            tmpl.find("<|header_start|>") != std::string::npos) return "llama3";
        if (tmpl.find("<start_of_turn>") != std::string::npos) return "gemma";
        if (tmpl.find("[INST]") != std::string::npos) return "mistral";
        if (tmpl.find("<|channel|>") != std::string::npos) return "gpt-oss";
        if (tmpl.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string::npos ||
            tmpl.find("<|User|>") != std::string::npos) return "deepseek";
    }

    if (arch.find("qwen") != std::string::npos || name.find("qwen") != std::string::npos) return "chatml";
    if (arch.find("gemma") != std::string::npos || name.find("gemma") != std::string::npos) return "gemma";
    if (arch.find("mistral") != std::string::npos || name.find("mistral") != std::string::npos ||
        arch.find("ministral") != std::string::npos || name.find("ministral") != std::string::npos) return "mistral";
    if (arch.find("gpt-oss") != std::string::npos || arch.find("gptoss") != std::string::npos ||
        name.find("gpt-oss") != std::string::npos || name.find("gptoss") != std::string::npos) return "gpt-oss";
    if (arch.find("llama") != std::string::npos ||
        name.find("llama3") != std::string::npos || name.find("llama-3") != std::string::npos ||
        name.find("llama4") != std::string::npos || name.find("llama-4") != std::string::npos) return "llama3";
    if (arch.find("deepseek") != std::string::npos || name.find("deepseek") != std::string::npos) return "deepseek";
    if (arch.find("phi") != std::string::npos || name.find("phi") != std::string::npos) return "chatml";
    if (arch == "gpt2" || arch == "gptneox" || arch == "bloom") return "plain";
    return "";
}

Result<RenderedPrompt> ChatTemplateEngine::render(
    const ModelMetadata& meta,
    const std::vector<Message>& messages,
    const std::vector<ToolDefinition>& tools,
    const ToolChoice& tool_choice,
    const std::string& template_override,
    bool add_generation_prompt,
    const std::function<Result<std::string>(const std::vector<Message>&, bool, const std::string&)>& backend_apply_fn) {

    const auto prepared = prepare_messages_with_tools(messages, tools, tool_choice);

    // 1. Explicit override (validated strictly; never silently ignored)
    if (!template_override.empty()) {
        const std::string ov = to_lower(template_override);
        auto tag_override = [&](RenderedPrompt rp) {
            rp.policy = TemplateSelectionPolicy::ExplicitOverride;
            rp.selection_reason = "explicit template override '" + template_override + "'";
            return rp;
        };
        if (ov == "chatml" || ov == "qwen" || ov == "qwen2" || ov == "qwen3" || ov == "qwen35" ||
            ov == "phi" || ov == "phi3" || ov == "phi4") {
            return tag_override(render_chatml(prepared, add_generation_prompt));
        }
        if (ov == "llama3" || ov == "llama4") return tag_override(render_llama3(prepared, add_generation_prompt));
        if (ov == "gemma" || ov == "gemma4") return tag_override(render_gemma(prepared, add_generation_prompt));
        if (ov == "mistral" || ov == "ministral") return tag_override(render_mistral(prepared, add_generation_prompt));
        if (ov == "gpt-oss" || ov == "gptoss") return tag_override(render_gpt_oss(prepared, add_generation_prompt));
        if (ov == "deepseek") return tag_override(render_deepseek(prepared, add_generation_prompt));
        if (ov == "plain" || ov == "raw") return tag_override(render_plain(prepared, add_generation_prompt));

        // Allow passing a raw Jinja template string directly if backend supports applying it
        if (template_override.find("{{") != std::string::npos && backend_apply_fn) {
            auto r = backend_apply_fn(prepared, add_generation_prompt, template_override);
            if (r.ok()) {
                return RenderedPrompt{
                    r.value(), "custom-template", {}, false,
                    TemplateSelectionPolicy::ExplicitOverride,
                    "explicit custom template string applied by backend"};
            }
            return r.error();
        }

        return Error::make(
            ErrorCode::InvalidArgument,
            "Unsupported chat template override '" + template_override + "'",
            "Supported built-in overrides: chatml, qwen, llama3, gemma, mistral, gpt-oss, plain",
            "chat_template");
    }

    // 2. Prefer model-embedded chat template via backend native formatter when available
    std::string native_failure_reason;
    if (meta.has_chat_template && backend_apply_fn) {
        auto r = backend_apply_fn(prepared, add_generation_prompt, "");
        if (r.ok() && !r.value().empty()) {
            const std::string fam = detect_template_family(meta);
            std::vector<std::string> stops;
            bool need_bos = false;
            if (fam == "chatml") {
                stops = {"<|im_end|>", "<|endoftext|>"};
            } else if (fam == "llama3") {
                stops = {"<|eot_id|>", "<|end_of_text|>"};
            } else if (fam == "gemma") {
                stops = {"<end_of_turn>", "<eos>"};
                need_bos = (r.value().rfind("<bos>", 0) != 0);
            } else if (fam == "mistral") {
                stops = {"</s>"};
                need_bos = (r.value().rfind("<s>", 0) != 0);
            } else if (fam == "gpt-oss") {
                stops = {"<|return|>", "<|end|>"};
            } else if (fam == "deepseek") {
                stops = {"<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", "<|end_of_sentence|>"};
            }
            return RenderedPrompt{
                r.value(),
                "model-embedded(" + (fam.empty() ? "native" : fam) + ")",
                stops,
                need_bos,
                TemplateSelectionPolicy::NativeModelTemplate,
                "native backend formatter succeeded on embedded model template"};
        }
        if (!r.ok()) {
            native_failure_reason = r.error().message;
        }
    }

    // 3. Verified architecture-specific formatter (never silently apply ChatML to unknown architectures)
    const std::string family = detect_template_family(meta);
    auto tag_arch = [&](RenderedPrompt rp) {
        rp.policy = TemplateSelectionPolicy::VerifiedArchitectureTemplate;
        if (!native_failure_reason.empty()) {
            rp.selection_reason = "native template formatter unavailable (" + native_failure_reason +
                                  "); selected verified architecture formatter '" + family + "'";
        } else {
            rp.selection_reason = "selected verified architecture formatter '" + family +
                                  "' for architecture '" + meta.architecture + "'";
        }
        return rp;
    };
    if (family == "chatml") return tag_arch(render_chatml(prepared, add_generation_prompt));
    if (family == "llama3") return tag_arch(render_llama3(prepared, add_generation_prompt));
    if (family == "gemma") return tag_arch(render_gemma(prepared, add_generation_prompt));
    if (family == "mistral") return tag_arch(render_mistral(prepared, add_generation_prompt));
    if (family == "gpt-oss") return tag_arch(render_gpt_oss(prepared, add_generation_prompt));
    if (family == "deepseek") return tag_arch(render_deepseek(prepared, add_generation_prompt));
    if (family == "plain") return tag_arch(render_plain(prepared, add_generation_prompt));

    return Error::make(
        ErrorCode::UnsupportedFeature,
        "Model '" + meta.id + "' (architecture: '" + meta.architecture +
        "') does not provide a supported chat template" +
        (native_failure_reason.empty() ? "" : " (native formatter error: " + native_failure_reason + ")"),
        "Specify an explicit --chat-template override (e.g., chatml, llama3, gemma, mistral, gpt-oss, plain)");
}

} // namespace llminfer
