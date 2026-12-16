#include "llminfer/tool_parser.hpp"

#include <atomic>
#include <iomanip>
#include <regex>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

namespace llminfer {

namespace {

std::atomic<uint64_t> g_tool_call_counter{1};

std::string next_tool_call_id() {
    uint64_t id = g_tool_call_counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "call_" << std::hex << std::setw(12) << std::setfill('0') << id;
    return oss.str();
}

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\n' || s[start] == '\r' || s[start] == '\t')) ++start;
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\n' || s[end - 1] == '\r' || s[end - 1] == '\t')) --end;
    return s.substr(start, end - start);
}

ToolCall parse_single_tool_json(
    const std::string& payload,
    const std::vector<ToolDefinition>& declared_tools) {
    ToolCall tc;
    tc.id = next_tool_call_id();
    const std::string trimmed = trim(payload);
    if (trimmed.empty()) {
        tc.status = ToolCallStatus::Incomplete;
        tc.parse_error = "Empty tool call payload";
        return tc;
    }

    try {
        auto j = nlohmann::json::parse(trimmed);
        if (!j.is_object()) {
            tc.status = ToolCallStatus::UnsupportedSyntax;
            tc.parse_error = "Tool call JSON must be an object";
            return tc;
        }
        // Support {"name": ..., "arguments": ...} or {"function": {"name": ..., "arguments": ...}}
        nlohmann::json obj = j;
        if (j.contains("function") && j["function"].is_object()) {
            obj = j["function"];
        }
        if (!obj.contains("name") || !obj["name"].is_string()) {
            tc.status = ToolCallStatus::UnsupportedSyntax;
            tc.parse_error = "Tool call JSON missing string 'name' field";
            return tc;
        }
        tc.name = obj["name"].get<std::string>();

        if (obj.contains("arguments")) {
            if (obj["arguments"].is_string()) {
                // Arguments encoded as JSON string -> verify it parses as JSON
                const std::string arg_str = obj["arguments"].get<std::string>();
                try {
                    auto parsed_args = nlohmann::json::parse(arg_str);
                    tc.arguments_json = parsed_args.dump();
                } catch (const std::exception& e) {
                    tc.arguments_json = arg_str;
                    tc.status = ToolCallStatus::InvalidJson;
                    tc.parse_error = std::string("Invalid JSON in tool arguments string: ") + e.what();
                    return tc;
                }
            } else if (obj["arguments"].is_object()) {
                tc.arguments_json = obj["arguments"].dump();
            } else {
                tc.status = ToolCallStatus::InvalidJson;
                tc.parse_error = "Tool call 'arguments' must be a JSON object or JSON object string";
                return tc;
            }
        } else if (obj.contains("parameters") && obj["parameters"].is_object()) {
            tc.arguments_json = obj["parameters"].dump();
        } else {
            tc.arguments_json = "{}";
        }
    } catch (const std::exception& e) {
        // Distinguish truncated/incomplete JSON from malformed syntax
        int brace_depth = 0;
        bool in_str = false;
        bool esc = false;
        for (char c : trimmed) {
            if (esc) { esc = false; continue; }
            if (c == '\\' && in_str) { esc = true; continue; }
            if (c == '"') { in_str = !in_str; continue; }
            if (!in_str) {
                if (c == '{') ++brace_depth;
                else if (c == '}') --brace_depth;
            }
        }
        tc.arguments_json = trimmed;
        if (in_str || brace_depth > 0) {
            tc.status = ToolCallStatus::Incomplete;
            tc.parse_error = std::string("Incomplete/truncated tool call JSON: ") + e.what();
        } else {
            tc.status = ToolCallStatus::InvalidJson;
            tc.parse_error = std::string("Malformed tool call JSON: ") + e.what();
        }
        return tc;
    }

    ToolCallParser::validate_tool_call(tc, declared_tools);
    return tc;
}

std::string build_gbnf_rule_for_schema(
    const nlohmann::json& schema,
    const std::string& rule_name,
    std::ostringstream& defs,
    int& counter) {
    if (!schema.is_object()) return "json-value";

    if (schema.contains("enum") && schema["enum"].is_array() && !schema["enum"].empty()) {
        std::string rname = rule_name + "-enum-" + std::to_string(counter++);
        defs << rname << " ::= ";
        for (size_t i = 0; i < schema["enum"].size(); ++i) {
            if (i > 0) defs << " | ";
            std::string lit = schema["enum"][i].dump();
            defs << "\"";
            for (char c : lit) {
                if (c == '"' || c == '\\') defs << '\\';
                defs << c;
            }
            defs << "\"";
        }
        defs << "\n";
        return rname;
    }

    std::string type_str = schema.value("type", "");
    if (type_str == "string") return "json-string";
    if (type_str == "integer") return "json-integer";
    if (type_str == "number") return "json-number";
    if (type_str == "boolean") return "json-boolean";
    if (type_str == "null") return "\"null\"";

    if (type_str == "array") {
        std::string item_rule = "json-value";
        if (schema.contains("items") && schema["items"].is_object()) {
            item_rule = build_gbnf_rule_for_schema(schema["items"], rule_name + "-item", defs, counter);
        }
        std::string rname = rule_name + "-arr-" + std::to_string(counter++);
        defs << rname << " ::= \"[\" ws (" << item_rule << " (\",\" ws " << item_rule << ")*)? \"]\" ws\n";
        return rname;
    }

    if (type_str == "object" || schema.contains("properties")) {
        if (!schema.contains("properties") || !schema["properties"].is_object() || schema["properties"].empty()) {
            return "json-object";
        }
        std::set<std::string> required_set;
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto& r : schema["required"]) {
                if (r.is_string()) required_set.insert(r.get<std::string>());
            }
        }
        std::string rname = rule_name + "-obj-" + std::to_string(counter++);
        std::vector<std::pair<std::string, std::string>> prop_rules;
        for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
            std::string pr = build_gbnf_rule_for_schema(it.value(), rule_name + "-" + it.key(), defs, counter);
            prop_rules.emplace_back(it.key(), pr);
        }
        defs << rname << " ::= \"{\" ws ";
        for (size_t i = 0; i < prop_rules.size(); ++i) {
            if (i > 0) defs << "\",\" ws ";
            defs << "\"\\\"" << prop_rules[i].first << "\\\"\" ws \":\" ws " << prop_rules[i].second << " ";
        }
        defs << "\"}\" ws\n";
        return rname;
    }

    return "json-value";
}

} // namespace

void ToolCallParser::validate_tool_call(
    ToolCall& call,
    const std::vector<ToolDefinition>& declared_tools) {
    if (call.status != ToolCallStatus::Valid) return;

    if (!declared_tools.empty()) {
        bool found = false;
        for (const auto& t : declared_tools) {
            if (t.name == call.name) {
                found = true;
                break;
            }
        }
        if (!found) {
            call.status = ToolCallStatus::UnknownTool;
            call.parse_error = "Model invoked undeclared tool '" + call.name + "'";
            return;
        }
    }

    // Validate arguments JSON parses cleanly as an object
    try {
        auto parsed = nlohmann::json::parse(call.arguments_json);
        if (!parsed.is_object()) {
            call.status = ToolCallStatus::InvalidJson;
            call.parse_error = "Tool arguments must be a JSON object";
        }
    } catch (const std::exception& e) {
        call.status = ToolCallStatus::InvalidJson;
        call.parse_error = std::string("Invalid JSON arguments: ") + e.what();
    }
}

ParsedAssistantOutput ToolCallParser::parse(
    const std::string& raw_output,
    const std::vector<ToolDefinition>& declared_tools,
    bool parse_reasoning) {

    ParsedAssistantOutput out;
    std::string working = raw_output;

    // 1. Extract explicit reasoning blocks (<think>...</think> or <thought>...</thought>)
    if (parse_reasoning) {
        auto extract_tag = [&](const std::string& open_tag, const std::string& close_tag) {
            size_t pos = 0;
            while ((pos = working.find(open_tag, pos)) != std::string::npos) {
                size_t content_start = pos + open_tag.size();
                size_t close_pos = working.find(close_tag, content_start);
                if (close_pos != std::string::npos) {
                    if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                    out.reasoning_text += trim(working.substr(content_start, close_pos - content_start));
                    working.erase(pos, (close_pos + close_tag.size()) - pos);
                } else {
                    // Unclosed thinking tag (e.g. hit max_tokens mid-thought)
                    if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                    out.reasoning_text += trim(working.substr(content_start));
                    working.erase(pos);
                    break;
                }
            }
        };
        extract_tag("<think>", "</think>");
        extract_tag("<thought>", "</thought>");
        extract_tag("<|channel>thought", "<channel|>");

        // Handle templates that pre-prime `<think>\n` in the prompt so the model output
        // begins directly inside reasoning and emits only the closing `</think>` delimiter.
        for (const char* close_only : {"</think>", "</thought>"}) {
            const std::string ctag(close_only);
            if (size_t cpos = working.find(ctag); cpos != std::string::npos) {
                if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                out.reasoning_text += trim(working.substr(0, cpos));
                working.erase(0, cpos + ctag.size());
            }
        }
    }

    // 2. Extract <tool_call>...</tool_call> blocks (including unclosed/fragmented ones)
    auto extract_tool_tag = [&](const std::string& open_tag, const std::string& close_tag) {
        size_t pos = 0;
        while ((pos = working.find(open_tag, pos)) != std::string::npos) {
            size_t content_start = pos + open_tag.size();
            size_t close_pos = working.find(close_tag, content_start);
            if (close_pos != std::string::npos) {
                std::string payload = working.substr(content_start, close_pos - content_start);
                auto tc = parse_single_tool_json(payload, declared_tools);
                out.tool_calls.push_back(std::move(tc));
                working.erase(pos, (close_pos + close_tag.size()) - pos);
            } else {
                // Truncated/incomplete tool call tag
                std::string payload = working.substr(content_start);
                auto tc = parse_single_tool_json(payload, declared_tools);
                if (tc.status == ToolCallStatus::Valid) {
                    tc.status = ToolCallStatus::Incomplete;
                    tc.parse_error = "Missing closing " + close_tag + " tag";
                }
                out.tool_calls.push_back(std::move(tc));
                working.erase(pos);
                break;
            }
        }
    };

    extract_tool_tag("<tool_call>", "</tool_call>");
    extract_tool_tag("<function_call>", "</function_call>");

    // 2b. Extract Mistral [TOOL_CALLS] [...] blocks
    {
        const std::string marker = "[TOOL_CALLS]";
        size_t pos = working.find(marker);
        if (pos != std::string::npos) {
            std::string after = trim(working.substr(pos + marker.size()));
            if (!after.empty()) {
                try {
                    auto j = nlohmann::json::parse(after);
                    if (j.is_array()) {
                        for (const auto& item : j) {
                            out.tool_calls.push_back(parse_single_tool_json(item.dump(), declared_tools));
                        }
                        working.erase(pos);
                    } else if (j.is_object()) {
                        out.tool_calls.push_back(parse_single_tool_json(j.dump(), declared_tools));
                        working.erase(pos);
                    }
                } catch (...) {
                    out.tool_calls.push_back(parse_single_tool_json(after, declared_tools));
                    working.erase(pos);
                }
            }
        }
    }

    // 2c. Extract Gemma <|call:func_name{...}<|call|> or <|call:func_name{...}|> blocks
    {
        const std::string open_prefix = "<|call:";
        size_t pos = 0;
        while ((pos = working.find(open_prefix, pos)) != std::string::npos) {
            size_t start = pos + open_prefix.size();
            size_t close_pos = working.find("<|call|>", start);
            size_t close_len = 8;
            if (close_pos == std::string::npos) {
                // Match closing `}|>` so `<|"|>` string delimiters inside the JSON are never confused with block close
                size_t alt = working.find("}|>", start);
                if (alt != std::string::npos) {
                    close_pos = alt + 1; // keep '}' inside body
                    close_len = 2;       // consume '|>'
                }
            }
            std::string body = (close_pos != std::string::npos)
                                   ? working.substr(start, close_pos - start)
                                   : working.substr(start);
            size_t brace = body.find('{');
            if (brace != std::string::npos) {
                std::string fn_name = trim(body.substr(0, brace));
                std::string raw_args = trim(body.substr(brace));
                // Gemma wraps string values with <|"|> delimiters
                for (size_t q = raw_args.find("<|\"|>"); q != std::string::npos; q = raw_args.find("<|\"|>")) {
                    raw_args.replace(q, 5, "\"");
                }
                std::string synth = "{\"name\":" + nlohmann::json(fn_name).dump() + ",\"arguments\":" + raw_args + "}";
                auto tc = parse_single_tool_json(synth, declared_tools);
                if (close_pos == std::string::npos && tc.status == ToolCallStatus::Valid) {
                    tc.status = ToolCallStatus::Incomplete;
                    tc.parse_error = "Missing closing Gemma call delimiter";
                }
                out.tool_calls.push_back(std::move(tc));
            } else {
                ToolCall tc;
                tc.id = next_tool_call_id();
                tc.status = ToolCallStatus::Incomplete;
                tc.parse_error = "Incomplete Gemma call block";
                out.tool_calls.push_back(std::move(tc));
            }
            if (close_pos != std::string::npos) {
                working.erase(pos, (close_pos + close_len) - pos);
            } else {
                working.erase(pos);
                break;
            }
        }
    }

    // 3. If tools were declared and no XML/model tool blocks were found, check if the entire output
    //    is a raw JSON tool call object or array of tool calls (common in Llama 3 / Mistral)
    if (out.tool_calls.empty() && !declared_tools.empty()) {
        std::string trimmed = trim(working);
        // Strip optional ```json ... ``` fence
        if (trimmed.rfind("```json", 0) == 0 && trimmed.size() > 10 &&
            trimmed.substr(trimmed.size() - 3) == "```") {
            trimmed = trim(trimmed.substr(7, trimmed.size() - 10));
        }
        if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
            try {
                auto j = nlohmann::json::parse(trimmed);
                if (j.is_object() && j.contains("name") && j["name"].is_string() &&
                    (j.contains("arguments") || j.contains("parameters"))) {
                    out.tool_calls.push_back(parse_single_tool_json(trimmed, declared_tools));
                    working.clear();
                } else if (j.is_array() && !j.empty() && j[0].is_object() && j[0].contains("name")) {
                    for (const auto& item : j) {
                        out.tool_calls.push_back(parse_single_tool_json(item.dump(), declared_tools));
                    }
                    working.clear();
                }
            } catch (...) {
                // Ordinary assistant text that happens to start with '{' or '['
            }
        }
    }

    for (const auto& tc : out.tool_calls) {
        if (tc.status == ToolCallStatus::Valid) {
            out.has_valid_tool_calls = true;
        } else {
            out.has_invalid_or_incomplete_tool_calls = true;
        }
    }

    out.visible_text = trim(working);
    return out;
}

std::string ToolCallParser::generic_json_gbnf() {
    return
        "root        ::= ws json-value\n"
        "json-value  ::= json-object | json-array | json-string | json-number | json-boolean | \"null\" ws\n"
        "json-object ::= \"{\" ws (json-string \":\" ws json-value (\",\" ws json-string \":\" ws json-value)*)? \"}\" ws\n"
        "json-array  ::= \"[\" ws (json-value (\",\" ws json-value)*)? \"]\" ws\n"
        "json-string ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\" ws\n"
        "json-integer ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14})) ws\n"
        "json-number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14}) (\".\" [0-9]{1,8})? ([eE] [-+]? [0-9]{1,3})?) ws\n"
        "json-boolean ::= (\"true\" | \"false\") ws\n"
        "ws          ::= [ \\t\\n]?\n";
}

Result<std::string> ToolCallParser::json_schema_to_gbnf(const std::string& schema_json) {
    nlohmann::json schema;
    try {
        schema = nlohmann::json::parse(schema_json);
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Invalid JSON Schema for structured output",
                           e.what(), "response_format");
    }
    if (!schema.is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema must be a JSON object", {}, "response_format");
    }

    std::ostringstream defs;
    int counter = 0;
    std::string top_rule = build_gbnf_rule_for_schema(schema, "schema", defs, counter);

    std::ostringstream gbnf;
    gbnf << "root ::= ws " << top_rule << "\n"
         << defs.str()
         << "json-value  ::= json-object | json-array | json-string | json-number | json-boolean | \"null\" ws\n"
         << "json-object ::= \"{\" ws (json-string \":\" ws json-value (\",\" ws json-string \":\" ws json-value)*)? \"}\" ws\n"
         << "json-array  ::= \"[\" ws (json-value (\",\" ws json-value)*)? \"]\" ws\n"
         << "json-string ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\" ws\n"
         << "json-integer ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14})) ws\n"
         << "json-number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14}) (\".\" [0-9]{1,8})? ([eE] [-+]? [0-9]{1,3})?) ws\n"
         << "json-boolean ::= (\"true\" | \"false\") ws\n"
         << "ws          ::= [ \\t\\n]?\n";
    return gbnf.str();
}

} // namespace llminfer
