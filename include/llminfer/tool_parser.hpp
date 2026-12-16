#pragma once

#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct ParsedAssistantOutput {
    std::string visible_text;
    std::string reasoning_text;
    std::vector<ToolCall> tool_calls;
    bool has_valid_tool_calls = false;
    bool has_invalid_or_incomplete_tool_calls = false;
};

class ToolCallParser {
public:
    // Parses raw generated model output into:
    // - visible assistant text
    // - optional reasoning (<think>...</think> or model-specific thought blocks)
    // - normalized ToolCall items validated against declared ToolDefinitions.
    // Distinguishes Valid, Incomplete, InvalidJson, UnknownTool, UnsupportedSyntax,
    // and never silently discards valid tool calls.
    static ParsedAssistantOutput parse(
        const std::string& raw_output,
        const std::vector<ToolDefinition>& declared_tools,
        bool parse_reasoning = true);

    // Validates a single ToolCall JSON arguments payload against declared tools.
    static void validate_tool_call(
        ToolCall& call,
        const std::vector<ToolDefinition>& declared_tools);

    // Converts a subset of JSON Schema into a GBNF grammar suitable for llama.cpp
    // grammar-constrained generation. Returns structured error for invalid JSON schema.
    static Result<std::string> json_schema_to_gbnf(const std::string& schema_json);

    // Returns a generic valid-JSON GBNF grammar for response_format = json_object.
    static std::string generic_json_gbnf();
};

} // namespace llminfer
