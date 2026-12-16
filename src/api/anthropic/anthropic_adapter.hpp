#pragma once

#include <string>
#include <nlohmann/json.hpp>

#include "llminfer/error.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/types.hpp"

namespace llminfer::api::anthropic {

nlohmann::json format_error(const Error& err);

Result<GenerationRequest> parse_messages_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool require_max_tokens = true);

nlohmann::json format_messages_response(const GenerationResult& res);

// Formats a single Anthropic SSE event frame (`event: <name>\ndata: <json>\n\n`).
std::string format_sse_event(const std::string& event_name, const nlohmann::json& payload);

} // namespace llminfer::api::anthropic
