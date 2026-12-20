#pragma once

#include <string>
#include <nlohmann/json.hpp>

#include "llminfer/error.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/types.hpp"

namespace llminfer::api::openai {

nlohmann::json format_error(const Error& err);

nlohmann::json build_models_list(const InferenceRuntime& runtime);
Result<nlohmann::json> build_model_object(const InferenceRuntime& runtime, const std::string& model_id);

Result<GenerationRequest> parse_chat_completions_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool* out_include_usage = nullptr);

nlohmann::json format_chat_completion_response(const GenerationResult& res, int64_t created_ts);

nlohmann::json format_chat_completion_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    const std::optional<std::string>& role,
    const std::optional<std::string>& content_delta,
    const std::optional<std::vector<ToolCall>>& tool_calls,
    const std::optional<std::string>& finish_reason,
    const std::optional<TokenUsage>& usage = std::nullopt);

nlohmann::json format_chat_completion_tool_call_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    uint32_t tool_call_index,
    const std::optional<std::string>& tool_call_id,
    const std::optional<std::string>& tool_call_name,
    const std::optional<std::string>& arguments_delta);

// Distinct OpenAI Responses API (/v1/responses) adapter
struct ParsedResponsesRequest {
    GenerationRequest gen_req;
    std::string response_id;
    std::string message_item_id;
};

Result<ParsedResponsesRequest> parse_responses_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary);

nlohmann::json format_responses_object(
    const ParsedResponsesRequest& parsed,
    const GenerationResult& res,
    int64_t created_ts,
    int64_t completed_ts,
    const std::string& status);

Result<GenerationRequest> parse_legacy_completions_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary,
    bool* out_include_usage = nullptr);

nlohmann::json format_legacy_completion_response(const GenerationResult& res, int64_t created_ts);

nlohmann::json format_legacy_completion_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created_ts,
    const std::string& text_delta,
    const std::optional<std::string>& finish_reason,
    const std::optional<TokenUsage>& usage = std::nullopt);

Result<std::vector<std::string>> parse_embeddings_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    std::string& out_model);

nlohmann::json format_embeddings_response(
    const std::string& model,
    const EmbeddingResult& res);

} // namespace llminfer::api::openai
