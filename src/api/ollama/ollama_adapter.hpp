#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "llminfer/error.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/types.hpp"

namespace llminfer::api::ollama {

struct ParsedOllamaRequest {
    GenerationRequest gen_req;
    std::optional<uint32_t> keep_alive_seconds;
};

nlohmann::json format_error(const Error& err);

nlohmann::json build_version();
nlohmann::json build_tags(const InferenceRuntime& runtime);
nlohmann::json build_ps(const InferenceRuntime& runtime);
Result<nlohmann::json> build_show(const InferenceRuntime& runtime, const nlohmann::json& body);

Result<ParsedOllamaRequest> parse_chat_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary);

Result<ParsedOllamaRequest> parse_generate_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary);

Result<std::vector<std::string>> parse_embed_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    std::string& out_model);

nlohmann::json format_chat_chunk(
    const std::string& model,
    const std::string& content_delta,
    bool done,
    const GenerationResult* final_res = nullptr);

nlohmann::json format_generate_chunk(
    const std::string& model,
    const std::string& response_delta,
    bool done,
    const GenerationResult* final_res = nullptr);

nlohmann::json format_embed_response(
    const std::string& model,
    const EmbeddingResult& res);

} // namespace llminfer::api::ollama
