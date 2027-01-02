#include "api/ollama/ollama_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>

#include "llminfer/media.hpp"
#include "llminfer/tool_parser.hpp"
#include "llminfer/version.hpp"

namespace llminfer::api::ollama {

namespace {

std::string iso8601_utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

int64_t ms_to_ns(double ms) {
    if (ms <= 0.0 || !std::isfinite(ms)) return 0;
    return static_cast<int64_t>(ms * 1e6);
}

Result<std::optional<uint32_t>> parse_keep_alive(const nlohmann::json& body) {
    if (!body.contains("keep_alive") || body["keep_alive"].is_null()) {
        return std::optional<uint32_t>{std::nullopt};
    }
    const auto& ka = body["keep_alive"];
    if (ka.is_number_integer()) {
        const int64_t v = ka.get<int64_t>();
        if (v < 0) return std::optional<uint32_t>{3600u};
        return std::optional<uint32_t>{static_cast<uint32_t>(std::min<int64_t>(v, 86400))};
    }
    if (ka.is_number_float()) {
        const double v = ka.get<double>();
        if (!std::isfinite(v)) {
            return Error::make(ErrorCode::InvalidArgument, "Invalid non-finite 'keep_alive' value", {}, "keep_alive");
        }
        if (v < 0.0) return std::optional<uint32_t>{3600u};
        return std::optional<uint32_t>{static_cast<uint32_t>(std::min<double>(v, 86400.0))};
    }
    if (ka.is_string()) {
        std::string s = ka.get<std::string>();
        if (s.empty()) {
            return Error::make(ErrorCode::InvalidArgument, "'keep_alive' string must not be empty", {}, "keep_alive");
        }
        char unit = s.back();
        std::string num_part = s;
        double mult = 1.0;
        if (unit == 's' || unit == 'm' || unit == 'h') {
            num_part = s.substr(0, s.size() - 1);
            if (unit == 'm') mult = 60.0;
            else if (unit == 'h') mult = 3600.0;
        }
        if (num_part.empty()) {
            return Error::make(ErrorCode::InvalidArgument, "Malformed 'keep_alive' duration: " + s, {}, "keep_alive");
        }
        size_t consumed = 0;
        double val = 0.0;
        try {
            val = std::stod(num_part, &consumed);
        } catch (...) {
            return Error::make(ErrorCode::InvalidArgument, "Malformed 'keep_alive' duration: " + s, {}, "keep_alive");
        }
        if (consumed != num_part.size() || !std::isfinite(val)) {
            return Error::make(ErrorCode::InvalidArgument, "Malformed 'keep_alive' duration: " + s, {}, "keep_alive");
        }
        if (val < 0.0) return std::optional<uint32_t>{3600u};
        const double secs = val * mult;
        if (!std::isfinite(secs) || secs > 86400.0) {
            return std::optional<uint32_t>{86400u};
        }
        return std::optional<uint32_t>{static_cast<uint32_t>(secs)};
    }
    return Error::make(ErrorCode::InvalidArgument,
                       "'keep_alive' must be a number (seconds) or duration string (e.g. '5m', '0')", {}, "keep_alive");
}

bool looks_like_filesystem_path(const std::string& id) {
    if (id.empty()) return false;
    if (id.front() == '/' || id.front() == '\\' || id.front() == '~') return true;
    if (id.find("..") != std::string::npos || id.find('/') != std::string::npos || id.find('\\') != std::string::npos) {
        return true;
    }
    if (id.size() >= 2 && std::isalpha(static_cast<unsigned char>(id[0])) && id[1] == ':') return true;
    return false;
}

Result<void> validate_model_field(const nlohmann::json& body, const InferenceRuntime& runtime, std::string& out_model) {
    if (!body.contains("model") || !body["model"].is_string() || body["model"].get<std::string>().empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required 'model' string field", {}, "model");
    }
    out_model = body["model"].get<std::string>();
    if (looks_like_filesystem_path(out_model)) {
        return Error::make(ErrorCode::Forbidden,
                           "Arbitrary filesystem paths are not permitted in API 'model' field",
                           "Query GET /api/tags for available model IDs", "model");
    }
    // Check if registered or currently active/resident
    if (runtime.model_manager().find_registered(out_model).has_value()) {
        return Result<void>::success();
    }
    for (const auto& rm : runtime.list_resident_models()) {
        if (rm.id == out_model || rm.alias == out_model) {
            return Result<void>::success();
        }
    }
    const auto st = runtime.status();
    if (st.model_loaded && (st.active_model_id == out_model || st.active_model_alias == out_model)) {
        return Result<void>::success();
    }
    return Error::make(ErrorCode::ModelNotFound, "Model '" + out_model + "' not found", {}, "model");
}

Result<void> parse_ollama_options(const nlohmann::json& body, SamplingParams& sp) {
    if (!body.contains("options") || body["options"].is_null()) return Result<void>::success();
    if (!body["options"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "'options' must be an object", {}, "options");
    }
    const auto& opt = body["options"];
    for (auto key : {"temperature", "top_p", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"}) {
        if (opt.contains(key) && !opt[key].is_number()) {
            return Error::make(ErrorCode::InvalidArgument, std::string(key) + " must be numeric");
        }
    }
    for (auto key : {"top_k", "repeat_last_n", "num_predict", "seed"}) {
        if (!opt.contains(key)) continue;
        const auto& value = opt[key];
        const int64_t max = std::string_view(key) == "seed" ? int64_t{UINT32_MAX} : INT32_MAX;
        if (!value.is_number_integer() || value < INT32_MIN || value > max ||
            (value.is_number_unsigned() && value.get<uint64_t>() > static_cast<uint64_t>(max))) {
            return Error::make(ErrorCode::InvalidArgument, std::string(key) + " must be an in-range integer");
        }
    }
    if (opt.contains("temperature")) sp.temperature = opt["temperature"].get<float>();
    if (opt.contains("top_p")) sp.top_p = opt["top_p"].get<float>();
    if (opt.contains("top_k")) sp.top_k = opt["top_k"].get<int32_t>();
    if (opt.contains("min_p")) sp.min_p = opt["min_p"].get<float>();
    if (opt.contains("repeat_penalty")) sp.repeat_penalty = opt["repeat_penalty"].get<float>();
    if (opt.contains("repeat_last_n")) sp.repeat_last_n = opt["repeat_last_n"].get<int32_t>();
    if (opt.contains("presence_penalty")) sp.presence_penalty = opt["presence_penalty"].get<float>();
    if (opt.contains("frequency_penalty")) sp.frequency_penalty = opt["frequency_penalty"].get<float>();
    if (opt.contains("num_predict")) {
        const int32_t np = opt["num_predict"].get<int32_t>();
        if (np > 0) sp.max_tokens = np;
    }
    if (opt.contains("seed")) {
        sp.seed = static_cast<uint32_t>(opt["seed"].get<int64_t>());
    }
    if (opt.contains("stop")) {
        if (opt["stop"].is_string()) {
            sp.stop_sequences.push_back(opt["stop"].get<std::string>());
        } else if (opt["stop"].is_array()) {
            for (const auto& s : opt["stop"]) {
                if (!s.is_string()) return Error::make(ErrorCode::InvalidArgument, "stop entries must be strings");
                sp.stop_sequences.push_back(s.get<std::string>());
            }
        } else {
            return Error::make(ErrorCode::InvalidArgument, "stop must be a string or string array");
        }
    }
    return validate_sampling_params(sp);
}

Result<void> parse_ollama_format(const nlohmann::json& body, SamplingParams& sp) {
    if (!body.contains("format") || body["format"].is_null()) return Result<void>::success();
    if (body["format"].is_string()) {
        const std::string fmt = body["format"].get<std::string>();
        if (fmt == "json") {
            sp.gbnf_grammar = ToolCallParser::strict_json_object_gbnf();
            return Result<void>::success();
        }
        return Error::make(ErrorCode::InvalidArgument, "Unsupported 'format' value: " + fmt, {}, "format");
    }
    if (body["format"].is_object()) {
        const std::string schema_str = body["format"].dump();
        auto gbnf = ToolCallParser::json_schema_to_gbnf(schema_str);
        if (!gbnf.ok()) return gbnf.error();
        sp.json_schema = schema_str;
        sp.gbnf_grammar = gbnf.value();
        return Result<void>::success();
    }
    return Error::make(ErrorCode::InvalidArgument, "'format' must be \"json\" or a JSON Schema object", {}, "format");
}

Result<void> parse_ollama_images(const nlohmann::json& imgs, Message& msg) {
    if (!imgs.is_array()) {
        return Error::make(ErrorCode::InvalidArgument, "'images' must be an array of base64 strings", {}, "images");
    }
    for (const auto& item : imgs) {
        if (!item.is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "Each entry in 'images' must be a base64 string", {}, "images");
        }
        const std::string b64 = item.get<std::string>();
        auto parsed = (b64.rfind("data:", 0) == 0)
                          ? parse_image_data_uri(b64)
                          : parse_image_base64(b64, "");
        if (!parsed.ok()) return parsed.error();
        ContentBlock blk;
        blk.type = ContentBlockType::Image;
        blk.image = parsed.value();
        msg.blocks.push_back(std::move(blk));
    }
    return Result<void>::success();
}

} // namespace

nlohmann::json format_error(const Error& err) {
    return nlohmann::json{{"error", err.message}};
}

nlohmann::json build_version() {
    return nlohmann::json{{"version", LLMINFER_VERSION_STR}};
}

nlohmann::json build_tags(const InferenceRuntime& runtime) {
    nlohmann::json arr = nlohmann::json::array();
    std::vector<std::string> seen;
    const std::string now_ts = iso8601_utc_now();

    for (const auto& rm : runtime.list_resident_models()) {
        const std::string name = rm.alias.empty() ? rm.id : rm.alias;
        seen.push_back(name);
        arr.push_back({
            {"name", name},
            {"model", name},
            {"modified_at", now_ts},
            {"size", rm.measured_memory_bytes},
            {"digest", ""},
            {"details", {
                {"format", rm.backend},
                {"family", rm.architecture.empty() ? "unknown" : rm.architecture},
                {"quantization_level", rm.quantization}
            }}
        });
    }
    for (const auto& reg : runtime.model_manager().list_registered()) {
        const std::string name = reg.aliases.empty() ? reg.id : reg.aliases.front();
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
        seen.push_back(name);
        arr.push_back({
            {"name", name},
            {"model", name},
            {"modified_at", now_ts},
            {"size", reg.estimated_memory_bytes},
            {"digest", ""},
            {"details", {
                {"format", model_format_name(reg.format)},
                {"family", reg.architecture.empty() ? "unknown" : reg.architecture},
                {"quantization_level", reg.quantization}
            }}
        });
    }
    return nlohmann::json{{"models", arr}};
}

nlohmann::json build_ps(const InferenceRuntime& runtime) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& rm : runtime.list_resident_models()) {
        const std::string name = rm.alias.empty() ? rm.id : rm.alias;
        arr.push_back({
            {"name", name},
            {"model", name},
            {"size", rm.measured_memory_bytes},
            {"size_vram", rm.measured_memory_bytes},
            {"details", {
                {"format", rm.backend},
                {"family", rm.architecture.empty() ? "unknown" : rm.architecture},
                {"quantization_level", rm.quantization}
            }}
        });
    }
    return nlohmann::json{{"models", arr}};
}

Result<nlohmann::json> build_show(const InferenceRuntime& runtime, const nlohmann::json& body) try {
    std::string model_name;
    if (body.contains("model") && body["model"].is_string()) {
        model_name = body["model"].get<std::string>();
    } else if (body.contains("name") && body["name"].is_string()) {
        model_name = body["name"].get<std::string>();
    } else {
        return Error::make(ErrorCode::InvalidArgument, "Missing 'model' field", {}, "model");
    }
    if (looks_like_filesystem_path(model_name)) {
        return Error::make(ErrorCode::Forbidden, "Arbitrary filesystem paths are not permitted", {}, "model");
    }
    for (const auto& rm : runtime.list_resident_models()) {
        if (rm.id == model_name || rm.alias == model_name) {
            return nlohmann::json{
                {"modelfile", ""},
                {"parameters", ""},
                {"template", ""},
                {"details", {
                    {"format", rm.backend},
                    {"family", rm.architecture.empty() ? "unknown" : rm.architecture},
                    {"quantization_level", rm.quantization}
                }},
                {"model_info", {
                    {"general.architecture", rm.architecture},
                    {"context_length", rm.context_capacity},
                    {"supports_vision", rm.supports_vision},
                    {"supports_embeddings", rm.supports_embeddings}
                }}
            };
        }
    }
    if (auto reg = runtime.model_manager().find_registered(model_name); reg.has_value()) {
        return nlohmann::json{
            {"modelfile", ""},
            {"parameters", ""},
            {"template", ""},
            {"details", {
                {"format", model_format_name(reg->format)},
                {"family", reg->architecture.empty() ? "unknown" : reg->architecture},
                {"quantization_level", reg->quantization}
            }},
            {"model_info", {
                {"general.architecture", reg->architecture},
                {"supports_vision", !reg->load_options.mmproj_path.empty()},
                {"supports_embeddings", reg->load_options.embeddings}
            }}
        };
    }
    return Error::make(ErrorCode::ModelNotFound, "Model '" + model_name + "' not found", {}, "model");
} catch (const nlohmann::json::exception&) {
    return Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure");
}

Result<ParsedOllamaRequest> parse_chat_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary) try {
    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }
    if ((body.contains("stream") && !body["stream"].is_boolean()) ||
        (body.contains("raw") && !body["raw"].is_boolean()) ||
        (body.contains("prompt") && !body["prompt"].is_string()) ||
        (body.contains("system") && !body["system"].is_string())) {
        return Error::make(ErrorCode::InvalidArgument, "Invalid stream, raw, prompt or system field type");
    }
    ParsedOllamaRequest out;
    if (auto r = parse_ollama_options(body, out.gen_req.sampling); !r.ok()) return r.error();
    auto mres = validate_model_field(body, runtime, out.gen_req.model);
    if (!mres.ok()) return mres.error();

    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing or empty 'messages' array", {}, "messages");
    }
    for (const auto& jm : body["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument, "Each message must have a string 'role'", {}, "messages");
        }
        Message m;
        const std::string r = jm["role"].get<std::string>();
        if (r == "system") m.role = Role::System;
        else if (r == "user") m.role = Role::User;
        else if (r == "assistant") m.role = Role::Assistant;
        else if (r == "tool") m.role = Role::Tool;
        else return Error::make(ErrorCode::InvalidArgument, "Unsupported message role: " + r, {}, "messages");

        if (jm.contains("content") && jm["content"].is_string()) {
            m.content = jm["content"].get<std::string>();
        }
        if (jm.contains("images") && !jm["images"].is_null()) {
            if (!m.content.empty()) {
                ContentBlock tb;
                tb.type = ContentBlockType::Text;
                tb.text = m.content;
                m.blocks.push_back(std::move(tb));
            }
            auto ir = parse_ollama_images(jm["images"], m);
            if (!ir.ok()) return ir.error();
        }
        out.gen_req.messages.push_back(std::move(m));
    }

    // Ollama defaults stream to TRUE unless explicitly set to false!
    out.gen_req.stream = body.value("stream", true);
    if (body.contains("think") && body["think"].is_boolean()) {
        out.gen_req.expose_reasoning = body["think"].get<bool>();
    }
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& jt : body["tools"]) {
            if (!jt.is_object()) continue;
            const auto& fn = jt.contains("function") && jt["function"].is_object() ? jt["function"] : jt;
            if (!fn.contains("name") || !fn["name"].is_string()) continue;
            ToolDefinition td;
            td.name = fn["name"].get<std::string>();
            if (fn.contains("description") && !fn["description"].is_string()) {
                return Error::make(ErrorCode::InvalidArgument, "Tool description must be a string");
            }
            td.description = fn.value("description", "");
            if (fn.contains("parameters")) td.parameters_json = fn["parameters"].dump();
            out.gen_req.tools.push_back(std::move(td));
        }
    }

    if (auto r = parse_ollama_format(body, out.gen_req.sampling); !r.ok()) return r.error();
    out.gen_req.session_boundary_id = client_boundary;
    auto ka_res = parse_keep_alive(body);
    if (!ka_res.ok()) return ka_res.error();
    out.keep_alive_seconds = ka_res.value();
    return out;
} catch (const nlohmann::json::exception&) {
    return Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure");
}

Result<ParsedOllamaRequest> parse_generate_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    const std::string& client_boundary) try {
    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }
    if ((body.contains("stream") && !body["stream"].is_boolean()) ||
        (body.contains("raw") && !body["raw"].is_boolean()) ||
        (body.contains("prompt") && !body["prompt"].is_string()) ||
        (body.contains("system") && !body["system"].is_string())) {
        return Error::make(ErrorCode::InvalidArgument, "Invalid stream, raw, prompt or system field type");
    }
    ParsedOllamaRequest out;
    if (auto r = parse_ollama_options(body, out.gen_req.sampling); !r.ok()) return r.error();
    auto mres = validate_model_field(body, runtime, out.gen_req.model);
    if (!mres.ok()) return mres.error();

    const std::string prompt = body.value("prompt", "");
    const bool raw = body.value("raw", false);
    if (raw) {
        out.gen_req.is_raw_completion = true;
        out.gen_req.raw_prompt = prompt;
    } else {
        if (body.contains("system") && body["system"].is_string() && !body["system"].get<std::string>().empty()) {
            Message sys;
            sys.role = Role::System;
            sys.content = body["system"].get<std::string>();
            out.gen_req.messages.push_back(std::move(sys));
        }
        Message usr;
        usr.role = Role::User;
        usr.content = prompt;
        if (body.contains("images") && !body["images"].is_null()) {
            if (!usr.content.empty()) {
                ContentBlock tb;
                tb.type = ContentBlockType::Text;
                tb.text = usr.content;
                usr.blocks.push_back(std::move(tb));
            }
            auto ir = parse_ollama_images(body["images"], usr);
            if (!ir.ok()) return ir.error();
        }
        out.gen_req.messages.push_back(std::move(usr));
    }

    out.gen_req.stream = body.value("stream", true);
    if (body.contains("think") && body["think"].is_boolean()) {
        out.gen_req.expose_reasoning = body["think"].get<bool>();
    }
    if (auto r = parse_ollama_format(body, out.gen_req.sampling); !r.ok()) return r.error();
    out.gen_req.session_boundary_id = client_boundary;
    auto ka_res = parse_keep_alive(body);
    if (!ka_res.ok()) return ka_res.error();
    out.keep_alive_seconds = ka_res.value();
    return out;
} catch (const nlohmann::json::exception&) {
    return Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure");
}

Result<std::vector<std::string>> parse_embed_request(
    const nlohmann::json& body,
    const InferenceRuntime& runtime,
    std::string& out_model) try {
    if (!body.is_object()) {
        return Error::make(ErrorCode::InvalidArgument, "Request body must be a JSON object");
    }
    auto mres = validate_model_field(body, runtime, out_model);
    if (!mres.ok()) return mres.error();

    std::vector<std::string> inputs;
    if (body.contains("input")) {
        if (body["input"].is_string()) {
            inputs.push_back(body["input"].get<std::string>());
        } else if (body["input"].is_array()) {
            for (const auto& s : body["input"]) {
                if (!s.is_string()) return Error::make(ErrorCode::InvalidArgument, "All 'input' elements must be strings");
                inputs.push_back(s.get<std::string>());
            }
        }
    } else if (body.contains("prompt") && body["prompt"].is_string()) {
        inputs.push_back(body["prompt"].get<std::string>());
    }
    if (inputs.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Missing required 'input' field", {}, "input");
    }
    return inputs;
} catch (const nlohmann::json::exception&) {
    return Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure");
}

nlohmann::json format_chat_chunk(
    const std::string& model,
    const std::string& content_delta,
    bool done,
    const GenerationResult* final_res) {
    nlohmann::json msg = {
        {"role", "assistant"},
        {"content", content_delta}
    };
    if (final_res && !final_res->tool_calls.empty()) {
        nlohmann::json tcs = nlohmann::json::array();
        for (const auto& tc : final_res->tool_calls) {
            if (tc.status != ToolCallStatus::Valid || tc.name.empty()) continue;
            auto args = nlohmann::json::parse(tc.arguments_json, nullptr, false);
            if (!args.is_object()) continue;
            tcs.push_back({
                {"function", {
                    {"name", tc.name},
                    {"arguments", args}
                }}
            });
        }
        if (!tcs.empty()) msg["tool_calls"] = std::move(tcs);
    }

    nlohmann::json j = {
        {"model", model},
        {"created_at", iso8601_utc_now()},
        {"message", std::move(msg)},
        {"done", done}
    };
    if (done && final_res) {
        j["done_reason"] = finish_reason_openai(final_res->finish_reason);
        j["total_duration"] = ms_to_ns(final_res->metrics.total_ms);
        j["load_duration"] = ms_to_ns(final_res->metrics.model_load_ms);
        j["prompt_eval_count"] = final_res->usage.prompt_tokens;
        j["prompt_eval_duration"] = ms_to_ns(final_res->metrics.prompt_eval_ms);
        j["eval_count"] = final_res->usage.completion_tokens;
        j["eval_duration"] = ms_to_ns(final_res->metrics.generation_ms);
    }
    return j;
}

nlohmann::json format_generate_chunk(
    const std::string& model,
    const std::string& response_delta,
    bool done,
    const GenerationResult* final_res) {
    nlohmann::json j = {
        {"model", model},
        {"created_at", iso8601_utc_now()},
        {"response", response_delta},
        {"done", done}
    };
    if (done && final_res) {
        j["done_reason"] = finish_reason_openai(final_res->finish_reason);
        j["total_duration"] = ms_to_ns(final_res->metrics.total_ms);
        j["load_duration"] = ms_to_ns(final_res->metrics.model_load_ms);
        j["prompt_eval_count"] = final_res->usage.prompt_tokens;
        j["prompt_eval_duration"] = ms_to_ns(final_res->metrics.prompt_eval_ms);
        j["eval_count"] = final_res->usage.completion_tokens;
        j["eval_duration"] = ms_to_ns(final_res->metrics.generation_ms);
    }
    return j;
}

nlohmann::json format_embed_response(const std::string& model, const EmbeddingResult& res) {
    return nlohmann::json{
        {"model", model},
        {"embeddings", res.embeddings},
        {"total_duration", ms_to_ns(res.metrics.total_ms)},
        {"load_duration", 0},
        {"prompt_eval_count", res.usage.prompt_tokens}
    };
}

} // namespace llminfer::api::ollama
