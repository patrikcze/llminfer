#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>

#include "llminfer/config.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/utf8.hpp"

namespace fs = std::filesystem;
using namespace llminfer;

namespace {

std::string find_test_gguf() {
    if (const char* env = std::getenv("LLMINFER_TEST_GGUF_MODEL"); env && *env && fs::exists(env)) {
        return env;
    }
    // Dynamically discover the smallest locally cached GGUF model (<= 512 MiB) for fast offline testing
    ModelManager mm;
    std::string best;
    uint64_t best_size = 512ULL * 1024ULL * 1024ULL;
    for (const auto& m : mm.list_models()) {
        if (m.format == ModelFormat::GGUF && !m.is_sharded && m.size_bytes > 0 && m.size_bytes < best_size) {
            best_size = m.size_bytes;
            best = m.path;
        }
    }
    return best;
}

} // namespace

TEST_CASE("GGUF real model: generation, streaming, GBNF JSON constraint, context overflow, cancellation recovery", "[integration][gguf]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        SKIP("No local GGUF test model found (set LLMINFER_TEST_GGUF_MODEL)");
    }

    AppConfig cfg;
    cfg.model.path = model_path;
    cfg.model.gpu_layers = 0; // CPU mode works identically inside and outside sandboxes
    cfg.model.context_size = 256;
    cfg.model.overflow_policy = ContextOverflowPolicy::Reject;

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model(model_path, cfg.to_load_options(), true);
    REQUIRE(lr.ok());
    REQUIRE(rt.is_ready());

    // 1. Streaming generation produces valid UTF-8 and non-empty text with accurate usage
    {
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Praha je";
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 16;
        req.stream = true;
        req.session_boundary_id = "test-session-1";

        std::string streamed;
        int delta_events = 0;
        auto res = rt.generate(req, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta) {
                REQUIRE(is_valid_utf8(ev.text));
                streamed += ev.text;
                ++delta_events;
            }
            return true;
        });
        REQUIRE(res.ok());
        REQUIRE(delta_events > 0);
        REQUIRE(streamed == res.value().text);
        REQUIRE(res.value().usage.prompt_tokens > 0);
        REQUIRE(res.value().usage.completion_tokens == 16);
        REQUIRE(res.value().usage.total_tokens ==
                res.value().usage.prompt_tokens + res.value().usage.completion_tokens);
        REQUIRE(res.value().metrics.gen_tok_per_sec > 0.0);
    }

    // 2. Grammar-constrained JSON Schema output produces strictly valid JSON matching schema!
    {
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "JSON:";
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 64;
        req.sampling.json_schema = R"({"type":"object","properties":{"ok":{"type":"boolean"},"count":{"type":"integer"}}})";
        req.session_boundary_id = "test-session-json";

        auto res = rt.generate(req);
        REQUIRE(res.ok());
        auto parsed = nlohmann::json::parse(res.value().text);
        REQUIRE(parsed.is_object());
        REQUIRE(parsed.contains("ok"));
        REQUIRE(parsed["ok"].is_boolean());
        REQUIRE(parsed.contains("count"));
        REQUIRE(parsed["count"].is_number_integer());
    }

    // 3. Context overflow is explicitly rejected (never silently truncated)
    {
        GenerationRequest req;
        req.is_raw_completion = true;
        std::string huge;
        for (int i = 0; i < 400; ++i) huge += "Praha Brno Ostrava ";
        req.raw_prompt = huge;
        req.sampling.max_tokens = 16;

        auto res = rt.generate(req);
        REQUIRE_FALSE(res.ok());
        REQUIRE(res.error().code == ErrorCode::ContextOverflow);
    }

    // 4. Mid-generation cancellation leaves the session intact for subsequent requests!
    {
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Historie";
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 100;
        req.stream = true;

        int seen = 0;
        auto res = rt.generate(req, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta) {
                ++seen;
                if (seen >= 3) {
                    req.cancel.cancel();
                    return false;
                }
            }
            return true;
        });
        REQUIRE_FALSE(res.ok());
        REQUIRE(res.error().code == ErrorCode::Cancelled);

        // Immediately issue a normal request to prove session is NOT stuck or corrupted!
        GenerationRequest follow;
        follow.is_raw_completion = true;
        follow.raw_prompt = "Praha";
        follow.sampling.temperature = 0.0f;
        follow.sampling.max_tokens = 8;
        auto follow_res = rt.generate(follow);
        REQUIRE(follow_res.ok());
        REQUIRE(follow_res.value().usage.completion_tokens == 8);
    }

    // 5. Explicit unload succeeds and marks runtime not ready
    REQUIRE(rt.unload_model().ok());
    REQUIRE_FALSE(rt.is_ready());
}
