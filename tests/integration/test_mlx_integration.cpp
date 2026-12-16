#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>

#include "llminfer/config.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/version.hpp"

namespace fs = std::filesystem;
using namespace llminfer;

namespace {

std::string find_test_mlx() {
    if (const char* env = std::getenv("LLMINFER_TEST_MLX_MODEL"); env && *env && fs::exists(env)) {
        return env;
    }
    // Dynamically discover a locally cached MLX LLM model (prefer Qwen/Llama/Gemma instruct models)
    ModelManager mm;
    std::string fallback;
    for (const auto& m : mm.list_models()) {
        if (m.format != ModelFormat::MLX) continue;
        auto meta = inspect_mlx_directory(m.path);
        if (!meta.ok() || !meta.value().has_chat_template) continue;
        if (m.id.find("Qwen") != std::string::npos || m.id.find("Llama") != std::string::npos) {
            return m.path;
        }
        if (fallback.empty()) fallback = m.path;
    }
    return fallback;
}

} // namespace

TEST_CASE("MLX real model: native Swift worker generation, streaming, tool call preservation, and teardown", "[integration][mlx]") {
    if (!kHasMlxSupport) {
        SKIP("Built without MLX support");
    }
    const std::string mlx_dir = find_test_mlx();
    if (mlx_dir.empty()) {
        SKIP("No local MLX test model found (set LLMINFER_TEST_MLX_MODEL)");
    }

    AppConfig cfg;
    cfg.runtime.backend = BackendType::MLX;
    cfg.model.path = mlx_dir;
    cfg.model.alias = "qwen3-4b-mlx";
    cfg.model.context_size = 4096;

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model("qwen3-4b-mlx", cfg.to_load_options(), true);
    REQUIRE(lr.ok());
    REQUIRE(rt.is_ready());
    REQUIRE(rt.status().active_backend == "mlx");

    // 1. Streaming multi-token generation with accurate usage & speed metrics
    {
        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.messages = {
            {Role::System, "Answer concisely in one sentence.", {}, {}, {}, {}},
            {Role::User, "What is 2 + 2?", {}, {}, {}, {}}
        };
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 24;
        req.stream = true;

        std::string streamed;
        auto res = rt.generate(req, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta) streamed += ev.text;
            return true;
        });
        REQUIRE(res.ok());
        REQUIRE(res.value().text.find("4") != std::string::npos);
        REQUIRE(res.value().usage.prompt_tokens > 0);
        REQUIRE(res.value().usage.completion_tokens > 0);
        REQUIRE(res.value().metrics.gen_tok_per_sec > 0.0);
    }

    // 2. Real model-generated tool call preservation!
    {
        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.messages = {
            {Role::User, "Call get_weather for city Prague right now.", {}, {}, {}, {}}
        };
        req.tools = {{
            "get_weather",
            "Get the current weather in a city",
            R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"
        }};
        req.tool_choice.mode = ToolChoiceMode::Required;
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 96;

        auto res = rt.generate(req);
        REQUIRE(res.ok());
        REQUIRE(res.value().finish_reason == FinishReason::ToolCalls);
        REQUIRE_FALSE(res.value().tool_calls.empty());
        REQUIRE(res.value().tool_calls[0].status == ToolCallStatus::Valid);
        REQUIRE(res.value().tool_calls[0].name == "get_weather");
        auto args = nlohmann::json::parse(res.value().tool_calls[0].arguments_json);
        REQUIRE(args.contains("city"));
    }

    // 3. Clean unload + worker teardown
    REQUIRE(rt.unload_model().ok());
    rt.shutdown();
}
