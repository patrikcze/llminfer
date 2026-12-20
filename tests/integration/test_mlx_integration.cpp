#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>

#include "llminfer/chat_template.hpp"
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
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no MLX test model was found");
        }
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

    // 3. Repeated 2x generate -> cancel -> generate recovery cycle on native MLX worker
    for (int cycle = 0; cycle < 2; ++cycle) {
        GenerationRequest creq;
        creq.model = "qwen3-4b-mlx";
        creq.messages = {
            {Role::User, "Count slowly from 1 to 100 separated by commas.", {}, {}, {}, {}}
        };
        creq.sampling.temperature = 0.0f;
        creq.sampling.max_tokens = 128;
        creq.stream = true;

        int chunks = 0;
        auto cr = rt.generate(creq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && ++chunks >= 3) {
                creq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(cr.ok());
        REQUIRE(cr.error().code == ErrorCode::Cancelled);

        // Immediately verify worker stays healthy and serves subsequent request
        REQUIRE(rt.is_ready());
        GenerationRequest follow;
        follow.model = "qwen3-4b-mlx";
        follow.messages = {{Role::User, "Say OK.", {}, {}, {}, {}}};
        follow.sampling.temperature = 0.0f;
        follow.sampling.max_tokens = 8;
        auto fr = rt.generate(follow);
        REQUIRE(fr.ok());
        REQUIRE_FALSE(fr.value().text.empty());
    }

    // 4. Clean unload + worker teardown
    REQUIRE(rt.unload_model().ok());
    rt.shutdown();
}

TEST_CASE("MLX deterministic cached-vs-fresh token-ID parity, invalidation, EOS/stop turn invariant, and penalty parity", "[integration][mlx][kv_parity]") {
    if (!kHasMlxSupport) {
        SKIP("Built without MLX support");
    }
    const std::string mlx_dir = find_test_mlx();
    if (mlx_dir.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no MLX test model was found");
        }
        SKIP("No local MLX test model found (set LLMINFER_TEST_MLX_MODEL)");
    }

    AppConfig cfg;
    cfg.runtime.backend = BackendType::MLX;
    cfg.model.path = mlx_dir;
    cfg.model.alias = "qwen3-4b-mlx";
    cfg.model.context_size = 4096;

    InferenceRuntime rt(cfg);
    REQUIRE(rt.load_model("qwen3-4b-mlx", cfg.to_load_options(), true).ok());

    const std::string shared_prefix =
        "Prague is the capital and largest city of the Czech Republic, situated on the Vltava river. ";
    const std::string full_prompt = shared_prefix + "Explain why Charles Bridge is famous in one short sentence.";
    const std::string rewound_prompt = shared_prefix + "Name two traditional Czech dishes briefly.";

    auto make_req = [](const std::string& prompt, PrefixCachePolicy policy, const std::string& boundary) {
        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.is_raw_completion = true;
        req.raw_prompt = prompt;
        req.sampling.temperature = 0.0f;
        req.sampling.seed = 42U;
        req.sampling.max_tokens = 16;
        req.prefix_cache_policy = policy;
        req.session_boundary_id = boundary;
        return req;
    };

    // Cold baselines
    REQUIRE(rt.reset_session_context().ok());
    auto cold = rt.generate(make_req(full_prompt, PrefixCachePolicy::Off, ""));
    REQUIRE(cold.ok());
    REQUIRE(cold.value().usage.cached_tokens == 0);
    REQUIRE_FALSE(cold.value().metrics.prefix_cache_reused);
    REQUIRE(cold.value().metrics.full_prefill_reason == "prefix_cache_disabled");
    REQUIRE_FALSE(cold.value().completion_token_ids.empty());

    REQUIRE(rt.reset_session_context().ok());
    auto cold_rewound = rt.generate(make_req(rewound_prompt, PrefixCachePolicy::Off, ""));
    REQUIRE(cold_rewound.ok());
    REQUIRE_FALSE(cold_rewound.value().completion_token_ids.empty());

    // 1. Exact prefix continuation parity
    REQUIRE(rt.reset_session_context().ok());
    auto seed = rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "mlx-b1"));
    REQUIRE(seed.ok());
    REQUIRE(seed.value().usage.cached_tokens == 0);
    REQUIRE_FALSE(seed.value().metrics.prefix_cache_reused);

    auto warm = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
    REQUIRE(warm.ok());
    REQUIRE(warm.value().usage.cached_tokens > 0);
    REQUIRE(warm.value().metrics.prefix_cache_reused);
    REQUIRE(warm.value().metrics.full_prefill_reason.empty());
    REQUIRE(warm.value().completion_token_ids == cold.value().completion_token_ids);

    // 2. Diverged prefix rewind parity (trim cached KV from full_prompt down to shared_prefix)
    auto warm_rewound = rt.generate(make_req(rewound_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
    REQUIRE(warm_rewound.ok());
    REQUIRE(warm_rewound.value().usage.cached_tokens > 0);
    REQUIRE(warm_rewound.value().metrics.prefix_cache_reused);
    REQUIRE(warm_rewound.value().completion_token_ids == cold_rewound.value().completion_token_ids);

    // 3. Invalidation matrix: Off, empty boundary, boundary change, reset_context, post-cancel, post-timeout
    {
        auto r_off = rt.generate(make_req(full_prompt, PrefixCachePolicy::Off, "mlx-b1"));
        REQUIRE(r_off.ok());
        REQUIRE(r_off.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_off.value().metrics.prefix_cache_reused);
        REQUIRE(r_off.value().metrics.full_prefill_reason == "prefix_cache_disabled");
        REQUIRE(r_off.value().completion_token_ids == cold.value().completion_token_ids);

        // Re-warm then empty boundary
        REQUIRE(rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "mlx-b1")).ok());
        auto r_empty_b = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, ""));
        REQUIRE(r_empty_b.ok());
        REQUIRE(r_empty_b.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_empty_b.value().metrics.prefix_cache_reused);
        REQUIRE(r_empty_b.value().metrics.full_prefill_reason == "no_session_boundary");
        REQUIRE(r_empty_b.value().completion_token_ids == cold.value().completion_token_ids);

        // Re-warm then change boundary
        REQUIRE(rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "mlx-b1")).ok());
        auto r_chg_b = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b2"));
        REQUIRE(r_chg_b.ok());
        REQUIRE(r_chg_b.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_chg_b.value().metrics.prefix_cache_reused);
        REQUIRE(r_chg_b.value().metrics.full_prefill_reason == "security_boundary_changed");
        REQUIRE(r_chg_b.value().completion_token_ids == cold.value().completion_token_ids);

        // Reset context clears cache
        REQUIRE(rt.reset_session_context().ok());
        auto r_rst = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
        REQUIRE(r_rst.ok());
        REQUIRE(r_rst.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_rst.value().metrics.prefix_cache_reused);
        REQUIRE(r_rst.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_rst.value().completion_token_ids == cold.value().completion_token_ids);

        // Post-cancel invalidates cache
        auto creq = make_req("Count slowly from 1 to 200 separated by commas: ", PrefixCachePolicy::SessionScoped, "mlx-b1");
        creq.sampling.max_tokens = 128;
        creq.stream = true;
        int deltas = 0;
        auto cr = rt.generate(creq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && ++deltas >= 3) {
                creq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(cr.ok());
        REQUIRE(cr.error().code == ErrorCode::Cancelled);

        auto r_post_cancel = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
        REQUIRE(r_post_cancel.ok());
        REQUIRE(r_post_cancel.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_post_cancel.value().metrics.prefix_cache_reused);
        REQUIRE(r_post_cancel.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_post_cancel.value().completion_token_ids == cold.value().completion_token_ids);

        // Post-timeout invalidates cache
        auto treq = make_req("Write a long detailed essay about European history: ", PrefixCachePolicy::SessionScoped, "mlx-b1");
        treq.sampling.max_tokens = 512;
        treq.timeout_ms = 15;
        auto tr = rt.generate(treq);
        REQUIRE_FALSE(tr.ok());
        REQUIRE((tr.error().code == ErrorCode::InferenceTimeout || tr.error().code == ErrorCode::QueueTimeout));

        auto r_post_to = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
        REQUIRE(r_post_to.ok());
        REQUIRE(r_post_to.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_post_to.value().metrics.prefix_cache_reused);
        REQUIRE(r_post_to.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_post_to.value().completion_token_ids == cold.value().completion_token_ids);
    }

    // 4. EOS & stop-sequence-terminated turn followed by continuation turn (committedTokens vs completionTokenIds invariant)
    {
        // 4a. EOS-terminated chat turn followed by turn-2 continuation
        REQUIRE(rt.reset_session_context().ok());
        GenerationRequest eos_t1;
        eos_t1.model = "qwen3-4b-mlx";
        eos_t1.messages = {{Role::User, "Reply with exactly one word: YES", {}, {}, {}, {}}};
        eos_t1.sampling.temperature = 0.0f;
        eos_t1.sampling.seed = 42U;
        eos_t1.sampling.max_tokens = 32;
        eos_t1.prefix_cache_policy = PrefixCachePolicy::SessionScoped;
        eos_t1.session_boundary_id = "mlx-eos";
        auto r_eos1 = rt.generate(eos_t1);
        REQUIRE(r_eos1.ok());
        REQUIRE(r_eos1.value().finish_reason == FinishReason::Stop);

        GenerationRequest eos_t2 = eos_t1;
        eos_t2.messages.push_back({Role::Assistant, r_eos1.value().text, {}, {}, {}, {}});
        eos_t2.messages.push_back({Role::User, "Now reply with one word: NO", {}, {}, {}, {}});
        auto r_eos2_warm = rt.generate(eos_t2);
        REQUIRE(r_eos2_warm.ok());
        REQUIRE(r_eos2_warm.value().usage.cached_tokens > 0);
        REQUIRE(r_eos2_warm.value().metrics.prefix_cache_reused);

        eos_t2.prefix_cache_policy = PrefixCachePolicy::Off;
        eos_t2.session_boundary_id.clear();
        auto r_eos2_cold = rt.generate(eos_t2);
        REQUIRE(r_eos2_cold.ok());
        REQUIRE(r_eos2_warm.value().completion_token_ids == r_eos2_cold.value().completion_token_ids);

        // 4b. Stop-sequence-terminated turn followed by continuation
        REQUIRE(rt.reset_session_context().ok());
        auto st1 = make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "mlx-stop");
        st1.sampling.max_tokens = 24;
        st1.sampling.stop_sequences = {" "};
        auto r_st1 = rt.generate(st1);
        REQUIRE(r_st1.ok());
        REQUIRE(r_st1.value().finish_reason == FinishReason::Stop);

        const std::string cont_prompt = shared_prefix + r_st1.value().text + " Next sentence.";
        auto r_st2_warm = rt.generate(make_req(cont_prompt, PrefixCachePolicy::SessionScoped, "mlx-stop"));
        REQUIRE(r_st2_warm.ok());
        REQUIRE(r_st2_warm.value().usage.cached_tokens > 0);
        REQUIRE(r_st2_warm.value().metrics.prefix_cache_reused);

        auto r_st2_cold = rt.generate(make_req(cont_prompt, PrefixCachePolicy::Off, ""));
        REQUIRE(r_st2_cold.ok());
        REQUIRE(r_st2_warm.value().completion_token_ids == r_st2_cold.value().completion_token_ids);
    }

    // 5. Penalty parity (repeat_penalty != 1.0, frequency_penalty != 0.0, presence_penalty != 0.0)
    {
        auto make_pen_req = [&](const std::string& prompt, PrefixCachePolicy policy, const std::string& boundary) {
            auto r = make_req(prompt, policy, boundary);
            r.sampling.repeat_penalty = 1.25f;
            r.sampling.frequency_penalty = 0.4f;
            r.sampling.presence_penalty = 0.3f;
            r.sampling.repeat_last_n = 64;
            return r;
        };

        REQUIRE(rt.reset_session_context().ok());
        auto pen_cold = rt.generate(make_pen_req(full_prompt, PrefixCachePolicy::Off, ""));
        REQUIRE(pen_cold.ok());
        REQUIRE_FALSE(pen_cold.value().completion_token_ids.empty());

        REQUIRE(rt.reset_session_context().ok());
        REQUIRE(rt.generate(make_pen_req(shared_prefix, PrefixCachePolicy::SessionScoped, "mlx-pen")).ok());
        auto pen_warm = rt.generate(make_pen_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-pen"));
        REQUIRE(pen_warm.ok());
        REQUIRE(pen_warm.value().usage.cached_tokens > 0);
        REQUIRE(pen_warm.value().metrics.prefix_cache_reused);
        REQUIRE(pen_warm.value().completion_token_ids == pen_cold.value().completion_token_ids);
    }

    // 6. Post-unload + reload invalidates cache
    REQUIRE(rt.unload_model().ok());
    REQUIRE(rt.load_model("qwen3-4b-mlx", cfg.to_load_options(), true).ok());
    auto r_reloaded = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "mlx-b1"));
    REQUIRE(r_reloaded.ok());
    REQUIRE(r_reloaded.value().usage.cached_tokens == 0);
    REQUIRE_FALSE(r_reloaded.value().metrics.prefix_cache_reused);
    REQUIRE(r_reloaded.value().metrics.full_prefill_reason == "cold_kv_cache");
    REQUIRE(r_reloaded.value().completion_token_ids == cold.value().completion_token_ids);

    REQUIRE(rt.unload_model().ok());
    rt.shutdown();
}

TEST_CASE("MLX structured outputs, invalid schema/GBNF rejection, guided cancellation recovery, and override_template", "[integration][mlx][structured]") {
    if (!kHasMlxSupport) {
        SKIP("Built without MLX support");
    }
    const std::string mlx_dir = find_test_mlx();
    if (mlx_dir.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no MLX test model was found");
        }
        SKIP("No local MLX test model found (set LLMINFER_TEST_MLX_MODEL)");
    }

    AppConfig cfg;
    cfg.runtime.backend = BackendType::MLX;
    cfg.model.path = mlx_dir;
    cfg.model.alias = "qwen3-4b-mlx";
    cfg.model.context_size = 4096;

    InferenceRuntime rt(cfg);
    REQUIRE(rt.load_model("qwen3-4b-mlx", cfg.to_load_options(), true).ok());

    const auto caps = rt.status().backend_capabilities;
    REQUIRE(caps.supports_prefix_cache);
    REQUIRE(caps.supports_structured_output);
    REQUIRE(caps.supports_native_json_schema);
    REQUIRE_FALSE(caps.supports_grammar);

    // 1. response_format_json = true produces valid JSON object
    {
        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.messages = {{Role::User, "Return a JSON object with keys city and country for Prague.", {}, {}, {}, {}}};
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 64;
        req.sampling.response_format_json = true;
        auto res = rt.generate(req);
        REQUIRE(res.ok());
        auto parsed = nlohmann::json::parse(res.value().text);
        REQUIRE(parsed.is_object());
    }

    // 2. json_schema (required + optional + enum + const + nested object/array)
    {
        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.messages = {{Role::User, "Return a weather report JSON for Prague with sunny status and 22C.", {}, {}, {}, {}}};
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 128;
        req.sampling.json_schema = R"({
            "type": "object",
            "properties": {
                "kind": {"const": "weather"},
                "city": {"type": "string"},
                "status": {"type": "string", "enum": ["sunny", "cloudy", "rainy"]},
                "metrics": {
                    "type": "object",
                    "properties": {
                        "temp_c": {"type": "integer"},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["temp_c"]
                },
                "note": {"type": "string"}
            },
            "required": ["kind", "city", "status", "metrics"],
            "additionalProperties": false
        })";
        auto res = rt.generate(req);
        REQUIRE(res.ok());
        auto j = nlohmann::json::parse(res.value().text);
        REQUIRE(j.is_object());
        REQUIRE(j["kind"] == "weather");
        REQUIRE(j["city"].is_string());
        REQUIRE((j["status"] == "sunny" || j["status"] == "cloudy" || j["status"] == "rainy"));
        REQUIRE(j["metrics"].is_object());
        REQUIRE(j["metrics"]["temp_c"].is_number_integer());
    }

    // 3. Invalid schema & raw gbnf_grammar return ErrorCode::InvalidArgument
    {
        GenerationRequest bad_schema;
        bad_schema.model = "qwen3-4b-mlx";
        bad_schema.messages = {{Role::User, "Hi", {}, {}, {}, {}}};
        bad_schema.sampling.max_tokens = 16;
        bad_schema.sampling.json_schema = R"({"type":42})";
        auto r1 = rt.generate(bad_schema);
        REQUIRE_FALSE(r1.ok());
        REQUIRE(r1.error().code == ErrorCode::InvalidArgument);

        GenerationRequest raw_gbnf;
        raw_gbnf.model = "qwen3-4b-mlx";
        raw_gbnf.messages = {{Role::User, "Hi", {}, {}, {}, {}}};
        raw_gbnf.sampling.max_tokens = 16;
        raw_gbnf.sampling.gbnf_grammar = "root ::= \"ok\"";
        auto r2 = rt.generate(raw_gbnf);
        REQUIRE_FALSE(r2.ok());
        REQUIRE(r2.error().code == ErrorCode::InvalidArgument);
    }

    // 4. Mid-generation cancellation during MLX guided generation recovers cleanly
    {
        GenerationRequest greq;
        greq.model = "qwen3-4b-mlx";
        greq.messages = {{Role::User, "Generate a JSON object containing a list of 30 European cities with detailed descriptions.", {}, {}, {}, {}}};
        greq.sampling.temperature = 0.0f;
        greq.sampling.max_tokens = 256;
        greq.sampling.json_schema = R"({
            "type": "object",
            "properties": {
                "cities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "summary": {"type": "string"}
                        },
                        "required": ["name", "summary"]
                    }
                }
            },
            "required": ["cities"]
        })";
        greq.stream = true;

        int chunks = 0;
        auto gr = rt.generate(greq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && ++chunks >= 2) {
                greq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(gr.ok());
        REQUIRE(gr.error().code == ErrorCode::Cancelled);
        REQUIRE(rt.is_ready());

        // Recovery with both normal and guided generation
        GenerationRequest rec;
        rec.model = "qwen3-4b-mlx";
        rec.messages = {{Role::User, "Return {\"ok\":true}.", {}, {}, {}, {}}};
        rec.sampling.temperature = 0.0f;
        rec.sampling.max_tokens = 32;
        rec.sampling.json_schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
        auto rr = rt.generate(rec);
        REQUIRE(rr.ok());
        REQUIRE(nlohmann::json::parse(rr.value().text)["ok"].is_boolean());
    }

    // 5. Literal Jinja override_template honored + invalid Jinja returns an error
    {
        auto load_opts_good = cfg.to_load_options();
        load_opts_good.chat_template_override =
            "{% for m in messages %}[{{ m.role }}]={{ m.content }}|{% endfor %}{% if add_generation_prompt %}[assistant]={% endif %}";
        REQUIRE(rt.unload_model().ok());
        REQUIRE(rt.load_model("qwen3-4b-mlx", load_opts_good, true).ok());

        GenerationRequest req;
        req.model = "qwen3-4b-mlx";
        req.messages = {{Role::User, "Hi", {}, {}, {}, {}}};
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 8;
        auto res = rt.generate(req);
        REQUIRE(res.ok());
        REQUIRE(res.value().template_used == "custom-template");
        REQUIRE(res.value().template_selection_reason.find("explicit_override") != std::string::npos);

        // Invalid Jinja string passed via ModelLoadOptions::chat_template_override triggers an error on count_tokens/generate
        auto load_opts_bad = cfg.to_load_options();
        load_opts_bad.chat_template_override = "{% if broken {{ unclosed";
        REQUIRE(rt.unload_model().ok());
        REQUIRE(rt.load_model("qwen3-4b-mlx", load_opts_bad, true).ok());
        auto bad_cnt = rt.count_tokens({{Role::User, "Hi", {}, {}, {}, {}}});
        REQUIRE_FALSE(bad_cnt.ok());
        REQUIRE(bad_cnt.error().code == ErrorCode::InvalidArgument);
    }

    REQUIRE(rt.unload_model().ok());
    rt.shutdown();
}
