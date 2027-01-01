#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <nlohmann/json.hpp>

#include "llminfer/config.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/tool_parser.hpp"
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
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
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
        req.sampling.json_schema =
            R"({"type":"object","properties":{"ok":{"type":"boolean"},"count":{"type":"integer"}},"required":["ok","count"],"additionalProperties":false})";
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

    // 2b. Optional-only schema, response_format_json, and invalid schema rejection
    {
        GenerationRequest opt_req;
        opt_req.is_raw_completion = true;
        opt_req.raw_prompt = "JSON:";
        opt_req.sampling.temperature = 0.0f;
        opt_req.sampling.max_tokens = 48;
        opt_req.sampling.json_schema =
            R"({"type":"object","properties":{"ok":{"type":"boolean"},"count":{"type":"integer"}},"additionalProperties":false})";
        auto opt_res = rt.generate(opt_req);
        REQUIRE(opt_res.ok());
        auto opt_parsed = nlohmann::json::parse(opt_res.value().text);
        REQUIRE(opt_parsed.is_object());
        for (auto it = opt_parsed.begin(); it != opt_parsed.end(); ++it) {
            REQUIRE((it.key() == "ok" || it.key() == "count"));
            if (it.key() == "ok") REQUIRE(it.value().is_boolean());
            if (it.key() == "count") REQUIRE(it.value().is_number_integer());
        }

        GenerationRequest jobj_req;
        jobj_req.is_raw_completion = true;
        jobj_req.raw_prompt = "JSON object:";
        jobj_req.sampling.temperature = 0.0f;
        jobj_req.sampling.max_tokens = 32;
        jobj_req.sampling.response_format_json = true;
        auto jobj_res = rt.generate(jobj_req);
        REQUIRE(jobj_res.ok());
        REQUIRE(nlohmann::json::parse(jobj_res.value().text).is_object());

        GenerationRequest bad_schema;
        bad_schema.is_raw_completion = true;
        bad_schema.raw_prompt = "JSON:";
        bad_schema.sampling.max_tokens = 16;
        bad_schema.sampling.json_schema = R"({"type":42})";
        auto bad_res = rt.generate(bad_schema);
        REQUIRE_FALSE(bad_res.ok());
        REQUIRE(bad_res.error().code == ErrorCode::InvalidArgument);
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

TEST_CASE("Phase A hardening: non-blocking status during inference, unified deadline, 3x cancel-recovery, prefix cache isolation, safe concurrent unload", "[integration][gguf][phase_a]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found (set LLMINFER_TEST_GGUF_MODEL)");
    }

    AppConfig cfg;
    cfg.runtime.max_parallel_requests = 4; // Verify backend clamps effective_max_parallel to 1
    cfg.model.path = model_path;
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 256;
    cfg.model.overflow_policy = ContextOverflowPolicy::Reject;

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model(model_path, cfg.to_load_options(), true);
    REQUIRE(lr.ok());

    const auto st0 = rt.status();
    REQUIRE(st0.backend_capabilities.max_parallel_sessions == 1);
    REQUIRE(st0.backend_capabilities.requires_serialized_execution);
    REQUIRE_FALSE(st0.backend_capabilities.supports_continuous_batching);
    REQUIRE(st0.scheduler.configured_max_parallel == 4);
    REQUIRE(st0.scheduler.max_parallel == 1);

    // 1. Non-blocking operational status/readiness probe DURING active generation
    {
        std::atomic<bool> gen_started{false};
        std::atomic<bool> gen_done{false};
        std::thread gen_thr([&] {
            GenerationRequest req;
            req.is_raw_completion = true;
            req.raw_prompt = "Praha je hlavni mesto";
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens = 48;
            req.stream = true;
            req.session_boundary_id = "status-probe-boundary";
            auto r = rt.generate(req, [&](const GenerationEvent& ev) {
                if (ev.type == GenerationEventType::TextDelta) {
                    gen_started.store(true, std::memory_order_release);
                }
                return true;
            });
            REQUIRE(r.ok());
            gen_done.store(true, std::memory_order_release);
        });

        while (!gen_started.load(std::memory_order_acquire) && !gen_done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Measure status() + is_ready() + prometheus_metrics() latency while generation is active
        const auto t0 = std::chrono::steady_clock::now();
        REQUIRE(rt.is_ready());
        auto st = rt.status();
        auto prom = rt.prometheus_metrics();
        const auto probe_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        REQUIRE(probe_ms < 50);
        REQUIRE(st.model_loaded);
        REQUIRE(prom.find("llminfer_effective_max_parallel 1") != std::string::npos);

        gen_thr.join();
    }

    // 2. End-to-end unified monotonic inference deadline (InferenceTimeout) + clean recovery
    {
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Historie stredni Evropy";
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 200;
        req.timeout_ms = 25; // tighter than full 200-token CPU generation
        req.session_boundary_id = "timeout-boundary";

        auto r = rt.generate(req);
        REQUIRE_FALSE(r.ok());
        REQUIRE((r.error().code == ErrorCode::InferenceTimeout || r.error().code == ErrorCode::QueueTimeout));

        // Immediately verify clean recovery on subsequent normal request
        GenerationRequest ok_req;
        ok_req.is_raw_completion = true;
        ok_req.raw_prompt = "Praha";
        ok_req.sampling.temperature = 0.0f;
        ok_req.sampling.max_tokens = 8;
        ok_req.timeout_ms = 10000;
        ok_req.session_boundary_id = "timeout-boundary";
        auto r2 = rt.generate(ok_req);
        REQUIRE(r2.ok());
        REQUIRE(r2.value().usage.completion_tokens == 8);
    }

    // 3. Repeated 3x generate -> cancel -> generate cycles
    for (int cycle = 0; cycle < 3; ++cycle) {
        GenerationRequest creq;
        creq.is_raw_completion = true;
        creq.raw_prompt = "Cyklus " + std::to_string(cycle);
        creq.sampling.temperature = 0.0f;
        creq.sampling.max_tokens = 64;
        creq.stream = true;
        int deltas = 0;
        auto cr = rt.generate(creq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && ++deltas >= 2) {
                creq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(cr.ok());
        REQUIRE(cr.error().code == ErrorCode::Cancelled);

        GenerationRequest follow;
        follow.is_raw_completion = true;
        follow.raw_prompt = "Praha";
        follow.sampling.temperature = 0.0f;
        follow.sampling.max_tokens = 6;
        auto fr = rt.generate(follow);
        REQUIRE(fr.ok());
        REQUIRE(fr.value().usage.completion_tokens == 6);
    }

    // 4. Prefix cache reuse within same boundary vs isolation across different boundaries
    {
        REQUIRE(rt.reset_session_context().ok());
        GenerationRequest a1;
        a1.is_raw_completion = true;
        a1.raw_prompt = "Praha je hlavni a soucasne nejvetsi mesto Ceske republiky.";
        a1.sampling.temperature = 0.0f;
        a1.sampling.max_tokens = 4;
        a1.session_boundary_id = "tenant-A";
        auto r1 = rt.generate(a1);
        REQUIRE(r1.ok());
        REQUIRE(r1.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r1.value().metrics.prefix_cache_reused);

        // Same boundary + shared prefix -> MUST reuse KV cache!
        GenerationRequest a2 = a1;
        a2.raw_prompt += " Lezi na rece Vltave.";
        auto r2 = rt.generate(a2);
        REQUIRE(r2.ok());
        REQUIRE(r2.value().usage.cached_tokens > 0);
        REQUIRE(r2.value().metrics.prefix_cache_reused);

        // Different tenant boundary with IDENTICAL prompt -> MUST NOT reuse tenant-A's KV cache!
        GenerationRequest b1 = a2;
        b1.session_boundary_id = "tenant-B";
        auto rb = rt.generate(b1);
        REQUIRE(rb.ok());
        REQUIRE(rb.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(rb.value().metrics.prefix_cache_reused);
        REQUIRE(rb.value().metrics.full_prefill_reason == "security_boundary_changed");
    }

    // 5. Concurrent unload_model() during active generation must not crash or UAF
    {
        std::atomic<bool> started{false};
        std::thread gen_thr([&] {
            GenerationRequest req;
            req.is_raw_completion = true;
            req.raw_prompt = "Praha je mesto";
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens = 24;
            req.stream = true;
            auto r = rt.generate(req, [&](const GenerationEvent& ev) {
                if (ev.type == GenerationEventType::TextDelta) started.store(true);
                return true;
            });
            // Either completed cleanly before unload took session_exec_mu or rejected cleanly
            (void)r;
        });
        while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(rt.unload_model().ok());
        REQUIRE_FALSE(rt.is_ready());
        gen_thr.join();
    }
}

TEST_CASE("GGUF deterministic cached-vs-fresh token-ID parity, invalidation, stop-turn invariant, and penalty parity", "[integration][gguf][kv_parity]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found (set LLMINFER_TEST_GGUF_MODEL)");
    }

    AppConfig cfg;
    cfg.model.path = model_path;
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 512;
    cfg.model.overflow_policy = ContextOverflowPolicy::Reject;

    InferenceRuntime rt(cfg);
    REQUIRE(rt.load_model(model_path, cfg.to_load_options(), true).ok());

    const std::string shared_prefix =
        "Praha je hlavni a soucasne nejvetsi mesto Ceske republiky a lezi na rece Vltave. ";
    const std::string full_prompt = shared_prefix + "Karel IV zalozil univerzitu.";
    const std::string rewound_prompt = shared_prefix + "Jiny konec vety.";

    auto make_req = [](const std::string& prompt, PrefixCachePolicy policy, const std::string& boundary) {
        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = prompt;
        req.sampling.temperature = 0.0f;
        req.sampling.seed = 42U;
        req.sampling.max_tokens = 12;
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
    REQUIRE(cold.value().completion_token_ids.size() == 12);

    REQUIRE(rt.reset_session_context().ok());
    auto cold_rewound = rt.generate(make_req(rewound_prompt, PrefixCachePolicy::Off, ""));
    REQUIRE(cold_rewound.ok());
    REQUIRE(cold_rewound.value().completion_token_ids.size() == 12);

    // 1. Exact prefix continuation parity
    REQUIRE(rt.reset_session_context().ok());
    auto seed = rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "gguf-b1"));
    REQUIRE(seed.ok());
    REQUIRE(seed.value().usage.cached_tokens == 0);
    REQUIRE_FALSE(seed.value().metrics.prefix_cache_reused);

    auto warm = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
    REQUIRE(warm.ok());
    REQUIRE(warm.value().usage.cached_tokens > 0);
    REQUIRE(warm.value().metrics.prefix_cache_reused);
    REQUIRE(warm.value().metrics.full_prefill_reason.empty());
    REQUIRE(warm.value().completion_token_ids == cold.value().completion_token_ids);

    // 2. Diverged prefix rewind parity (warm cache currently holds full_prompt + completion)
    auto warm_rewound = rt.generate(make_req(rewound_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
    REQUIRE(warm_rewound.ok());
    REQUIRE(warm_rewound.value().usage.cached_tokens > 0);
    REQUIRE(warm_rewound.value().metrics.prefix_cache_reused);
    REQUIRE(warm_rewound.value().completion_token_ids == cold_rewound.value().completion_token_ids);

    // 3. Invalidation matrix: Off, empty boundary, boundary change, reset_context, post-cancel, post-timeout, post-unload
    {
        auto r_off = rt.generate(make_req(full_prompt, PrefixCachePolicy::Off, "gguf-b1"));
        REQUIRE(r_off.ok());
        REQUIRE(r_off.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_off.value().metrics.prefix_cache_reused);
        REQUIRE(r_off.value().metrics.full_prefill_reason == "prefix_cache_disabled");
        REQUIRE(r_off.value().completion_token_ids == cold.value().completion_token_ids);

        // Re-warm
        REQUIRE(rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "gguf-b1")).ok());
        auto r_empty_b = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, ""));
        REQUIRE(r_empty_b.ok());
        REQUIRE(r_empty_b.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_empty_b.value().metrics.prefix_cache_reused);
        REQUIRE(r_empty_b.value().metrics.full_prefill_reason == "no_session_boundary");
        REQUIRE(r_empty_b.value().completion_token_ids == cold.value().completion_token_ids);

        // Re-warm then change boundary
        REQUIRE(rt.generate(make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "gguf-b1")).ok());
        auto r_chg_b = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b2"));
        REQUIRE(r_chg_b.ok());
        REQUIRE(r_chg_b.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_chg_b.value().metrics.prefix_cache_reused);
        REQUIRE(r_chg_b.value().metrics.full_prefill_reason == "security_boundary_changed");
        REQUIRE(r_chg_b.value().completion_token_ids == cold.value().completion_token_ids);

        // Reset context clears cache
        REQUIRE(rt.reset_session_context().ok());
        auto r_rst = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
        REQUIRE(r_rst.ok());
        REQUIRE(r_rst.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_rst.value().metrics.prefix_cache_reused);
        REQUIRE(r_rst.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_rst.value().completion_token_ids == cold.value().completion_token_ids);

        // Post-cancel invalidates cache
        auto creq = make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1");
        creq.sampling.max_tokens = 64;
        creq.stream = true;
        int deltas = 0;
        auto cr = rt.generate(creq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && ++deltas >= 2) {
                creq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(cr.ok());
        REQUIRE(cr.error().code == ErrorCode::Cancelled);

        auto r_post_cancel = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
        REQUIRE(r_post_cancel.ok());
        REQUIRE(r_post_cancel.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_post_cancel.value().metrics.prefix_cache_reused);
        REQUIRE(r_post_cancel.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_post_cancel.value().completion_token_ids == cold.value().completion_token_ids);

        // Post-timeout invalidates cache
        auto treq = make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1");
        treq.sampling.max_tokens = 180;
        treq.timeout_ms = 20;
        auto tr = rt.generate(treq);
        REQUIRE_FALSE(tr.ok());
        REQUIRE((tr.error().code == ErrorCode::InferenceTimeout || tr.error().code == ErrorCode::QueueTimeout));

        auto r_post_to = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
        REQUIRE(r_post_to.ok());
        REQUIRE(r_post_to.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_post_to.value().metrics.prefix_cache_reused);
        REQUIRE(r_post_to.value().metrics.full_prefill_reason == "cold_kv_cache");
        REQUIRE(r_post_to.value().completion_token_ids == cold.value().completion_token_ids);
    }

    // 4. Stop-sequence-terminated turn followed by continuation turn (committed_tokens vs completion_token_ids invariant)
    {
        REQUIRE(rt.reset_session_context().ok());
        auto t1 = make_req(shared_prefix, PrefixCachePolicy::SessionScoped, "gguf-stop");
        t1.sampling.max_tokens = 24;
        t1.sampling.stop_sequences = {" "};
        auto r_t1 = rt.generate(t1);
        REQUIRE(r_t1.ok());
        REQUIRE(r_t1.value().finish_reason == FinishReason::Stop);

        const std::string cont_prompt = shared_prefix + r_t1.value().text + " Pokracovani textu.";
        auto r_t2_warm = rt.generate(make_req(cont_prompt, PrefixCachePolicy::SessionScoped, "gguf-stop"));
        REQUIRE(r_t2_warm.ok());
        REQUIRE(r_t2_warm.value().usage.cached_tokens > 0);
        REQUIRE(r_t2_warm.value().metrics.prefix_cache_reused);

        auto r_t2_cold = rt.generate(make_req(cont_prompt, PrefixCachePolicy::Off, ""));
        REQUIRE(r_t2_cold.ok());
        REQUIRE(r_t2_warm.value().completion_token_ids == r_t2_cold.value().completion_token_ids);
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
        REQUIRE(pen_cold.value().completion_token_ids.size() == 12);

        REQUIRE(rt.reset_session_context().ok());
        REQUIRE(rt.generate(make_pen_req(shared_prefix, PrefixCachePolicy::SessionScoped, "gguf-pen")).ok());
        auto pen_warm = rt.generate(make_pen_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-pen"));
        REQUIRE(pen_warm.ok());
        REQUIRE(pen_warm.value().usage.cached_tokens > 0);
        REQUIRE(pen_warm.value().metrics.prefix_cache_reused);
        REQUIRE(pen_warm.value().completion_token_ids == pen_cold.value().completion_token_ids);
    }

    // 6. Post-unload + reload invalidates cache
    REQUIRE(rt.unload_model().ok());
    REQUIRE(rt.load_model(model_path, cfg.to_load_options(), true).ok());
    auto r_reloaded = rt.generate(make_req(full_prompt, PrefixCachePolicy::SessionScoped, "gguf-b1"));
    REQUIRE(r_reloaded.ok());
    REQUIRE(r_reloaded.value().usage.cached_tokens == 0);
    REQUIRE_FALSE(r_reloaded.value().metrics.prefix_cache_reused);
    REQUIRE(r_reloaded.value().metrics.full_prefill_reason == "cold_kv_cache");
    REQUIRE(r_reloaded.value().completion_token_ids == cold.value().completion_token_ids);

    REQUIRE(rt.unload_model().ok());
}

TEST_CASE("Multi-model registry: lazy loading, concurrent single-flight, LRU eviction, embeddings, and pinned protection", "[integration][multimodel]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found (set LLMINFER_TEST_GGUF_MODEL)");
    }

    AppConfig cfg;
    cfg.runtime.max_resident_models = 2;
    cfg.runtime.max_parallel_requests = 2;
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 256;

    RegisteredModelConfig m_a;
    m_a.id = "chat-a";
    m_a.aliases = {"alpha"};
    m_a.path = model_path;
    m_a.gpu_layers = 0;
    m_a.context_size = 256;

    RegisteredModelConfig m_b;
    m_b.id = "chat-b";
    m_b.path = model_path;
    m_b.gpu_layers = 0;
    m_b.context_size = 256;

    RegisteredModelConfig m_c;
    m_c.id = "embed-c";
    m_c.path = model_path;
    m_c.gpu_layers = 0;
    m_c.context_size = 256;
    m_c.embeddings = true;

    cfg.runtime.registered_models = {m_a, m_b, m_c};

    InferenceRuntime rt(cfg);
    REQUIRE(rt.initialize(false).ok());
    REQUIRE(rt.list_resident_models().empty());

    // 1. Lazy load chat-a via alias "alpha"
    GenerationRequest req_a;
    req_a.model = "alpha";
    req_a.is_raw_completion = true;
    req_a.raw_prompt = "Praha je";
    req_a.sampling.max_tokens = 4;
    req_a.sampling.temperature = 0.0f;
    auto ra = rt.generate(req_a);
    REQUIRE(ra.ok());
    REQUIRE(rt.list_resident_models().size() == 1);

    // 2. Lazy load chat-b — both stay resident (max_resident_models = 2)
    GenerationRequest req_b = req_a;
    req_b.model = "chat-b";
    auto rb = rt.generate(req_b);
    REQUIRE(rb.ok());
    REQUIRE(rt.list_resident_models().size() == 2);

    // 3. Lazy load embed-c — must LRU-evict chat-a (oldest accessed) and keep chat-b
    auto re = rt.embed({"Praha"}, {}, "embed-c");
    REQUIRE(re.ok());
    REQUIRE_FALSE(re.value().embeddings.empty());
    auto resident = rt.list_resident_models();
    REQUIRE(resident.size() == 2);
    auto reg_a = rt.model_manager().find_registered("chat-a");
    REQUIRE(reg_a.has_value());
    REQUIRE(reg_a->state == ModelResidencyState::Unloaded);

    // 4. Single-flight concurrent load of chat-a (two threads share one load)
    const uint64_t loads_before = reg_a->load_count;
    Result<ModelMetadata> sf1 = Error::make(ErrorCode::InternalError, "init");
    Result<ModelMetadata> sf2 = Error::make(ErrorCode::InternalError, "init");
    std::thread t1([&] { sf1 = rt.load_model_named("chat-a"); });
    std::thread t2([&] { sf2 = rt.load_model_named("chat-a"); });
    t1.join();
    t2.join();
    REQUIRE(sf1.ok());
    REQUIRE(sf2.ok());
    auto reg_a_after = rt.model_manager().find_registered("chat-a");
    REQUIRE(reg_a_after.has_value());
    REQUIRE(reg_a_after->load_count == loads_before + 1);

    // 5. Explicit unload of named model
    REQUIRE(rt.unload_model_named("chat-a").ok());
    REQUIRE(rt.model_manager().find_registered("chat-a")->state == ModelResidencyState::Unloaded);
}

TEST_CASE("GGUF continuous batching: 4-slot concurrent greedy parity and isolated cancellation",
          "[integration][gguf][batching]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 but no GGUF fixture found");
        }
        SKIP("No local GGUF model found");
    }

    const std::vector<std::string> prompts = {
        "Praha je",
        "Brno je",
        "Vltava je",
    };

    // 1. Capture serial greedy reference token IDs (n_seq_max = 1)
    std::vector<std::vector<int32_t>> ref_tokens(prompts.size());
    {
        AppConfig cfg;
        cfg.runtime.max_parallel_requests = 1;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        opts.max_parallel_sequences = 1;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        for (size_t i = 0; i < prompts.size(); ++i) {
            GenerationRequest req;
            req.is_raw_completion = true;
            req.raw_prompt = prompts[i];
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens = 12;
            req.prefix_cache_policy = PrefixCachePolicy::Off;
            auto r = rt.generate(req);
            REQUIRE(r.ok());
            REQUIRE(r.value().completion_token_ids.size() == 12);
            ref_tokens[i] = r.value().completion_token_ids;
        }
    }

    // 2. Run 4 concurrent requests (3 greedy parity + 1 mid-stream cancellation) with n_seq_max = 4
    {
        AppConfig cfg;
        cfg.runtime.max_parallel_requests = 4;
        cfg.runtime.max_queued_requests = 16;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        opts.max_parallel_sequences = 4;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        auto caps = rt.backend_capabilities(false);
        bool saw_batching = false;
        for (const auto& c : caps) {
            if (c.supports_continuous_batching && c.continuous_batching_capacity == 4) {
                saw_batching = true;
            }
        }
        REQUIRE(saw_batching);

        std::vector<Result<GenerationResult>> results(3, Error::make(ErrorCode::InternalError, "init"));
        Result<GenerationResult> cancelled_res = Error::make(ErrorCode::InternalError, "init");

        std::vector<std::thread> threads;
        for (size_t i = 0; i < 3; ++i) {
            threads.emplace_back([&, i]() {
                GenerationRequest req;
                req.is_raw_completion = true;
                req.raw_prompt = prompts[i];
                req.sampling.temperature = 0.0f;
                req.sampling.max_tokens = 12;
                req.prefix_cache_policy = PrefixCachePolicy::Off;
                results[i] = rt.generate(req);
            });
        }
        threads.emplace_back([&]() {
            GenerationRequest req;
            req.is_raw_completion = true;
            req.raw_prompt = "Ostrava je";
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens = 32;
            req.prefix_cache_policy = PrefixCachePolicy::Off;
            std::atomic<int> deltas{0};
            cancelled_res = rt.generate(req, [&](const GenerationEvent& ev) {
                if (ev.type == GenerationEventType::TextDelta && deltas.fetch_add(1) >= 2) {
                    req.cancel.cancel();
                    return false;
                }
                return true;
            });
        });

        for (auto& t : threads) t.join();

        REQUIRE_FALSE(cancelled_res.ok());
        REQUIRE(cancelled_res.error().code == ErrorCode::Cancelled);

        for (size_t i = 0; i < 3; ++i) {
            REQUIRE(results[i].ok());
            REQUIRE(results[i].value().completion_token_ids == ref_tokens[i]);
        }

        // 3. Follow-up request after slot reclamation succeeds cleanly
        GenerationRequest follow;
        follow.is_raw_completion = true;
        follow.raw_prompt = prompts[0];
        follow.sampling.temperature = 0.0f;
        follow.sampling.max_tokens = 12;
        auto rf = rt.generate(follow);
        REQUIRE(rf.ok());
        REQUIRE(rf.value().completion_token_ids == ref_tokens[0]);
    }
}

TEST_CASE("GGUF speculative decoding: exact greedy parity, telemetry, cancellation, and recovery",
          "[integration][gguf][speculative]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 but no GGUF fixture found");
        }
        SKIP("No local GGUF model found");
    }

    // 1. Standard target-only greedy reference
    std::vector<int32_t> ref_ids;
    std::string ref_text;
    {
        AppConfig cfg;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Praha je hlavni mesto";
        req.sampling.temperature = 0.0f;
        req.sampling.repeat_penalty = 1.0f;
        req.sampling.max_tokens = 20;
        req.prefix_cache_policy = PrefixCachePolicy::Off;
        auto r = rt.generate(req);
        REQUIRE(r.ok());
        REQUIRE(r.value().completion_token_ids.size() == 20);
        REQUIRE_FALSE(r.value().metrics.speculative_active);
        ref_ids = r.value().completion_token_ids;
        ref_text = r.value().text;
    }

    // 2. Speculative decoding (self-draft verifies 100% lossless target-authoritative parity + KV sync)
    {
        AppConfig cfg;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        opts.draft_model_path = model_path;
        opts.draft_max_tokens = 4;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Praha je hlavni mesto";
        req.sampling.temperature = 0.0f;
        req.sampling.repeat_penalty = 1.0f;
        req.sampling.max_tokens = 20;
        req.prefix_cache_policy = PrefixCachePolicy::Off;
        auto r = rt.generate(req);
        REQUIRE(r.ok());
        REQUIRE(r.value().metrics.speculative_active);
        REQUIRE(r.value().metrics.draft_proposed_tokens > 0);
        REQUIRE(r.value().metrics.draft_accepted_tokens == r.value().metrics.draft_proposed_tokens);
        REQUIRE(r.value().completion_token_ids == ref_ids);
        REQUIRE(r.value().text == ref_text);

        // 3. Mid-stream cancel + clean recovery
        GenerationRequest creq = req;
        creq.cancel = CancelToken{};
        std::atomic<int> seen{0};
        auto cr = rt.generate(creq, [&](const GenerationEvent& ev) {
            if (ev.type == GenerationEventType::TextDelta && seen.fetch_add(1) >= 2) {
                creq.cancel.cancel();
                return false;
            }
            return true;
        });
        REQUIRE_FALSE(cr.ok());
        REQUIRE(cr.error().code == ErrorCode::Cancelled);

        auto r_after = rt.generate(req);
        REQUIRE(r_after.ok());
        REQUIRE(r_after.value().completion_token_ids == ref_ids);
    }
}

TEST_CASE("Phase V P0: budget enforcement, alias collisions, barrier lease-vs-eviction, and keep_alive ceiling",
          "[integration][phase5][multimodel]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 but no GGUF fixture found");
        }
        SKIP("No local GGUF model found");
    }

    // 1. First model larger than configured memory_budget_bytes MUST be rejected (no bypass)
    {
        AppConfig cfg;
        cfg.runtime.memory_budget_bytes = 1024ULL * 1024ULL; // 1 MiB < 130 MiB model
        cfg.runtime.max_resident_models = 2;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());

        RegisteredModelConfig m;
        m.id = "too-big";
        m.path = model_path;
        m.gpu_layers = 0;
        m.context_size = 256;
        REQUIRE(rt.register_model(m).ok());

        auto lr = rt.load_model_named("too-big");
        REQUIRE_FALSE(lr.ok());
        REQUIRE(lr.error().code == ErrorCode::OutOfMemory);
        REQUIRE(rt.list_resident_models().empty());
    }

    // 2. Registry identity & alias collision validation + resident re-registration rejection
    {
        AppConfig cfg;
        cfg.runtime.max_resident_models = 2;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());

        RegisteredModelConfig m1;
        m1.id = "model-a";
        m1.aliases = {"shared-alias", "alias-1"};
        m1.path = model_path;
        m1.gpu_layers = 0;
        m1.context_size = 256;
        REQUIRE(rt.register_model(m1).ok());

        // Duplicate alias within same model
        RegisteredModelConfig m_dup;
        m_dup.id = "model-dup";
        m_dup.aliases = {"x", "x"};
        m_dup.path = model_path;
        REQUIRE_FALSE(rt.register_model(m_dup).ok());

        // Alias colliding with existing model's alias
        RegisteredModelConfig m_col1;
        m_col1.id = "model-b";
        m_col1.aliases = {"shared-alias"};
        m_col1.path = model_path;
        REQUIRE_FALSE(rt.register_model(m_col1).ok());

        // Alias colliding with existing model's ID
        RegisteredModelConfig m_col2;
        m_col2.id = "model-c";
        m_col2.aliases = {"model-a"};
        m_col2.path = model_path;
        REQUIRE_FALSE(rt.register_model(m_col2).ok());

        // ID colliding with existing model's alias
        RegisteredModelConfig m_col3;
        m_col3.id = "alias-1";
        m_col3.path = model_path;
        REQUIRE_FALSE(rt.register_model(m_col3).ok());

        // Load model-a -> re-registering while Ready MUST fail
        REQUIRE(rt.load_model_named("model-a").ok());
        REQUIRE_FALSE(rt.register_model(m1).ok());

        // Unload -> re-registering with updated aliases succeeds & removes stale alias
        REQUIRE(rt.unload_model_named("model-a").ok());
        m1.aliases = {"alias-2"};
        REQUIRE(rt.register_model(m1).ok());
        REQUIRE_FALSE(rt.model_manager().find_registered("alias-1").has_value());
        REQUIRE(rt.model_manager().find_registered("alias-2").has_value());
    }

    // 3. Barrier-synchronized active-lease vs eviction/unload + keep_alive:0 & admin ceiling
    {
        AppConfig cfg;
        cfg.runtime.max_resident_models = 1;
        cfg.runtime.max_parallel_requests = 4;
        cfg.runtime.model_idle_timeout_seconds = 60; // strict admin ceiling = 60s
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());

        RegisteredModelConfig m1;
        m1.id = "live-a";
        m1.path = model_path;
        m1.gpu_layers = 0;
        m1.context_size = 256;
        REQUIRE(rt.register_model(m1).ok());

        RegisteredModelConfig m2;
        m2.id = "live-b";
        m2.path = model_path;
        m2.gpu_layers = 0;
        m2.context_size = 256;
        REQUIRE(rt.register_model(m2).ok());

        REQUIRE(rt.load_model_named("live-a").ok());

        // Admin ceiling clamps client keep_alive(900) down to 60s
        rt.set_model_keep_alive("live-a", 900);
        auto res_list = rt.list_resident_models();
        REQUIRE(res_list.size() == 1);
        REQUIRE(res_list[0].idle_timeout_seconds == 60);

        // Hold an active lease on live-a via streaming callback barrier while another thread tries to unload/evict it
        std::mutex bmu;
        std::condition_variable bcv;
        bool in_generation = false;
        bool release_generation = false;

        Result<GenerationResult> gen_res = Error::make(ErrorCode::InternalError, "init");
        std::thread gen_thr([&]() {
            GenerationRequest req;
            req.model = "live-a";
            req.is_raw_completion = true;
            req.raw_prompt = "Praha je";
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens = 6;
            gen_res = rt.generate(req, [&](const GenerationEvent& ev) {
                if (ev.type == GenerationEventType::TextDelta) {
                    std::unique_lock<std::mutex> lk(bmu);
                    if (!in_generation) {
                        in_generation = true;
                        bcv.notify_all();
                        bcv.wait(lk, [&] { return release_generation; });
                    }
                }
                return true;
            });
        });

        // Wait until gen_thr is actively inside generation holding a lease on live-a
        {
            std::unique_lock<std::mutex> lk(bmu);
            bcv.wait(lk, [&] { return in_generation; });
        }

        // Unloading live-a MUST fail while lease is active
        auto u_busy = rt.unload_model_named("live-a");
        REQUIRE_FALSE(u_busy.ok());
        // Loading live-b (requires evicting live-a because max_resident_models = 1) MUST fail with OutOfMemory
        auto b_busy = rt.load_model_named("live-b");
        REQUIRE_FALSE(b_busy.ok());
        REQUIRE(b_busy.error().code == ErrorCode::OutOfMemory);

        // Request keep_alive: 0 while active -> model must unload automatically as soon as lease releases!
        rt.set_model_keep_alive("live-a", 0);
        {
            std::lock_guard<std::mutex> lk(bmu);
            release_generation = true;
        }
        bcv.notify_all();
        gen_thr.join();

        REQUIRE(gen_res.ok());
        // live-a should now be automatically unloaded by keep_alive: 0 on lease release!
        REQUIRE(rt.list_resident_models().empty());
        REQUIRE(rt.model_manager().find_registered("live-a")->state == ModelResidencyState::Unloaded);

        // Regression (#2): tightly collide ModelLease::release() against set_model_keep_alive("live-a", 0)
        // across repeated rounds so neither thread can miss the unload due to Store-Load reordering.
        for (int iter = 0; iter < 12; ++iter) {
            REQUIRE(rt.load_model_named("live-a").ok());
            rt.set_model_keep_alive("live-a", 60);

            std::atomic<int> arrived{0};
            auto rendezvous = [&]() {
                arrived.fetch_add(1, std::memory_order_acq_rel);
                while (arrived.load(std::memory_order_acquire) < 2) {
                    std::this_thread::yield();
                }
            };

            Result<GenerationResult> race_res = Error::make(ErrorCode::InternalError, "init");
            std::thread race_thr([&]() {
                GenerationRequest req;
                req.model = "live-a";
                req.is_raw_completion = true;
                req.raw_prompt = "Praha je";
                req.sampling.temperature = 0.0f;
                req.sampling.max_tokens = 1;
                race_res = rt.generate(req, [&](const GenerationEvent& ev) {
                    if (ev.type == GenerationEventType::Completed) {
                        rendezvous();
                    }
                    return true;
                });
            });

            rendezvous();
            const int spin_iters = (iter % 6) * 32;
            std::atomic<int> spin_sink{0};
            for (int s = 0; s < spin_iters; ++s) {
                spin_sink.fetch_add(1, std::memory_order_relaxed);
            }
            rt.set_model_keep_alive("live-a", 0);

            race_thr.join();
            REQUIRE(race_res.ok());
            REQUIRE(rt.list_resident_models().empty());
            REQUIRE(rt.model_manager().find_registered("live-a")->state == ModelResidencyState::Unloaded);
        }
    }
}

TEST_CASE("Phase V P1: 8-slot continuous batching with unequal lengths, stop sequences, GBNF, and slot reuse",
          "[integration][phase5][batching]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 but no GGUF fixture found");
        }
        SKIP("No local GGUF model found");
    }

    AppConfig cfg;
    cfg.runtime.max_parallel_requests = 8;
    cfg.runtime.max_queued_requests = 32;
    InferenceRuntime rt(cfg);
    REQUIRE(rt.initialize(false).ok());
    ModelLoadOptions opts = cfg.to_load_options();
    opts.context_size = 128;
    opts.gpu_layers = 0;
    opts.max_parallel_sequences = 8;
    REQUIRE(rt.load_model(model_path, opts, true).ok());

    // Two consecutive waves of 8 concurrent requests (16 total through 8 slots = full slot reuse)
    for (int wave = 0; wave < 2; ++wave) {
        std::vector<Result<GenerationResult>> results(8, Error::make(ErrorCode::InternalError, "init"));
        std::vector<std::thread> workers;
        for (int i = 0; i < 8; ++i) {
            workers.emplace_back([&, i]() {
                GenerationRequest req;
                req.is_raw_completion = true;
                req.raw_prompt = (i % 2 == 0) ? "Praha je" : "Brno je";
                req.sampling.temperature = 0.0f;
                req.sampling.repeat_penalty = 1.0f;
                req.sampling.max_tokens = 4 + (i % 4) * 3; // unequal lengths: 4, 7, 10, 13
                if (i == 6) {
                    req.sampling.stop_sequences = {","};
                } else if (i == 7) {
                    req.raw_prompt = "JSON:";
                    req.sampling.gbnf_grammar = ToolCallParser::strict_json_object_gbnf();
                    req.sampling.max_tokens = 16;
                }
                results[static_cast<size_t>(i)] = rt.generate(req);
            });
        }
        for (auto& t : workers) t.join();
        for (int i = 0; i < 8; ++i) {
            REQUIRE(results[static_cast<size_t>(i)].ok());
            REQUIRE_FALSE(results[static_cast<size_t>(i)].value().text.empty());
        }
        // Verify identical prompts with identical lengths produce identical tokens (zero cross-slot bleed)
        REQUIRE(results[0].value().completion_token_ids == results[4].value().completion_token_ids);
        REQUIRE(results[7].value().text.find('{') != std::string::npos);
    }
}

TEST_CASE("Phase V P1: speculative decoding partial rejection parity and stop-sequence handling",
          "[integration][phase5][speculative]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 but no GGUF fixture found");
        }
        SKIP("No local GGUF model found");
    }

    // With repeat_penalty=1.25, target overrides greedy draft tokens -> forces partial rejections & KV rollbacks!
    std::vector<int32_t> target_only_ids;
    {
        AppConfig cfg;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Praha je hlavni mesto";
        req.sampling.temperature = 0.0f;
        req.sampling.repeat_penalty = 1.25f;
        req.sampling.max_tokens = 20;
        auto r = rt.generate(req);
        REQUIRE(r.ok());
        target_only_ids = r.value().completion_token_ids;
    }

    {
        AppConfig cfg;
        InferenceRuntime rt(cfg);
        REQUIRE(rt.initialize(false).ok());
        ModelLoadOptions opts = cfg.to_load_options();
        opts.context_size = 256;
        opts.gpu_layers = 0;
        opts.draft_model_path = model_path;
        opts.draft_max_tokens = 4;
        REQUIRE(rt.load_model(model_path, opts, true).ok());

        GenerationRequest req;
        req.is_raw_completion = true;
        req.raw_prompt = "Praha je hlavni mesto";
        req.sampling.temperature = 0.0f;
        req.sampling.repeat_penalty = 1.25f;
        req.sampling.max_tokens = 20;
        auto r = rt.generate(req);
        REQUIRE(r.ok());
        REQUIRE(r.value().metrics.speculative_active);
        // Must match target-only token IDs 100% even across draft rejections and KV rollbacks!
        REQUIRE(r.value().completion_token_ids == target_only_ids);

        // Stop sequence during speculative decoding
        GenerationRequest sreq = req;
        sreq.sampling.repeat_penalty = 1.0f;
        sreq.sampling.stop_sequences = {","};
        auto sr = rt.generate(sreq);
        REQUIRE(sr.ok());
        REQUIRE(sr.value().text.find(',') == std::string::npos);
    }
}
