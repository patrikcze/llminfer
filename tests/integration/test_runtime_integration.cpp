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
