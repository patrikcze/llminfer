#include <catch2/catch_test_macros.hpp>

#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include <locale>
#include "core/sha256.hpp"
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "llminfer/chat_template.hpp"
#include "llminfer/config.hpp"
#include "llminfer/context_manager.hpp"
#include "llminfer/hardware.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/media.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/scheduler.hpp"
#include "llminfer/security.hpp"
#include "llminfer/tool_parser.hpp"
#include "llminfer/utf8.hpp"

namespace fs = std::filesystem;
using namespace llminfer;

TEST_CASE("Streaming UTF-8 decoder handles split multibyte sequences and invalid bytes", "[utf8]") {
    StreamingUtf8Decoder dec;
    // "Hello 🚀 世界"
    const std::string input = "Hello \xF0\x9F\x9A\x80 \xE4\xB8\x96\xE7\x95\x8C";
    std::string rebuilt;
    for (char c : input) {
        rebuilt += dec.push(std::string_view(&c, 1));
    }
    rebuilt += dec.flush();
    REQUIRE(rebuilt == input);
    REQUIRE(is_valid_utf8(rebuilt));

    // Invalid lead byte replaced with U+FFFD rather than emitting invalid UTF-8
    dec.reset();
    std::string bad = dec.push(std::string_view("\xFF\xFE" "ok", 4)) + dec.flush();
    REQUIRE(is_valid_utf8(bad));
    REQUIRE(bad.find("ok") != std::string::npos);
}

TEST_CASE("Terminal sanitizer strips ANSI CSI and OSC escape sequences", "[utf8][security]") {
    std::string nasty = "Hello \x1B[31;1mRED\x1B[0m \x1B]0;evil-title\x07world\n\t\x01\x02!";
    std::string clean = sanitize_for_terminal(nasty);
    REQUIRE(clean == "Hello RED world\n\t!");
}

TEST_CASE("Configuration parser rejects unknown keys and out-of-range values", "[config]") {
    const fs::path tmp = fs::temp_directory_path() / "llminfer_test_bad.toml";
    {
        std::ofstream ofs(tmp);
        ofs << "[runtime]\nunknown_option = 42\n";
    }
    auto res = load_config_file(tmp.string());
    fs::remove(tmp);
    REQUIRE_FALSE(res.ok());
    REQUIRE(res.error().code == ErrorCode::InvalidConfig);

    // Valid config
    const fs::path good = fs::temp_directory_path() / "llminfer_test_good.toml";
    {
        std::ofstream ofs(good);
        ofs << "[runtime]\nbackend = \"gguf\"\nmax_parallel_requests = 1\nmax_queued_requests = 8\n"
            << "[model]\ncontext_size = 4096\nbatch_size = 512\nmicrobatch_size = 256\nprefix_cache_policy = \"off\"\n"
            << "[sampling]\ntemperature = 0.6\ntop_p = 0.9\nmax_tokens = 256\n"
            << "[server]\nhost = \"127.0.0.1\"\nport = 8080\nenable_prefix_cache = true\n"
            << "[security]\nauthentication = \"Required\"\n";
    }
    auto gres = load_config_file(good.string());
    fs::remove(good);
    REQUIRE(gres.ok());
    REQUIRE(gres.value().security.authentication == "required");
    REQUIRE(gres.value().runtime.backend == BackendType::GGUF);
    REQUIRE(gres.value().model.context_size == 4096);
    REQUIRE(gres.value().model.prefix_cache_policy == PrefixCachePolicy::Off);
    REQUIRE(gres.value().server.host == "127.0.0.1");
    REQUIRE(gres.value().server.enable_prefix_cache);

    // PrefixCachePolicy string parser & invalid rejection
    REQUIRE(parse_prefix_cache_policy("off").value() == PrefixCachePolicy::Off);
    REQUIRE(parse_prefix_cache_policy("disabled").value() == PrefixCachePolicy::Off);
    REQUIRE(parse_prefix_cache_policy("none").value() == PrefixCachePolicy::Off);
    REQUIRE(parse_prefix_cache_policy("session").value() == PrefixCachePolicy::SessionScoped);
    REQUIRE(parse_prefix_cache_policy("session_scoped").value() == PrefixCachePolicy::SessionScoped);
    REQUIRE(parse_prefix_cache_policy("opt_in").value() == PrefixCachePolicy::SessionScoped);
    auto bad_pol = parse_prefix_cache_policy("always_on");
    REQUIRE_FALSE(bad_pol.ok());
    REQUIRE(bad_pol.error().code == ErrorCode::InvalidArgument);

    const fs::path bad_pol_toml = fs::temp_directory_path() / "llminfer_test_bad_policy.toml";
    {
        std::ofstream ofs(bad_pol_toml);
        ofs << "[model]\nprefix_cache_policy = \"always\"\n";
    }
    auto bpres = load_config_file(bad_pol_toml.string());
    fs::remove(bad_pol_toml);
    REQUIRE_FALSE(bpres.ok());
    REQUIRE(bpres.error().code == ErrorCode::InvalidConfig);

    const fs::path bad_srv_toml = fs::temp_directory_path() / "llminfer_test_bad_srv_cache.toml";
    {
        std::ofstream ofs(bad_srv_toml);
        ofs << "[server]\nenable_prefix_cache = \"yes\"\n";
    }
    auto bsres = load_config_file(bad_srv_toml.string());
    fs::remove(bad_srv_toml);
    REQUIRE_FALSE(bsres.ok());
    REQUIRE(bsres.error().code == ErrorCode::InvalidConfig);
}

TEST_CASE("Sharded GGUF validation rejects missing and corrupted shards", "[models][security]") {
    const fs::path dir = fs::temp_directory_path() / "llminfer_shard_test";
    fs::create_directories(dir);
    const fs::path s1 = dir / "demo-00001-of-00003.gguf";
    const fs::path s2 = dir / "demo-00002-of-00003.gguf";

    // Write valid GGUF magic bytes + padding for shard 1 and 2, omit shard 3
    {
        std::ofstream f1(s1, std::ios::binary);
        f1.write("GGUF\x03\x00\x00\x00" "012345678901234567890123", 32);
        std::ofstream f2(s2, std::ios::binary);
        f2.write("GGUF\x03\x00\x00\x00" "012345678901234567890123", 32);
    }

    auto res = validate_gguf_shards(s1.string());
    REQUIRE_FALSE(res.ok());
    REQUIRE(res.error().code == ErrorCode::ShardMissing);
    REQUIRE(res.error().detail.find("demo-00003-of-00003.gguf") != std::string::npos);

    // Add corrupted shard 3 (wrong magic)
    const fs::path s3 = dir / "demo-00003-of-00003.gguf";
    {
        std::ofstream f3(s3, std::ios::binary);
        f3.write("NOTG\x03\x00\x00\x00" "012345678901234567890123", 32);
    }
    auto res2 = validate_gguf_shards(s1.string());
    REQUIRE_FALSE(res2.ok());
    REQUIRE(res2.error().code == ErrorCode::ShardCorrupted);

    fs::remove_all(dir);
}

TEST_CASE("ModelManager forbids arbitrary filesystem paths for API clients", "[models][security]") {
    ModelManager mm;
    mm.enable_hf_cache_discovery(false);
    auto r = mm.resolve_model("/etc/passwd", /*allow_filesystem_path=*/false);
    REQUIRE_FALSE(r.ok());
    REQUIRE(r.error().code == ErrorCode::Forbidden);
}

TEST_CASE("ContextManager enforces reject policy, checked arithmetic, and boundary isolation", "[context]") {
    ContextManager cm(8192, 2048, ContextOverflowPolicy::Reject, false);

    auto ok_budget = cm.check_budget(1500, 1024, 1);
    REQUIRE(ok_budget.ok());
    REQUIRE(ok_budget.value().available_output_tokens == 548);

    auto overflow = cm.check_budget(2048, 64, 1);
    REQUIRE_FALSE(overflow.ok());
    REQUIRE(overflow.error().code == ErrorCode::ContextOverflow);

    // Integer overflow attempt
    auto huge = cm.check_budget(UINT32_MAX, 10, 10);
    REQUIRE_FALSE(huge.ok());

    // Shift policy rejected when backend does not support shift
    ContextManager shift_unsupported(8192, 2048, ContextOverflowPolicy::Shift, false);
    auto sr = shift_unsupported.check_budget(2048, 64, 1);
    REQUIRE_FALSE(sr.ok());
    REQUIRE(sr.error().code == ErrorCode::UnsupportedFeature);

    // Cache boundary, template, KV config, add_bos, model_epoch isolation & miss classification
    CacheCompatibilityKey k1{"m", "v", "t", "client-A", 2048, "f16/f16", "s1", true, 1};
    CacheCompatibilityKey k2{"m", "v", "t", "client-B", 2048, "f16/f16", "s1", true, 1};
    CacheCompatibilityKey k3{"m", "v", "t", "client-A", 2048, "q8_0/q8_0", "s1", true, 1};
    CacheCompatibilityKey k4{"m", "v", "t2", "client-A", 2048, "f16/f16", "s1", true, 1};
    CacheCompatibilityKey k5{"m", "v", "t", "client-A", 2048, "f16/f16", "s1", false, 1};
    CacheCompatibilityKey k6{"m", "v", "t", "client-A", 2048, "f16/f16", "s1", true, 2};
    CacheCompatibilityKey k_empty{"m", "v", "t", "", 2048, "f16/f16", "s1", true, 1};
    std::vector<int32_t> toks = {1, 2, 3, 4};
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k1, toks) == 4);
    REQUIRE(ContextManager::compatible_prefix_length(PrefixCachePolicy::SessionScoped, k1, toks, k1, toks) == 4);
    REQUIRE(ContextManager::compatible_prefix_length(PrefixCachePolicy::Off, k1, toks, k1, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k2, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k3, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k4, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k5, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k6, toks) == 0);
    REQUIRE(ContextManager::compatible_prefix_length(k1, toks, k_empty, toks) == 0);

    REQUIRE(ContextManager::cap_prefix_for_eval(4, 4) == 3);
    REQUIRE(ContextManager::cap_prefix_for_eval(5, 4) == 3);
    REQUIRE(ContextManager::cap_prefix_for_eval(2, 4) == 2);
    REQUIRE(ContextManager::cap_prefix_for_eval(2, 0) == 0);

    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::Off, k1, toks, k1) == "prefix_cache_disabled");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, toks, k_empty) == "no_session_boundary");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, {}, k1) == "cold_kv_cache");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, toks, k2) == "security_boundary_changed");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, toks, k5) == "cache_key_mismatch");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, toks, k6) == "cache_key_mismatch");
    REQUIRE(ContextManager::classify_prefill_miss_reason(PrefixCachePolicy::SessionScoped, k1, toks, k1) == "no_common_token_prefix");
}

TEST_CASE("ChatTemplateEngine formats distinct architectures and rejects unknown overrides", "[templates]") {
    ModelMetadata qwen;
    qwen.id = "qwen3-4b";
    qwen.architecture = "qwen3";

    std::vector<Message> msgs = {
        {Role::System, "Be concise.", {}, {}, {}, {}},
        {Role::User, "Hi!", {}, {}, {}, {}}
    };

    auto r1 = ChatTemplateEngine::render(qwen, msgs, {}, {}, "");
    REQUIRE(r1.ok());
    REQUIRE(r1.value().prompt.find("<|im_start|>user\nHi!<|im_end|>") != std::string::npos);

    ModelMetadata gemma;
    gemma.id = "gemma-4";
    gemma.architecture = "gemma4";
    auto r2 = ChatTemplateEngine::render(gemma, msgs, {}, {}, "");
    REQUIRE(r2.ok());
    REQUIRE(r2.value().prompt.find("<start_of_turn>model\n") != std::string::npos);

    ModelMetadata unknown;
    unknown.id = "mystery-arch";
    unknown.architecture = "custom_unknown_arch";
    auto r3 = ChatTemplateEngine::render(unknown, msgs, {}, {}, "");
    REQUIRE_FALSE(r3.ok()); // Must NOT silently apply ChatML!

    auto bad_ov = ChatTemplateEngine::render(qwen, msgs, {}, {}, "nonexistent_tmpl");
    REQUIRE_FALSE(bad_ov.ok());
    REQUIRE(bad_ov.error().code == ErrorCode::InvalidArgument);
}

TEST_CASE("ToolCallParser distinguishes valid, multiple, incomplete, invalid, unknown, and Unicode tool calls", "[tools]") {
    std::vector<ToolDefinition> tools = {
        {"get_weather", "Get weather", R"({"type":"object","properties":{"city":{"type":"string"}}})"},
        {"calc", "Calculator", R"({"type":"object","properties":{"expr":{"type":"string"}}})"}
    };

    // Valid multiple tool calls + Unicode + reasoning block
    std::string raw =
        "<think>Let me look up Praha weather.</think>\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Praha ☀️\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"2+2\"}}\n</tool_call>";
    auto parsed = ToolCallParser::parse(raw, tools, true);
    REQUIRE(parsed.reasoning_text == "Let me look up Praha weather.");
    REQUIRE(parsed.has_valid_tool_calls);
    REQUIRE_FALSE(parsed.has_invalid_or_incomplete_tool_calls);
    REQUIRE(parsed.tool_calls.size() == 2);
    REQUIRE(parsed.tool_calls[0].name == "get_weather");
    REQUIRE(parsed.tool_calls[0].status == ToolCallStatus::Valid);
    REQUIRE(parsed.tool_calls[0].arguments_json.find("Praha") != std::string::npos);
    REQUIRE(parsed.tool_calls[1].name == "calc");

    // Incomplete / truncated tool call
    auto inc = ToolCallParser::parse("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Prag", tools);
    REQUIRE(inc.tool_calls.size() == 1);
    REQUIRE(inc.tool_calls[0].status == ToolCallStatus::Incomplete);

    // Malformed JSON
    auto bad = ToolCallParser::parse("<tool_call>{not valid json}</tool_call>", tools);
    REQUIRE(bad.tool_calls.size() == 1);
    REQUIRE(bad.tool_calls[0].status == ToolCallStatus::InvalidJson);

    // Unknown tool
    auto unk = ToolCallParser::parse("<tool_call>{\"name\": \"rm_rf\", \"arguments\": {}}</tool_call>", tools);
    REQUIRE(unk.tool_calls.size() == 1);
    REQUIRE(unk.tool_calls[0].status == ToolCallStatus::UnknownTool);

    // Pre-primed reasoning (no opening <think>, only closing </think>)
    auto primed = ToolCallParser::parse("Quick internal check.</think>\nHi there!", {}, true);
    REQUIRE(primed.reasoning_text == "Quick internal check.");
    REQUIRE(primed.visible_text == "Hi there!");

    // JSON Schema -> GBNF compilation
    auto gbnf = ToolCallParser::json_schema_to_gbnf(
        R"({"type":"object","properties":{"answer":{"type":"string"},"score":{"type":"integer"}}})");
    REQUIRE(gbnf.ok());
    REQUIRE(gbnf.value().find("root ::=") != std::string::npos);
}

TEST_CASE("Security policies enforce fail-closed listener defaults and redact secrets", "[security]") {
    REQUIRE(constant_time_equals("secret-key-12345678", "secret-key-12345678"));
    REQUIRE_FALSE(constant_time_equals("secret-key-12345678", "secret-key-12345679"));
    REQUIRE(is_loopback_host("127.0.0.1"));
    REQUIRE(is_loopback_host("::1"));
    REQUIRE(is_loopback_host("localhost"));
    REQUIRE_FALSE(is_loopback_host("0.0.0.0"));

    // Non-loopback without auth MUST fail
    ServerConfig srv;
    srv.host = "0.0.0.0";
    SecurityConfig sec;
    sec.authentication = "none";
    TlsConfig tls;
    auto r1 = validate_server_security_policy(srv, sec, tls, {});
    REQUIRE_FALSE(r1.ok());
    REQUIRE(r1.error().code == ErrorCode::SecurityPolicyViolation);

    // Non-loopback cleartext HTTP without trusted proxy MUST fail even with auth
    sec.authentication = "required";
    auto r2 = validate_server_security_policy(srv, sec, tls, {"super-secret-api-key-12345"});
    REQUIRE_FALSE(r2.ok());
    REQUIRE(r2.error().code == ErrorCode::SecurityPolicyViolation);

    // Loopback with auth and valid key succeeds
    srv.host = "127.0.0.1";
    auto r3 = validate_server_security_policy(srv, sec, tls, {"super-secret-api-key-12345"});
    REQUIRE(r3.ok());

    // Log redaction strips registered secrets and Bearer/x-api-key headers
    register_redacted_secret("my-ultra-secret-token-999");
    std::string redacted = redact_sensitive("Authorization: Bearer my-ultra-secret-token-999 x-api-key: sk-abcdef12345678");
    REQUIRE(redacted.find("my-ultra-secret-token-999") == std::string::npos);
    REQUIRE(redacted.find("sk-abcdef12345678") == std::string::npos);
    clear_redacted_secrets();

    // Rate limiter enforces burst
    RateLimiter rl(60, 2);
    REQUIRE(rl.allow("client1"));
    REQUIRE(rl.allow("client1"));
    REQUIRE_FALSE(rl.allow("client1"));
}

TEST_CASE("RequestScheduler enforces concurrency, bounded queue, and cancellation", "[scheduler]") {
    RequestScheduler sched(1, 1);
    std::atomic<bool> hold{true};
    std::atomic<bool> started{false};

    std::thread t1([&] {
        CancelToken c;
        auto r = sched.execute("r1", c, std::chrono::milliseconds(2000), [&](double) -> Result<void> {
            started.store(true);
            while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return Result<void>::success();
        });
        REQUIRE(r.ok());
    });

    while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));

    // Occupy the single queue slot with a cancellable request
    CancelToken c2;
    std::thread t2([&] {
        auto r = sched.execute("r2", c2, std::chrono::milliseconds(2000), [&](double) -> Result<void> {
            return Result<void>::success();
        });
        (void)r;
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // Third request MUST be rejected with QueueFull
    CancelToken c3;
    auto r3 = sched.execute("r3", c3, std::chrono::milliseconds(200), [&](double) -> Result<void> {
        return Result<void>::success();
    });
    REQUIRE_FALSE(r3.ok());
    REQUIRE(r3.error().code == ErrorCode::QueueFull);

    hold.store(false);
    t1.join();
    t2.join();
}

TEST_CASE("RequestScheduler enforces backend concurrency cap, instant cancel wakeup, queue timeout, and shutdown", "[scheduler]") {
    // Configured max_parallel=4 must be clamped when backend supports only 1 session
    RequestScheduler sched(4, 2);
    sched.set_backend_concurrency_limit(1);
    {
        auto st = sched.stats();
        REQUIRE(st.configured_max_parallel == 4);
        REQUIRE(st.backend_max_parallel == 1);
        REQUIRE(st.max_parallel == 1);
    }

    std::atomic<bool> hold{true};
    std::atomic<bool> started{false};
    std::thread t1([&] {
        CancelToken c;
        auto r = sched.execute("r1", c, std::chrono::milliseconds(5000), [&](double) -> Result<void> {
            started.store(true);
            while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return Result<void>::success();
        });
        REQUIRE(r.ok());
    });
    while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));

    // Queued cancellation must wake immediately (< 200 ms even with 10s deadline)
    CancelToken c_cancel;
    std::atomic<bool> cancel_done{false};
    ErrorCode cancel_code = ErrorCode::Ok;
    auto t_cancel_start = std::chrono::steady_clock::now();
    std::thread t_cancel([&] {
        auto r = sched.execute("r-cancel", c_cancel, std::chrono::milliseconds(10000), [&](double) -> Result<void> {
            return Result<void>::success();
        });
        if (!r.ok()) cancel_code = r.error().code;
        cancel_done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    t_cancel_start = std::chrono::steady_clock::now();
    c_cancel.cancel();
    c_cancel.cancel(); // idempotent
    t_cancel.join();
    const auto cancel_elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_cancel_start).count();
    REQUIRE(cancel_done.load());
    REQUIRE(cancel_code == ErrorCode::Cancelled);
    REQUIRE(cancel_elapsed_ms < 250);

    // Queue timeout returns distinct QueueTimeout error
    CancelToken c_to;
    auto r_to = sched.execute("r-to", c_to, std::chrono::milliseconds(40), [&](double) -> Result<void> {
        return Result<void>::success();
    });
    REQUIRE_FALSE(r_to.ok());
    REQUIRE(r_to.error().code == ErrorCode::QueueTimeout);
    REQUIRE(sched.stats().total_timed_out >= 1);

    hold.store(false);
    t1.join();
    REQUIRE(sched.wait_idle(std::chrono::milliseconds(500)));

    // Shutdown rejects new submissions with ServerShuttingDown
    sched.shutdown();
    CancelToken c_sd;
    auto r_sd = sched.execute("r-sd", c_sd, std::chrono::milliseconds(100), [&](double) -> Result<void> {
        return Result<void>::success();
    });
    REQUIRE_FALSE(r_sd.ok());
    REQUIRE(r_sd.error().code == ErrorCode::ServerShuttingDown);
}

TEST_CASE("Hardware discovery reports sensible host values", "[hardware]") {
    auto hw = detect_hardware();
    REQUIRE(hw.logical_cores >= 1);
    REQUIRE(hw.total_ram_bytes > 0);
    REQUIRE_FALSE(hw.os_name.empty());
}

TEST_CASE("Media validation guards base64, headers, decompression bombs, and SSRF URLs", "[media]") {
    // 1x1 red PNG
    const std::string png_1x1_b64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    auto decoded = decode_base64_bounded(png_1x1_b64, 1024);
    REQUIRE(decoded.ok());
    REQUIRE(encode_base64(decoded.value().data(), decoded.value().size()) == png_1x1_b64);

    // Reject size cap overflow
    auto capped = decode_base64_bounded(png_1x1_b64, 8);
    REQUIRE_FALSE(capped.ok());
    REQUIRE(capped.error().code == ErrorCode::PayloadTooLarge);

    // Reject invalid base64 characters
    auto bad_b64 = decode_base64_bounded("not!valid@base64###", 1024);
    REQUIRE_FALSE(bad_b64.ok());
    REQUIRE(bad_b64.error().code == ErrorCode::InvalidArgument);

    // Valid PNG data URI
    auto valid_uri = parse_image_data_uri("data:image/png;base64," + png_1x1_b64);
    REQUIRE(valid_uri.ok());
    REQUIRE(valid_uri.value()->media_type == "image/png");
    REQUIRE(valid_uri.value()->width == 1);
    REQUIRE(valid_uri.value()->height == 1);
    CHECK(valid_uri.value()->sha256_hex == "b1ff9c8ea3a780bad09b346c423d2d0e46815926879b18e841d928376a946640");

    // Declared MIME mismatch rejected
    auto mime_mismatch = parse_image_base64(png_1x1_b64, "image/jpeg");
    REQUIRE_FALSE(mime_mismatch.ok());
    REQUIRE(mime_mismatch.error().code == ErrorCode::InvalidArgument);

    // Non-image magic bytes rejected
    std::vector<uint8_t> text_bytes = {'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd', '!'};
    auto bad_magic = validate_image_bytes(text_bytes, "image/png");
    REQUIRE_FALSE(bad_magic.ok());

    // Decompression bomb (PNG IHDR claiming 10000 x 10000 = 100 MP > 16 MP limit)
    std::vector<uint8_t> bomb_png = decoded.value();
    REQUIRE(bomb_png.size() >= 24);
    bomb_png[16] = 0x00; bomb_png[17] = 0x00; bomb_png[18] = 0x27; bomb_png[19] = 0x10; // 10000
    bomb_png[20] = 0x00; bomb_png[21] = 0x00; bomb_png[22] = 0x27; bomb_png[23] = 0x10; // 10000
    auto bomb_res = validate_image_bytes(bomb_png, "image/png");
    REQUIRE_FALSE(bomb_res.ok());
    REQUIRE(bomb_res.error().code == ErrorCode::PayloadTooLarge);

    // SSRF remote URL validator
    REQUIRE(validate_remote_image_url("https://example.com/images/cat.png").ok());
    REQUIRE_FALSE(validate_remote_image_url("http://example.com/cat.png").ok());
    REQUIRE_FALSE(validate_remote_image_url("file:///etc/passwd").ok());
    REQUIRE_FALSE(validate_remote_image_url("https://127.0.0.1/secret.png").ok());
    REQUIRE_FALSE(validate_remote_image_url("https://localhost/secret.png").ok());
    REQUIRE_FALSE(validate_remote_image_url("https://169.254.169.254/latest/meta-data").ok());
    REQUIRE_FALSE(validate_remote_image_url("https://10.0.0.5/internal.png").ok());
    REQUIRE_FALSE(validate_remote_image_url("https://[::1]/loopback.png").ok());

    // Per-request image count limit
    MediaLimits strict_limits;
    strict_limits.max_images_per_request = 2;
    Message msg;
    msg.role = Role::User;
    for (int i = 0; i < 3; ++i) {
        ContentBlock blk;
        blk.type = ContentBlockType::Image;
        blk.image = valid_uri.value();
        msg.blocks.push_back(std::move(blk));
    }
    auto too_many = collect_and_validate_request_images({msg}, strict_limits);
    REQUIRE_FALSE(too_many.ok());
    REQUIRE(too_many.error().code == ErrorCode::PayloadTooLarge);
}

TEST_CASE("Listener policy accepts only explicit local opt-out", "[audit][security]") {
    ServerConfig server;
    SecurityConfig security;
    TlsConfig tls;
    for (auto mode : {"Required", "REQUIRED", "invalid", ""}) {
        security.authentication = mode;
        CHECK_FALSE(validate_server_security_policy(server, security, tls, {}).ok());
    }
    security.authentication = "none";
    CHECK(validate_server_security_policy(server, security, tls, {}).ok());
    for (auto host : {"127.lan.internal", "127.0.0.1.example.org", "127.1", "127.0.0.256", "0127.0.0.1"}) {
        server.host = host;
        CHECK_FALSE(is_loopback_host(host));
        CHECK_FALSE(validate_server_security_policy(server, security, tls, {}).ok());
    }
    CHECK(is_loopback_host("127.255.255.254"));
    CHECK(is_loopback_host("0:0:0:0:0:0:0:1"));
    CHECK(is_loopback_host("[::ffff:127.0.0.1]"));
}

TEST_CASE("Memory estimates saturate for extreme metadata", "[audit][hardware]") {
    ModelMetadata m;
    ModelLoadOptions opts;
    m.head_count = 64;
    m.embedding_length = 1;
    CHECK(estimate_model_memory(m, opts, 1).kv_cache_bytes > 0);
    m.layer_count = m.head_count_kv = m.embedding_length = UINT32_MAX;
    opts.context_size = opts.batch_size = UINT32_MAX;
    auto estimate = estimate_model_memory(m, opts, UINT32_MAX);
    CHECK(estimate.total_bytes == UINT64_MAX);
    CHECK(estimate.kv_cache_bytes == UINT64_MAX);
    CHECK(estimate.compute_buffer_bytes == UINT64_MAX);
}

TEST_CASE("Cancellation racing with admission never stalls a full scheduler", "[scheduler]") {
    RequestScheduler scheduler(1, 1);
    CancelToken outer;
    auto result = scheduler.execute("outer", outer, std::chrono::seconds(5), [&](double) {
        for (int i = 0; i < 100; ++i) {
            CancelToken token;
            if (i == 0) token.cancel();
            std::jthread cancel([token] { token.cancel(); });
            auto queued = scheduler.execute("inner", token, std::chrono::seconds(1), [](double) {
                return Result<void>::success();
            });
            REQUIRE_FALSE(queued.ok());
            REQUIRE(queued.error().code == ErrorCode::Cancelled);
        }
        return Result<void>::success();
    });
    REQUIRE(result.ok());
    CHECK(scheduler.stats().queued_requests == 0);
}

TEST_CASE("Stop holdback splits only between UTF-8 codepoints", "[utf8]") {
    const std::string text = "Příliš žluťoučký 世界 🚀";
    for (size_t stop = 0; stop <= text.size() + 2; ++stop) {
        const auto count = streamable_utf8_prefix(text, stop);
        const auto prefix = text.substr(0, count);
        CHECK(is_valid_utf8(prefix));
        CHECK(is_valid_utf8(text.substr(count)));
        CHECK_NOTHROW(nlohmann::json(prefix).dump());
        const auto limit = text.size() - std::min(text.size(), stop > 0 ? stop - 1 : 0);
        CHECK(count <= limit);
        CHECK(limit - count < 4);
    }
}

TEST_CASE("Reject alternate representations of nonpublic destinations", "[audit][media]") {
    for (auto host : {"localhost.", "metadata.google.internal.", "127.0.0.1.", "127.1", "2130706433",
                      "0177.0.0.1", "0x7f000001", "[64:ff9b::7f00:1]", "[2002:7f00:1::]", "[::127.0.0.1]"}) {
        CAPTURE(host);
        CHECK_FALSE(validate_remote_image_url(std::string("https://") + host + "/").ok());
    }
    CHECK(validate_remote_image_url("https://example.org:443/").ok());
}

TEST_CASE("Untrusted strings cannot overwrite lines or leak token suffixes", "[audit][security]") {
    CHECK(sanitize_for_terminal("č\r\n🚀\x9b") == "č\r\n🚀");
    CHECK(sanitize_for_terminal("one\rtwo") == "onetwo");
    CHECK(redact_sensitive("Bearer abc~:!$%tail").find("tail") == std::string::npos);
}

#if !defined(_WIN32)
TEST_CASE("JSON logging preserves one physical record per message", "[security][logging]") {
    std::unique_ptr<FILE, decltype(&fclose)> capture(tmpfile(), fclose);
    REQUIRE(capture);
    int saved = dup(STDERR_FILENO);
    REQUIRE(saved >= 0);
    REQUIRE(dup2(fileno(capture.get()), STDERR_FILENO) >= 0);
    init_logging("info", true);
    log_error("quoted \"message\"\n{\"extra\":true}\nBearer hidden~:%tail");
    spdlog::default_logger()->flush();
    init_logging("warn");
    const auto restored = dup2(saved, STDERR_FILENO);
    close(saved);
    REQUIRE(restored >= 0);
    rewind(capture.get());
    char line[1024]{};
    REQUIRE(fgets(line, sizeof(line), capture.get()));
    const auto record = nlohmann::json::parse(line);
    CHECK(record.size() == 3);
    CHECK(record.at("msg") == "quoted \"message\"\n{\"extra\":true}\nBearer [REDACTED]");
    CHECK(fgetc(capture.get()) == EOF);
}
#endif

TEST_CASE("Private saves replace readable files and refuse symlinks", "[security][save]") {
    const auto dir = fs::temp_directory_path() / RequestScheduler::generate_request_id();
    REQUIRE(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{dir};
    const auto target = dir / "chat.json";
    REQUIRE(save_private_file(target.string(), "first").ok());
#if !defined(_WIN32)
    CHECK(fs::status(target).permissions() == (fs::perms::owner_read | fs::perms::owner_write));
    fs::permissions(target, fs::perms::others_read, fs::perm_options::add);
    fs::create_hard_link(target, dir / "original");
#endif
    REQUIRE(save_private_file(target.string(), "second").ok());
    std::string data;
    std::ifstream(target) >> data;
    CHECK(data == "second");
#if !defined(_WIN32)
    CHECK(fs::status(target).permissions() == (fs::perms::owner_read | fs::perms::owner_write));
    std::ifstream(dir / "original") >> data;
    CHECK(data == "first");
    fs::create_symlink(target, dir / "link");
    CHECK_FALSE(save_private_file((dir / "link").string(), "unsafe").ok());
    std::ifstream(target) >> data;
    CHECK(data == "second");
#endif
    CHECK_FALSE(save_private_file(dir.string(), "unsafe").ok());
}

TEST_CASE("Embedded digest length is independent of global digit grouping", "[security]") {
    struct Grouped : std::numpunct<char> {
        std::string do_grouping() const override { return "\3"; }
    };
    struct RestoreLocale {
        std::locale previous;
        ~RestoreLocale() { std::locale::global(previous); }
    } restore;
    std::locale::global(std::locale(restore.previous, new Grouped));
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}
