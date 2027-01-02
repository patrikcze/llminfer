#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "api/ollama/ollama_adapter.hpp"
#include "llminfer/config.hpp"
#include "llminfer/model_downloader.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/server.hpp"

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

TEST_CASE("REST API server: Auth, OpenAI Chat/Responses/Models, Anthropic Messages/CountTokens, SSE streaming, security limits", "[integration][api]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found");
    }

    const fs::path key_file = fs::temp_directory_path() / "llminfer_test_api.key";
    const std::string test_key = "llminfer-test-secret-key-9876543210";
    {
        std::ofstream ofs(key_file);
        ofs << test_key << "\n";
    }

    AppConfig cfg;
    cfg.model.path = model_path;
    cfg.model.alias = "test-gpt2";
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 512;
    cfg.server.enabled = true;
    cfg.server.host = "127.0.0.1";
    cfg.server.port = 0; // ephemeral free port
    cfg.server.max_request_bytes = 8192;
    cfg.server.metrics_enabled = true;
    cfg.server.rate_limit_rpm = 600;
    cfg.server.rate_limit_burst = 100;
    cfg.security.authentication = "required";
    cfg.security.api_key_file = key_file.string();

    InferenceRuntime rt(cfg);
    auto lr = rt.load_model("test-gpt2", cfg.to_load_options(), true);
    REQUIRE(lr.ok());

    ApiServer srv(rt, cfg);
    auto sr = srv.start_async();
    REQUIRE(sr.ok());
    const uint16_t port = srv.bound_port();
    REQUIRE(port > 0);

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30, 0);

    const httplib::Headers openai_hdrs = {
        {"Authorization", "Bearer " + test_key}
    };
    const httplib::Headers anth_hdrs = {
        {"x-api-key", test_key},
        {"anthropic-version", "2023-06-01"}
    };

    // 1. Health endpoints (unauthenticated, zero sensitive path leakage)
    {
        auto r1 = cli.Get("/health/live");
        REQUIRE(r1);
        REQUIRE(r1->status == 200);

        auto r2 = cli.Get("/health/ready");
        REQUIRE(r2);
        REQUIRE(r2->status == 200);
        REQUIRE(r2->body.find("/Users/") == std::string::npos);
        REQUIRE(r2->body == R"({"status":"ready"})");
    }

    // 2. Authentication enforcement (missing / wrong key -> 401)
    {
        auto unauth = cli.Get("/v1/models");
        REQUIRE(unauth);
        REQUIRE(unauth->status == 401);

        auto wrong = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer wrong-key-0000000000"}});
        REQUIRE(wrong);
        REQUIRE(wrong->status == 401);

        auto unauth_anth = cli.Post("/v1/messages", R"({"model":"test-gpt2","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})", "application/json");
        REQUIRE(unauth_anth);
        REQUIRE(unauth_anth->status == 401);
        auto ej = nlohmann::json::parse(unauth_anth->body);
        REQUIRE(ej["type"] == "error");
        REQUIRE(ej["error"]["type"] == "authentication_error");
    }

    // 3. Metrics endpoint (authenticated)
    {
        auto unauth_m = cli.Get("/metrics");
        REQUIRE(unauth_m);
        REQUIRE(unauth_m->status == 401);

        auto auth_m = cli.Get("/metrics", openai_hdrs);
        REQUIRE(auth_m);
        REQUIRE(auth_m->status == 200);
        REQUIRE(auth_m->body.find("llminfer_model_loaded 1") != std::string::npos);
    }

    // 4. OpenAI GET /v1/models and /v1/models/{model}
    {
        auto r = cli.Get("/v1/models", openai_hdrs);
        REQUIRE(r);
        REQUIRE(r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        REQUIRE(j["object"] == "list");
        REQUIRE(j["data"].size() == 1);
        REQUIRE(j["data"][0]["id"] == "test-gpt2");

        auto r2 = cli.Get("/v1/models/test-gpt2", openai_hdrs);
        REQUIRE(r2);
        REQUIRE(r2->status == 200);

        auto r3 = cli.Get("/v1/models/nonexistent", openai_hdrs);
        REQUIRE(r3);
        REQUIRE(r3->status == 404);
    }

    // 5. Security: reject arbitrary local path in model field & oversized payload & unsupported hosted tools
    {
        auto r_path = cli.Post("/v1/chat/completions", openai_hdrs,
            R"({"model":"/etc/passwd","messages":[{"role":"user","content":"hi"}]})", "application/json");
        REQUIRE(r_path);
        REQUIRE(r_path->status == 403);

        std::string huge_body(16384, 'x');
        auto r_big = cli.Post("/v1/chat/completions", openai_hdrs, huge_body, "application/json");
        REQUIRE(r_big);
        REQUIRE(r_big->status == 413);

        auto r_hosted = cli.Post("/v1/responses", openai_hdrs,
            R"({"model":"test-gpt2","input":"hi","store":true})", "application/json");
        REQUIRE(r_hosted);
        REQUIRE(r_hosted->status == 400);
    }

    // 6. OpenAI POST /v1/chat/completions (non-streaming + streaming SSE)
    {
        auto r = cli.Post("/v1/chat/completions", openai_hdrs,
            R"({"model":"test-gpt2","messages":[{"role":"user","content":"Praha"}],"max_tokens":12,"temperature":0})",
            "application/json");
        REQUIRE(r);
        REQUIRE(r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        REQUIRE(j["object"] == "chat.completion");
        REQUIRE(j["choices"].size() == 1);
        REQUIRE(j["usage"]["completion_tokens"] == 12);

        auto rs = cli.Post("/v1/chat/completions", openai_hdrs,
            R"({"model":"test-gpt2","messages":[{"role":"user","content":"Praha"}],"max_tokens":8,"temperature":0,"stream":true,"stream_options":{"include_usage":true}})",
            "application/json");
        REQUIRE(rs);
        REQUIRE(rs->status == 200);
        REQUIRE(rs->body.find("chat.completion.chunk") != std::string::npos);
        REQUIRE(rs->body.find("data: [DONE]") != std::string::npos);
    }

    // 7. OpenAI POST /v1/responses (non-streaming + semantic SSE)
    {
        auto r = cli.Post("/v1/responses", openai_hdrs,
            R"({"model":"test-gpt2","input":"Praha","max_output_tokens":10,"temperature":0})",
            "application/json");
        REQUIRE(r);
        REQUIRE(r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        REQUIRE(j["object"] == "response");
        REQUIRE(j["output"][0]["type"] == "message");
        REQUIRE(j["usage"]["output_tokens"] == 10);

        auto rs = cli.Post("/v1/responses", openai_hdrs,
            R"({"model":"test-gpt2","input":"Praha","max_output_tokens":8,"temperature":0,"stream":true})",
            "application/json");
        REQUIRE(rs);
        REQUIRE(rs->status == 200);
        REQUIRE(rs->body.find("event: response.created") != std::string::npos);
        REQUIRE(rs->body.find("event: response.output_text.delta") != std::string::npos);
        // When max_output_tokens (8) truncates output, OpenAI Responses spec requires response.incomplete;
        // otherwise response.completed.
        const bool saw_terminal =
            (rs->body.find("event: response.incomplete") != std::string::npos) ||
            (rs->body.find("event: response.completed") != std::string::npos);
        REQUIRE(saw_terminal);
    }

    // 8. Anthropic POST /v1/messages/count_tokens & POST /v1/messages (non-streaming + SSE)
    {
        auto rc = cli.Post("/v1/messages/count_tokens", anth_hdrs,
            R"({"model":"test-gpt2","system":"Be brief.","messages":[{"role":"user","content":"Praha je mesto"}]})",
            "application/json");
        REQUIRE(rc);
        REQUIRE(rc->status == 200);
        auto cj = nlohmann::json::parse(rc->body);
        REQUIRE(cj["input_tokens"].get<uint32_t>() > 0);

        auto rm = cli.Post("/v1/messages", anth_hdrs,
            R"({"model":"test-gpt2","max_tokens":10,"temperature":0,"system":"Be brief.","messages":[{"role":"user","content":"Praha"}]})",
            "application/json");
        REQUIRE(rm);
        REQUIRE(rm->status == 200);
        auto mj = nlohmann::json::parse(rm->body);
        REQUIRE(mj["type"] == "message");
        REQUIRE(mj["role"] == "assistant");
        REQUIRE(mj["usage"]["output_tokens"] == 10);

        auto rms = cli.Post("/v1/messages", anth_hdrs,
            R"({"model":"test-gpt2","max_tokens":8,"temperature":0,"stream":true,"messages":[{"role":"user","content":"Praha"}]})",
            "application/json");
        REQUIRE(rms);
        REQUIRE(rms->status == 200);
        REQUIRE(rms->body.find("event: message_start") != std::string::npos);
        REQUIRE(rms->body.find("event: content_block_start") != std::string::npos);
        REQUIRE(rms->body.find("event: content_block_delta") != std::string::npos);
        REQUIRE(rms->body.find("event: content_block_stop") != std::string::npos);
        REQUIRE(rms->body.find("event: message_delta") != std::string::npos);
        REQUIRE(rms->body.find("event: message_stop") != std::string::npos);
        REQUIRE(rms->body.find("[DONE]") == std::string::npos); // Anthropic NEVER uses [DONE]
    }

    srv.stop();
    fs::remove(key_file);
}

#if defined(LLMINFER_ENABLE_TLS) && LLMINFER_ENABLE_TLS
TEST_CASE("REST API server: HTTPS TLS 1.2/1.3 with OpenSSL certificate verification", "[integration][api][tls]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found");
    }

    const fs::path tmp = fs::temp_directory_path() / "llminfer_tls_test";
    fs::create_directories(tmp);
    const fs::path cert_file = tmp / "server.crt";
    const fs::path key_file = tmp / "server.key";
    const fs::path api_key_file = tmp / "api.key";
    const std::string test_key = "llminfer-https-secret-key-0123456789";
    {
        std::ofstream ofs(api_key_file);
        ofs << test_key << "\n";
    }
    set_owner_only_permissions(api_key_file.string());

    // Generate ephemeral local self-signed TLS cert with SAN=IP:127.0.0.1
    const std::string cmd =
        "openssl req -x509 -newkey rsa:2048 -nodes "
        "-keyout \"" + key_file.string() + "\" "
        "-out \"" + cert_file.string() + "\" "
        "-days 1 -subj \"/CN=127.0.0.1\" "
        "-addext \"subjectAltName=IP:127.0.0.1,DNS:localhost\" >/dev/null 2>&1";
    if (std::system(cmd.c_str()) != 0 || !fs::exists(cert_file)) {
        fs::remove_all(tmp);
        SKIP("openssl CLI unavailable to generate ephemeral test certificate");
    }

    AppConfig cfg;
    cfg.model.path = model_path;
    cfg.model.alias = "tls-gpt2";
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 256;
    cfg.server.enabled = true;
    cfg.server.host = "127.0.0.1";
    cfg.server.port = 0;
    cfg.security.authentication = "required";
    cfg.security.api_key_file = api_key_file.string();
    cfg.tls.enabled = true;
    cfg.tls.certificate_file = cert_file.string();
    cfg.tls.private_key_file = key_file.string();
    cfg.tls.min_version = "1.2";

    InferenceRuntime rt(cfg);
    REQUIRE(rt.load_model("tls-gpt2", cfg.to_load_options(), true).ok());

    ApiServer srv(rt, cfg);
    REQUIRE(srv.start_async().ok());
    REQUIRE(srv.scheme() == "https");

    httplib::SSLClient cli("127.0.0.1", srv.bound_port());
    cli.set_ca_cert_path(cert_file.string().c_str());
    cli.enable_server_certificate_verification(true);
    cli.set_read_timeout(30, 0);

    auto h = cli.Get("/health/ready");
    REQUIRE(h);
    REQUIRE(h->status == 200);

    httplib::Headers hdrs = {{"Authorization", "Bearer " + test_key}};
    auto r = cli.Post("/v1/chat/completions", hdrs,
        R"({"model":"tls-gpt2","messages":[{"role":"user","content":"Praha"}],"max_tokens":6,"temperature":0})",
        "application/json");
    REQUIRE(r);
    REQUIRE(r->status == 200);
    auto j = nlohmann::json::parse(r->body);
    REQUIRE(j["usage"]["completion_tokens"] == 6);

    srv.stop();
    fs::remove_all(tmp);
}
#endif

TEST_CASE("REST API server: v0.3.0 protocol conformance, structured outputs, error containment, and opt-in X-LLMinfer-Cache-Session", "[integration][api][v030]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found");
    }

    const fs::path key_file = fs::temp_directory_path() / "llminfer_test_api_v030.key";
    const std::string key_a = "llminfer-v030-key-alpha-0123456789";
    const std::string key_b = "llminfer-v030-key-bravo-0123456789";
    {
        std::ofstream ofs(key_file);
        ofs << key_a << "\n" << key_b << "\n";
    }

#if defined(_WIN32)
    auto set_env_var = [](const char* k, const char* v) { _putenv_s(k, v ? v : ""); };
    auto unset_env_var = [](const char* k) { _putenv_s(k, ""); };
#else
    auto set_env_var = [](const char* k, const char* v) { ::setenv(k, v, 1); };
    auto unset_env_var = [](const char* k) { ::unsetenv(k); };
#endif

    const fs::path trace_file = fs::temp_directory_path() / "llminfer_test_api_v030_trace.jsonl";
    fs::remove(trace_file);
    const std::string trace_file_str = trace_file.string();
    set_env_var("LLMINFER_DIAGNOSTIC_TRACE_FILE", trace_file_str.c_str());
    struct TraceCleanup {
        fs::path path;
        decltype(unset_env_var) unset_fn;
        ~TraceCleanup() {
            unset_fn("LLMINFER_DIAGNOSTIC_TRACE_FILE");
            std::error_code ec;
            fs::remove(path, ec);
        }
    } trace_cleanup{trace_file, unset_env_var};

    auto read_trace_lines = [&]() -> std::vector<nlohmann::json> {
        std::vector<nlohmann::json> lines;
        std::ifstream ifs(trace_file);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) {
                lines.push_back(nlohmann::json::parse(line));
            }
        }
        return lines;
    };

    // --- Part A: Default server (enable_prefix_cache = false) ---
    {
        AppConfig cfg;
        cfg.model.path = model_path;
        cfg.model.alias = "test-v030";
        cfg.model.gpu_layers = 0;
        cfg.model.context_size = 512;
        cfg.server.enabled = true;
        cfg.server.host = "127.0.0.1";
        cfg.server.port = 0;
        cfg.server.rate_limit_rpm = 1200;
        cfg.server.rate_limit_burst = 200;
        cfg.security.authentication = "required";
        cfg.security.api_key_file = key_file.string();

        InferenceRuntime rt(cfg);
        REQUIRE(rt.load_model("test-v030", cfg.to_load_options(), true).ok());
        ApiServer srv(rt, cfg);
        REQUIRE(srv.start_async().ok());

        httplib::Client cli("127.0.0.1", srv.bound_port());
        cli.set_read_timeout(30, 0);
        const httplib::Headers hdrs_a = {{"Authorization", "Bearer " + key_a}};
        const httplib::Headers anth_hdrs = {{"x-api-key", key_a}, {"anthropic-version", "2023-06-01"}};

        // 1. /v1/completions: non-streaming, SSE streaming with include_usage & [DONE], and 400 rejections
        {
            auto rc = cli.Post("/v1/completions", hdrs_a,
                R"({"model":"test-v030","prompt":"Praha je","max_tokens":8,"temperature":0})",
                "application/json");
            REQUIRE(rc);
            REQUIRE(rc->status == 200);
            auto jc = nlohmann::json::parse(rc->body);
            REQUIRE(jc["object"] == "text_completion");
            REQUIRE(jc["choices"].size() == 1);
            REQUIRE(jc["usage"]["completion_tokens"] == 8);

            auto rcs = cli.Post("/v1/completions", hdrs_a,
                R"({"model":"test-v030","prompt":"Praha je","max_tokens":6,"temperature":0,"stream":true,"stream_options":{"include_usage":true}})",
                "application/json");
            REQUIRE(rcs);
            REQUIRE(rcs->status == 200);
            REQUIRE(rcs->body.find("text_completion") != std::string::npos);
            REQUIRE(rcs->body.find("\"usage\"") != std::string::npos);
            REQUIRE(rcs->body.find("data: [DONE]") != std::string::npos);

            auto r_echo = cli.Post("/v1/completions", hdrs_a,
                R"({"model":"test-v030","prompt":"hi","echo":true,"max_tokens":4})", "application/json");
            REQUIRE(r_echo);
            REQUIRE(r_echo->status == 400);

            auto r_n = cli.Post("/v1/completions", hdrs_a,
                R"({"model":"test-v030","prompt":"hi","n":2,"max_tokens":4})", "application/json");
            REQUIRE(r_n);
            REQUIRE(r_n->status == 400);

            auto r_lp = cli.Post("/v1/completions", hdrs_a,
                R"({"model":"test-v030","prompt":"hi","logprobs":1,"max_tokens":4})", "application/json");
            REQUIRE(r_lp);
            REQUIRE(r_lp->status == 400);
        }

        // 2. /v1/chat/completions: non-string arguments safety, undeclared tool_choice -> 400, response_format, SSE tools
        {
            // Object arguments in assistant tool_calls history must succeed (not throw json::type_error)
            auto r_obj_args = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[
                    {"role":"user","content":"Weather?"},
                    {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_w","arguments":{"city":"Praha"}}}]},
                    {"role":"tool","tool_call_id":"c1","content":"20C"}
                ],"max_tokens":6,"temperature":0})",
                "application/json");
            REQUIRE(r_obj_args);
            REQUIRE(r_obj_args->status == 200);

            // Invalid type for arguments -> 400 invalid_request_error (never 500)
            auto r_bad_args = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[
                    {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_w","arguments":42}}]}
                ],"max_tokens":6})",
                "application/json");
            REQUIRE(r_bad_args);
            REQUIRE(r_bad_args->status == 400);

            // Undeclared tool_choice -> 400
            auto r_undecl = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[{"role":"user","content":"hi"}],
                    "tools":[{"type":"function","function":{"name":"alpha","parameters":{"type":"object"}}}],
                    "tool_choice":{"type":"function","function":{"name":"missing_tool"}},"max_tokens":6})",
                "application/json");
            REQUIRE(r_undecl);
            REQUIRE(r_undecl->status == 400);
            auto ej = nlohmann::json::parse(r_undecl->body);
            REQUIRE(ej["error"]["type"] == "invalid_request_error");
            REQUIRE(ej["error"]["param"] == "tool_choice");

            // response_format: json_object & json_schema & invalid schema -> 400
            auto r_jobj = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[{"role":"user","content":"JSON"}],
                    "response_format":{"type":"json_object"},"max_tokens":128,"temperature":0})",
                "application/json");
            REQUIRE(r_jobj);
            REQUIRE(r_jobj->status == 200);
            auto jj = nlohmann::json::parse(r_jobj->body);
            const std::string jobj_content = jj["choices"][0]["message"]["content"].get<std::string>();
            INFO("json_object output: " << jobj_content << " finish_reason=" << jj["choices"][0]["finish_reason"]);
            if (jj["choices"][0]["finish_reason"] == "stop") {
                REQUIRE(nlohmann::json::parse(jobj_content).is_object());
            } else {
                REQUIRE(!jobj_content.empty());
                REQUIRE(jobj_content.front() == '{');
            }

            auto r_jschema = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[{"role":"user","content":"JSON"}],
                    "response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}},
                    "max_tokens":128,"temperature":0})",
                "application/json");
            REQUIRE(r_jschema);
            REQUIRE(r_jschema->status == 200);
            auto js_body = nlohmann::json::parse(r_jschema->body);
            const std::string js_content = js_body["choices"][0]["message"]["content"].get<std::string>();
            INFO("json_schema output: " << js_content << " finish_reason=" << js_body["choices"][0]["finish_reason"]);
            if (js_body["choices"][0]["finish_reason"] == "stop") {
                auto jsp = nlohmann::json::parse(js_content);
                REQUIRE(jsp.is_object());
                REQUIRE(jsp["ok"].is_boolean());
            } else {
                REQUIRE(!js_content.empty());
                REQUIRE(js_content.front() == '{');
            }

            auto r_bad_schema = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[{"role":"user","content":"JSON"}],
                    "response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":42}}},
                    "max_tokens":8})",
                "application/json");
            REQUIRE(r_bad_schema);
            REQUIRE(r_bad_schema->status == 400);

            // Chat completions SSE with tools declared
            auto r_sse_tools = cli.Post("/v1/chat/completions", hdrs_a,
                R"({"model":"test-v030","messages":[{"role":"user","content":"Praha"}],
                    "tools":[{"type":"function","function":{"name":"get_w","parameters":{"type":"object"}}}],
                    "max_tokens":8,"temperature":0,"stream":true})",
                "application/json");
            REQUIRE(r_sse_tools);
            REQUIRE(r_sse_tools->status == 200);
            REQUIRE(r_sse_tools->body.find("data: [DONE]") != std::string::npos);
        }

        // 3. /v1/responses: empty input:[] -> 400, function_call_output safe parsing, text.format
        {
            auto r_empty = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","input":[],"max_output_tokens":8})", "application/json");
            REQUIRE(r_empty);
            REQUIRE(r_empty->status == 400);
            REQUIRE(nlohmann::json::parse(r_empty->body)["error"]["param"] == "input");

            // Valid with instructions
            auto r_instr = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","instructions":"Say ok.","input":[],"max_output_tokens":6,"temperature":0})",
                "application/json");
            REQUIRE(r_instr);
            REQUIRE(r_instr->status == 200);

            // function_call_output with array of text parts + non-string rejection
            auto r_fco = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","input":[
                    {"type":"function_call","call_id":"fc1","name":"get_w","arguments":{"city":"Praha"}},
                    {"type":"function_call_output","call_id":"fc1","output":[{"type":"output_text","text":"20C"}]}
                ],"max_output_tokens":6,"temperature":0})",
                "application/json");
            REQUIRE(r_fco);
            REQUIRE(r_fco->status == 200);

            auto r_fco_bad = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","input":[
                    {"type":"function_call_output","call_id":"fc1","output":12345}
                ],"max_output_tokens":6})",
                "application/json");
            REQUIRE(r_fco_bad);
            REQUIRE(r_fco_bad->status == 400);

            // text.format json_schema & invalid schema -> 400
            auto r_tf = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","input":"JSON","text":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}}},"max_output_tokens":128,"temperature":0})",
                "application/json");
            REQUIRE(r_tf);
            REQUIRE(r_tf->status == 200);
            auto r_tf_body = nlohmann::json::parse(r_tf->body);
            const std::string r_tf_text = r_tf_body["output_text"].get<std::string>();
            INFO("responses json_schema output: " << r_tf_text << " status=" << r_tf_body["status"]);
            if (r_tf_body["status"] == "completed") {
                auto r_tf_out = nlohmann::json::parse(r_tf_text);
                REQUIRE(r_tf_out.is_object());
                REQUIRE(r_tf_out["n"].is_number_integer());
            } else {
                REQUIRE(!r_tf_text.empty());
                REQUIRE(r_tf_text.front() == '{');
            }

            auto r_tf_bad = cli.Post("/v1/responses", hdrs_a,
                R"({"model":"test-v030","input":"JSON","text":{"format":{"type":"json_schema","schema":{"type":"bogus"}}},"max_output_tokens":8})",
                "application/json");
            REQUIRE(r_tf_bad);
            REQUIRE(r_tf_bad->status == 400);
        }

        // 4. /v1/messages: thinking toggle (valid + invalid), tool_result.is_error, streaming vs non-streaming
        {
            auto r_bad_think = cli.Post("/v1/messages", anth_hdrs,
                R"({"model":"test-v030","max_tokens":8,"thinking":{"type":"always"},"messages":[{"role":"user","content":"hi"}]})",
                "application/json");
            REQUIRE(r_bad_think);
            REQUIRE(r_bad_think->status == 400);
            auto ej = nlohmann::json::parse(r_bad_think->body);
            REQUIRE(ej["type"] == "error");
            REQUIRE(ej["error"]["type"] == "invalid_request_error");

            auto r_tool_err = cli.Post("/v1/messages", anth_hdrs,
                R"({"model":"test-v030","max_tokens":8,"temperature":0,"messages":[
                    {"role":"user","content":"Check"},
                    {"role":"assistant","content":[{"type":"tool_use","id":"tu1","name":"get_w","input":{"city":"Praha"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","is_error":true,"content":"timeout"}]}
                ]})",
                "application/json");
            REQUIRE(r_tool_err);
            REQUIRE(r_tool_err->status == 200);

            auto r_th_sync = cli.Post("/v1/messages", anth_hdrs,
                R"({"model":"test-v030","max_tokens":8,"temperature":0,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"Praha"}]})",
                "application/json");
            REQUIRE(r_th_sync);
            REQUIRE(r_th_sync->status == 200);

            auto r_th_sse = cli.Post("/v1/messages", anth_hdrs,
                R"({"model":"test-v030","max_tokens":8,"temperature":0,"stream":true,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"Praha"}]})",
                "application/json");
            REQUIRE(r_th_sse);
            REQUIRE(r_th_sse->status == 200);
            REQUIRE(r_th_sse->body.find("event: message_start") != std::string::npos);
            REQUIRE(r_th_sse->body.find("event: content_block_stop") != std::string::npos);
            REQUIRE(r_th_sse->body.find("event: message_stop") != std::string::npos);
        }

        // 5a. Prefix cache disabled by default even when X-LLMinfer-Cache-Session header is sent
        {
            const size_t before_count = read_trace_lines().size();
            httplib::Headers cache_hdrs = {
                {"Authorization", "Bearer " + key_a},
                {"X-LLMinfer-Cache-Session", "sess-disabled-default"}
            };
            const std::string payload =
                R"({"model":"test-v030","prompt":"Praha je hlavni a soucasne nejvetsi mesto Ceske republiky.","max_tokens":4,"temperature":0})";
            REQUIRE(cli.Post("/v1/completions", cache_hdrs, payload, "application/json")->status == 200);
            REQUIRE(cli.Post("/v1/completions", cache_hdrs, payload, "application/json")->status == 200);
            auto traces = read_trace_lines();
            REQUIRE(traces.size() >= before_count + 2);
            const auto& last_trace = traces.back();
            REQUIRE_FALSE(last_trace["prefix_cache_reused"].get<bool>());
            REQUIRE(last_trace["full_prefill_reason"] == "prefix_cache_disabled");
        }

        srv.stop();
    }

    // --- Part B: Opt-in server.enable_prefix_cache = true with principal isolation ---
    {
        fs::remove(trace_file);

        AppConfig cfg;
        cfg.model.path = model_path;
        cfg.model.alias = "test-v030-cache";
        cfg.model.gpu_layers = 0;
        cfg.model.context_size = 512;
        cfg.server.enabled = true;
        cfg.server.host = "127.0.0.1";
        cfg.server.port = 0;
        cfg.server.enable_prefix_cache = true;
        cfg.server.rate_limit_rpm = 1200;
        cfg.server.rate_limit_burst = 200;
        cfg.security.authentication = "required";
        cfg.security.api_key_file = key_file.string();

        InferenceRuntime rt(cfg);
        REQUIRE(rt.load_model("test-v030-cache", cfg.to_load_options(), true).ok());
        ApiServer srv(rt, cfg);
        REQUIRE(srv.start_async().ok());

        httplib::Client cli("127.0.0.1", srv.bound_port());
        cli.set_read_timeout(30, 0);

        const std::string base_prompt =
            "Praha je hlavni a soucasne nejvetsi mesto Ceske republiky a lezi na rece Vltave.";
        const std::string body_p1 = nlohmann::json({
            {"model", "test-v030-cache"}, {"prompt", base_prompt}, {"max_tokens", 4}, {"temperature", 0}
        }).dump();
        const std::string body_p2 = nlohmann::json({
            {"model", "test-v030-cache"}, {"prompt", base_prompt + " Karel IV."}, {"max_tokens", 4}, {"temperature", 0}
        }).dump();

        httplib::Headers hdrs_a_valid = {{"Authorization", "Bearer " + key_a}, {"X-LLMinfer-Cache-Session", "alice-1.a_b"}};
        httplib::Headers hdrs_b_same_sess = {{"Authorization", "Bearer " + key_b}, {"X-LLMinfer-Cache-Session", "alice-1.a_b"}};
        httplib::Headers hdrs_a_invalid = {{"Authorization", "Bearer " + key_a}, {"X-LLMinfer-Cache-Session", "bad session/hdr!"}};

        // 1. Principal A turn 1 -> cold_kv_cache
        REQUIRE(cli.Post("/v1/completions", hdrs_a_valid, body_p1, "application/json")->status == 200);
        // 2. Principal A turn 2 with same session header -> prefix_cache_reused == true
        REQUIRE(cli.Post("/v1/completions", hdrs_a_valid, body_p2, "application/json")->status == 200);
        // 3. Principal B with SAME session header -> isolated (security_boundary_changed, no reuse)
        REQUIRE(cli.Post("/v1/completions", hdrs_b_same_sess, body_p2, "application/json")->status == 200);
        // 4. Invalid header -> ignored/treated as disabled (prefix_cache_disabled)
        REQUIRE(cli.Post("/v1/completions", hdrs_a_invalid, body_p2, "application/json")->status == 200);

        auto traces = read_trace_lines();
        REQUIRE(traces.size() == 4);
        REQUIRE_FALSE(traces[0]["prefix_cache_reused"].get<bool>());
        REQUIRE(traces[0]["full_prefill_reason"] == "cold_kv_cache");
        REQUIRE(traces[1]["prefix_cache_reused"].get<bool>());
        REQUIRE_FALSE(traces[2]["prefix_cache_reused"].get<bool>());
        REQUIRE(traces[2]["full_prefill_reason"] == "security_boundary_changed");
        REQUIRE_FALSE(traces[3]["prefix_cache_reused"].get<bool>());
        REQUIRE(traces[3]["full_prefill_reason"] == "prefix_cache_disabled");

        srv.stop();
    }

    fs::remove(key_file);
}

TEST_CASE("Model downloader: verified pull, redirect credential stripping, traversal guard, and offline verify",
          "[integration][downloader]") {
    REQUIRE(validate_safe_relative_filename("model-q4.gguf").ok());
    REQUIRE(validate_safe_relative_filename("weights/shard-00001-of-00002.gguf").ok());
    REQUIRE_FALSE(validate_safe_relative_filename("../escape.gguf").ok());
    REQUIRE_FALSE(validate_safe_relative_filename("a/../../escape.gguf").ok());
    REQUIRE_FALSE(validate_safe_relative_filename("/etc/passwd").ok());
    REQUIRE_FALSE(validate_safe_relative_filename("sub\\evil.gguf").ok());
    REQUIRE_FALSE(validate_safe_relative_filename("C:evil.gguf").ok());

    const std::string fixture_payload = "GGUF_TEST_PAYLOAD_PHASE4_VERIFIED_BYTES";
    const fs::path tmp_root = fs::temp_directory_path() / RequestScheduler::generate_request_id();
    std::error_code ec;
    REQUIRE(fs::create_directory(tmp_root));
    struct TempCleanup {
        fs::path dir;
        ~TempCleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{tmp_root};
    struct Listener {
        httplib::Server& server;
        std::thread thread;
        explicit Listener(httplib::Server& s) : server(s), thread([&s] { s.listen_after_bind(); }) {
            server.wait_until_ready();
        }
        ~Listener() { server.stop(); thread.join(); }
    };
    const fs::path seed_file = tmp_root / "seed.bin";
    {
        std::ofstream ofs(seed_file, std::ios::binary);
        ofs << fixture_payload;
    }
    auto expected_sha_res = compute_file_sha256_hex(seed_file.string());
    REQUIRE(expected_sha_res.ok());
    const std::string expected_sha = expected_sha_res.value();

    std::atomic<bool> cdn_saw_auth_header{false};
    httplib::Server cdn_srv;
    cdn_srv.Get("/cdn/tiny.gguf", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.has_header("Authorization")) {
            cdn_saw_auth_header.store(true);
        }
        res.set_content(fixture_payload, "application/octet-stream");
    });
    const int cdn_port = cdn_srv.bind_to_any_port("127.0.0.1");
    REQUIRE(cdn_port > 0);
    Listener cdn_listener(cdn_srv);

    std::atomic<bool> origin_saw_auth_header{false};
    httplib::Server hf_srv;
    hf_srv.Get("/api/models/org/tiny/revision/main", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.get_header_value("Authorization") == "Bearer secret-hf-token") {
            origin_saw_auth_header.store(true);
        }
        nlohmann::json meta = {
            {"sha", "deadbeef1234567890abcdef1234567890abcdef"},
            {"siblings", nlohmann::json::array({
                {{"rfilename", "tiny.gguf"},
                 {"size", fixture_payload.size()},
                 {"lfs", {{"oid", expected_sha}}}}
            })}
        };
        res.set_content(meta.dump(), "application/json");
    });
    hf_srv.Get("/org/tiny/resolve/deadbeef1234567890abcdef1234567890abcdef/tiny.gguf",
               [&](const httplib::Request&, httplib::Response& res) {
        res.status = 302;
        res.set_header("Location", "http://localhost:" + std::to_string(cdn_port) + "/cdn/tiny.gguf");
    });
    hf_srv.Get("/api/models/org/badsha/revision/main", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json meta = {
            {"sha", "1111111111111111111111111111111111111111"},
            {"siblings", nlohmann::json::array({
                {{"rfilename", "tiny.gguf"},
                 {"size", fixture_payload.size()},
                 {"lfs", {{"oid", "0000000000000000000000000000000000000000000000000000000000000000"}}}}
            })}
        };
        res.set_content(meta.dump(), "application/json");
    });
    hf_srv.Get("/org/badsha/resolve/1111111111111111111111111111111111111111/tiny.gguf",
               [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(fixture_payload, "application/octet-stream");
    });
    hf_srv.Get("/api/models/org/nosha/revision/main", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json meta = {
            {"sha", "2222222222222222222222222222222222222222"},
            {"siblings", nlohmann::json::array({{{"rfilename", "tiny.gguf"}}})}
        };
        res.set_content(meta.dump(), "application/json");
    });
    hf_srv.Get("/api/models/org/traversal/revision/main", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json meta = {
            {"sha", "3333333333333333333333333333333333333333"},
            {"siblings", nlohmann::json::array({{{"rfilename", "../escape.gguf"}}})}
        };
        res.set_content(meta.dump(), "application/json");
    });

    hf_srv.Get(R"(/api/models/org/revision/revision/(.+))", [](const httplib::Request& req, httplib::Response& res) {
        const auto revision = req.matches[1].str();
        const auto sha = revision == "main" ? "../../invalid" : std::string(40, 'b');
        res.set_content(nlohmann::json{{"sha", sha}, {"siblings", {{{"rfilename", "tiny.gguf"}}}}}.dump(),
                        "application/json");
    });

    hf_srv.Get("/stream.gguf", [](const httplib::Request&, httplib::Response& response) {
        response.set_chunked_content_provider("application/octet-stream", [](size_t, httplib::DataSink& sink) {
            sink.write("12345678", 8);
            sink.done();
            return true;
        });
    });
    const int hf_port = hf_srv.bind_to_any_port("127.0.0.1");
    REQUIRE(hf_port > 0);
    Listener hf_listener(hf_srv);

    const std::string hf_base = "http://127.0.0.1:" + std::to_string(hf_port);
    const fs::path dest_dir = tmp_root / "models";
    {
        PullOptions opts;
        opts.source = hf_base + "/stream.gguf";
        opts.destination_dir = dest_dir.string();
        opts.allow_insecure_loopback = true;
        opts.max_download_bytes = 7;
        uint64_t written = 0;
        auto oversized = pull_model(opts, [&](const PullProgress& progress) { written = progress.downloaded_bytes; });
        REQUIRE_FALSE(oversized.ok());
        CHECK(oversized.error().code == ErrorCode::PayloadTooLarge);
        CHECK(written <= 7);
        opts.max_download_bytes = 8;
        REQUIRE(pull_model(opts).ok());
        opts.source = "hf://org/tiny";
        opts.hf_base_url = hf_base;
        auto declared = pull_model(opts);
        REQUIRE_FALSE(declared.ok());
        CHECK(declared.error().code == ErrorCode::PayloadTooLarge);
    }
    {
        PullOptions opts;
        opts.source = "hf://org/revision";
        opts.destination_dir = dest_dir.string();
        opts.hf_base_url = hf_base;
        opts.allow_insecure_loopback = true;
        for (auto rev : {std::string{"main"}, std::string(40, 'a')}) {
            opts.revision = rev;
            auto result = pull_model(opts);
            REQUIRE_FALSE(result.ok());
            REQUIRE(result.error().code == ErrorCode::ModelInvalid);
        }
        opts.revision = "main";
        opts.source = "hf://org/tiny";
        opts.strict = true;
        auto unpinned = pull_model(opts);
        REQUIRE_FALSE(unpinned.ok());
        CHECK(unpinned.error().code == ErrorCode::Forbidden);
        opts.expected_sha256 = expected_sha;
        REQUIRE(pull_model(opts).ok());
        opts.expected_sha256 = std::string(64, '0');
        REQUIRE_FALSE(pull_model(opts).ok());
    }

    {
        PullOptions popts;
        popts.source = "hf://org/tiny";
        popts.destination_dir = dest_dir.string();
        popts.auth_token = "secret-hf-token";
        popts.hf_base_url = hf_base;
        popts.strict = true;
        popts.trust_upstream_lfs = true;
        popts.allow_insecure_loopback = true;

        auto pr = pull_model(popts);
        REQUIRE(pr.ok());
        REQUIRE(pr.value().resolved_revision == "deadbeef1234567890abcdef1234567890abcdef");
        REQUIRE(pr.value().files.size() == 1);
        REQUIRE(pr.value().files[0].verified);
        REQUIRE(pr.value().files[0].sha256 == expected_sha);
        REQUIRE(origin_saw_auth_header.load());
        REQUIRE_FALSE(cdn_saw_auth_header.load());

        auto vr = verify_model_manifest(pr.value().model_dir);
        REQUIRE(vr.ok());
        REQUIRE(vr.value().files_verified == 1);
        auto nested = fs::path(pr.value().model_dir) / "nested";
        fs::create_directory(nested);
        std::ofstream(nested / "extra.SAFETENSORS") << "unlisted";
        CHECK_FALSE(verify_model_manifest(pr.value().manifest_path).ok());
        CHECK_FALSE(pull_model(popts).ok());
        REQUIRE(fs::exists(nested / "extra.SAFETENSORS"));
        fs::remove(nested / "extra.SAFETENSORS");
        CHECK(verify_model_manifest(pr.value().manifest_path).ok());

        {
            std::ofstream ofs(pr.value().files[0].local_path, std::ios::binary | std::ios::app);
            ofs << "X";
        }
        auto vr_bad = verify_model_manifest(pr.value().model_dir);
        REQUIRE_FALSE(vr_bad.ok());
        REQUIRE(vr_bad.error().code == ErrorCode::ModelInvalid);
    }

    {
        PullOptions popts;
        popts.source = "hf://org/badsha";
        popts.destination_dir = dest_dir.string();
        popts.hf_base_url = hf_base;
        popts.allow_insecure_loopback = true;
        auto pr = pull_model(popts);
        REQUIRE_FALSE(pr.ok());
        REQUIRE(pr.error().code == ErrorCode::ModelInvalid);
    }

    {
        PullOptions popts;
        popts.source = "hf://org/nosha";
        popts.destination_dir = dest_dir.string();
        popts.hf_base_url = hf_base;
        popts.strict = true;
        popts.trust_upstream_lfs = true;
        popts.allow_insecure_loopback = true;
        auto pr = pull_model(popts);
        REQUIRE_FALSE(pr.ok());
        REQUIRE(pr.error().code == ErrorCode::Forbidden);
    }

    {
        PullOptions popts;
        popts.source = "hf://org/traversal";
        popts.destination_dir = dest_dir.string();
        popts.hf_base_url = hf_base;
        popts.allow_insecure_loopback = true;
        auto pr = pull_model(popts);
        REQUIRE_FALSE(pr.ok());
        REQUIRE(pr.error().code == ErrorCode::Forbidden);
    }

    // Phase V P0-05: malformed SHA-256 format rejected before download
    {
        PullOptions popts;
        popts.source = "hf://org/tiny";
        popts.destination_dir = dest_dir.string();
        popts.hf_base_url = hf_base;
        popts.expected_sha256 = "not-a-64-char-hex-sha";
        popts.allow_insecure_loopback = true;
        auto pr = pull_model(popts);
        REQUIRE_FALSE(pr.ok());
        REQUIRE(pr.error().code == ErrorCode::InvalidArgument);
    }

    // Phase V P0-05: parent symlink directory rejected (no traversal)
    {
        const fs::path real_target = tmp_root / "real_target";
        fs::create_directories(real_target, ec);
        const fs::path sym_root = tmp_root / "sym_models";
        fs::create_directory_symlink(real_target, sym_root, ec);
        if (!ec) {
            PullOptions popts;
            popts.source = "hf://org/tiny";
            popts.destination_dir = sym_root.string();
            popts.hf_base_url = hf_base;
            popts.allow_insecure_loopback = true;
            auto pr = pull_model(popts);
            REQUIRE_FALSE(pr.ok());
            REQUIRE(pr.error().code == ErrorCode::Forbidden);
        }
    }

    // Phase V P0-05: idempotent re-pull of verified immutable revision
    {
        const fs::path idem_dest = tmp_root / "idem_models";
        PullOptions popts;
        popts.source = "hf://org/tiny";
        popts.destination_dir = idem_dest.string();
        popts.hf_base_url = hf_base;
        popts.strict = true;
        popts.trust_upstream_lfs = true;
        popts.allow_insecure_loopback = true;
        auto pr1 = pull_model(popts);
        REQUIRE(pr1.ok());
        auto pr2 = pull_model(popts);
        REQUIRE(pr2.ok());
        REQUIRE(pr2.value().model_dir == pr1.value().model_dir);
        for (auto invalid : {R"({"files":[]})", R"({"files":[{"filename":5,"sha256":"abc"}]})",
                             R"({"files":[{"filename":"tiny.gguf","sha256":null}]})",
                             R"({"resolved_revision":[],"files":[{}]})"}) {
            std::ofstream(pr1.value().manifest_path) << invalid;
            CHECK_FALSE(verify_model_manifest(pr1.value().model_dir).ok());
        }
    }

}

TEST_CASE("Ollama-compatible REST API: NDJSON streaming, sync chat/generate, tags/ps/show, auth, and mutation rejection",
          "[integration][api][ollama]") {
    const std::string model_path = find_test_gguf();
    if (model_path.empty()) {
        if (const char* req = std::getenv("LLMINFER_REQUIRE_REAL_MODEL_TESTS"); req && std::string(req) == "1") {
            FAIL("LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 is set, but no GGUF test model was found");
        }
        SKIP("No local GGUF test model found");
    }

    const fs::path key_file = fs::temp_directory_path() / "llminfer_ollama_test_key.txt";
    const std::string api_key = "ollama-test-secret-key-0123456789";
    {
        std::ofstream ofs(key_file);
        ofs << api_key << "\n";
    }

    AppConfig cfg;
    cfg.model.path = model_path;
    cfg.model.alias = "ollama-tiny";
    cfg.model.gpu_layers = 0;
    cfg.model.context_size = 512;
    cfg.server.enabled = true;
    cfg.server.host = "127.0.0.1";
    cfg.server.port = 0;
    cfg.server.rate_limit_rpm = 600;
    cfg.server.rate_limit_burst = 100;
    cfg.security.authentication = "required";
    cfg.security.api_key_file = key_file.string();

    InferenceRuntime rt(cfg);
    REQUIRE(rt.load_model("ollama-tiny", cfg.to_load_options(), true).ok());
    ApiServer srv(rt, cfg);
    REQUIRE(srv.start_async().ok());

    httplib::Client cli("127.0.0.1", srv.bound_port());
    cli.set_read_timeout(30, 0);
    httplib::Headers hdrs = {{"Authorization", "Bearer " + api_key}};

    // 1. Auth enforced on Ollama endpoints
    {
        auto r = cli.Get("/api/tags");
        REQUIRE(r);
        REQUIRE(r->status == 401);
    }

    // 2. GET /api/version, /api/tags, /api/ps, POST /api/show
    {
        auto rv = cli.Get("/api/version", hdrs);
        REQUIRE(rv);
        REQUIRE(rv->status == 200);
        auto jv = nlohmann::json::parse(rv->body);
        REQUIRE(jv.contains("version"));

        auto rt_tags = cli.Get("/api/tags", hdrs);
        REQUIRE(rt_tags);
        REQUIRE(rt_tags->status == 200);
        auto jt = nlohmann::json::parse(rt_tags->body);
        REQUIRE(jt["models"].is_array());
        REQUIRE(jt["models"].size() >= 1);
        REQUIRE(jt["models"][0]["name"] == "ollama-tiny");

        auto rps = cli.Get("/api/ps", hdrs);
        REQUIRE(rps);
        REQUIRE(rps->status == 200);
        auto jps = nlohmann::json::parse(rps->body);
        REQUIRE(jps["models"].size() == 1);

        auto rshow = cli.Post("/api/show", hdrs, R"({"model":"ollama-tiny"})", "application/json");
        REQUIRE(rshow);
        REQUIRE(rshow->status == 200);
        auto jshow = nlohmann::json::parse(rshow->body);
        REQUIRE(jshow["details"]["format"] == "gguf");
    }

    // 3. POST /api/chat non-streaming (stream: false)
    {
        auto r = cli.Post("/api/chat", hdrs,
            R"({"model":"ollama-tiny","stream":false,"keep_alive":"2m","options":{"temperature":0,"num_predict":8},"messages":[{"role":"user","content":"Praha je"}]})",
            "application/json");
        REQUIRE(r);
        REQUIRE(r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        REQUIRE(j["done"] == true);
        REQUIRE(j["message"]["role"] == "assistant");
        REQUIRE_FALSE(j["message"]["content"].get<std::string>().empty());
        REQUIRE(j["eval_count"].get<int>() > 0);
        REQUIRE(j["total_duration"].get<int64_t>() > 0);
    }

    // 4. POST /api/chat NDJSON streaming (stream default = true, NO SSE data: framing)
    {
        auto r = cli.Post("/api/chat", hdrs,
            R"({"model":"ollama-tiny","options":{"temperature":0,"num_predict":8},"messages":[{"role":"user","content":"Praha je"}]})",
            "application/json");
        REQUIRE(r);
        REQUIRE(r->status == 200);
        REQUIRE(r->get_header_value("Content-Type").find("application/x-ndjson") != std::string::npos);
        REQUIRE(r->body.find("data:") == std::string::npos);

        std::istringstream iss(r->body);
        std::string line;
        int lines = 0;
        bool saw_done = false;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            auto j = nlohmann::json::parse(line);
            REQUIRE(j["model"] == "ollama-tiny");
            if (j["done"].get<bool>()) {
                saw_done = true;
                REQUIRE(j["eval_count"].get<int>() > 0);
            }
            ++lines;
        }
        REQUIRE(lines >= 2);
        REQUIRE(saw_done);
    }

    // 5. POST /api/generate raw NDJSON streaming
    {
        auto r = cli.Post("/api/generate", hdrs,
            R"({"model":"ollama-tiny","prompt":"Praha je","raw":true,"options":{"temperature":0,"num_predict":6}})",
            "application/json");
        REQUIRE(r);
        REQUIRE(r->status == 200);
        REQUIRE(r->get_header_value("Content-Type").find("application/x-ndjson") != std::string::npos);
        std::istringstream iss(r->body);
        std::string line;
        bool saw_done = false;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            auto j = nlohmann::json::parse(line);
            REQUIRE(j.contains("response"));
            if (j["done"].get<bool>()) saw_done = true;
        }
        REQUIRE(saw_done);
    }

    // 6. Explicit rejection of remote mutation endpoints & filesystem path model IDs
    {
        auto rpull = cli.Post("/api/pull", hdrs, R"({"name":"llama3"})", "application/json");
        REQUIRE(rpull);
        REQUIRE(rpull->status == 403);

        auto rdel = cli.Delete("/api/delete", hdrs);
        REQUIRE(rdel);
        REQUIRE(rdel->status == 403);

        auto rpath = cli.Post("/api/chat", hdrs,
            R"({"model":"/etc/passwd","stream":false,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(rpath);
        REQUIRE(rpath->status == 403);

        // A shared server must not let one caller evict another caller's model.
        const auto before = rt.list_resident_models();
        REQUIRE(before.size() == 1);
        auto zero = cli.Post("/api/generate", hdrs,
            R"({"model":"ollama-tiny","stream":false,"prompt":"Hello","options":{"num_predict":1},"keep_alive":0})",
            "application/json");
        REQUIRE(zero);
        REQUIRE(zero->status == 200);
        const auto after = rt.list_resident_models();
        REQUIRE(after.size() == 1);
        CHECK(after.front().idle_timeout_seconds == before.front().idle_timeout_seconds);

        // Malformed keep_alive duration MUST return 400 InvalidArgument
        auto rbad_ka = cli.Post("/api/chat", hdrs,
            R"({"model":"ollama-tiny","stream":false,"keep_alive":"bogus_duration","messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(rbad_ka);
        REQUIRE(rbad_ka->status == 400);
    }

    srv.stop();
    std::error_code ec;
    fs::remove(key_file, ec);
}

TEST_CASE("Ollama emits only declared calls with object arguments", "[audit][ollama]") {
    GenerationResult result;
    for (auto status : {ToolCallStatus::Incomplete, ToolCallStatus::UnsupportedSyntax,
                        ToolCallStatus::UnknownTool, ToolCallStatus::InvalidJson}) {
        result.tool_calls.push_back({"", "bad", "{}", status, ""});
    }
    for (auto args : {"[1]", "{", "null"}) {
        result.tool_calls.push_back({"", "bad", args, ToolCallStatus::Valid, ""});
    }
    result.tool_calls.push_back({"", "ok", "{}", ToolCallStatus::Valid, ""});
    auto chunk = api::ollama::format_chat_chunk("test", "", true, &result);
    auto calls = chunk.at("message").at("tool_calls");
    REQUIRE(calls.size() == 1);
    CHECK(calls.at(0).at("function").at("name") == "ok");
}

TEST_CASE("Listener enforces credentials, proxy peer and probe limits without weights", "[audit][listener]") {
    AppConfig cfg;
    cfg.server.port = 0;
    cfg.security.authentication = "REQUIRED";
    cfg.security.api_key_env.clear();
    const auto file = fs::temp_directory_path() / RequestScheduler::generate_request_id();
    const std::string key = "listener-test-key-123456";
    std::ofstream(file) << key << "\n";
    struct Cleanup { fs::path file; ~Cleanup() { std::error_code ec; fs::remove(file, ec); } } cleanup{file};
    cfg.security.api_key_file = file.string();
    InferenceRuntime runtime(cfg);
    SECTION("header handling") {
        ApiServer server(runtime, cfg);
        REQUIRE(server.start_async().ok());
        httplib::Client client("127.0.0.1", server.bound_port());
        auto check = [&](const httplib::Headers& headers, int status) {
            auto r = client.Get("/v1/models", headers);
            REQUIRE(r);
            CHECK(r->status == status);
        };
        check({}, 401);
        check({{"Authorization", "BEARER " + key}}, 200);
        check({{"x-api-key", key}}, 200);
        check({{"Authorization", "Bearer " + key}, {"x-api-key", key}}, 401);
        check({{"Authorization", "Basic ignored"}, {"x-api-key", key}}, 401);
        check({{"Authorization", "Bearer " + key}, {"authorization", "Bearer other"}}, 401);
        check({{"x-api-key", key}, {"X-Api-Key", key}}, 401);
    }
    SECTION("Ollama rejects malformed fields before inference") {
        ApiServer server(runtime, cfg);
        REQUIRE(server.start_async().ok());
        httplib::Client client("127.0.0.1", server.bound_port());
        const httplib::Headers headers{{"x-api-key", key}};
        for (auto path : {"/api/chat", "/api/generate"}) {
            for (auto body : {R"({"stream":"false","model":"test"})", R"({"prompt":123,"model":"test"})",
                              R"({"raw":[],"model":"test"})", R"({"options":{"top_p":2},"model":"test"})",
                              R"({"options":{"top_k":4294967296},"model":"test"})"}) {
                auto r = client.Post(path, headers, body, "application/json");
                REQUIRE(r);
                CHECK(r->status == 400);
                CHECK(nlohmann::json::parse(r->body).contains("error"));
            }
        }
    }
    SECTION("trusted proxies only") {
        cfg.server.host = "0.0.0.0";
        cfg.server.allow_cleartext_behind_trusted_proxy = true;
        cfg.server.trusted_proxies = {"192.0.2.1"};
        ApiServer server(runtime, cfg);
        REQUIRE(server.start_async().ok());
        httplib::Client client("127.0.0.1", server.bound_port());
        auto r = client.Get("/health/live", httplib::Headers{{"X-Forwarded-For", "192.0.2.1"}});
        REQUIRE(r);
        CHECK(r->status == 403);
    }
    SECTION("readiness shares rate limits") {
        cfg.server.rate_limit_burst = cfg.server.rate_limit_rpm = 1;
        ApiServer server(runtime, cfg);
        REQUIRE(server.start_async().ok());
        httplib::Client client("127.0.0.1", server.bound_port());
        auto first = client.Get("/health/ready");
        REQUIRE(first);
        CHECK(first->status == 503);
        auto second = client.Get("/health/ready");
        REQUIRE(second);
        CHECK(second->status == 429);
    }
}
