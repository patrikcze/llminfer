#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "llminfer/config.hpp"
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
        REQUIRE(r2->body.find("test-gpt2") != std::string::npos);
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
