#include "llminfer/server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif

#include <httplib.h>
#include <nlohmann/json.hpp>

#if defined(LLMINFER_ENABLE_TLS) && LLMINFER_ENABLE_TLS
#include <openssl/sha.h>
#include <openssl/ssl.h>
#endif

#include "llminfer/logging.hpp"
#include "llminfer/security.hpp"
#include "api/ollama/ollama_adapter.hpp"
#include "api/anthropic/anthropic_adapter.hpp"
#include "api/openai/openai_adapter.hpp"

namespace llminfer {

namespace {

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// Bounded thread-safe queue connecting the generation callback to cpp-httplib's chunked SSE writer.
// Enforces both event-count and byte ceilings with deadline-aware waits so a slow or disconnected
// client cannot stall generation or grow memory without bound.
struct BoundedSseQueue {
    static constexpr size_t kMaxBuffered = 64;
    static constexpr size_t kMaxBufferedBytes = 2 * 1024 * 1024; // 2 MiB
    static constexpr std::chrono::seconds kDefaultPushTimeout{30};
    static constexpr std::chrono::seconds kHeartbeatInterval{15};

    enum class PopStatus { Item, Finished, Timeout };

    std::mutex mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::deque<std::string> items;
    size_t buffered_bytes = 0;
    bool finished = false;
    bool consumer_aborted = false;

    bool is_aborted() {
        std::lock_guard<std::mutex> lock(mu);
        return consumer_aborted;
    }

    bool push(std::string chunk,
              std::chrono::steady_clock::time_point deadline =
                  std::chrono::steady_clock::now() + kDefaultPushTimeout) {
        const size_t chunk_size = chunk.size();
        std::unique_lock<std::mutex> lock(mu);
        const bool ready = cv_not_full.wait_until(lock, deadline, [&] {
            if (consumer_aborted || finished) return true;
            if (items.empty()) return true; // always allow at least 1 item so oversized single events cannot deadlock
            return items.size() < kMaxBuffered &&
                   buffered_bytes + chunk_size <= kMaxBufferedBytes;
        });
        if (!ready) {
            consumer_aborted = true;
            cv_not_empty.notify_all();
            return false;
        }
        if (consumer_aborted || finished) return false;
        buffered_bytes += chunk_size;
        items.push_back(std::move(chunk));
        cv_not_empty.notify_one();
        return true;
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lock(mu);
            finished = true;
        }
        cv_not_empty.notify_all();
        cv_not_full.notify_all();
    }

    void abort_consumer() {
        {
            std::lock_guard<std::mutex> lock(mu);
            consumer_aborted = true;
        }
        cv_not_full.notify_all();
        cv_not_empty.notify_all();
    }

    PopStatus pop(std::string& out,
                  std::chrono::milliseconds timeout = kHeartbeatInterval) {
        std::unique_lock<std::mutex> lock(mu);
        const bool woke = cv_not_empty.wait_for(lock, timeout, [&] {
            return !items.empty() || finished || consumer_aborted;
        });
        if (!woke) {
            return PopStatus::Timeout;
        }
        if (items.empty()) {
            return PopStatus::Finished;
        }
        out = std::move(items.front());
        buffered_bytes -= std::min(buffered_bytes, out.size());
        items.pop_front();
        cv_not_full.notify_one();
        return PopStatus::Item;
    }
};

struct QueueFinishGuard {
    std::shared_ptr<BoundedSseQueue> queue;
    ~QueueFinishGuard() {
        if (queue) queue->finish();
    }
};

bool is_valid_ip_literal(const std::string& candidate) {
    if (candidate.empty() || candidate.size() > 64) return false;
    unsigned char buf[sizeof(struct in6_addr)]{};
#if defined(_WIN32)
    return InetPtonA(AF_INET, candidate.c_str(), buf) == 1 ||
           InetPtonA(AF_INET6, candidate.c_str(), buf) == 1;
#else
    return ::inet_pton(AF_INET, candidate.c_str(), buf) == 1 ||
           ::inet_pton(AF_INET6, candidate.c_str(), buf) == 1;
#endif
}

std::string trim_ascii_ws(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
}

bool is_anthropic_path(const std::string& path) {
    return path.rfind("/v1/messages", 0) == 0;
}

void write_protocol_error(httplib::Response& res, const Error& err, bool anthropic_format) {
    res.status = err.http_status();
    const auto j = anthropic_format
                       ? api::anthropic::format_error(err)
                       : api::openai::format_error(err);
    res.set_content(j.dump(), "application/json");
}

std::string extract_client_ip(const httplib::Request& req, const ServerConfig& scfg) {
    std::string peer_ip = req.remote_addr;
    if (!is_trusted_proxy(scfg, peer_ip) || !req.has_header("X-Forwarded-For")) {
        return peer_ip;
    }

    // Walk X-Forwarded-For right-to-left: skip valid trusted proxy hops and stop at
    // the first valid untrusted IP. Any invalid entry fails closed to peer_ip.
    const std::string xff = req.get_header_value("X-Forwarded-For");
    std::vector<std::string> hops;
    size_t start = 0;
    while (start <= xff.size()) {
        const size_t comma = xff.find(',', start);
        const std::string raw = (comma == std::string::npos)
                                    ? xff.substr(start)
                                    : xff.substr(start, comma - start);
        std::string hop = trim_ascii_ws(raw);
        if (!hop.empty()) hops.push_back(std::move(hop));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }

    for (auto it = hops.rbegin(); it != hops.rend(); ++it) {
        if (!is_valid_ip_literal(*it)) {
            return peer_ip;
        }
        if (!is_trusted_proxy(scfg, *it)) {
            return *it;
        }
    }
    return peer_ip;
}

std::string extract_auth_token(const httplib::Request& req) {
    if (req.has_header("Authorization")) {
        const std::string val = req.get_header_value("Authorization");
        if (val.size() > 7 &&
            (val.rfind("Bearer ", 0) == 0 || val.rfind("bearer ", 0) == 0)) {
            return val.substr(7);
        }
    }
    if (req.has_header("x-api-key")) {
        return req.get_header_value("x-api-key");
    }
    if (req.has_header("X-Api-Key")) {
        return req.get_header_value("X-Api-Key");
    }
    return {};
}

std::string hash_secret_token(const std::string& token) {
    if (token.empty()) return "anon";
#if defined(LLMINFER_ENABLE_TLS) && LLMINFER_ENABLE_TLS
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(token.data()), token.size(), digest);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) { // 128-bit truncated SHA-256 boundary tag
        oss << std::setw(2) << static_cast<unsigned int>(digest[i]);
    }
    return oss.str();
#else
    // Dual 64-bit FNV-1a fallback when built without OpenSSL
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL;
    for (unsigned char c : token) {
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 ^ static_cast<unsigned char>(c ^ 0x5AU)) * 14695981039346656037ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
#endif
}

std::string make_client_boundary(
    const char* protocol_prefix,
    const httplib::Request& req,
    const ServerConfig& scfg) {
    // Include a monotonic per-request nonce so distinct end-user conversations sharing
    // the same API key or IP never reuse each other's KV prefix cache by default.
    static std::atomic<uint64_t> req_nonce{1};
    const uint64_t nonce = req_nonce.fetch_add(1, std::memory_order_relaxed);
    return std::string(protocol_prefix) + "-" + extract_client_ip(req, scfg) + "-" +
           hash_secret_token(extract_auth_token(req)) + "-r" + std::to_string(nonce);
}

bool is_valid_cache_session_header(const std::string& val) {
    if (val.empty() || val.size() > 128) return false;
    for (unsigned char c : val) {
        const bool ok = (c >= 'A' && c <= 'Z') ||
                        (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

std::string make_scoped_client_boundary(
    const char* protocol_prefix,
    const httplib::Request& req,
    const ServerConfig& scfg,
    const std::string& session_id) {
    const std::string material = std::string(protocol_prefix) + "|" +
                                 extract_client_ip(req, scfg) + "|" +
                                 hash_secret_token(extract_auth_token(req)) + "|" +
                                 session_id;
    return std::string(protocol_prefix) + "-sess-" + hash_secret_token(material);
}

struct ResolvedCacheBoundary {
    std::string boundary_id;
    PrefixCachePolicy policy = PrefixCachePolicy::Off;
};

ResolvedCacheBoundary resolve_request_cache_boundary(
    const char* protocol_prefix,
    const httplib::Request& req,
    const ServerConfig& scfg) {
    if (scfg.enable_prefix_cache && req.has_header("X-LLMinfer-Cache-Session")) {
        const std::string session_id = req.get_header_value("X-LLMinfer-Cache-Session");
        if (is_valid_cache_session_header(session_id)) {
            return {
                make_scoped_client_boundary(protocol_prefix, req, scfg, session_id),
                PrefixCachePolicy::SessionScoped
            };
        }
    }
    return {
        make_client_boundary(protocol_prefix, req, scfg),
        PrefixCachePolicy::Off
    };
}

} // namespace

struct ApiServer::Impl {
    std::unique_ptr<httplib::Server> server;
    std::thread server_thread;
    std::mutex active_mu;
    std::unordered_map<std::string, uint32_t> active_by_principal;
    uint32_t max_per_principal = 8;

    struct SlotLease {
        ApiServer::Impl* owner = nullptr;
        std::string key;
        ~SlotLease() {
            if (!owner) return;
            std::lock_guard<std::mutex> lock(owner->active_mu);
            auto it = owner->active_by_principal.find(key);
            if (it != owner->active_by_principal.end()) {
                if (it->second <= 1) {
                    owner->active_by_principal.erase(it);
                } else {
                    --it->second;
                }
            }
        }
    };

    std::shared_ptr<SlotLease> try_acquire_slot(const std::string& key) {
        std::lock_guard<std::mutex> lock(active_mu);
        uint32_t& count = active_by_principal[key];
        if (count >= max_per_principal) {
            return nullptr;
        }
        ++count;
        return std::shared_ptr<SlotLease>(new SlotLease{this, key});
    }
};

ApiServer::ApiServer(InferenceRuntime& runtime, AppConfig config)
    : runtime_(runtime),
      config_(std::move(config)),
      rate_limiter_(std::make_unique<RateLimiter>(config_.server.rate_limit_rpm, config_.server.rate_limit_burst)),
      impl_(std::make_unique<Impl>()) {}

ApiServer::~ApiServer() {
    stop();
}

Result<void> ApiServer::start() {
    auto keys_res = load_api_keys(config_.security);
    if (!keys_res.ok()) return keys_res.error();
    api_keys_ = std::move(keys_res.value());

    auto policy_res = validate_server_security_policy(
        config_.server, config_.security, config_.tls, api_keys_);
    if (!policy_res.ok()) return policy_res.error();

    if (config_.tls.enabled) {
#if defined(LLMINFER_ENABLE_TLS) && LLMINFER_ENABLE_TLS
        auto ssl_srv = std::make_unique<httplib::SSLServer>(
            config_.tls.certificate_file.c_str(),
            config_.tls.private_key_file.c_str(),
            config_.tls.ca_chain_file.empty() ? nullptr : config_.tls.ca_chain_file.c_str());
        if (!ssl_srv->is_valid()) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "Failed to initialize OpenSSL TLS server context (verify certificate and private key)");
        }
        // Enforce TLS 1.2 minimum (TLS 1.3 preferred by OpenSSL 3)
        if (SSL_CTX* ctx = static_cast<SSL_CTX*>(ssl_srv->tls_context())) {
            const int min_ver = (config_.tls.min_version == "1.3") ? TLS1_3_VERSION : TLS1_2_VERSION;
            SSL_CTX_set_min_proto_version(ctx, min_ver);
            SSL_CTX_set_options(ctx, SSL_OP_NO_COMPRESSION | SSL_OP_CIPHER_SERVER_PREFERENCE);
        }
        impl_->server = std::move(ssl_srv);
#else
        return Error::make(ErrorCode::UnsupportedFeature,
                           "TLS requested, but this binary was compiled without OpenSSL TLS support");
#endif
    } else {
        impl_->server = std::make_unique<httplib::Server>();
    }

    auto& srv = *impl_->server;
    const size_t max_threads = std::max<size_t>(2, std::min<size_t>(config_.server.max_connections, 64));
    impl_->max_per_principal = std::max<uint32_t>(2, std::min<uint32_t>(config_.server.max_connections, 8));
    srv.new_task_queue = [max_threads] { return new httplib::ThreadPool(max_threads); };
    srv.set_payload_max_length(config_.server.max_request_bytes);
    srv.set_read_timeout(static_cast<time_t>(config_.server.request_timeout_seconds), 0);
    srv.set_write_timeout(static_cast<time_t>(config_.server.request_timeout_seconds), 0);
    srv.set_idle_interval(0, 100000);
    srv.set_keep_alive_timeout(static_cast<time_t>(config_.server.idle_timeout_seconds));
    srv.set_default_headers({
        {"X-Content-Type-Options", "nosniff"},
        {"Cache-Control", "no-store"}
    });

    // Global pre-routing middleware: CORS, header bounds, auth, rate limiting
    srv.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        const bool anthropic = is_anthropic_path(req.path);

        // Enforce header size budget
        size_t total_hdr_bytes = 0;
        for (const auto& [k, v] : req.headers) {
            total_hdr_bytes += k.size() + v.size() + 4;
        }
        if (total_hdr_bytes > config_.server.max_header_bytes) {
            write_protocol_error(res, Error::make(ErrorCode::PayloadTooLarge, "Request headers exceed size limit"), anthropic);
            return httplib::Server::HandlerResponse::Handled;
        }

        // Strict CORS (disabled by default)
        if (req.has_header("Origin")) {
            const std::string origin = req.get_header_value("Origin");
            if (is_origin_allowed(config_.server, origin)) {
                res.set_header("Access-Control-Allow-Origin", origin);
                res.set_header("Vary", "Origin");
                res.set_header("Access-Control-Allow-Headers",
                               "Authorization, Content-Type, x-api-key, anthropic-version, X-LLMinfer-Cache-Session");
                res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            }
            if (req.method == "OPTIONS") {
                res.status = is_origin_allowed(config_.server, origin) ? 204 : 403;
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        // Health probes stay unauthenticated (and leak zero sensitive information)
        if (req.path == "/health/live" || req.path == "/health/ready") {
            return httplib::Server::HandlerResponse::Unhandled;
        }

        // Authentication (constant-time comparison against loaded API keys)
        if (config_.security.authentication == "required") {
            const std::string token = extract_auth_token(req);
            bool matched = false;
            for (const auto& valid_key : api_keys_) {
                if (constant_time_equals(token, valid_key)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                res.set_header("WWW-Authenticate", "Bearer");
                write_protocol_error(
                    res,
                    Error::make(ErrorCode::Unauthorized, "Invalid or missing API key"),
                    anthropic);
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        // Rate limiting per client IP
        const std::string client_ip = extract_client_ip(req, config_.server);
        if (!rate_limiter_->allow(client_ip)) {
            write_protocol_error(
                res,
                Error::make(ErrorCode::RateLimited, "Rate limit exceeded; retry later"),
                anthropic);
            return httplib::Server::HandlerResponse::Handled;
        }

        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Operational endpoints
    srv.Get("/health/live", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(R"({"status":"live"})", "application/json");
    });

    srv.Get("/health/ready", [this](const httplib::Request&, httplib::Response& res) {
        if (runtime_.is_ready()) {
            const auto st = runtime_.status();
            nlohmann::json j = {
                {"status", "ready"},
                {"model", st.active_model_alias},
                {"backend", st.active_backend}
            };
            res.status = 200;
            res.set_content(j.dump(), "application/json");
        } else {
            res.status = 503;
            res.set_content(R"({"status":"not_ready"})", "application/json");
        }
    });

    srv.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        if (!config_.server.metrics_enabled) {
            res.status = 404;
            res.set_content(R"({"error":"metrics disabled"})", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(runtime_.prometheus_metrics(), "text/plain; version=0.0.4; charset=utf-8");
    });

    // OpenAI: GET /v1/models
    srv.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(api::openai::build_models_list(runtime_).dump(), "application/json");
    });

    // OpenAI: GET /v1/models/{model}
    srv.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        const std::string model_id = req.matches[1];
        auto r = api::openai::build_model_object(runtime_, model_id);
        if (!r.ok()) {
            write_protocol_error(res, r.error(), false);
            return;
        }
        res.status = 200;
        res.set_content(r.value().dump(), "application/json");
    });

    // OpenAI: POST /v1/chat/completions
    srv.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON request body", e.what()), false);
            return;
        }

        const auto cache_ctx = resolve_request_cache_boundary("api-openai", req, config_.server);
        auto lease = impl_->try_acquire_slot(extract_client_ip(req, config_.server) + ":" + hash_secret_token(extract_auth_token(req)));
        if (!lease) {
            write_protocol_error(res, Error::make(ErrorCode::RateLimited, "Too many concurrent requests for this client"), false);
            return;
        }
        bool include_usage = false;
        Result<GenerationRequest> parsed_res = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            parsed_res = api::openai::parse_chat_completions_request(body, runtime_, cache_ctx.boundary_id, &include_usage);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), false);
            return;
        }
        if (!parsed_res.ok()) {
            write_protocol_error(res, parsed_res.error(), false);
            return;
        }
        auto gen_req = std::move(parsed_res.value());
        gen_req.prefix_cache_policy = cache_ctx.policy;
        const int64_t created_ts = unix_now();

        if (!gen_req.stream) {
            auto r = runtime_.generate(gen_req);
            if (!r.ok()) {
                write_protocol_error(res, r.error(), false);
                return;
            }
            res.status = 200;
            res.set_content(api::openai::format_chat_completion_response(r.value(), created_ts).dump(), "application/json");
            return;
        }

        // Streaming SSE (OpenAI Chat Completions format)
        auto queue = std::make_shared<BoundedSseQueue>();
        auto cancel_tok = gen_req.cancel;
        const std::string cmpl_id = gen_req.request_id;
        const std::string model_name = gen_req.model;
        const bool has_tools = !gen_req.tools.empty();

        auto worker = std::make_shared<std::thread>(
            [this, lease, gen_req = std::move(gen_req), queue, cancel_tok, created_ts, cmpl_id, model_name, include_usage, has_tools]() mutable {
                QueueFinishGuard finish_guard{queue};
                try {
                    // Initial role chunk
                    auto first_chunk = api::openai::format_chat_completion_chunk(
                        cmpl_id, model_name, created_ts, std::string("assistant"), std::string(""), std::nullopt, std::nullopt);
                    if (!queue->push("data: " + first_chunk.dump() + "\n\n")) {
                        cancel_tok.cancel(true);
                        return;
                    }

                    bool streamed_tool_calls_emitted = false;
                    std::vector<GenerationEvent> buffered_tool_events;

                    auto emit_tool_event = [&](const GenerationEvent& ev) -> bool {
                        if (ev.type == GenerationEventType::ToolCallStart) {
                            auto c = api::openai::format_chat_completion_tool_call_chunk(
                                cmpl_id, model_name, created_ts,
                                ev.tool_call_index, ev.tool_call_id, ev.tool_call_name, std::string(""));
                            if (!queue->push("data: " + c.dump() + "\n\n")) {
                                cancel_tok.cancel(true);
                                return false;
                            }
                        } else if (ev.type == GenerationEventType::ToolCallDelta && !ev.arguments_delta.empty()) {
                            auto c = api::openai::format_chat_completion_tool_call_chunk(
                                cmpl_id, model_name, created_ts,
                                ev.tool_call_index, std::nullopt, std::nullopt, ev.arguments_delta);
                            if (!queue->push("data: " + c.dump() + "\n\n")) {
                                cancel_tok.cancel(true);
                                return false;
                            }
                        }
                        return true;
                    };

                    auto res_gen = runtime_.generate(gen_req, [&](const GenerationEvent& ev) -> bool {
                        if (queue->is_aborted()) {
                            cancel_tok.cancel(true);
                            return false;
                        }
                        if (ev.type == GenerationEventType::TextDelta) {
                            // If tools are declared, hold text until final parsing if tool tags appear; otherwise stream live!
                            if (!has_tools) {
                                auto c = api::openai::format_chat_completion_chunk(
                                    cmpl_id, model_name, created_ts, std::nullopt, ev.text, std::nullopt, std::nullopt);
                                if (!queue->push("data: " + c.dump() + "\n\n")) {
                                    cancel_tok.cancel(true);
                                    return false;
                                }
                            }
                        } else if (ev.type == GenerationEventType::ToolCallStart ||
                                   ev.type == GenerationEventType::ToolCallDelta ||
                                   ev.type == GenerationEventType::ToolCallComplete) {
                            if (ev.type == GenerationEventType::ToolCallStart) {
                                streamed_tool_calls_emitted = true;
                            }
                            if (has_tools) {
                                buffered_tool_events.push_back(ev);
                            } else if (!emit_tool_event(ev)) {
                                return false;
                            }
                        }
                        return !queue->is_aborted();
                    });

                    if (res_gen.ok() && !queue->is_aborted() && !cancel_tok.is_cancelled()) {
                        const auto& out = res_gen.value();
                        if (has_tools) {
                            if (!out.text.empty()) {
                                auto c = api::openai::format_chat_completion_chunk(
                                    cmpl_id, model_name, created_ts, std::nullopt, out.text, std::nullopt, std::nullopt);
                                if (!queue->push("data: " + c.dump() + "\n\n")) return;
                            }
                            if (streamed_tool_calls_emitted) {
                                for (const auto& tev : buffered_tool_events) {
                                    if (!emit_tool_event(tev)) return;
                                }
                            } else if (!out.tool_calls.empty()) {
                                auto tc_chunk = api::openai::format_chat_completion_chunk(
                                    cmpl_id, model_name, created_ts, std::nullopt, std::nullopt, out.tool_calls, std::nullopt);
                                if (!queue->push("data: " + tc_chunk.dump() + "\n\n")) return;
                            }
                        }
                        auto final_chunk = api::openai::format_chat_completion_chunk(
                            cmpl_id, model_name, created_ts, std::nullopt, std::nullopt, std::nullopt,
                            std::string(finish_reason_openai(out.finish_reason)),
                            include_usage ? std::optional<TokenUsage>(out.usage) : std::nullopt);
                        if (!queue->push("data: " + final_chunk.dump() + "\n\n")) return;
                        (void)queue->push("data: [DONE]\n\n");
                    } else if (!res_gen.ok() && res_gen.error().code != ErrorCode::Cancelled &&
                               res_gen.error().code != ErrorCode::ClientDisconnected &&
                               !queue->is_aborted()) {
                        (void)queue->push("data: " + api::openai::format_error(res_gen.error()).dump() + "\n\n");
                        (void)queue->push("data: [DONE]\n\n");
                    }
                } catch (const std::exception& e) {
                    log_error(std::string("OpenAI chat SSE worker exception: ") + e.what());
                    if (!queue->is_aborted()) {
                        (void)queue->push("data: " + api::openai::format_error(
                            Error::make(ErrorCode::InternalError, "Streaming worker error")).dump() + "\n\n");
                        (void)queue->push("data: [DONE]\n\n");
                    }
                } catch (...) {
                    log_error("OpenAI chat SSE worker unknown exception");
                }
            });

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [queue, cancel_tok](size_t, httplib::DataSink& sink) {
                std::string chunk;
                const auto st = queue->pop(chunk);
                if (st == BoundedSseQueue::PopStatus::Finished) {
                    sink.done();
                    return false;
                }
                if (st == BoundedSseQueue::PopStatus::Timeout) {
                    static constexpr char kHeartbeat[] = ": keep-alive\n\n";
                    if (!sink.write(kHeartbeat, sizeof(kHeartbeat) - 1)) {
                        cancel_tok.cancel(true);
                        queue->abort_consumer();
                        return false;
                    }
                    return true;
                }
                if (!sink.write(chunk.data(), chunk.size())) {
                    cancel_tok.cancel(true);
                    queue->abort_consumer();
                    return false;
                }
                return true;
            },
            [queue, cancel_tok, worker](bool ok) {
                cancel_tok.cancel(!ok);
                queue->abort_consumer();
                if (worker->joinable()) worker->join();
            });
    });

    // OpenAI: POST /v1/responses (Distinct Responses API adapter!)
    srv.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON request body", e.what()), false);
            return;
        }

        const auto cache_ctx = resolve_request_cache_boundary("api-resp", req, config_.server);
        auto lease = impl_->try_acquire_slot(extract_client_ip(req, config_.server) + ":" + hash_secret_token(extract_auth_token(req)));
        if (!lease) {
            write_protocol_error(res, Error::make(ErrorCode::RateLimited, "Too many concurrent requests for this client"), false);
            return;
        }
        Result<api::openai::ParsedResponsesRequest> parsed_res = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            parsed_res = api::openai::parse_responses_request(body, runtime_, cache_ctx.boundary_id);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), false);
            return;
        }
        if (!parsed_res.ok()) {
            write_protocol_error(res, parsed_res.error(), false);
            return;
        }
        auto parsed = std::move(parsed_res.value());
        parsed.gen_req.prefix_cache_policy = cache_ctx.policy;
        const int64_t created_ts = unix_now();

        if (!parsed.gen_req.stream) {
            auto r = runtime_.generate(parsed.gen_req);
            if (!r.ok()) {
                write_protocol_error(res, r.error(), false);
                return;
            }
            const std::string status = (r.value().finish_reason == FinishReason::Length) ? "incomplete" : "completed";
            res.status = 200;
            res.set_content(
                api::openai::format_responses_object(parsed, r.value(), created_ts, unix_now(), status).dump(),
                "application/json");
            return;
        }

        // Semantic Responses API SSE stream (supports both output_text and function_call items)
        auto queue = std::make_shared<BoundedSseQueue>();
        auto cancel_tok = parsed.gen_req.cancel;
        const bool has_tools = !parsed.gen_req.tools.empty();
        auto worker = std::make_shared<std::thread>([this, lease, parsed = std::move(parsed), queue, cancel_tok, created_ts, has_tools]() mutable {
            QueueFinishGuard finish_guard{queue};
            try {
                int seq = 0;
                auto emit = [&](const std::string& ev_type, nlohmann::json payload) -> bool {
                    payload["type"] = ev_type;
                    payload["sequence_number"] = seq++;
                    if (!queue->push("event: " + ev_type + "\ndata: " + payload.dump() + "\n\n")) {
                        cancel_tok.cancel(true);
                        return false;
                    }
                    return true;
                };

                GenerationResult empty_res;
                empty_res.model = parsed.gen_req.model;
                auto initial_resp = api::openai::format_responses_object(parsed, empty_res, created_ts, 0, "in_progress");
                initial_resp["output"] = nlohmann::json::array();
                if (!emit("response.created", {{"response", initial_resp}})) return;
                if (!emit("response.in_progress", {{"response", initial_resp}})) return;

                bool msg_item_opened = false;
                int next_output_index = 0;

                auto open_message_item = [&]() -> bool {
                    if (msg_item_opened) return true;
                    msg_item_opened = true;
                    if (!emit("response.output_item.added", {
                            {"output_index", next_output_index},
                            {"item", {
                                {"id", parsed.message_item_id},
                                {"type", "message"},
                                {"status", "in_progress"},
                                {"role", "assistant"},
                                {"content", nlohmann::json::array()}
                            }}
                        })) {
                        return false;
                    }
                    return emit("response.content_part.added", {
                        {"item_id", parsed.message_item_id},
                        {"output_index", next_output_index},
                        {"content_index", 0},
                        {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", nlohmann::json::array()}}}
                    });
                };

                if (!has_tools) {
                    if (!open_message_item()) return;
                }

                auto r = runtime_.generate(parsed.gen_req, [&](const GenerationEvent& ev) -> bool {
                    if (queue->is_aborted()) {
                        cancel_tok.cancel(true);
                        return false;
                    }
                    if (ev.type == GenerationEventType::TextDelta && !has_tools) {
                        if (!open_message_item()) return false;
                        return emit("response.output_text.delta", {
                            {"item_id", parsed.message_item_id},
                            {"output_index", next_output_index},
                            {"content_index", 0},
                            {"delta", ev.text}
                        });
                    }
                    return !queue->is_aborted();
                });

                if (r.ok() && !queue->is_aborted() && !cancel_tok.is_cancelled()) {
                    const auto& out = r.value();
                    if (msg_item_opened || !out.text.empty() || out.tool_calls.empty()) {
                        if (!msg_item_opened) {
                            if (!open_message_item()) return;
                            if (!out.text.empty()) {
                                if (!emit("response.output_text.delta", {
                                        {"item_id", parsed.message_item_id},
                                        {"output_index", next_output_index},
                                        {"content_index", 0},
                                        {"delta", out.text}
                                    })) return;
                            }
                        }
                        if (!emit("response.output_text.done", {
                                {"item_id", parsed.message_item_id},
                                {"output_index", next_output_index},
                                {"content_index", 0},
                                {"text", out.text}
                            })) return;
                        if (!emit("response.content_part.done", {
                                {"item_id", parsed.message_item_id},
                                {"output_index", next_output_index},
                                {"content_index", 0},
                                {"part", {{"type", "output_text"}, {"text", out.text}, {"annotations", nlohmann::json::array()}}}
                            })) return;
                        if (!emit("response.output_item.done", {
                                {"output_index", next_output_index},
                                {"item", {
                                    {"id", parsed.message_item_id},
                                    {"type", "message"},
                                    {"status", "completed"},
                                    {"role", "assistant"},
                                    {"content", nlohmann::json::array({{
                                        {"type", "output_text"}, {"text", out.text}, {"annotations", nlohmann::json::array()}
                                    }})}
                                }}
                            })) return;
                        ++next_output_index;
                    }

                    // Emit distinct semantic function_call items for all valid tool calls
                    for (const auto& tc : out.tool_calls) {
                        if (tc.status != ToolCallStatus::Valid) continue;
                        const std::string fc_item_id = "fc_" + tc.id;
                        if (!emit("response.output_item.added", {
                                {"output_index", next_output_index},
                                {"item", {
                                    {"id", fc_item_id},
                                    {"type", "function_call"},
                                    {"status", "in_progress"},
                                    {"call_id", tc.id},
                                    {"name", tc.name},
                                    {"arguments", ""}
                                }}
                            })) return;
                        if (!emit("response.function_call_arguments.delta", {
                                {"item_id", fc_item_id},
                                {"output_index", next_output_index},
                                {"delta", tc.arguments_json}
                            })) return;
                        if (!emit("response.function_call_arguments.done", {
                                {"item_id", fc_item_id},
                                {"output_index", next_output_index},
                                {"arguments", tc.arguments_json}
                            })) return;
                        if (!emit("response.output_item.done", {
                                {"output_index", next_output_index},
                                {"item", {
                                    {"id", fc_item_id},
                                    {"type", "function_call"},
                                    {"status", "completed"},
                                    {"call_id", tc.id},
                                    {"name", tc.name},
                                    {"arguments", tc.arguments_json}
                                }}
                            })) return;
                        ++next_output_index;
                    }

                    const bool incomplete = (out.finish_reason == FinishReason::Length);
                    const std::string status = incomplete ? "incomplete" : "completed";
                    auto final_resp = api::openai::format_responses_object(parsed, out, created_ts, unix_now(), status);
                    (void)emit(incomplete ? "response.incomplete" : "response.completed", {{"response", final_resp}});
                } else if (!r.ok() && r.error().code != ErrorCode::Cancelled &&
                           r.error().code != ErrorCode::ClientDisconnected &&
                           !queue->is_aborted()) {
                    (void)emit("response.failed", {{"error", api::openai::format_error(r.error())["error"]}});
                }
            } catch (const std::exception& e) {
                log_error(std::string("OpenAI Responses SSE worker exception: ") + e.what());
            } catch (...) {
                log_error("OpenAI Responses SSE worker unknown exception");
            }
        });

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [queue, cancel_tok](size_t, httplib::DataSink& sink) {
                std::string chunk;
                const auto st = queue->pop(chunk);
                if (st == BoundedSseQueue::PopStatus::Finished) {
                    sink.done();
                    return false;
                }
                if (st == BoundedSseQueue::PopStatus::Timeout) {
                    static constexpr char kHeartbeat[] = ": keep-alive\n\n";
                    if (!sink.write(kHeartbeat, sizeof(kHeartbeat) - 1)) {
                        cancel_tok.cancel(true);
                        queue->abort_consumer();
                        return false;
                    }
                    return true;
                }
                if (!sink.write(chunk.data(), chunk.size())) {
                    cancel_tok.cancel(true);
                    queue->abort_consumer();
                    return false;
                }
                return true;
            },
            [queue, cancel_tok, worker](bool ok) {
                cancel_tok.cancel(!ok);
                queue->abort_consumer();
                if (worker->joinable()) worker->join();
            });
    });

    // OpenAI: POST /v1/completions
    srv.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON", e.what()), false);
            return;
        }
        const auto cache_ctx = resolve_request_cache_boundary("api-cmpl", req, config_.server);
        auto lease = impl_->try_acquire_slot(extract_client_ip(req, config_.server) + ":" + hash_secret_token(extract_auth_token(req)));
        if (!lease) {
            write_protocol_error(res, Error::make(ErrorCode::RateLimited, "Too many concurrent requests for this client"), false);
            return;
        }
        bool include_usage = false;
        Result<GenerationRequest> parsed = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            parsed = api::openai::parse_legacy_completions_request(body, runtime_, cache_ctx.boundary_id, &include_usage);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), false);
            return;
        }
        if (!parsed.ok()) {
            write_protocol_error(res, parsed.error(), false);
            return;
        }
        auto gen_req = std::move(parsed.value());
        gen_req.prefix_cache_policy = cache_ctx.policy;
        const int64_t created_ts = unix_now();

        if (!gen_req.stream) {
            auto r = runtime_.generate(gen_req);
            if (!r.ok()) {
                write_protocol_error(res, r.error(), false);
                return;
            }
            res.status = 200;
            res.set_content(api::openai::format_legacy_completion_response(r.value(), created_ts).dump(), "application/json");
            return;
        }

        // Streaming SSE (OpenAI Legacy Text Completions format)
        auto queue = std::make_shared<BoundedSseQueue>();
        auto cancel_tok = gen_req.cancel;
        const std::string cmpl_id = gen_req.request_id;
        const std::string model_name = gen_req.model;

        auto worker = std::make_shared<std::thread>(
            [this, lease, gen_req = std::move(gen_req), queue, cancel_tok, created_ts, cmpl_id, model_name, include_usage]() mutable {
                QueueFinishGuard finish_guard{queue};
                try {
                    auto res_gen = runtime_.generate(gen_req, [&](const GenerationEvent& ev) -> bool {
                        if (queue->is_aborted()) {
                            cancel_tok.cancel(true);
                            return false;
                        }
                        if (ev.type == GenerationEventType::TextDelta && !ev.text.empty()) {
                            auto c = api::openai::format_legacy_completion_chunk(
                                cmpl_id, model_name, created_ts, ev.text, std::nullopt);
                            if (!queue->push("data: " + c.dump() + "\n\n")) {
                                cancel_tok.cancel(true);
                                return false;
                            }
                        }
                        return !queue->is_aborted();
                    });

                    if (res_gen.ok() && !queue->is_aborted() && !cancel_tok.is_cancelled()) {
                        const auto& out = res_gen.value();
                        auto final_chunk = api::openai::format_legacy_completion_chunk(
                            cmpl_id, model_name, created_ts, "",
                            std::string(finish_reason_openai(out.finish_reason)),
                            include_usage ? std::optional<TokenUsage>(out.usage) : std::nullopt);
                        if (!queue->push("data: " + final_chunk.dump() + "\n\n")) return;
                        (void)queue->push("data: [DONE]\n\n");
                    } else if (!res_gen.ok() && res_gen.error().code != ErrorCode::Cancelled &&
                               res_gen.error().code != ErrorCode::ClientDisconnected &&
                               !queue->is_aborted()) {
                        (void)queue->push("data: " + api::openai::format_error(res_gen.error()).dump() + "\n\n");
                        (void)queue->push("data: [DONE]\n\n");
                    }
                } catch (const std::exception& e) {
                    log_error(std::string("OpenAI completions SSE worker exception: ") + e.what());
                    if (!queue->is_aborted()) {
                        (void)queue->push("data: " + api::openai::format_error(
                            Error::make(ErrorCode::InternalError, "Streaming worker error")).dump() + "\n\n");
                        (void)queue->push("data: [DONE]\n\n");
                    }
                } catch (...) {
                    log_error("OpenAI completions SSE worker unknown exception");
                }
            });

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [queue, cancel_tok](size_t, httplib::DataSink& sink) {
                std::string chunk;
                const auto st = queue->pop(chunk);
                if (st == BoundedSseQueue::PopStatus::Finished) {
                    sink.done();
                    return false;
                }
                if (st == BoundedSseQueue::PopStatus::Timeout) {
                    static constexpr char kHeartbeat[] = ": keep-alive\n\n";
                    if (!sink.write(kHeartbeat, sizeof(kHeartbeat) - 1)) {
                        cancel_tok.cancel(true);
                        queue->abort_consumer();
                        return false;
                    }
                    return true;
                }
                if (!sink.write(chunk.data(), chunk.size())) {
                    cancel_tok.cancel(true);
                    queue->abort_consumer();
                    return false;
                }
                return true;
            },
            [queue, cancel_tok, worker](bool ok) {
                cancel_tok.cancel(!ok);
                queue->abort_consumer();
                if (worker->joinable()) worker->join();
            });
    });

    // OpenAI: POST /v1/embeddings
    srv.Post("/v1/embeddings", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON", e.what()), false);
            return;
        }
        std::string model;
        Result<std::vector<std::string>> inputs = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            inputs = api::openai::parse_embeddings_request(body, runtime_, model);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), false);
            return;
        }
        if (!inputs.ok()) {
            write_protocol_error(res, inputs.error(), false);
            return;
        }
        auto er = runtime_.embed(inputs.value(), {}, model);
        if (!er.ok()) {
            write_protocol_error(res, er.error(), false);
            return;
        }
        res.status = 200;
        res.set_content(api::openai::format_embeddings_response(model, er.value()).dump(), "application/json");
    });

    // Anthropic: POST /v1/messages/count_tokens
    srv.Post("/v1/messages/count_tokens", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON", e.what()), true);
            return;
        }
        Result<GenerationRequest> parsed = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            parsed = api::anthropic::parse_messages_request(body, runtime_, "count-tokens", /*require_max_tokens=*/false);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), true);
            return;
        }
        if (!parsed.ok()) {
            write_protocol_error(res, parsed.error(), true);
            return;
        }
        auto cnt = runtime_.count_tokens(parsed.value().messages, parsed.value().tools, parsed.value().tool_choice, "", parsed.value().model);
        if (!cnt.ok()) {
            write_protocol_error(res, cnt.error(), true);
            return;
        }
        res.status = 200;
        res.set_content(nlohmann::json({{"input_tokens", cnt.value()}}).dump(), "application/json");
    });

    // Anthropic: POST /v1/messages
    srv.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        if (req.has_header("anthropic-version")) {
            res.set_header("anthropic-version", req.get_header_value("anthropic-version"));
        } else {
            res.set_header("anthropic-version", "2023-06-01");
        }

        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON", e.what()), true);
            return;
        }

        const auto cache_ctx = resolve_request_cache_boundary("api-anth", req, config_.server);
        auto lease = impl_->try_acquire_slot(extract_client_ip(req, config_.server) + ":" + hash_secret_token(extract_auth_token(req)));
        if (!lease) {
            write_protocol_error(res, Error::make(ErrorCode::RateLimited, "Too many concurrent requests for this client"), true);
            return;
        }
        Result<GenerationRequest> parsed_res = Error::make(ErrorCode::InvalidArgument, "Invalid JSON request");
        try {
            parsed_res = api::anthropic::parse_messages_request(body, runtime_, cache_ctx.boundary_id, /*require_max_tokens=*/true);
        } catch (const nlohmann::json::exception& e) {
            write_protocol_error(res, Error::make(ErrorCode::InvalidArgument, "Invalid JSON field type or structure", e.what()), true);
            return;
        }
        if (!parsed_res.ok()) {
            write_protocol_error(res, parsed_res.error(), true);
            return;
        }
        auto gen_req = std::move(parsed_res.value());
        gen_req.prefix_cache_policy = cache_ctx.policy;

        if (!gen_req.stream) {
            auto r = runtime_.generate(gen_req);
            if (!r.ok()) {
                write_protocol_error(res, r.error(), true);
                return;
            }
            res.status = 200;
            res.set_content(api::anthropic::format_messages_response(r.value()).dump(), "application/json");
            return;
        }

        // Protocol-correct Anthropic SSE stream (NEVER OpenAI chunks, NEVER [DONE]!)
        auto queue = std::make_shared<BoundedSseQueue>();
        auto cancel_tok = gen_req.cancel;
        const std::string msg_id = gen_req.request_id;
        const std::string model_name = gen_req.model;
        const bool has_tools = !gen_req.tools.empty();

        // Pre-count input tokens accurately for message_start
        uint32_t est_input_tokens = 0;
        if (auto c = runtime_.count_tokens(gen_req.messages, gen_req.tools, gen_req.tool_choice, "", gen_req.model); c.ok()) {
            est_input_tokens = c.value();
        }

        auto worker = std::make_shared<std::thread>(
            [this, lease, gen_req = std::move(gen_req), queue, cancel_tok, msg_id, model_name, est_input_tokens, has_tools]() mutable {
                QueueFinishGuard finish_guard{queue};
                try {
                    auto push_or_cancel = [&](std::string chunk) -> bool {
                        if (!queue->push(std::move(chunk))) {
                            cancel_tok.cancel(true);
                            return false;
                        }
                        return true;
                    };

                    // 1. message_start
                    if (!push_or_cancel(api::anthropic::format_sse_event("message_start", {
                            {"type", "message_start"},
                            {"message", {
                                {"id", msg_id},
                                {"type", "message"},
                                {"role", "assistant"},
                                {"model", model_name},
                                {"content", nlohmann::json::array()},
                                {"stop_reason", nullptr},
                                {"stop_sequence", nullptr},
                                {"usage", {{"input_tokens", est_input_tokens}, {"output_tokens", 0}}}
                            }}
                        }))) return;

                    enum class AnthBlockKind { None, Thinking, Text, ToolUse };
                    AnthBlockKind active_block = AnthBlockKind::None;
                    int block_index = 0;
                    bool thinking_emitted = false;
                    bool text_emitted = false;
                    bool streamed_tool_calls_emitted = false;
                    std::vector<GenerationEvent> buffered_tool_events;

                    auto close_active_block = [&]() -> bool {
                        if (active_block == AnthBlockKind::None) return true;
                        active_block = AnthBlockKind::None;
                        return push_or_cancel(api::anthropic::format_sse_event("content_block_stop", {
                            {"type", "content_block_stop"},
                            {"index", block_index++}
                        }));
                    };

                    auto emit_tool_event = [&](const GenerationEvent& ev) -> bool {
                        if (ev.type == GenerationEventType::ToolCallStart) {
                            if (!close_active_block()) return false;
                            active_block = AnthBlockKind::ToolUse;
                            return push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                {"type", "content_block_start"},
                                {"index", block_index},
                                {"content_block", {
                                    {"type", "tool_use"},
                                    {"id", ev.tool_call_id},
                                    {"name", ev.tool_call_name},
                                    {"input", nlohmann::json::object()}
                                }}
                            }));
                        } else if (ev.type == GenerationEventType::ToolCallDelta) {
                            if (active_block == AnthBlockKind::ToolUse && !ev.arguments_delta.empty()) {
                                return push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                    {"type", "content_block_delta"},
                                    {"index", block_index},
                                    {"delta", {{"type", "input_json_delta"}, {"partial_json", ev.arguments_delta}}}
                                }));
                            }
                        } else if (ev.type == GenerationEventType::ToolCallComplete) {
                            if (active_block == AnthBlockKind::ToolUse) {
                                return close_active_block();
                            }
                        }
                        return true;
                    };

                    auto res_gen = runtime_.generate(gen_req, [&](const GenerationEvent& ev) -> bool {
                        if (queue->is_aborted()) {
                            cancel_tok.cancel(true);
                            return false;
                        }
                        if (ev.type == GenerationEventType::ReasoningDelta && gen_req.expose_reasoning) {
                            if (!ev.text.empty()) {
                                if (active_block != AnthBlockKind::Thinking) {
                                    if (!close_active_block()) return false;
                                    active_block = AnthBlockKind::Thinking;
                                    thinking_emitted = true;
                                    if (!push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                            {"type", "content_block_start"},
                                            {"index", block_index},
                                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                                        }))) {
                                        return false;
                                    }
                                }
                                return push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                    {"type", "content_block_delta"},
                                    {"index", block_index},
                                    {"delta", {{"type", "thinking_delta"}, {"thinking", ev.text}}}
                                }));
                            }
                        } else if (ev.type == GenerationEventType::TextDelta && !has_tools) {
                            if (!ev.text.empty()) {
                                if (active_block != AnthBlockKind::Text) {
                                    if (!close_active_block()) return false;
                                    active_block = AnthBlockKind::Text;
                                    text_emitted = true;
                                    if (!push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                            {"type", "content_block_start"},
                                            {"index", block_index},
                                            {"content_block", {{"type", "text"}, {"text", ""}}}
                                        }))) {
                                        return false;
                                    }
                                }
                                return push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                    {"type", "content_block_delta"},
                                    {"index", block_index},
                                    {"delta", {{"type", "text_delta"}, {"text", ev.text}}}
                                }));
                            }
                        } else if (ev.type == GenerationEventType::ToolCallStart ||
                                   ev.type == GenerationEventType::ToolCallDelta ||
                                   ev.type == GenerationEventType::ToolCallComplete) {
                            if (ev.type == GenerationEventType::ToolCallStart) {
                                streamed_tool_calls_emitted = true;
                            }
                            if (has_tools) {
                                buffered_tool_events.push_back(ev);
                            } else if (!emit_tool_event(ev)) {
                                return false;
                            }
                        }
                        return !queue->is_aborted();
                    });

                    if (res_gen.ok() && !queue->is_aborted() && !cancel_tok.is_cancelled()) {
                        const auto& out = res_gen.value();
                        if (!close_active_block()) return;

                        // Strict block ordering: thinking -> text -> tool_use
                        if (!thinking_emitted && gen_req.expose_reasoning && !out.reasoning.empty()) {
                            if (!push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                    {"type", "content_block_start"},
                                    {"index", block_index},
                                    {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                                }))) return;
                            if (!push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                    {"type", "content_block_delta"},
                                    {"index", block_index},
                                    {"delta", {{"type", "thinking_delta"}, {"thinking", out.reasoning}}}
                                }))) return;
                            if (!push_or_cancel(api::anthropic::format_sse_event("content_block_stop", {
                                    {"type", "content_block_stop"},
                                    {"index", block_index++}
                                }))) return;
                        }

                        if (!text_emitted && (!out.text.empty() || (!streamed_tool_calls_emitted && out.tool_calls.empty()))) {
                            if (!push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                    {"type", "content_block_start"},
                                    {"index", block_index},
                                    {"content_block", {{"type", "text"}, {"text", ""}}}
                                }))) return;
                            if (!out.text.empty()) {
                                if (!push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                        {"type", "content_block_delta"},
                                        {"index", block_index},
                                        {"delta", {{"type", "text_delta"}, {"text", out.text}}}
                                    }))) return;
                            }
                            if (!push_or_cancel(api::anthropic::format_sse_event("content_block_stop", {
                                    {"type", "content_block_stop"},
                                    {"index", block_index++}
                                }))) return;
                        }

                        // Emit tool_use blocks exclusively from streamed ToolCallStart/Delta/Complete when present,
                        // falling back to out.tool_calls only if zero ToolCallStart events fired.
                        if (streamed_tool_calls_emitted) {
                            if (has_tools) {
                                for (const auto& tev : buffered_tool_events) {
                                    if (!emit_tool_event(tev)) return;
                                }
                                if (!close_active_block()) return;
                            }
                        } else {
                            for (const auto& tc : out.tool_calls) {
                                if (tc.status != ToolCallStatus::Valid) continue;
                                if (!push_or_cancel(api::anthropic::format_sse_event("content_block_start", {
                                        {"type", "content_block_start"},
                                        {"index", block_index},
                                        {"content_block", {
                                            {"type", "tool_use"},
                                            {"id", tc.id},
                                            {"name", tc.name},
                                            {"input", nlohmann::json::object()}
                                        }}
                                    }))) return;
                                if (!push_or_cancel(api::anthropic::format_sse_event("content_block_delta", {
                                        {"type", "content_block_delta"},
                                        {"index", block_index},
                                        {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}
                                    }))) return;
                                if (!push_or_cancel(api::anthropic::format_sse_event("content_block_stop", {
                                        {"type", "content_block_stop"},
                                        {"index", block_index++}
                                    }))) return;
                            }
                        }

                        std::string stop_reason = finish_reason_anthropic(out.finish_reason);
                        if (!out.stop_sequence_matched.empty() && out.finish_reason == FinishReason::Stop) {
                            stop_reason = "stop_sequence";
                        }
                        if (!push_or_cancel(api::anthropic::format_sse_event("message_delta", {
                                {"type", "message_delta"},
                                {"delta", {
                                    {"stop_reason", stop_reason},
                                    {"stop_sequence", out.stop_sequence_matched.empty()
                                                          ? nlohmann::json(nullptr)
                                                          : nlohmann::json(out.stop_sequence_matched)}
                                }},
                                {"usage", {{"output_tokens", out.usage.completion_tokens}}}
                            }))) return;
                        (void)push_or_cancel(api::anthropic::format_sse_event("message_stop", {
                            {"type", "message_stop"}
                        }));
                    } else if (!res_gen.ok() && res_gen.error().code != ErrorCode::Cancelled &&
                               res_gen.error().code != ErrorCode::ClientDisconnected &&
                               !queue->is_aborted()) {
                        (void)queue->push(api::anthropic::format_sse_event("error", api::anthropic::format_error(res_gen.error())));
                    }
                } catch (const std::exception& e) {
                    log_error(std::string("Anthropic SSE worker exception: ") + e.what());
                } catch (...) {
                    log_error("Anthropic SSE worker unknown exception");
                }
            });

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [queue, cancel_tok](size_t, httplib::DataSink& sink) {
                std::string chunk;
                const auto st = queue->pop(chunk);
                if (st == BoundedSseQueue::PopStatus::Finished) {
                    sink.done();
                    return false;
                }
                if (st == BoundedSseQueue::PopStatus::Timeout) {
                    static constexpr char kHeartbeat[] = ": keep-alive\n\n";
                    if (!sink.write(kHeartbeat, sizeof(kHeartbeat) - 1)) {
                        cancel_tok.cancel(true);
                        queue->abort_consumer();
                        return false;
                    }
                    return true;
                }
                if (!sink.write(chunk.data(), chunk.size())) {
                    cancel_tok.cancel(true);
                    queue->abort_consumer();
                    return false;
                }
                return true;
            },
            [queue, cancel_tok, worker](bool ok) {
                cancel_tok.cancel(!ok);
                queue->abort_consumer();
                if (worker->joinable()) worker->join();
            });
    });

    // =========================================================================
    // Ollama-Compatible REST API Endpoints (NDJSON streaming, security-hardened)
    // =========================================================================
    auto write_ollama_error = [](httplib::Response& res, const Error& err) {
        res.status = err.http_status();
        res.set_content(api::ollama::format_error(err).dump(), "application/json");
    };

    srv.Get("/api/version", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(api::ollama::build_version().dump(), "application/json");
    });

    srv.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(api::ollama::build_tags(runtime_).dump(), "application/json");
    });

    srv.Get("/api/ps", [this](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(api::ollama::build_ps(runtime_).dump(), "application/json");
    });

    srv.Post("/api/show", [this, write_ollama_error](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_ollama_error(res, Error::make(ErrorCode::InvalidArgument, std::string("Invalid JSON: ") + e.what()));
            return;
        }
        auto r = api::ollama::build_show(runtime_, body);
        if (!r.ok()) {
            write_ollama_error(res, r.error());
            return;
        }
        res.status = 200;
        res.set_content(r.value().dump(), "application/json");
    });

    // Explicitly reject remote model mutation endpoints (offline-safe policy)
    auto reject_ollama_mutation = [write_ollama_error](const httplib::Request& req, httplib::Response& res) {
        write_ollama_error(
            res,
            Error::make(ErrorCode::Forbidden,
                        "Endpoint '" + req.path +
                            "' is disabled for security; use the 'llminfer models pull' CLI explicitly"));
    };
    srv.Post("/api/pull", reject_ollama_mutation);
    srv.Post("/api/create", reject_ollama_mutation);
    srv.Post("/api/copy", reject_ollama_mutation);
    srv.Post("/api/push", reject_ollama_mutation);
    srv.Delete("/api/delete", reject_ollama_mutation);

    // Ollama: POST /api/embed and /api/embeddings
    auto handle_ollama_embed = [this, write_ollama_error](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_ollama_error(res, Error::make(ErrorCode::InvalidArgument, std::string("Invalid JSON: ") + e.what()));
            return;
        }
        std::string model_id;
        auto parsed = api::ollama::parse_embed_request(body, runtime_, model_id);
        if (!parsed.ok()) {
            write_ollama_error(res, parsed.error());
            return;
        }
        CancelToken cancel_tok;
        auto emb_res = runtime_.embed(parsed.value(), cancel_tok, model_id);
        if (!emb_res.ok()) {
            write_ollama_error(res, emb_res.error());
            return;
        }
        res.status = 200;
        res.set_content(api::ollama::format_embed_response(model_id, emb_res.value()).dump(), "application/json");
    };
    srv.Post("/api/embed", handle_ollama_embed);
    srv.Post("/api/embeddings", handle_ollama_embed);

    // Shared Ollama NDJSON streaming & sync handler for /api/chat and /api/generate
    auto handle_ollama_generation = [this, write_ollama_error](
                                        const httplib::Request& req,
                                        httplib::Response& res,
                                        bool is_chat) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            write_ollama_error(res, Error::make(ErrorCode::InvalidArgument, std::string("Invalid JSON: ") + e.what()));
            return;
        }
        const auto cache_ctx = resolve_request_cache_boundary("api-ollama", req, config_.server);
        auto parsed_res = is_chat
                              ? api::ollama::parse_chat_request(body, runtime_, cache_ctx.boundary_id)
                              : api::ollama::parse_generate_request(body, runtime_, cache_ctx.boundary_id);
        if (!parsed_res.ok()) {
            write_ollama_error(res, parsed_res.error());
            return;
        }
        auto parsed = std::move(parsed_res.value());
        parsed.gen_req.prefix_cache_policy = cache_ctx.policy;
        if (parsed.keep_alive_seconds.has_value()) {
            runtime_.set_model_keep_alive(parsed.gen_req.model, *parsed.keep_alive_seconds);
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(std::max<uint32_t>(1, config_.server.request_timeout_seconds));
        parsed.gen_req.deadline = deadline;

        if (!parsed.gen_req.stream) {
            auto r = runtime_.generate(parsed.gen_req);
            if (!r.ok()) {
                write_ollama_error(res, r.error());
                return;
            }
            const auto& out = r.value();
            nlohmann::json j = is_chat
                                   ? api::ollama::format_chat_chunk(parsed.gen_req.model, out.text, true, &out)
                                   : api::ollama::format_generate_chunk(parsed.gen_req.model, out.text, true, &out);
            res.status = 200;
            res.set_content(j.dump(), "application/json");
            return;
        }

        // NDJSON streaming (application/x-ndjson, one JSON object per line)
        const std::string model_name = parsed.gen_req.model;
        auto queue = std::make_shared<BoundedSseQueue>();
        auto cancel_tok = parsed.gen_req.cancel;
        auto gen_req_ptr = std::make_shared<GenerationRequest>(std::move(parsed.gen_req));

        auto worker = std::make_shared<std::thread>(
            [this, queue, cancel_tok, gen_req_ptr, model_name, is_chat]() {
                try {
                    auto r = runtime_.generate(*gen_req_ptr, [&](const GenerationEvent& ev) -> bool {
                        if (queue->is_aborted() || cancel_tok.is_cancelled()) return false;
                        if (ev.type == GenerationEventType::TextDelta && !ev.text.empty()) {
                            nlohmann::json chunk = is_chat
                                                       ? api::ollama::format_chat_chunk(model_name, ev.text, false, nullptr)
                                                       : api::ollama::format_generate_chunk(model_name, ev.text, false, nullptr);
                            if (!queue->push(chunk.dump() + "\n")) {
                                cancel_tok.cancel(true);
                                return false;
                            }
                        }
                        return !queue->is_aborted();
                    });
                    if (r.ok() && !queue->is_aborted() && !cancel_tok.is_cancelled()) {
                        const auto& out = r.value();
                        nlohmann::json fin = is_chat
                                                 ? api::ollama::format_chat_chunk(model_name, "", true, &out)
                                                 : api::ollama::format_generate_chunk(model_name, "", true, &out);
                        queue->push(fin.dump() + "\n");
                    } else if (!r.ok() && !queue->is_aborted()) {
                        queue->push(api::ollama::format_error(r.error()).dump() + "\n");
                    }
                } catch (const std::exception& e) {
                    queue->push(nlohmann::json({{"error", std::string("Internal stream error: ") + e.what()}}).dump() + "\n");
                } catch (...) {
                    queue->push(nlohmann::json({{"error", "Unknown internal stream error"}}).dump() + "\n");
                }
                queue->finish();
            });

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "application/x-ndjson",
            [queue, cancel_tok](size_t, httplib::DataSink& sink) -> bool {
                std::string line;
                const auto st = queue->pop(line);
                if (st == BoundedSseQueue::PopStatus::Finished) {
                    sink.done();
                    return false;
                }
                if (st == BoundedSseQueue::PopStatus::Timeout) {
                    // For NDJSON, do not inject invalid non-JSON lines; check client liveness on next pop
                    return !cancel_tok.is_cancelled() && !queue->is_aborted();
                }
                if (!sink.write(line.data(), line.size())) {
                    cancel_tok.cancel(true);
                    queue->abort_consumer();
                    return false;
                }
                return true;
            },
            [queue, cancel_tok, worker](bool ok) {
                cancel_tok.cancel(!ok);
                queue->abort_consumer();
                if (worker->joinable()) worker->join();
            });
    };

    srv.Post("/api/chat", [handle_ollama_generation](const httplib::Request& req, httplib::Response& res) {
        handle_ollama_generation(req, res, true);
    });
    srv.Post("/api/generate", [handle_ollama_generation](const httplib::Request& req, httplib::Response& res) {
        handle_ollama_generation(req, res, false);
    });

    int port = config_.server.port;
    if (port == 0) {
        port = srv.bind_to_any_port(config_.server.host);
        if (port <= 0) {
            return Error::make(ErrorCode::InternalError,
                               "Failed to bind server on " + config_.server.host + ":0");
        }
    } else {
        if (!srv.bind_to_port(config_.server.host, port)) {
            return Error::make(ErrorCode::InternalError,
                               "Failed to bind server on " + config_.server.host + ":" + std::to_string(port));
        }
    }

    bound_port_.store(static_cast<uint16_t>(port));
    running_.store(true);
    log_info("llminfer API server listening on " + scheme() + "://" +
             config_.server.host + ":" + std::to_string(port) +
             " (auth=" + config_.security.authentication + ", tls=" +
             (config_.tls.enabled ? "enabled" : "disabled") + ")");

    srv.listen_after_bind();
    running_.store(false);
    return Result<void>::success();
}

Result<void> ApiServer::start_async() {
    auto keys_res = load_api_keys(config_.security);
    if (!keys_res.ok()) return keys_res.error();
    auto policy_res = validate_server_security_policy(
        config_.server, config_.security, config_.tls, keys_res.value());
    if (!policy_res.ok()) return policy_res.error();

    impl_->server_thread = std::thread([this]() {
        (void)start();
    });

    // Wait up to 3 seconds for bind completion
    for (int i = 0; i < 150; ++i) {
        if (running_.load() && bound_port_.load() > 0) {
            return Result<void>::success();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return Error::make(ErrorCode::Timeout, "Timed out waiting for ApiServer to bind");
}

void ApiServer::stop() {
    if (impl_ && impl_->server) {
        impl_->server->stop();
    }
    if (impl_ && impl_->server_thread.joinable()) {
        impl_->server_thread.join();
    }
    running_.store(false);
}

} // namespace llminfer
