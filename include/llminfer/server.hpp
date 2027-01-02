#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "llminfer/config.hpp"
#include "llminfer/error.hpp"
#include "llminfer/runtime.hpp"
#include "llminfer/security.hpp"

namespace llminfer {

class ApiServer {
public:
    ApiServer(InferenceRuntime& runtime, AppConfig config);
    ~ApiServer();

    // Validates security policy, binds socket (HTTP or HTTPS with TLS 1.2+/1.3),
    // and starts serving until stop() is called.
    Result<void> start();

    // Starts in a background thread (used for embedded integration testing).
    Result<void> start_async();

    // Gracefully stops accepting new connections and drains active requests.
    void stop();

    bool is_running() const noexcept { return running_.load(); }
    uint16_t bound_port() const noexcept { return bound_port_.load(); }
    std::string scheme() const { return config_.tls.enabled ? "https" : "http"; }

private:
    struct Impl;
    InferenceRuntime& runtime_;
    AppConfig config_;
    AuthMode auth_mode_ = AuthMode::Required;
    std::vector<std::string> key_digests_;
    std::unique_ptr<RateLimiter> rate_limiter_;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> running_{false};
    std::atomic<uint16_t> bound_port_{0};
};

} // namespace llminfer
