#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "llminfer/config.hpp"
#include "llminfer/error.hpp"

namespace llminfer {

// Portable fixed-length comparison. Callers must hash variable-length secrets first.
bool constant_time_equals(std::string_view a, std::string_view b) noexcept;

// Checks whether a bind host string refers strictly to loopback (127.0.0.1, ::1, localhost).
bool is_loopback_host(std::string_view host) noexcept;

// Loads API key(s) from key file and/or environment variable, validating permissions and format.
Result<std::vector<std::string>> load_api_keys(const SecurityConfig& sec);

// Enforces fail-closed listener security policy:
// - Rejects non-loopback bind without authentication.
// - Rejects non-loopback cleartext HTTP unless explicitly configured behind trusted proxies.
// - Validates TLS certificate/key files when TLS is enabled.
Result<void> validate_server_security_policy(
    const ServerConfig& server,
    const SecurityConfig& security,
    const TlsConfig& tls,
    const std::vector<std::string>& loaded_keys);

// Validates CORS origin against explicit allowlist (disabled by default).
bool is_origin_allowed(const ServerConfig& server, std::string_view origin) noexcept;

// Checks whether a peer IP is listed in trusted_proxies.
bool is_trusted_proxy(const ServerConfig& server, std::string_view remote_addr) noexcept;

// Per-client sliding-window / token-bucket rate limiter.
class RateLimiter {
public:
    RateLimiter(uint32_t requests_per_minute, uint32_t burst);

    // Returns true if allowed, false if rate-limited.
    bool allow(const std::string& client_key);

private:
    uint32_t rpm_;
    uint32_t burst_;
    std::mutex mu_;
    struct Bucket {
        double tokens = 0.0;
        std::chrono::steady_clock::time_point last_refill;
    };
    std::unordered_map<std::string, Bucket> buckets_;
};

// Publish a private regular file without following destination symlinks.
Result<void> save_private_file(const std::string& path, std::string_view contents);

// Restricts file permissions to owner-only (0600 on POSIX) for saved conversations or secret files.
Result<void> set_owner_only_permissions(const std::string& path);

} // namespace llminfer
