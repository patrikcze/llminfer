#include "llminfer/security.hpp"
#include "llminfer/logging.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <sddl.h>
#else
#include <arpa/inet.h>
#include <sys/stat.h>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace llminfer {

bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    volatile unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = static_cast<unsigned char>(diff | (static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i])));
    }
    return diff == 0;
}

bool is_loopback_host(std::string_view host) noexcept {
    // The listener maps this alias directly to a numeric address, without DNS.
    if (host == "localhost") return true;
    if (host.starts_with('[') && host.ends_with(']')) host = host.substr(1, host.size() - 2);
    char literal[INET6_ADDRSTRLEN]{};
    if (host.empty() || host.size() >= sizeof(literal) || host.find('\0') != host.npos) return false;
    host.copy(literal, host.size());
    in_addr v4{};
    if (inet_pton(AF_INET, literal, &v4) == 1) {
        char canonical[INET_ADDRSTRLEN]{};
        return inet_ntop(AF_INET, &v4, canonical, sizeof(canonical)) && host == canonical &&
               (ntohl(v4.s_addr) >> 24) == 127;
    }
    in6_addr v6{};
    return inet_pton(AF_INET6, literal, &v6) == 1 &&
           (IN6_IS_ADDR_LOOPBACK(&v6) || (IN6_IS_ADDR_V4MAPPED(&v6) && v6.s6_addr[12] == 127));
}

Result<std::vector<std::string>> load_api_keys(const SecurityConfig& sec) {
    std::vector<std::string> keys;

    if (!sec.api_key_file.empty()) {
        std::error_code ec;
        if (!fs::exists(sec.api_key_file, ec) || !fs::is_regular_file(sec.api_key_file, ec)) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "API key file does not exist or is not a regular file: " + sec.api_key_file);
        }
#if !defined(_WIN32)
        struct stat st{};
        if (stat(sec.api_key_file.c_str(), &st) == 0) {
            if ((st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
                log_warn("API key file has overly permissive group/other permissions; recommend chmod 0600");
            }
        }
#endif
        std::ifstream ifs(sec.api_key_file);
        if (!ifs.is_open()) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "Unable to read API key file: " + sec.api_key_file);
        }
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            size_t start = 0;
            while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
            line = line.substr(start);
            if (line.empty() || line[0] == '#') continue;
            if (line.size() < 16) {
                return Error::make(ErrorCode::SecurityPolicyViolation,
                                   "API key in key file is too short (minimum 16 characters required)");
            }
            register_redacted_secret(line);
            keys.push_back(std::move(line));
        }
    }

    if (!sec.api_key_env.empty()) {
        if (const char* env_val = std::getenv(sec.api_key_env.c_str())) {
            std::string key(env_val);
            if (!key.empty()) {
                if (key.size() < 16) {
                    return Error::make(ErrorCode::SecurityPolicyViolation,
                                       "API key from environment variable " + sec.api_key_env +
                                       " is too short (minimum 16 characters required)");
                }
                register_redacted_secret(key);
                keys.push_back(std::move(key));
            }
        }
    }

    return keys;
}

Result<void> validate_server_security_policy(
    const ServerConfig& server,
    const SecurityConfig& security,
    const TlsConfig& tls,
    const std::vector<std::string>& loaded_keys) {

    const bool loopback = is_loopback_host(server.host);
    auto auth = parse_auth_mode(security.authentication);
    if (!auth.ok()) return auth.error();
    const bool auth_required = auth.value() != AuthMode::None;

    // 1. Reject non-loopback listener without authentication
    if (!loopback && !auth_required) {
        return Error::make(
            ErrorCode::SecurityPolicyViolation,
            "Refusing to bind to non-loopback address '" + server.host + "' without authentication",
            "Set security.authentication = \"required\" and provide an API key via api_key_file or LLMINFER_API_KEY");
    }

    // 2. If authentication is required, at least one valid API key must be configured
    if (auth_required && loaded_keys.empty()) {
        return Error::make(
            ErrorCode::SecurityPolicyViolation,
            "Authentication is required, but no API key was configured",
            "Provide an API key (>= 16 chars) via security.api_key_file or environment variable " +
            security.api_key_env + " (or explicitly set authentication=\"none\" for loopback-only local use)");
    }

    // 3. Reject cleartext remote HTTP by default
    if (!loopback && !tls.enabled) {
        if (!server.allow_cleartext_behind_trusted_proxy || server.trusted_proxies.empty()) {
            return Error::make(
                ErrorCode::SecurityPolicyViolation,
                "Refusing cleartext HTTP on non-loopback interface '" + server.host + "'",
                "Enable [tls] with a valid certificate and private key, or explicitly configure "
                "server.allow_cleartext_behind_trusted_proxy = true together with server.trusted_proxies");
        }
    }

    // 4. Validate TLS configuration when enabled
    if (tls.enabled) {
        if (tls.certificate_file.empty() || tls.private_key_file.empty()) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "TLS is enabled, but certificate_file or private_key_file is empty");
        }
        std::error_code ec;
        if (!fs::exists(tls.certificate_file, ec) || !fs::is_regular_file(tls.certificate_file, ec)) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "TLS certificate file not found: " + tls.certificate_file);
        }
        if (!fs::exists(tls.private_key_file, ec) || !fs::is_regular_file(tls.private_key_file, ec)) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "TLS private key file not found: " + tls.private_key_file);
        }
        if (!tls.ca_chain_file.empty() && !fs::exists(tls.ca_chain_file, ec)) {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "TLS CA chain file not found: " + tls.ca_chain_file);
        }
        if (tls.min_version != "1.2" && tls.min_version != "1.3") {
            return Error::make(ErrorCode::SecurityPolicyViolation,
                               "Unsupported TLS min_version (must be 1.2 or 1.3): " + tls.min_version);
        }
    }

    return Result<void>::success();
}

bool is_origin_allowed(const ServerConfig& server, std::string_view origin) noexcept {
    if (!server.cors_enabled || origin.empty()) return false;
    for (const auto& allowed : server.cors_allowed_origins) {
        if (allowed == origin) return true;
    }
    return false;
}

bool is_trusted_proxy(const ServerConfig& server, std::string_view remote_addr) noexcept {
    for (const auto& p : server.trusted_proxies) {
        if (p == remote_addr) return true;
    }
    return false;
}

RateLimiter::RateLimiter(uint32_t requests_per_minute, uint32_t burst)
    : rpm_(requests_per_minute), burst_(std::max<uint32_t>(1, burst)) {}

bool RateLimiter::allow(const std::string& client_key) {
    if (rpm_ == 0) return true; // disabled
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();

    // Hard memory ceiling to prevent unbounded map growth under IP spoofing / DoS
    static constexpr size_t kMaxBuckets = 16384;
    if (buckets_.size() >= kMaxBuckets && buckets_.find(client_key) == buckets_.end()) {
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            if (now - it->second.last_refill > std::chrono::minutes(5)) {
                it = buckets_.erase(it);
            } else {
                ++it;
            }
        }
        // If all entries are still fresh, fail closed by rejecting new unknown keys
        // rather than allowing unbounded memory growth.
        if (buckets_.size() >= kMaxBuckets) {
            return false;
        }
    }

    auto& b = buckets_[client_key];
    if (b.last_refill.time_since_epoch().count() == 0) {
        b.tokens = static_cast<double>(burst_);
        b.last_refill = now;
    } else {
        const double elapsed_sec = std::chrono::duration<double>(now - b.last_refill).count();
        const double refill = elapsed_sec * (static_cast<double>(rpm_) / 60.0);
        b.tokens = std::min(static_cast<double>(burst_), b.tokens + refill);
        b.last_refill = now;
    }

    if (b.tokens >= 1.0) {
        b.tokens -= 1.0;
        return true;
    }
    return false;
}

Result<void> save_private_file(const std::string& path, std::string_view contents) {
    if (path.empty() || path.find('\0') != path.npos) {
        return Error::make(ErrorCode::InvalidArgument, "Invalid save path");
    }
    const fs::path target(path);
    std::error_code ec;
    const auto status = fs::symlink_status(target, ec);
    if ((ec && ec != std::errc::no_such_file_or_directory) ||
        (fs::exists(status) && !fs::is_regular_file(status))) {
        return Error::make(ErrorCode::Forbidden, "Save target must be a regular file");
    }
    // Never truncate the destination in place. A pre-existing file can be
    // world-readable, already open elsewhere, or hard-linked to another file.
    const auto failure = Error::make(ErrorCode::InternalError, "Cannot securely save conversation");
#if defined(_WIN32)
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            L"D:P(A;;FA;;;OW)", SDDL_REVISION_1, &descriptor, nullptr)) return failure;
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), descriptor, FALSE};
    const auto tmp = target.parent_path() / (L".llminfer-" + std::to_wstring(GetCurrentProcessId()) +
                                              L"-" + std::to_wstring(GetTickCount64()) + L".tmp");
    HANDLE file = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, &security, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    LocalFree(descriptor);
    if (file == INVALID_HANDLE_VALUE) return failure;
    DWORD written = 0;
    const bool ok = contents.size() <= MAXDWORD &&
                    WriteFile(file, contents.data(), static_cast<DWORD>(contents.size()), &written, nullptr) &&
                    written == contents.size();
    if (!CloseHandle(file) || !ok || !MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(tmp.c_str());
        return failure;
    }
#else
    auto tmp = (target.parent_path() / ".llminfer-XXXXXX").string();
    const int fd = mkstemp(tmp.data()); // exclusive creation with mode 0600
    if (fd < 0) return failure;
    bool ok = fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 && fchmod(fd, 0600) == 0;
    while (ok && !contents.empty()) {
        const auto written = ::write(fd, contents.data(), contents.size());
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) ok = false;
        else contents.remove_prefix(static_cast<size_t>(written));
    }
    if (::close(fd) != 0 || !ok || ::rename(tmp.c_str(), target.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return failure;
    }
#endif
    return Result<void>::success();
}

Result<void> set_owner_only_permissions(const std::string& path) {
#if !defined(_WIN32)
    if (chmod(path.c_str(), S_IRUSR | S_IWUSR) != 0) {
        return Error::make(ErrorCode::InternalError,
                           "Failed to set 0600 permissions on file: " + path);
    }
#endif
    return Result<void>::success();
}

} // namespace llminfer
