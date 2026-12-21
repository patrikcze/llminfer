#include "llminfer/model_downloader.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#endif

#include "llminfer/logging.hpp"
#include "llminfer/media.hpp"
#include "llminfer/model_manager.hpp"

namespace fs = std::filesystem;

namespace llminfer {

namespace {

// ============================================================================
// Pure C++20 Streaming SHA-256 (FIPS 180-4) — portable across all builds
// ============================================================================
class Sha256Hasher {
public:
    Sha256Hasher() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bits_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_.data(), data + i, buf_len_);
        }
    }

    std::string final_hex() {
        uint8_t pad[128]{};
        pad[0] = 0x80;
        const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        const uint64_t bits = total_bits_;
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        }
        update(len_be, 8);

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t w : h_) {
            oss << std::setw(8) << w;
        }
        return oss.str();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* block) {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

struct ParsedUrl {
    std::string scheme; // "https" or "http"
    std::string host;
    int port = 0;
    std::string host_port; // "scheme://host[:port]"
    std::string path;
};

bool is_valid_sha256_hex(const std::string& s) {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        if (!std::isxdigit(c)) return false;
    }
    return true;
}

bool is_private_or_reserved_ipv4(uint32_t ip_host_order) {
    const uint8_t a = static_cast<uint8_t>((ip_host_order >> 24) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((ip_host_order >> 16) & 0xFFu);
    if (a == 0 || a == 10 || a == 127) return true;                    // 0.0.0.0/8, 10/8, 127/8
    if (a == 100 && (b >= 64 && b <= 127)) return true;                // 100.64.0.0/10 CGNAT
    if (a == 169 && b == 254) return true;                             // 169.254.0.0/16 link-local / IMDS
    if (a == 172 && (b >= 16 && b <= 31)) return true;                 // 172.16.0.0/12
    if (a == 192 && b == 168) return true;                             // 192.168.0.0/16
    if (a >= 224) return true;                                         // multicast / reserved
    return false;
}

bool is_private_or_reserved_ipv6(const uint8_t addr[16]) {
    bool all_zero = true;
    for (int i = 0; i < 15; ++i) {
        if (addr[i] != 0) { all_zero = false; break; }
    }
    if (all_zero && (addr[15] == 0 || addr[15] == 1)) return true;     // :: and ::1
    if ((addr[0] & 0xFEu) == 0xFCu) return true;                       // fc00::/7 ULA
    if (addr[0] == 0xFEu && (addr[1] & 0xC0u) == 0x80u) return true;   // fe80::/10 link-local
    if (addr[0] == 0xFFu) return true;                                 // ff00::/8 multicast
    // IPv4-mapped IPv6 ::ffff:a.b.c.d
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) if (addr[i] != 0) v4_mapped = false;
    if (v4_mapped && addr[10] == 0xFFu && addr[11] == 0xFFu) {
        const uint32_t v4 = (static_cast<uint32_t>(addr[12]) << 24) |
                            (static_cast<uint32_t>(addr[13]) << 16) |
                            (static_cast<uint32_t>(addr[14]) << 8) |
                            static_cast<uint32_t>(addr[15]);
        return is_private_or_reserved_ipv4(v4);
    }
    return false;
}

// Resolves host via DNS and rejects any private, loopback, link-local, metadata, or reserved IP.
Result<void> validate_resolved_host_not_private(const std::string& host) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const int rc = getaddrinfo(host.c_str(), nullptr, &hints, &res);
    if (rc != 0 || !res) {
        return Error::make(ErrorCode::InternalError, "DNS resolution failed for host: " + host);
    }
    struct AddrFree { addrinfo* p; ~AddrFree() { if (p) freeaddrinfo(p); } } guard{res};

    bool saw_any = false;
    for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
        if (cur->ai_family == AF_INET) {
            saw_any = true;
            const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ai_addr);
            if (is_private_or_reserved_ipv4(ntohl(sin->sin_addr.s_addr))) {
                return Error::make(ErrorCode::Forbidden,
                                   "DNS resolution for '" + host + "' points to a private/loopback/reserved IPv4 address");
            }
        } else if (cur->ai_family == AF_INET6) {
            saw_any = true;
            const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(cur->ai_addr);
            if (is_private_or_reserved_ipv6(reinterpret_cast<const uint8_t*>(&sin6->sin6_addr))) {
                return Error::make(ErrorCode::Forbidden,
                                   "DNS resolution for '" + host + "' points to a private/loopback/reserved IPv6 address");
            }
        }
    }
    if (!saw_any) {
        return Error::make(ErrorCode::InternalError, "DNS resolution returned no usable addresses for: " + host);
    }
    return Result<void>::success();
}

// Verifies no component along the relative path from root to target is a symbolic link.
Result<void> verify_no_symlink_ancestors(const fs::path& base_root, const fs::path& target) {
    std::error_code ec;
    fs::path cur = base_root;
    if (fs::is_symlink(cur, ec)) {
        return Error::make(ErrorCode::Forbidden, "Destination root must not be a symbolic link: " + cur.string());
    }
    fs::path rel = target.lexically_relative(base_root);
    for (const auto& part : rel) {
        if (part.empty() || part == ".") continue;
        if (part == "..") {
            return Error::make(ErrorCode::Forbidden, "Path escapes destination root: " + target.string());
        }
        cur /= part;
        if (fs::exists(fs::symlink_status(cur, ec)) && fs::is_symlink(cur, ec)) {
            return Error::make(ErrorCode::Forbidden,
                               "Refusing to traverse symbolic link component: " + cur.string());
        }
    }
    return Result<void>::success();
}

Result<ParsedUrl> parse_http_url(const std::string& url, bool allow_insecure_loopback) {
    ParsedUrl out;
    size_t pos = 0;
    if (url.rfind("https://", 0) == 0) {
        out.scheme = "https";
        pos = 8;
    } else if (url.rfind("http://", 0) == 0) {
        out.scheme = "http";
        pos = 7;
    } else {
        return Error::make(ErrorCode::InvalidArgument, "Unsupported URL scheme (HTTPS required): " + url);
    }

    const size_t slash = url.find('/', pos);
    std::string authority = (slash == std::string::npos) ? url.substr(pos) : url.substr(pos, slash - pos);
    out.path = (slash == std::string::npos) ? "/" : url.substr(slash);
    if (authority.empty() || authority.find('@') != std::string::npos) {
        return Error::make(ErrorCode::InvalidArgument, "Invalid URL authority: " + url);
    }

    std::string host = authority;
    int port = (out.scheme == "https") ? 443 : 80;
    if (!authority.empty() && authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string::npos) {
            return Error::make(ErrorCode::InvalidArgument, "Malformed IPv6 host in URL");
        }
        host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size() && authority[rb + 1] == ':') {
            port = std::atoi(authority.substr(rb + 2).c_str());
        }
    } else if (const size_t colon = authority.rfind(':'); colon != std::string::npos) {
        host = authority.substr(0, colon);
        port = std::atoi(authority.substr(colon + 1).c_str());
    }
    if (port < 1 || port > 65535) {
        return Error::make(ErrorCode::InvalidArgument, "Invalid TCP port in URL: " + url);
    }

    std::string lower_host = host;
    std::transform(lower_host.begin(), lower_host.end(), lower_host.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool is_loopback = (lower_host == "127.0.0.1" || lower_host == "localhost" || lower_host == "::1");

    if (out.scheme == "http") {
        if (!allow_insecure_loopback || !is_loopback) {
            return Error::make(ErrorCode::Forbidden,
                               "Plaintext HTTP downloads are forbidden (HTTPS required): " + url);
        }
    } else {
        if (!is_loopback) {
            auto ssrf = validate_remote_image_url(url);
            if (!ssrf.ok()) return ssrf.error();
            auto dns_ok = validate_resolved_host_not_private(lower_host);
            if (!dns_ok.ok()) return dns_ok.error();
        } else if (!allow_insecure_loopback) {
            return Error::make(ErrorCode::Forbidden,
                               "Loopback download targets are blocked by SSRF policy: " + url);
        }
    }

    out.host = lower_host;
    out.port = port;
    out.host_port = out.scheme + "://" + authority;
    return out;
}

std::string to_lower_hex(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string sanitize_slug(const std::string& repo_id) {
    std::string out;
    out.reserve(repo_id.size());
    for (char c : repo_id) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? "model" : out;
}

std::string random_hex_suffix() {
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << gen();
    return oss.str();
}

std::string iso8601_utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

// Performs an HTTP(S) GET with manual redirect following (max 8 hops),
// stripping Authorization headers whenever redirecting to a different host.
Result<std::string> http_get_json_body(
    const std::string& initial_url,
    const std::string& auth_token,
    bool allow_insecure_loopback,
    uint32_t timeout_seconds) {
    std::string current_url = initial_url;
    std::string origin_scheme;
    std::string origin_host;
    int origin_port = 0;

    for (int hop = 0; hop < 8; ++hop) {
        auto parsed_res = parse_http_url(current_url, allow_insecure_loopback);
        if (!parsed_res.ok()) return parsed_res.error();
        const auto& u = parsed_res.value();
        if (hop == 0) {
            origin_scheme = u.scheme;
            origin_host = u.host;
            origin_port = u.port;
        }

        httplib::Client cli(u.host_port);
        cli.set_connection_timeout(std::min<uint32_t>(timeout_seconds, 30), 0);
        cli.set_read_timeout(timeout_seconds, 0);
        cli.set_follow_location(false);
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        cli.enable_server_certificate_verification(true);
#endif
        httplib::Headers hdrs = {{"User-Agent", "llminfer/" LLMINFER_VERSION_STR}};
        const bool same_origin = (u.scheme == origin_scheme && u.host == origin_host && u.port == origin_port);
        if (!auth_token.empty() && same_origin) {
            hdrs.emplace("Authorization", "Bearer " + auth_token);
        }

        auto res = cli.Get(u.path, hdrs);
        if (!res) {
            return Error::make(ErrorCode::InternalError,
                               "Network request failed for " + current_url + ": " + httplib::to_string(res.error()));
        }
        if (res->body.size() > 4U * 1024U * 1024U) {
            return Error::make(ErrorCode::PayloadTooLarge, "Remote metadata response exceeded 4 MiB limit");
        }
        if (res->status >= 300 && res->status < 400 && res->has_header("Location")) {
            std::string loc = res->get_header_value("Location");
            if (!loc.empty() && loc.front() == '/') {
                current_url = u.host_port + loc;
            } else {
                current_url = loc;
            }
            continue;
        }
        if (res->status < 200 || res->status >= 300) {
            return Error::make(ErrorCode::ModelNotFound,
                               "Remote server returned HTTP " + std::to_string(res->status) + " for " + current_url);
        }
        return res->body;
    }
    return Error::make(ErrorCode::InvalidArgument, "Too many HTTP redirects while fetching metadata");
}

Result<std::pair<uint64_t, std::string>> http_download_file_sha256(
    const std::string& initial_url,
    const fs::path& dest_file,
    const std::string& auth_token,
    bool allow_insecure_loopback,
    uint32_t timeout_seconds,
    const CancelToken& cancel,
    const std::function<void(uint64_t, uint64_t)>& progress_cb) {
    std::string current_url = initial_url;
    std::string origin_scheme;
    std::string origin_host;
    int origin_port = 0;

    for (int hop = 0; hop < 8; ++hop) {
        if (cancel.is_cancelled()) {
            return Error::make(ErrorCode::Cancelled, "Download cancelled");
        }
        auto parsed_res = parse_http_url(current_url, allow_insecure_loopback);
        if (!parsed_res.ok()) return parsed_res.error();
        const auto& u = parsed_res.value();
        if (hop == 0) {
            origin_scheme = u.scheme;
            origin_host = u.host;
            origin_port = u.port;
        }

        httplib::Client cli(u.host_port);
        cli.set_connection_timeout(std::min<uint32_t>(timeout_seconds, 30), 0);
        cli.set_read_timeout(timeout_seconds, 0);
        cli.set_follow_location(false);
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        cli.enable_server_certificate_verification(true);
#endif
        httplib::Headers hdrs = {{"User-Agent", "llminfer/" LLMINFER_VERSION_STR}};
        // NEVER leak credentials across cross-origin redirects (scheme, host, or port change)!
        const bool same_origin = (u.scheme == origin_scheme && u.host == origin_host && u.port == origin_port);
        if (!auth_token.empty() && same_origin) {
            hdrs.emplace("Authorization", "Bearer " + auth_token);
        }

        fs::create_directories(dest_file.parent_path());
        std::ofstream ofs(dest_file, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Error::make(ErrorCode::InternalError, "Failed to open staging file: " + dest_file.string());
        }

        Sha256Hasher hasher;
        uint64_t total_written = 0;
        uint64_t content_length = 0;
        int status_code = 0;
        std::string redirect_location;
        bool write_error = false;
        bool cancelled = false;

        auto res = cli.Get(
            u.path,
            hdrs,
            [&](const httplib::Response& response) -> bool {
                status_code = response.status;
                if (status_code >= 300 && status_code < 400 && response.has_header("Location")) {
                    redirect_location = response.get_header_value("Location");
                    return true;
                }
                if (response.has_header("Content-Length")) {
                    content_length = static_cast<uint64_t>(std::strtoull(
                        response.get_header_value("Content-Length").c_str(), nullptr, 10));
                }
                return status_code >= 200 && status_code < 300;
            },
            [&](const char* data, size_t data_length) -> bool {
                if (status_code >= 300 && status_code < 400) return true;
                if (cancel.is_cancelled()) {
                    cancelled = true;
                    return false;
                }
                ofs.write(data, static_cast<std::streamsize>(data_length));
                if (!ofs) {
                    write_error = true;
                    return false;
                }
                hasher.update(reinterpret_cast<const uint8_t*>(data), data_length);
                total_written += data_length;
                if (progress_cb) {
                    progress_cb(total_written, content_length);
                }
                return true;
            });

        ofs.close();

        if (status_code >= 300 && status_code < 400 && !redirect_location.empty()) {
            std::error_code ec;
            fs::remove(dest_file, ec);
            if (redirect_location.front() == '/') {
                current_url = u.host_port + redirect_location;
            } else {
                current_url = redirect_location;
            }
            continue;
        }
        if (cancelled || cancel.is_cancelled()) {
            std::error_code ec;
            fs::remove(dest_file, ec);
            return Error::make(ErrorCode::Cancelled, "Model download cancelled");
        }
        if (write_error) {
            std::error_code ec;
            fs::remove(dest_file, ec);
            return Error::make(ErrorCode::InternalError, "Disk write error while downloading model");
        }
        if (!res) {
            std::error_code ec;
            fs::remove(dest_file, ec);
            return Error::make(ErrorCode::InternalError,
                               "Download failed for " + current_url + ": " + httplib::to_string(res.error()));
        }
        if (status_code < 200 || status_code >= 300) {
            std::error_code ec;
            fs::remove(dest_file, ec);
            return Error::make(ErrorCode::ModelNotFound,
                               "Remote server returned HTTP " + std::to_string(status_code) + " for " + current_url);
        }
        return std::make_pair(total_written, hasher.final_hex());
    }
    return Error::make(ErrorCode::InvalidArgument, "Too many HTTP redirects while downloading file");
}

} // namespace

Result<void> validate_safe_relative_filename(const std::string& rel_path) {
    if (rel_path.empty() || rel_path.size() > 512) {
        return Error::make(ErrorCode::Forbidden, "Invalid relative filename length");
    }
    if (rel_path.front() == '/' || rel_path.front() == '\\') {
        return Error::make(ErrorCode::Forbidden, "Absolute paths are forbidden in model downloads: " + rel_path);
    }
    if (rel_path.size() >= 2 && std::isalpha(static_cast<unsigned char>(rel_path[0])) && rel_path[1] == ':') {
        return Error::make(ErrorCode::Forbidden, "Drive-letter paths are forbidden: " + rel_path);
    }
    for (unsigned char c : rel_path) {
        if (c < 0x20 || c == '\\' || c == 0x7F) {
            return Error::make(ErrorCode::Forbidden, "Illegal character in model filename");
        }
    }
    // Split on '/' and reject empty, ".", or ".." segments
    size_t start = 0;
    while (start <= rel_path.size()) {
        const size_t slash = rel_path.find('/', start);
        const std::string seg = (slash == std::string::npos)
                                    ? rel_path.substr(start)
                                    : rel_path.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return Error::make(ErrorCode::Forbidden,
                               "Path traversal segment rejected in filename: " + rel_path);
        }
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return Result<void>::success();
}

Result<std::string> compute_file_sha256_hex(const std::string& path) {
    std::error_code ec;
    if (fs::is_symlink(path, ec)) {
        return Error::make(ErrorCode::Forbidden, "Refusing to hash symbolic link: " + path);
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Error::make(ErrorCode::ModelNotFound, "Cannot open file for SHA-256 verification: " + path);
    }
    Sha256Hasher hasher;
    std::array<char, 65536> buf{};
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = ifs.gcount();
        if (got > 0) {
            hasher.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(got));
        }
    }
    return hasher.final_hex();
}

Result<PullResult> pull_model(const PullOptions& opts, const PullProgressCallback& on_progress) {
    if (opts.source.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Model source must not be empty");
    }
    if (opts.destination_dir.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Destination directory must not be empty");
    }

    struct DownloadPlanItem {
        std::string filename;
        std::string url;
        std::string expected_sha256;
        std::string verification_source;
        uint64_t expected_size = 0;
    };

    std::string repo_id;
    std::string resolved_rev = opts.revision.empty() ? "main" : opts.revision;
    std::vector<DownloadPlanItem> plan;

    if (opts.source.rfind("hf://", 0) == 0) {
        std::string spec = opts.source.substr(5);
        if (const size_t at = spec.find('@'); at != std::string::npos) {
            resolved_rev = spec.substr(at + 1);
            spec = spec.substr(0, at);
        }
        if (spec.empty() || spec.find("..") != std::string::npos) {
            return Error::make(ErrorCode::InvalidArgument, "Invalid hf:// repository identifier: " + opts.source);
        }
        repo_id = spec;

        std::string base = opts.hf_base_url;
        while (!base.empty() && base.back() == '/') base.pop_back();
        const std::string meta_url = base + "/api/models/" + repo_id + "/revision/" + resolved_rev;

        auto meta_body_res = http_get_json_body(
            meta_url, opts.auth_token, opts.allow_insecure_loopback, opts.timeout_seconds);
        if (!meta_body_res.ok()) return meta_body_res.error();

        nlohmann::json meta_j;
        try {
            meta_j = nlohmann::json::parse(meta_body_res.value());
        } catch (const std::exception& e) {
            return Error::make(ErrorCode::ModelInvalid,
                               std::string("Failed to parse Hugging Face metadata JSON: ") + e.what());
        }

        if (meta_j.contains("sha") && meta_j["sha"].is_string() && !meta_j["sha"].get<std::string>().empty()) {
            resolved_rev = meta_j["sha"].get<std::string>();
        }
        if (!meta_j.contains("siblings") || !meta_j["siblings"].is_array()) {
            return Error::make(ErrorCode::ModelInvalid, "Hugging Face metadata missing 'siblings' file list");
        }

        for (const auto& sib : meta_j["siblings"]) {
            if (!sib.is_object() || !sib.contains("rfilename") || !sib["rfilename"].is_string()) continue;
            const std::string rfile = sib["rfilename"].get<std::string>();
            auto safe_r = validate_safe_relative_filename(rfile);
            if (!safe_r.ok()) return safe_r.error();

            if (!opts.file_filter.empty()) {
                if (rfile != opts.file_filter && rfile.find(opts.file_filter) == std::string::npos) {
                    continue;
                }
            }
            DownloadPlanItem item;
            item.filename = rfile;
            item.url = base + "/" + repo_id + "/resolve/" + resolved_rev + "/" + rfile;
            if (sib.contains("size") && sib["size"].is_number_unsigned()) {
                item.expected_size = sib["size"].get<uint64_t>();
            }
            if (!opts.expected_sha256.empty()) {
                item.expected_sha256 = to_lower_hex(opts.expected_sha256);
                item.verification_source = "user_sha256";
            } else if (sib.contains("lfs") && sib["lfs"].is_object() &&
                       sib["lfs"].contains("oid") && sib["lfs"]["oid"].is_string()) {
                item.expected_sha256 = to_lower_hex(sib["lfs"]["oid"].get<std::string>());
                item.verification_source = "upstream_lfs_sha256";
            } else if (sib.contains("sha256") && sib["sha256"].is_string()) {
                item.expected_sha256 = to_lower_hex(sib["sha256"].get<std::string>());
                item.verification_source = "upstream_lfs_sha256";
            } else {
                item.verification_source = "computed_local_only";
            }
            plan.push_back(std::move(item));
        }

        if (plan.empty()) {
            return Error::make(ErrorCode::ModelNotFound,
                               "No matching files found in repository '" + repo_id + "' (filter='" + opts.file_filter + "')");
        }
    } else if (opts.source.rfind("https://", 0) == 0 || opts.source.rfind("http://", 0) == 0) {
        auto parsed_res = parse_http_url(opts.source, opts.allow_insecure_loopback);
        if (!parsed_res.ok()) return parsed_res.error();
        const std::string& p = parsed_res.value().path;
        std::string fname = p.substr(p.find_last_of('/') + 1);
        if (fname.empty()) fname = "model.gguf";
        auto safe_r = validate_safe_relative_filename(fname);
        if (!safe_r.ok()) return safe_r.error();

        repo_id = sanitize_slug(parsed_res.value().host + "_" + fname);
        resolved_rev = "direct";
        DownloadPlanItem item;
        item.filename = fname;
        item.url = opts.source;
        if (!opts.expected_sha256.empty()) {
            item.expected_sha256 = to_lower_hex(opts.expected_sha256);
            item.verification_source = "user_sha256";
        } else {
            item.verification_source = "computed_local_only";
        }
        plan.push_back(std::move(item));
    } else {
        return Error::make(ErrorCode::InvalidArgument,
                           "Unsupported model source '" + opts.source + "' (expected hf://org/repo or https://...)");
    }

    if (!opts.expected_sha256.empty() && !is_valid_sha256_hex(opts.expected_sha256)) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Expected SHA-256 must be a valid 64-character hexadecimal string");
    }

    // Validate strict expected SHA-256 format on every planned item
    for (const auto& item : plan) {
        if (!item.expected_sha256.empty() && !is_valid_sha256_hex(item.expected_sha256)) {
            return Error::make(ErrorCode::ModelInvalid,
                               "Invalid expected SHA-256 format for '" + item.filename + "'");
        }
        if (opts.strict && item.expected_sha256.empty()) {
            return Error::make(
                ErrorCode::Forbidden,
                "Strict verification mode (--strict) requires an expected SHA-256 checksum for '" +
                    item.filename + "' (none provided or advertised by upstream)");
        }
    }

    // Destination & parent-component symlink validation
    std::error_code ec;
    const fs::path dest_root(opts.destination_dir);
    if (fs::exists(fs::symlink_status(dest_root, ec)) && fs::is_symlink(dest_root, ec)) {
        return Error::make(ErrorCode::Forbidden,
                           "Refusing to pull into symbolic link destination root: " + opts.destination_dir);
    }
    fs::create_directories(dest_root, ec);
    if (ec) {
        return Error::make(ErrorCode::InternalError,
                           "Failed to create destination directory '" + opts.destination_dir + "': " + ec.message());
    }

    const fs::path repo_dir = dest_root / sanitize_slug(repo_id);
    const fs::path target_dir = repo_dir / sanitize_slug(resolved_rev);
    if (auto sym_r = verify_no_symlink_ancestors(dest_root, target_dir); !sym_r.ok()) {
        return sym_r.error();
    }

    // Idempotent fast-path: if immutable target_dir already exists and passes manifest verification, return it
    if (fs::exists(target_dir, ec) && fs::is_directory(target_dir, ec)) {
        auto existing_v = verify_model_manifest(target_dir.string());
        if (existing_v.ok() && existing_v.value().files_verified > 0) {
            PullResult out;
            out.source = opts.source;
            out.repo_id = repo_id;
            out.resolved_revision = resolved_rev;
            out.model_dir = target_dir.string();
            out.manifest_path = existing_v.value().manifest_path;
            out.files = std::move(existing_v.value().files);
            return out;
        }
    }

    // Checked arithmetic for total expected download size & disk space pre-check
    uint64_t total_expected_bytes = 0;
    for (const auto& item : plan) {
        if (item.expected_size > UINT64_MAX - total_expected_bytes) {
            return Error::make(ErrorCode::InvalidArgument, "Total expected model download size overflow");
        }
        total_expected_bytes += item.expected_size;
    }
    const uint64_t headroom = 64ULL * 1024ULL * 1024ULL;
    const auto sp = fs::space(dest_root, ec);
    if (!ec && total_expected_bytes > 0) {
        if (total_expected_bytes > UINT64_MAX - headroom || sp.available < total_expected_bytes + headroom) {
            return Error::make(ErrorCode::OutOfMemory,
                               "Insufficient disk space in '" + opts.destination_dir + "' for download");
        }
    }

    // Stage ENTIRE model + manifest in sibling staging directory for single atomic directory publication
    fs::create_directories(repo_dir, ec);
    if (ec) {
        return Error::make(ErrorCode::InternalError, "Failed to create repo directory: " + ec.message());
    }
    const fs::path staging_dir = repo_dir / (".llminfer-staging-" + random_hex_suffix());
    fs::create_directories(staging_dir, ec);
    if (ec) {
        return Error::make(ErrorCode::InternalError, "Failed to create staging directory: " + ec.message());
    }
    struct StagingCleanup {
        fs::path dir;
        bool active = true;
        ~StagingCleanup() {
            if (active) {
                std::error_code e;
                fs::remove_all(dir, e);
            }
        }
    } cleanup{staging_dir};

    std::vector<PulledFileRecord> staged_records;
    staged_records.reserve(plan.size());

    for (size_t idx = 0; idx < plan.size(); ++idx) {
        const auto& item = plan[idx];
        const fs::path staged_file = staging_dir / item.filename;
        auto dl_res = http_download_file_sha256(
            item.url,
            staged_file,
            opts.auth_token,
            opts.allow_insecure_loopback,
            opts.timeout_seconds,
            opts.cancel,
            [&](uint64_t done, uint64_t total) {
                if (on_progress) {
                    on_progress(PullProgress{item.filename, done, total, idx, plan.size()});
                }
            });
        if (!dl_res.ok()) return dl_res.error();

        const uint64_t actual_size = dl_res.value().first;
        const std::string actual_sha = dl_res.value().second;

        if (item.expected_size > 0 && actual_size != item.expected_size) {
            return Error::make(
                ErrorCode::ModelInvalid,
                "File size mismatch for '" + item.filename + "': expected " +
                    std::to_string(item.expected_size) + " bytes, got " + std::to_string(actual_size));
        }
        if (!item.expected_sha256.empty() && actual_sha != item.expected_sha256) {
            return Error::make(
                ErrorCode::ModelInvalid,
                "SHA-256 checksum mismatch for '" + item.filename + "': expected " +
                    item.expected_sha256 + ", got " + actual_sha);
        }

        PulledFileRecord rec;
        rec.filename = item.filename;
        rec.size_bytes = actual_size;
        rec.sha256 = actual_sha;
        rec.expected_sha256 = item.expected_sha256;
        rec.verification_source = item.verification_source;
        rec.verified = !item.expected_sha256.empty();
        staged_records.push_back(std::move(rec));
    }

    // Write complete llminfer-manifest.json INSIDE staging_dir BEFORE atomic directory publish
    nlohmann::json manifest;
    manifest["schema_version"] = 1;
    manifest["source"] = opts.source;
    manifest["repo_id"] = repo_id;
    manifest["resolved_revision"] = resolved_rev;
    manifest["pulled_at_utc"] = iso8601_utc_now();
    manifest["files"] = nlohmann::json::array();
    for (const auto& rec : staged_records) {
        manifest["files"].push_back({
            {"filename", rec.filename},
            {"size_bytes", rec.size_bytes},
            {"sha256", rec.sha256},
            {"expected_sha256", rec.expected_sha256},
            {"verification_source", rec.verification_source},
            {"verified", rec.verified}
        });
    }
    const fs::path manifest_staged = staging_dir / "llminfer-manifest.json";
    {
        std::ofstream mfs(manifest_staged, std::ios::binary | std::ios::trunc);
        if (!mfs) {
            return Error::make(ErrorCode::InternalError, "Failed to write staged model manifest");
        }
        mfs << manifest.dump(2) << "\n";
    }

    // Validate complete staged bundle before publishing
    auto staged_v = verify_model_manifest(staging_dir.string());
    if (!staged_v.ok()) {
        return staged_v.error();
    }

    // Atomic directory-level publication (preserving any previously valid installation on failure)
    if (auto sym_r = verify_no_symlink_ancestors(dest_root, target_dir); !sym_r.ok()) {
        return sym_r.error();
    }
    fs::path backup_dir;
    if (fs::exists(target_dir, ec)) {
        backup_dir = repo_dir / (".llminfer-backup-" + random_hex_suffix());
        fs::rename(target_dir, backup_dir, ec);
        if (ec) {
            return Error::make(ErrorCode::InternalError,
                               "Failed to move previous incomplete model directory out of way: " + ec.message());
        }
    }

    fs::rename(staging_dir, target_dir, ec);
    if (ec) {
        // Roll back previous installation if one existed
        if (!backup_dir.empty()) {
            std::error_code rb_ec;
            fs::rename(backup_dir, target_dir, rb_ec);
        }
        return Error::make(ErrorCode::InternalError,
                           "Failed to atomically publish model directory: " + ec.message());
    }
    cleanup.active = false;
    if (!backup_dir.empty()) {
        std::error_code rm_ec;
        fs::remove_all(backup_dir, rm_ec);
    }

    for (auto& rec : staged_records) {
        rec.local_path = (target_dir / rec.filename).string();
    }

    PullResult out;
    out.source = opts.source;
    out.repo_id = repo_id;
    out.resolved_revision = resolved_rev;
    out.model_dir = target_dir.string();
    out.manifest_path = (target_dir / "llminfer-manifest.json").string();
    out.files = std::move(staged_records);
    return out;
}

Result<VerifyResult> verify_model_manifest(const std::string& path_or_dir) {
    if (path_or_dir.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Verification path must not be empty");
    }
    std::error_code ec;
    fs::path p(path_or_dir);
    fs::path manifest_path = fs::is_directory(p, ec) ? (p / "llminfer-manifest.json") : p;
    if (!fs::exists(manifest_path, ec) || fs::is_symlink(manifest_path, ec)) {
        return Error::make(ErrorCode::ModelNotFound,
                           "Manifest file not found or unsafe symlink: " + manifest_path.string());
    }
    std::ifstream ifs(manifest_path, std::ios::binary);
    if (!ifs) {
        return Error::make(ErrorCode::ModelNotFound, "Cannot read manifest: " + manifest_path.string());
    }
    nlohmann::json j;
    try {
        ifs >> j;
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::ModelInvalid, std::string("Invalid manifest JSON: ") + e.what());
    }
    if (!j.is_object() || !j.contains("files") || !j["files"].is_array()) {
        return Error::make(ErrorCode::ModelInvalid, "Manifest missing 'files' array");
    }

    const fs::path base_dir = manifest_path.parent_path();
    VerifyResult vr;
    vr.manifest_path = manifest_path.string();
    vr.model_dir = base_dir.string();
    vr.resolved_revision = j.value("resolved_revision", "");

    for (const auto& f : j["files"]) {
        if (!f.is_object() || !f.contains("filename") || !f.contains("sha256")) {
            return Error::make(ErrorCode::ModelInvalid, "Malformed file entry in manifest");
        }
        const std::string fname = f["filename"].get<std::string>();
        const std::string expected_sha = to_lower_hex(f["sha256"].get<std::string>());
        auto safe_r = validate_safe_relative_filename(fname);
        if (!safe_r.ok()) return safe_r.error();

        const fs::path fpath = base_dir / fname;
        if (!fs::exists(fpath, ec) || fs::is_symlink(fpath, ec)) {
            return Error::make(ErrorCode::ModelInvalid,
                               "Manifest file missing or symlink: " + fpath.string());
        }
        auto sha_res = compute_file_sha256_hex(fpath.string());
        if (!sha_res.ok()) return sha_res.error();

        ++vr.files_checked;
        if (sha_res.value() != expected_sha) {
            return Error::make(ErrorCode::ModelInvalid,
                               "Integrity verification FAILED for '" + fname + "': expected " +
                                   expected_sha + ", actual " + sha_res.value());
        }

        PulledFileRecord rec;
        rec.filename = fname;
        rec.local_path = fpath.string();
        rec.size_bytes = fs::file_size(fpath, ec);
        rec.sha256 = sha_res.value();
        rec.expected_sha256 = expected_sha;
        rec.verification_source = f.value("verification_source", "manifest");
        rec.verified = true;
        ++vr.files_verified;
        vr.files.push_back(std::move(rec));
    }
    return vr;
}

} // namespace llminfer
