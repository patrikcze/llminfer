#include "llminfer/media.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#endif

namespace fs = std::filesystem;

namespace llminfer {

namespace {

uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8U) | p[1]);
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24U) | (static_cast<uint32_t>(p[1]) << 16U) |
           (static_cast<uint32_t>(p[2]) << 8U) | p[3];
}

uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8U));
}

// Dual 64-bit deterministic content fingerprint (transport-independent, zero OpenSSL dependency in core).
std::string compute_content_fingerprint(const uint8_t* data, size_t len) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        h1 = (h1 ^ data[i]) * 1099511628211ULL;
        h2 = (h2 ^ static_cast<uint8_t>(data[i] ^ 0x5AU)) * 14695981039346656037ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool probe_image_header(
    const std::vector<uint8_t>& b,
    std::string& out_media_type,
    uint32_t& out_w,
    uint32_t& out_h) {

    // 1. PNG: 8-byte signature + IHDR chunk (width @ 16, height @ 20)
    if (b.size() >= 24 &&
        b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' && b[3] == 'G' &&
        b[4] == 0x0D && b[5] == 0x0A && b[6] == 0x1A && b[7] == 0x0A &&
        b[12] == 'I' && b[13] == 'H' && b[14] == 'D' && b[15] == 'R') {
        out_media_type = "image/png";
        out_w = read_be32(b.data() + 16);
        out_h = read_be32(b.data() + 20);
        return true;
    }

    // 2. GIF87a / GIF89a
    if (b.size() >= 10 &&
        b[0] == 'G' && b[1] == 'I' && b[2] == 'F' && b[3] == '8' &&
        (b[4] == '7' || b[4] == '9') && b[5] == 'a') {
        out_media_type = "image/gif";
        out_w = read_le16(b.data() + 6);
        out_h = read_le16(b.data() + 8);
        return true;
    }

    // 3. JPEG: SOI (FF D8) -> scan markers for SOF0/1/2/3/5/6/7/9/10/11/13/14/15
    if (b.size() >= 4 && b[0] == 0xFF && b[1] == 0xD8) {
        size_t pos = 2;
        while (pos + 4 <= b.size()) {
            while (pos < b.size() && b[pos] != 0xFF) ++pos;
            while (pos < b.size() && b[pos] == 0xFF) ++pos;
            if (pos >= b.size()) break;
            const uint8_t marker = b[pos++];
            if (marker == 0xD9 || marker == 0xDA) break; // EOI or SOS
            if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
            if (pos + 2 > b.size()) break;
            const uint16_t seg_len = read_be16(b.data() + pos);
            if (seg_len < 2 || pos + seg_len > b.size()) break;
            const bool is_sof =
                (marker >= 0xC0 && marker <= 0xC3) || (marker >= 0xC5 && marker <= 0xC7) ||
                (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF);
            if (is_sof && seg_len >= 7 && pos + 7 <= b.size()) {
                out_media_type = "image/jpeg";
                out_h = read_be16(b.data() + pos + 3);
                out_w = read_be16(b.data() + pos + 5);
                return true;
            }
            pos += seg_len;
        }
        return false;
    }

    // 4. WebP: RIFF....WEBP + VP8 / VP8L / VP8X
    if (b.size() >= 30 &&
        std::memcmp(b.data(), "RIFF", 4) == 0 &&
        std::memcmp(b.data() + 8, "WEBP", 4) == 0) {
        out_media_type = "image/webp";
        if (std::memcmp(b.data() + 12, "VP8X", 4) == 0 && b.size() >= 30) {
            out_w = 1U + (static_cast<uint32_t>(b[24]) | (static_cast<uint32_t>(b[25]) << 8U) | (static_cast<uint32_t>(b[26]) << 16U));
            out_h = 1U + (static_cast<uint32_t>(b[27]) | (static_cast<uint32_t>(b[28]) << 8U) | (static_cast<uint32_t>(b[29]) << 16U));
            return true;
        }
        if (std::memcmp(b.data() + 12, "VP8 ", 4) == 0 && b.size() >= 30) {
            out_w = read_le16(b.data() + 26) & 0x3FFFU;
            out_h = read_le16(b.data() + 28) & 0x3FFFU;
            return true;
        }
        if (std::memcmp(b.data() + 12, "VP8L", 4) == 0 && b.size() >= 25) {
            const uint32_t bits = static_cast<uint32_t>(b[21]) |
                                  (static_cast<uint32_t>(b[22]) << 8U) |
                                  (static_cast<uint32_t>(b[23]) << 16U) |
                                  (static_cast<uint32_t>(b[24]) << 24U);
            out_w = (bits & 0x3FFFU) + 1U;
            out_h = ((bits >> 14U) & 0x3FFFU) + 1U;
            return true;
        }
    }

    return false;
}

bool is_private_or_reserved_ipv4(uint32_t ip_host_order) {
    const uint8_t a = static_cast<uint8_t>((ip_host_order >> 24U) & 0xFFU);
    const uint8_t b = static_cast<uint8_t>((ip_host_order >> 16U) & 0xFFU);
    if (a == 0) return true;                            // 0.0.0.0/8
    if (a == 10) return true;                           // 10.0.0.0/8
    if (a == 100 && (b >= 64 && b <= 127)) return true; // 100.64.0.0/10 CGNAT
    if (a == 127) return true;                          // 127.0.0.0/8 loopback
    if (a == 169 && b == 254) return true;              // 169.254.0.0/16 link-local & cloud metadata
    if (a == 172 && (b >= 16 && b <= 31)) return true;  // 172.16.0.0/12
    if (a == 192 && b == 168) return true;              // 192.168.0.0/16
    if (a >= 224) return true;                          // multicast & reserved
    return false;
}

bool is_private_or_reserved_ipv6(const uint8_t addr[16]) {
    bool all_zero = true;
    for (int i = 0; i < 15; ++i) {
        if (addr[i] != 0) { all_zero = false; break; }
    }
    if (all_zero && (addr[15] == 0 || addr[15] == 1)) return true; // :: and ::1
    if ((addr[0] & 0xFEU) == 0xFCU) return true;                   // fc00::/7 unique local
    if (addr[0] == 0xFEU && (addr[1] & 0xC0U) == 0x80U) return true; // fe80::/10 link-local
    if (addr[0] == 0xFFU) return true;                             // ff00::/8 multicast
    // IPv4-mapped IPv6 ::ffff:a.b.c.d
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) if (addr[i] != 0) v4_mapped = false;
    if (v4_mapped && addr[10] == 0xFF && addr[11] == 0xFF) {
        uint32_t v4 = read_be32(addr + 12);
        return is_private_or_reserved_ipv4(v4);
    }
    return false;
}

} // namespace

Result<std::vector<uint8_t>> decode_base64_bounded(std::string_view encoded, size_t max_decoded_bytes) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(26 + (c - 'a'));
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(52 + (c - '0'));
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    // Quick upper-bound check before allocating
    if (encoded.size() > (max_decoded_bytes / 3 + 2) * 4 + 1024) {
        return Error::make(ErrorCode::PayloadTooLarge, "Base64 image payload exceeds maximum allowed size");
    }

    std::vector<uint8_t> out;
    out.reserve(std::min<size_t>((encoded.size() * 3) / 4, max_decoded_bytes));

    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : encoded) {
        if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        if (c == '=') break;
        const int8_t d = kDec[c];
        if (d < 0) {
            return Error::make(ErrorCode::InvalidArgument, "Invalid base64 character in image payload");
        }
        val = (val << 6U) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            if (out.size() >= max_decoded_bytes) {
                return Error::make(ErrorCode::PayloadTooLarge, "Decoded image exceeds maximum allowed byte limit");
            }
            out.push_back(static_cast<uint8_t>((val >> static_cast<uint32_t>(valb)) & 0xFFU));
            valb -= 8;
        }
    }
    if (out.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Empty base64 image payload");
    }
    return out;
}

std::string encode_base64(const uint8_t* data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16U) | (b1 << 8U) | b2;
        out.push_back(kTab[(triple >> 18U) & 0x3FU]);
        out.push_back(kTab[(triple >> 12U) & 0x3FU]);
        out.push_back((i + 1 < len) ? kTab[(triple >> 6U) & 0x3FU] : '=');
        out.push_back((i + 2 < len) ? kTab[triple & 0x3FU] : '=');
    }
    return out;
}

Result<std::shared_ptr<const ImagePayload>> validate_image_bytes(
    std::vector<uint8_t> bytes,
    const std::string& declared_media_type,
    const std::string& detail,
    const MediaLimits& limits) {
    if (bytes.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "Image payload is empty");
    }
    if (bytes.size() > limits.max_encoded_image_bytes) {
        return Error::make(ErrorCode::PayloadTooLarge,
                           "Image exceeds maximum allowed size of " +
                               std::to_string(limits.max_encoded_image_bytes) + " bytes");
    }

    std::string detected_type;
    uint32_t w = 0;
    uint32_t h = 0;
    if (!probe_image_header(bytes, detected_type, w, h) || w == 0 || h == 0) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Unsupported or malformed image data (supported formats: PNG, JPEG, GIF, WebP)");
    }

    if (!declared_media_type.empty()) {
        std::string decl = to_lower_ascii(declared_media_type);
        if (decl == "image/jpg") decl = "image/jpeg";
        if (decl != detected_type) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Declared image media_type '" + declared_media_type +
                                   "' does not match actual image format '" + detected_type + "'");
        }
    }

    if (w > limits.max_image_width || h > limits.max_image_height) {
        return Error::make(ErrorCode::PayloadTooLarge,
                           "Image dimensions " + std::to_string(w) + "x" + std::to_string(h) +
                               " exceed limit " + std::to_string(limits.max_image_width) + "x" +
                               std::to_string(limits.max_image_height));
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (pixels > limits.max_image_pixels) {
        return Error::make(ErrorCode::PayloadTooLarge,
                           "Image pixel count (" + std::to_string(pixels) +
                               ") exceeds decompression-bomb guard (" + std::to_string(limits.max_image_pixels) + ")");
    }

    auto payload = std::make_shared<ImagePayload>();
    payload->sha256_hex = compute_content_fingerprint(bytes.data(), bytes.size());
    payload->bytes = std::move(bytes);
    payload->media_type = detected_type;
    payload->width = w;
    payload->height = h;
    payload->detail = detail.empty() ? "auto" : detail;
    return std::shared_ptr<const ImagePayload>(std::move(payload));
}

Result<std::shared_ptr<const ImagePayload>> parse_image_data_uri(
    std::string_view data_uri,
    const std::string& detail,
    const MediaLimits& limits) {
    if (data_uri.rfind("data:", 0) != 0) {
        return Error::make(ErrorCode::InvalidArgument, "Image URL must be a base64 data URI (remote image URLs are disabled by default)");
    }
    const size_t comma = data_uri.find(',');
    if (comma == std::string_view::npos) {
        return Error::make(ErrorCode::InvalidArgument, "Malformed data URI: missing ',' separator");
    }
    const std::string_view meta = data_uri.substr(5, comma - 5);
    const std::string_view b64 = data_uri.substr(comma + 1);
    const size_t semi = meta.find(';');
    if (semi == std::string_view::npos || to_lower_ascii(meta.substr(semi + 1)) != "base64") {
        return Error::make(ErrorCode::InvalidArgument, "Data URI must specify ';base64,' encoding");
    }
    const std::string media_type = to_lower_ascii(meta.substr(0, semi));
    return parse_image_base64(b64, media_type, detail, limits);
}

Result<std::shared_ptr<const ImagePayload>> parse_image_base64(
    std::string_view b64_data,
    const std::string& media_type,
    const std::string& detail,
    const MediaLimits& limits) {
    auto dec = decode_base64_bounded(b64_data, limits.max_encoded_image_bytes);
    if (!dec.ok()) return dec.error();
    return validate_image_bytes(std::move(dec.value()), media_type, detail, limits);
}

Result<std::shared_ptr<const ImagePayload>> load_local_image_file(
    const std::string& file_path,
    const MediaLimits& limits) {
    std::error_code ec;
    fs::path p(file_path);
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        return Error::make(ErrorCode::NotFound, "Image file not found or not a regular file: " + file_path);
    }
    const auto sz = fs::file_size(p, ec);
    if (ec || sz == 0 || sz > limits.max_encoded_image_bytes) {
        return Error::make(ErrorCode::PayloadTooLarge, "Image file is empty or exceeds maximum allowed size: " + file_path);
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return Error::make(ErrorCode::InvalidArgument, "Unable to read image file: " + file_path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ifs) {
        return Error::make(ErrorCode::InternalError, "Failed reading image bytes from: " + file_path);
    }
    return validate_image_bytes(std::move(buf), {}, "auto", limits);
}

Result<void> validate_remote_image_url(std::string_view url) {
    if (url.rfind("https://", 0) != 0) {
        return Error::make(ErrorCode::Forbidden, "Only HTTPS remote image URLs are permitted (file:// and http:// are blocked)");
    }
    const std::string_view rest = url.substr(8);
    const size_t slash = rest.find_first_of("/?#");
    std::string authority(slash == std::string_view::npos ? rest : rest.substr(0, slash));
    if (authority.empty() || authority.find('@') != std::string::npos) {
        return Error::make(ErrorCode::Forbidden, "Invalid or credential-bearing image URL authority");
    }
    std::string host = authority;
    if (!host.empty() && host.front() == '[') {
        const size_t rb = host.find(']');
        if (rb == std::string::npos) return Error::make(ErrorCode::InvalidArgument, "Malformed IPv6 host in URL");
        host = host.substr(1, rb - 1);
    } else if (auto colon = host.find(':'); colon != std::string::npos) {
        host = host.substr(0, colon);
    }
    const std::string lower_host = to_lower_ascii(host);
    if (lower_host.empty() || lower_host == "localhost" || lower_host.ends_with(".local") ||
        lower_host.ends_with(".internal") || lower_host == "metadata.google.internal") {
        return Error::make(ErrorCode::Forbidden, "SSRF protection blocked loopback or internal hostname: " + host);
    }

    // Direct numeric IP literal check
    struct in_addr v4{};
    struct in6_addr v6{};
    if (inet_pton(AF_INET, host.c_str(), &v4) == 1) {
        if (is_private_or_reserved_ipv4(ntohl(v4.s_addr))) {
            return Error::make(ErrorCode::Forbidden, "SSRF protection blocked private/reserved IPv4 address: " + host);
        }
        return Result<void>::success();
    }
    if (inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
        if (is_private_or_reserved_ipv6(reinterpret_cast<const uint8_t*>(&v6))) {
            return Error::make(ErrorCode::Forbidden, "SSRF protection blocked private/reserved IPv6 address: " + host);
        }
        return Result<void>::success();
    }

    return Result<void>::success();
}

Result<std::vector<std::shared_ptr<const ImagePayload>>> collect_and_validate_request_images(
    const std::vector<Message>& messages,
    const MediaLimits& limits) {
    std::vector<std::shared_ptr<const ImagePayload>> out;
    size_t total_bytes = 0;
    for (const auto& m : messages) {
        for (const auto& b : m.blocks) {
            if (b.type == ContentBlockType::Image) {
                if (!b.image || b.image->bytes.empty()) {
                    return Error::make(ErrorCode::InvalidArgument, "Image content block is missing validated image payload");
                }
                if (out.size() >= limits.max_images_per_request) {
                    return Error::make(ErrorCode::PayloadTooLarge,
                                       "Too many images in request (max " + std::to_string(limits.max_images_per_request) + ")");
                }
                total_bytes += b.image->bytes.size();
                if (total_bytes > limits.max_total_media_bytes) {
                    return Error::make(ErrorCode::PayloadTooLarge, "Total request media payload exceeds allowed limit");
                }
                out.push_back(b.image);
            }
        }
    }
    return out;
}

} // namespace llminfer
