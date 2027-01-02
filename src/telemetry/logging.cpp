#include "llminfer/logging.hpp"

#include <algorithm>
#include <cctype>
#include <mutex>
#include <regex>
#include <vector>

#include <nlohmann/json.hpp>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

namespace llminfer {

namespace {

// Escape at the sink so direct spdlog calls and wrapper calls share the same framing.
class JsonMessage final : public spdlog::custom_flag_formatter {
public:
    void format(const spdlog::details::log_msg& message, const std::tm&, spdlog::memory_buf_t& dest) override {
        const auto text = std::string(message.payload.data(), message.payload.size());
        const auto encoded = nlohmann::json(text).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        dest.append(encoded.data(), encoded.data() + encoded.size());
    }

    std::unique_ptr<spdlog::custom_flag_formatter> clone() const override {
        return std::make_unique<JsonMessage>();
    }
};

std::mutex g_secret_mu;
std::vector<std::string> g_secrets;
std::shared_ptr<spdlog::logger> g_logger;
std::mutex g_logger_mu;

std::shared_ptr<spdlog::logger> get_logger() {
    std::lock_guard<std::mutex> lock(g_logger_mu);
    if (!g_logger) {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        g_logger = std::make_shared<spdlog::logger>("llminfer", sink);
        g_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
        g_logger->set_level(spdlog::level::warn);
    }
    return g_logger;
}

spdlog::level::level_enum parse_level(const std::string& level_str) {
    std::string lower = level_str;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "trace") return spdlog::level::trace;
    if (lower == "debug") return spdlog::level::debug;
    if (lower == "info") return spdlog::level::info;
    if (lower == "warn" || lower == "warning") return spdlog::level::warn;
    if (lower == "error" || lower == "err") return spdlog::level::err;
    if (lower == "critical") return spdlog::level::critical;
    if (lower == "off" || lower == "none") return spdlog::level::off;
    return spdlog::level::info;
}

} // namespace

void init_logging(const std::string& level_str, bool json_format) {
    std::lock_guard<std::mutex> lock(g_logger_mu);
    auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    g_logger = std::make_shared<spdlog::logger>("llminfer", sink);
    if (json_format) {
        auto formatter = std::make_unique<spdlog::pattern_formatter>(spdlog::pattern_time_type::utc);
        formatter->add_flag<JsonMessage>('J').set_pattern(
            R"({"ts":"%Y-%m-%dT%H:%M:%S.%eZ","level":"%l","msg":%J})");
        g_logger->set_formatter(std::move(formatter));
    } else {
        g_logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
    }
    g_logger->set_level(parse_level(level_str));
    spdlog::set_default_logger(g_logger);
}

void register_redacted_secret(const std::string& secret) {
    if (secret.size() < 4) return;
    std::lock_guard<std::mutex> lock(g_secret_mu);
    if (std::find(g_secrets.begin(), g_secrets.end(), secret) == g_secrets.end()) {
        g_secrets.push_back(secret);
    }
}

void clear_redacted_secrets() {
    std::lock_guard<std::mutex> lock(g_secret_mu);
    g_secrets.clear();
}

std::string redact_sensitive(std::string_view input) {
    std::string out(input);

    // 1. Replace any registered secret literals
    {
        std::lock_guard<std::mutex> lock(g_secret_mu);
        for (const auto& sec : g_secrets) {
            size_t pos = 0;
            while ((pos = out.find(sec, pos)) != std::string::npos) {
                out.replace(pos, sec.size(), "[REDACTED]");
                pos += 10;
            }
        }
    }

    // 2. Redact common header/token patterns
    static const std::regex kBearerRe(R"((Bearer\s+)[^\s,;"']+)", std::regex::icase);
    static const std::regex kApiKeyHdrRe(R"(((?:x-api-key|authorization)\s*[:=]\s*)[^\s,;"']+)", std::regex::icase);
    static const std::regex kSkTokenRe(R"(\b(sk-[A-Za-z0-9_\-]{8,})\b)");

    out = std::regex_replace(out, kBearerRe, "$1[REDACTED]");
    out = std::regex_replace(out, kApiKeyHdrRe, "$1[REDACTED]");
    out = std::regex_replace(out, kSkTokenRe, "[REDACTED]");
    return out;
}

void log_info(std::string_view msg) { get_logger()->info("{}", redact_sensitive(msg)); }
void log_warn(std::string_view msg) { get_logger()->warn("{}", redact_sensitive(msg)); }
void log_error(std::string_view msg) { get_logger()->error("{}", redact_sensitive(msg)); }
void log_debug(std::string_view msg) { get_logger()->debug("{}", redact_sensitive(msg)); }

} // namespace llminfer
