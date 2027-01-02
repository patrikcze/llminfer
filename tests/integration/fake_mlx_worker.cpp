// Deterministic fault-injection fake MLX worker for IPC hardening tests (P0-03).
// Speaks the exact 4-byte big-endian length-prefixed JSON IPC protocol over stdin/stdout.

#include <arpa/inet.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <chrono>
#include <unistd.h>
#include <sys/stat.h>

#include <nlohmann/json.hpp>

namespace {

constexpr uint32_t kProtocolVersion = 1;
constexpr uint32_t kMaxFrameBytes = 32U * 1024U * 1024U;

std::string read_fault_mode() {
    const char* tmpdir = std::getenv("TMPDIR");
    std::string path = (tmpdir && *tmpdir) ? std::string(tmpdir) : "/tmp";
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += "llminfer_fake_mlx_mode.txt";
    std::ifstream ifs(path);
    std::string mode;
    if (ifs >> mode) return mode;
    return "ok";
}

bool write_all(int fd, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::write(fd, data + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool read_exact(int fd, uint8_t* buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::read(fd, buf + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool send_frame(const nlohmann::json& j) {
    const std::string payload = j.dump();
    uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
    return write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(&net_len), 4) &&
           write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
}

bool recv_frame(nlohmann::json& out) {
    uint32_t net_len = 0;
    if (!read_exact(STDIN_FILENO, reinterpret_cast<uint8_t*>(&net_len), 4)) return false;
    uint32_t len = ntohl(net_len);
    if (len == 0 || len > kMaxFrameBytes) return false;
    std::string payload(len, '\0');
    if (!read_exact(STDIN_FILENO, reinterpret_cast<uint8_t*>(payload.data()), len)) return false;
    try {
        out = nlohmann::json::parse(payload);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

int main() {
    const std::string mode = read_fault_mode();
    if (mode.starts_with("socket_")) {
        struct stat st{};
        if (fstat(std::stoi(mode.substr(7)), &st) == 0 && S_ISSOCK(st.st_mode)) return 1;
    }
    bool has_cached_prefix = false;
    std::string cached_key;
    std::vector<int> cached_tokens;

    while (true) {
        nlohmann::json req;
        if (!recv_frame(req)) return 0;

        const std::string op = req.value("op", "");
        const uint64_t req_id = req.value("request_id", 0ULL);

        if (op == "hello") {
            if (mode == "env_check" && std::getenv("LLMINFER_API_KEY") != nullptr) {
                send_frame({{"op", "error"}, {"request_id", req_id}, {"message", "LLMINFER_API_KEY leaked to worker"}});
                return 1;
            }
            if (mode == "wrong_protocol") {
                send_frame({{"op", "hello_ack"}, {"request_id", req_id}, {"protocol_version", 999}, {"worker_version", "fake"}});
                return 0;
            }
            if (mode == "missing_req_id") {
                send_frame({{"op", "hello_ack"}, {"protocol_version", kProtocolVersion}, {"worker_version", "fake"}});
                return 0;
            }
            send_frame({
                {"op", "hello_ack"},
                {"request_id", req_id},
                {"protocol_version", kProtocolVersion},
                {"worker_version", "fake-1.0"},
                {"capabilities", {
                    {"streaming", true},
                    {"cancellation", true},
                    {"local_only", true},
                    {"prefix_cache", true},
                    {"guided_generation", true}
                }}
            });
            continue;
        }

        if (op == "shutdown") {
            has_cached_prefix = false;
            cached_key.clear();
            cached_tokens.clear();
            send_frame({{"op", "shutdown_ack"}, {"request_id", req_id}});
            return 0;
        }

        if (op == "load_model") {
            has_cached_prefix = false;
            cached_key.clear();
            cached_tokens.clear();
            if (mode == "mismatch_req_id") {
                send_frame({{"op", "ok"}, {"request_id", req_id + 1}});
                return 0;
            }
            if (mode == "partial_header_then_eof") {
                const uint8_t partial[2] = {0x00, 0x00};
                (void)write_all(STDOUT_FILENO, partial, 2);
                return 0;
            }
            if (mode == "partial_payload_then_eof") {
                uint32_t net_len = htonl(100);
                (void)write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(&net_len), 4);
                const char stub[] = "{\"op\":\"ok\"";
                (void)write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(stub), 10);
                return 0;
            }
            send_frame({{"op", "ok"}, {"request_id", req_id}});
            continue;
        }

        if (op == "unload_model") {
            has_cached_prefix = false;
            cached_key.clear();
            cached_tokens.clear();
            send_frame({{"op", "ok"}, {"request_id", req_id}});
            continue;
        }

        if (op == "reset_context") {
            has_cached_prefix = false;
            cached_key.clear();
            cached_tokens.clear();
            send_frame({{"op", "reset_context_ack"}, {"request_id", req_id}});
            continue;
        }

        if (op == "tokenize") {
            send_frame({{"op", "tokens"}, {"request_id", req_id}, {"tokens", nlohmann::json::array({1, 2, 3})}});
            continue;
        }

        if (op == "detokenize") {
            send_frame({{"op", "text"}, {"request_id", req_id}, {"text", "hello"}});
            continue;
        }

        if (op == "apply_chat_template") {
            const std::string ov = req.value("override_template", "");
            if (ov == "INVALID_JINJA") {
                send_frame({
                    {"op", "error"},
                    {"request_id", req_id},
                    {"message", "Invalid Jinja template"},
                    {"error_code", "invalid_argument"}
                });
                continue;
            }
            send_frame({{"op", "prompt"}, {"request_id", req_id}, {"prompt", ov.empty() ? "hello" : ov}});
            continue;
        }

        if (op == "generate") {
            if (mode == "crash_on_generate") {
                _exit(42);
            }
            if (mode == "hang_on_generate") {
                // Ignore stdin and never respond so deadline/cancel grace timeout triggers teardown.
                std::this_thread::sleep_for(std::chrono::seconds(30));
                return 0;
            }
            if (mode == "invalid_schema" || req.value("json_schema", "") == "INVALID_SCHEMA_TRIGGER") {
                has_cached_prefix = false;
                cached_key.clear();
                cached_tokens.clear();
                send_frame({
                    {"op", "error"},
                    {"request_id", req_id},
                    {"message", "Invalid JSON schema for guided generation"},
                    {"detail", "synthetic fault injection invalid_schema"},
                    {"error_code", "invalid_schema"}
                });
                continue;
            }
            if (mode == "split_frame_delay") {
                // Split both the 4-byte header and JSON payload across >100ms poll slices.
                const std::string p = nlohmann::json({
                    {"op", "token"},
                    {"request_id", req_id},
                    {"text", "hi"}
                }).dump();
                uint32_t net_len = htonl(static_cast<uint32_t>(p.size()));
                const auto* hdr = reinterpret_cast<const uint8_t*>(&net_len);
                (void)write_all(STDOUT_FILENO, hdr, 2);
                std::this_thread::sleep_for(std::chrono::milliseconds(160));
                (void)write_all(STDOUT_FILENO, hdr + 2, 2);
                const size_t half = p.size() / 2;
                (void)write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(p.data()), half);
                std::this_thread::sleep_for(std::chrono::milliseconds(160));
                (void)write_all(STDOUT_FILENO, reinterpret_cast<const uint8_t*>(p.data() + half), p.size() - half);

                send_frame({
                    {"op", "done"},
                    {"request_id", req_id},
                    {"finish_reason", "stop"},
                    {"prompt_tokens", 3},
                    {"completion_tokens", 1}
                });
                continue;
            }

            // Default ok mode with stateful simulated prefix cache
            const std::string prompt = req.value("prompt", "");
            std::vector<int> prompt_ids;
            prompt_ids.reserve(std::max<size_t>(1, prompt.size()));
            for (unsigned char c : prompt) {
                prompt_ids.push_back(static_cast<int>(c));
            }
            if (prompt_ids.empty()) prompt_ids.push_back(1);

            const std::string policy = req.value("prefix_cache_policy", "off");
            const std::string cache_key = req.value("cache_key", "");
            const bool is_guided = !req.value("json_schema", "").empty() || req.value("response_format_json", false);

            size_t common_prefix = 0;
            std::string reason;
            if (policy != "session") {
                reason = "prefix_cache_disabled";
            } else if (cache_key.empty()) {
                reason = "no_session_boundary";
            } else if (is_guided) {
                reason = "guided_generation_cold_prefill";
            } else if (has_cached_prefix && cached_key == cache_key) {
                const size_t n = std::min(cached_tokens.size(), prompt_ids.size());
                while (common_prefix < n && cached_tokens[common_prefix] == prompt_ids[common_prefix]) {
                    ++common_prefix;
                }
                if (common_prefix >= prompt_ids.size()) {
                    common_prefix = prompt_ids.size() - 1;
                }
                if (common_prefix == 0) reason = "no_common_token_prefix";
            } else {
                reason = has_cached_prefix ? "cache_key_mismatch" : "cold_kv_cache";
            }

            const std::vector<int> completion_ids = {999};
            uint64_t kv_bytes = 0;
            if (policy == "session" && !cache_key.empty() && !is_guided) {
                has_cached_prefix = true;
                cached_key = cache_key;
                cached_tokens = prompt_ids;
                cached_tokens.insert(cached_tokens.end(), completion_ids.begin(), completion_ids.end());
                kv_bytes = static_cast<uint64_t>(cached_tokens.size() * 256);
            } else {
                has_cached_prefix = false;
                cached_key.clear();
                cached_tokens.clear();
            }

            send_frame({{"op", "token"}, {"request_id", req_id}, {"text", "hello"}});
            send_frame({
                {"op", "done"},
                {"request_id", req_id},
                {"finish_reason", "stop"},
                {"prompt_tokens", prompt_ids.size()},
                {"completion_tokens", completion_ids.size()},
                {"cached_tokens", common_prefix},
                {"prefix_cache_reused", common_prefix > 0},
                {"full_prefill_reason", common_prefix > 0 ? "" : reason},
                {"prompt_token_ids", prompt_ids},
                {"completion_token_ids", completion_ids},
                {"kv_cache_bytes", kv_bytes}
            });
            continue;
        }

        if (op == "cancel") {
            has_cached_prefix = false;
            cached_key.clear();
            cached_tokens.clear();
            send_frame({{"op", "cancelled"}, {"request_id", req_id}});
            continue;
        }

        send_frame({{"op", "error"}, {"request_id", req_id}, {"message", "unknown op: " + op}});
    }
}
