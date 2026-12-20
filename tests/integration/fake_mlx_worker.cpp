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

#include <nlohmann/json.hpp>

namespace {

constexpr uint32_t kProtocolVersion = 1;
constexpr uint32_t kMaxFrameBytes = 16U * 1024U * 1024U;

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
                {"worker_version", "fake-1.0"}
            });
            continue;
        }

        if (op == "shutdown") {
            send_frame({{"op", "shutdown_ack"}, {"request_id", req_id}});
            return 0;
        }

        if (op == "load_model") {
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
            send_frame({{"op", "ok"}, {"request_id", req_id}});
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
            send_frame({{"op", "prompt"}, {"request_id", req_id}, {"prompt", "hello"}});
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

            // Default ok mode
            send_frame({{"op", "token"}, {"request_id", req_id}, {"text", "hello"}});
            send_frame({
                {"op", "done"},
                {"request_id", req_id},
                {"finish_reason", "stop"},
                {"prompt_tokens", 3},
                {"completion_tokens", 1}
            });
            continue;
        }

        if (op == "cancel") {
            send_frame({{"op", "cancelled"}, {"request_id", req_id}});
            continue;
        }

        send_frame({{"op", "error"}, {"request_id", req_id}, {"message", "unknown op: " + op}});
    }
}
