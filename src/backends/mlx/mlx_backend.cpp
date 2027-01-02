#include "mlx_backend.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "llminfer/context_manager.hpp"
#include "llminfer/hardware.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/media.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/utf8.hpp"
#include "llminfer/version.hpp"

#if defined(__APPLE__)
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace llminfer {

namespace {

#if defined(__APPLE__) && defined(LLMINFER_ENABLE_MLX) && LLMINFER_ENABLE_MLX

using Clock = std::chrono::steady_clock;

constexpr uint32_t kMaxIpcFrameBytes = 32U * 1024U * 1024U; // 32 MiB hard cap (aligned with 20 MiB MediaLimits base64)
constexpr int kStartupTimeoutMs = 15000;
constexpr int kControlTimeoutMs = 30000;
constexpr int kLoadTimeoutMs = 300000;

std::atomic<uint64_t> g_mlx_session_seq{1};

ErrorCode map_worker_error_code(const nlohmann::json& msg) {
    const std::string ec = msg.value("error_code", std::string());
    if (ec == "invalid_schema" || ec == "invalid_argument") {
        return ErrorCode::InvalidArgument;
    }
    if (ec == "context_overflow") {
        return ErrorCode::ContextOverflow;
    }
    if (ec == "unsupported_feature") {
        return ErrorCode::UnsupportedFeature;
    }
    return ErrorCode::InferenceFailed;
}

std::string serialize_cache_key(const CacheCompatibilityKey& key) {
    if (key.boundary_id.empty()) return {};
    return nlohmann::json::array({
        key.model_id,
        key.tokenizer_id,
        key.chat_template,
        key.boundary_id,
        key.context_size,
        key.kv_cache_config,
        key.session_id,
        key.add_bos,
        key.model_epoch
    }).dump();
}

std::string find_worker_binary(const std::string& explicit_path) {
    std::error_code ec;
    auto trusted_worker = [&](const fs::path& path) -> std::string {
        const auto resolved = fs::canonical(path, ec);
        struct stat st{};
        if (ec || stat(resolved.c_str(), &st) || !S_ISREG(st.st_mode) ||
            (st.st_uid != geteuid() && st.st_uid != 0) || (st.st_mode & 0022) ||
            access(resolved.c_str(), X_OK)) return {};
        return resolved.string();
    };
    if (!explicit_path.empty()) return trusted_worker(explicit_path);

    // Only accept binaries located relative to the installed executable (never arbitrary CWD).
    char exe_buf[4096];
    uint32_t sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) {
        fs::path exe_dir = fs::weakly_canonical(fs::path(exe_buf), ec).parent_path();
        if (ec || exe_dir.empty()) return {};
        std::vector<fs::path> candidates = {
            exe_dir / "llminfer-mlx-worker",
            exe_dir.parent_path() / "llminfer-mlx-worker",
            exe_dir.parent_path() / "libexec" / "llminfer-mlx-worker",
            exe_dir.parent_path() / "bin" / "llminfer-mlx-worker",
        };
        for (const auto& cand : candidates) {
            if (auto path = trusted_worker(cand); !path.empty()) return path;
        }
    }
    return {};
}

std::vector<std::string> build_minimal_worker_env() {
    std::vector<std::string> env;
    constexpr const char* kAllowedKeys[] = {
        "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "MLX_CACHE_DIR"
    };
    for (const char* key : kAllowedKeys) {
        if (const char* val = std::getenv(key); val != nullptr) {
            env.push_back(std::string(key) + "=" + val);
        }
    }
    if (env.empty()) {
        env.emplace_back("PATH=/usr/bin:/bin");
    }
    return env;
}

void set_nonblocking_and_nosigpipe(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
    fcntl(fd, F_SETFD, FD_CLOEXEC);
#if defined(F_SETNOSIGPIPE)
    fcntl(fd, F_SETNOSIGPIPE, 1);
#endif
}

class PipeIpcClient {
public:
    explicit PipeIpcClient(std::string worker_path) : worker_path_(std::move(worker_path)) {}
    ~PipeIpcClient() { stop(); }

    bool is_alive() const noexcept { return pid_.load(std::memory_order_acquire) > 0 && tx_fd_ >= 0 && rx_fd_ >= 0; }
    uint64_t epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }
    const std::string& worker_path() const noexcept { return worker_path_; }
    const std::string& worker_version() const noexcept { return worker_version_; }
    bool supports_prefix_cache() const noexcept { return worker_supports_prefix_cache_; }
    bool supports_guided_generation() const noexcept { return worker_supports_guided_generation_; }

    Result<void> start() {
        std::lock_guard<std::mutex> lock(io_mu_);
        if (is_alive()) return Result<void>::success();

        std::string bin = find_worker_binary(worker_path_);
        if (bin.empty()) {
            return Error::make(
                ErrorCode::BackendInitFailed,
                "Native MLX worker binary 'llminfer-mlx-worker' missing or unsafe (check ownership and permissions)",
                "Build the MLX worker (cd workers/mlx && swift build -c release) or pass --mlx-worker / LLMINFER_MLX_WORKER");
        }
        worker_path_ = bin;

        int parent_to_child[2] = {-1, -1};
        int child_to_parent[2] = {-1, -1};
        if (pipe(parent_to_child) != 0 || pipe(child_to_parent) != 0) {
            if (parent_to_child[0] >= 0) close(parent_to_child[0]);
            if (parent_to_child[1] >= 0) close(parent_to_child[1]);
            if (child_to_parent[0] >= 0) close(child_to_parent[0]);
            if (child_to_parent[1] >= 0) close(child_to_parent[1]);
            return Error::make(ErrorCode::IpcError, "Failed to create private IPC pipes for MLX worker");
        }

        // Prevent fd leaks, avoid SIGPIPE, and use non-blocking deadline-aware I/O
        set_nonblocking_and_nosigpipe(parent_to_child[1]);
        set_nonblocking_and_nosigpipe(child_to_parent[0]);

        std::vector<std::string> child_env_storage = build_minimal_worker_env();
        std::vector<char*> child_envp;
        child_envp.reserve(child_env_storage.size() + 1);
        for (auto& kv : child_env_storage) {
            child_envp.push_back(kv.data());
        }
        child_envp.push_back(nullptr);

        // Only the two IPC pipes and diagnostic stderr may cross exec, even
        // when the embedding application has other non-CLOEXEC descriptors.
        pid_t pid = -1;
        posix_spawnattr_t attr{};
        posix_spawn_file_actions_t actions{};
        int rc = posix_spawnattr_init(&attr);
        if (!rc) {
            rc = posix_spawn_file_actions_init(&actions);
            if (!rc) {
                rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
                if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, parent_to_child[0], STDIN_FILENO);
                if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, child_to_parent[1], STDOUT_FILENO);
                if (!rc && parent_to_child[0] > STDERR_FILENO && fcntl(STDERR_FILENO, F_GETFD) >= 0) {
                    rc = posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO);
                }
                char ipc_arg[] = "--ipc-stdio";
                char* argv[] = {bin.data(), ipc_arg, nullptr};
                if (!rc) rc = posix_spawn(&pid, bin.c_str(), &actions, &attr, argv, child_envp.data());
                posix_spawn_file_actions_destroy(&actions);
            }
            posix_spawnattr_destroy(&attr);
        }
        if (rc) {
            close(parent_to_child[0]); close(parent_to_child[1]);
            close(child_to_parent[0]); close(child_to_parent[1]);
            return Error::make(ErrorCode::BackendInitFailed, "Failed to spawn MLX worker", std::strerror(rc));
        }

        // Parent process
        close(parent_to_child[0]);
        close(child_to_parent[1]);
        rx_state_.reset();
        pid_.store(pid, std::memory_order_release);
        tx_fd_ = parent_to_child[1];
        rx_fd_ = child_to_parent[0];
        epoch_.fetch_add(1, std::memory_order_acq_rel);

        // Perform hello handshake with startup timeout
        const uint64_t hello_id = next_req_id();
        nlohmann::json hello = {
            {"op", "hello"},
            {"request_id", hello_id},
            {"protocol_version", kMlxIpcProtocolVersion}
        };
        auto send_r = send_frame_locked(hello, kStartupTimeoutMs);
        if (!send_r.ok()) {
            stop_locked();
            return send_r.error();
        }
        auto recv_r = recv_frame_locked(kStartupTimeoutMs);
        if (!recv_r.ok()) {
            stop_locked();
            return Error::make(ErrorCode::BackendInitFailed,
                               "MLX worker failed startup handshake", recv_r.error().format());
        }
        const auto& ack = recv_r.value();
        if (!ack.contains("request_id") || !ack["request_id"].is_number_unsigned() ||
            ack["request_id"].get<uint64_t>() != hello_id ||
            ack.value("op", "") != "hello_ack" ||
            ack.value("protocol_version", 0) != kMlxIpcProtocolVersion) {
            stop_locked();
            return Error::make(ErrorCode::IpcError,
                               "MLX worker protocol version mismatch or invalid hello_ack");
        }
        worker_version_ = ack.value("worker_version", "unknown");
        worker_supports_prefix_cache_ = false;
        worker_supports_guided_generation_ = false;
        if (ack.contains("capabilities") && ack["capabilities"].is_object()) {
            const auto& caps = ack["capabilities"];
            worker_supports_prefix_cache_ = caps.value("prefix_cache", false);
            worker_supports_guided_generation_ = caps.value("guided_generation", false);
        }
        return Result<void>::success();
    }

    void stop() {
        std::lock_guard<std::mutex> lock(io_mu_);
        stop_locked();
    }

    Result<nlohmann::json> call(const nlohmann::json& req, int timeout_ms = kControlTimeoutMs) {
        std::lock_guard<std::mutex> lock(io_mu_);
        if (!is_alive()) {
            return Error::make(ErrorCode::WorkerCrashed, "MLX worker is not running");
        }
        const uint64_t req_id = req.value("request_id", 0ULL);
        auto sr = send_frame_locked(req, std::min(timeout_ms, kControlTimeoutMs));
        if (!sr.ok()) {
            stop_locked();
            return sr.error();
        }
        auto rr = recv_frame_locked(timeout_ms);
        if (!rr.ok()) {
            // Always tear down on timeout, crash, or protocol error so an ambiguously
            // synchronized connection is never reused.
            stop_locked();
            return rr.error();
        }
        const auto& resp = rr.value();
        if (req_id != 0 &&
            (!resp.contains("request_id") || !resp["request_id"].is_number_unsigned() ||
             resp["request_id"].get<uint64_t>() != req_id)) {
            stop_locked();
            return Error::make(ErrorCode::IpcError, "MLX IPC response request_id correlation missing or mismatched");
        }
        if (resp.value("op", "") == "error") {
            return Error::make(
                map_worker_error_code(resp),
                resp.value("message", "MLX worker error"),
                resp.value("detail", ""));
        }
        return resp;
    }

    // Streaming RPC supporting cooperative cancel frame dispatch, request correlation, and unified deadline
    Result<nlohmann::json> call_streaming(
        const nlohmann::json& req,
        const CancelToken& cancel,
        std::optional<Clock::time_point> deadline,
        const std::function<bool(const nlohmann::json&)>& on_chunk) {
        std::lock_guard<std::mutex> lock(io_mu_);
        if (!is_alive()) {
            return Error::make(ErrorCode::WorkerCrashed, "MLX worker is not running");
        }
        const uint64_t req_id = req.value("request_id", 0ULL);
        int send_timeout_ms = kControlTimeoutMs;
        if (deadline.has_value()) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - Clock::now()).count();
            if (rem <= 0) {
                return Error::make(ErrorCode::InferenceTimeout, "MLX inference deadline exceeded before dispatch");
            }
            send_timeout_ms = static_cast<int>(std::min<int64_t>(send_timeout_ms, rem));
        }
        auto sr = send_frame_locked(req, send_timeout_ms);
        if (!sr.ok()) {
            stop_locked();
            return sr.error();
        }

        bool cancel_sent = false;
        bool timed_out = false;
        Clock::time_point cancel_grace_deadline{};

        auto dispatch_cancel = [&]() {
            if (!cancel_sent) {
                nlohmann::json cancel_msg = {{"op", "cancel"}, {"request_id", req_id}};
                auto cr = send_frame_locked(cancel_msg, 500);
                if (!cr.ok()) {
                    // Best-effort cancel write failed; force clean termination on next check.
                    cancel_grace_deadline = Clock::now();
                } else {
                    cancel_grace_deadline = Clock::now() + std::chrono::milliseconds(3000);
                }
                cancel_sent = true;
            }
        };

        while (true) {
            const auto now = Clock::now();
            if (deadline.has_value() && now >= *deadline) {
                timed_out = true;
                dispatch_cancel();
            }
            if (cancel.is_cancelled()) {
                dispatch_cancel();
            }
            if (cancel_sent && now >= cancel_grace_deadline) {
                // Worker failed to acknowledge cancellation within grace period — force clean restart
                stop_locked();
                return timed_out
                           ? Error::make(ErrorCode::InferenceTimeout, "MLX inference deadline exceeded (worker unresponsive to cancel)")
                           : Error::make(ErrorCode::Cancelled, "MLX generation cancelled (worker terminated after grace timeout)");
            }

            int slice_ms = 100;
            if (deadline.has_value() && !timed_out) {
                auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now).count();
                if (rem <= 0) rem = 1;
                slice_ms = static_cast<int>(std::min<int64_t>(slice_ms, rem));
            }

            auto rr = recv_frame_locked(slice_ms);
            if (!rr.ok()) {
                if (rr.error().code == ErrorCode::Timeout) {
                    continue;
                }
                stop_locked();
                return rr.error();
            }
            const auto& msg = rr.value();
            if (req_id != 0 &&
                (!msg.contains("request_id") || !msg["request_id"].is_number_unsigned() ||
                 msg["request_id"].get<uint64_t>() != req_id)) {
                stop_locked();
                return Error::make(ErrorCode::IpcError, "MLX IPC streaming frame request_id correlation missing or mismatched");
            }
            const std::string op = msg.value("op", "");
            if (op == "token" || op == "delta") {
                if (!cancel_sent && on_chunk && !on_chunk(msg)) {
                    dispatch_cancel();
                }
                continue;
            }
            if (op == "cancelled") {
                if (timed_out) {
                    return Error::make(ErrorCode::InferenceTimeout, "MLX generation aborted due to unified request deadline");
                }
                return msg;
            }
            if (op == "done") {
                if (timed_out) {
                    return Error::make(ErrorCode::InferenceTimeout, "MLX generation exceeded unified request deadline");
                }
                return msg;
            }
            if (op == "error") {
                return Error::make(
                    map_worker_error_code(msg),
                    msg.value("message", "MLX generation error"),
                    msg.value("detail", ""));
            }
        }
    }

    uint64_t next_req_id() noexcept {
        return req_seq_.fetch_add(1, std::memory_order_relaxed);
    }

private:
    struct RxState {
        uint8_t header[4]{};
        size_t header_got = 0;
        uint32_t payload_len = 0;
        std::string payload;
        size_t payload_got = 0;

        void reset() {
            header_got = 0;
            payload_len = 0;
            payload.clear();
            payload_got = 0;
        }
    };

    Result<void> write_all(int fd, const uint8_t* data, size_t len, Clock::time_point deadline) {
        size_t sent = 0;
        while (sent < len) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) {
                return Error::make(ErrorCode::Timeout, "Timed out writing IPC frame to MLX worker");
            }
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr = poll(&pfd, 1, static_cast<int>(rem));
            if (pr < 0) {
                if (errno == EINTR) continue;
                return Error::make(ErrorCode::IpcError, "poll() error writing MLX worker pipe");
            }
            if (pr == 0) {
                return Error::make(ErrorCode::Timeout, "Timed out writing IPC frame to MLX worker");
            }
            ssize_t n = write(fd, data + sent, len - sent);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return Error::make(ErrorCode::WorkerCrashed, "Broken pipe writing to MLX worker");
            }
            if (n == 0) return Error::make(ErrorCode::WorkerCrashed, "EOF writing to MLX worker");
            sent += static_cast<size_t>(n);
        }
        return Result<void>::success();
    }

    Result<void> read_some_until(int fd, uint8_t* buf, size_t len, size_t& got, Clock::time_point deadline) {
        while (got < len) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) {
                return Error::make(ErrorCode::Timeout, "Timed out waiting for MLX worker IPC frame");
            }
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, static_cast<int>(rem));
            if (pr < 0) {
                if (errno == EINTR) continue;
                return Error::make(ErrorCode::IpcError, "poll() error reading MLX worker pipe");
            }
            if (pr == 0) {
                return Error::make(ErrorCode::Timeout, "Timed out waiting for MLX worker response");
            }
            ssize_t n = read(fd, buf + got, len - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return Error::make(ErrorCode::WorkerCrashed, "read() error on MLX worker pipe");
            }
            if (n == 0) {
                return Error::make(ErrorCode::WorkerCrashed, "MLX worker closed IPC pipe unexpectedly (possible crash)");
            }
            got += static_cast<size_t>(n);
        }
        return Result<void>::success();
    }

    Result<void> send_frame_locked(const nlohmann::json& j, int timeout_ms = kControlTimeoutMs) {
        const std::string payload = j.dump();
        if (payload.size() > kMaxIpcFrameBytes) {
            return Error::make(ErrorCode::PayloadTooLarge, "IPC message exceeds 32 MiB limit");
        }
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(timeout_ms, 1));
        uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
        auto r1 = write_all(tx_fd_, reinterpret_cast<const uint8_t*>(&net_len), 4, deadline);
        if (!r1.ok()) return r1;
        return write_all(tx_fd_, reinterpret_cast<const uint8_t*>(payload.data()), payload.size(), deadline);
    }

    Result<nlohmann::json> recv_frame_locked(int timeout_ms) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(timeout_ms, 1));
        if (rx_state_.header_got < 4) {
            auto r1 = read_some_until(rx_fd_, rx_state_.header, 4, rx_state_.header_got, deadline);
            if (!r1.ok()) return r1.error();
            uint32_t net_len = 0;
            std::memcpy(&net_len, rx_state_.header, 4);
            const uint32_t len = ntohl(net_len);
            if (len == 0 || len > kMaxIpcFrameBytes) {
                rx_state_.reset();
                return Error::make(ErrorCode::IpcError,
                                   "Invalid MLX IPC frame length: " + std::to_string(len));
            }
            rx_state_.payload_len = len;
            rx_state_.payload.assign(len, '\0');
            rx_state_.payload_got = 0;
        }
        auto r2 = read_some_until(
            rx_fd_,
            reinterpret_cast<uint8_t*>(rx_state_.payload.data()),
            rx_state_.payload_len,
            rx_state_.payload_got,
            deadline);
        if (!r2.ok()) return r2.error();

        std::string completed = std::move(rx_state_.payload);
        rx_state_.reset();
        try {
            return nlohmann::json::parse(completed);
        } catch (const std::exception& e) {
            return Error::make(ErrorCode::IpcError, "Malformed JSON frame from MLX worker", e.what());
        }
    }

    void stop_locked() {
        const pid_t cur_pid = pid_.load(std::memory_order_acquire);
        if (tx_fd_ >= 0 && cur_pid > 0) {
            nlohmann::json bye = {{"op", "shutdown"}, {"request_id", next_req_id()}};
            (void)send_frame_locked(bye, 200);
        }
        if (tx_fd_ >= 0) { close(tx_fd_); tx_fd_ = -1; }
        if (rx_fd_ >= 0) { close(rx_fd_); rx_fd_ = -1; }
        rx_state_.reset();
        if (cur_pid > 0) {
            int status = 0;
            bool exited = false;
            for (int i = 0; i < 20; ++i) {
                pid_t r = waitpid(cur_pid, &status, WNOHANG);
                if (r == cur_pid || r < 0) { exited = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!exited) {
                kill(cur_pid, SIGTERM);
                for (int i = 0; i < 20; ++i) {
                    pid_t r = waitpid(cur_pid, &status, WNOHANG);
                    if (r == cur_pid || r < 0) { exited = true; break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            if (!exited) {
                kill(cur_pid, SIGKILL);
                waitpid(cur_pid, &status, 0);
            }
            pid_.store(-1, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
        }
        worker_supports_prefix_cache_ = false;
        worker_supports_guided_generation_ = false;
    }

    std::string worker_path_;
    std::string worker_version_;
    bool worker_supports_prefix_cache_ = false;
    bool worker_supports_guided_generation_ = false;
    std::atomic<pid_t> pid_{-1};
    std::atomic<uint64_t> epoch_{0};
    int tx_fd_ = -1;
    int rx_fd_ = -1;
    RxState rx_state_;
    std::mutex io_mu_;
    std::atomic<uint64_t> req_seq_{1};
};

class MlxSession final : public InferenceSession {
public:
    MlxSession(PipeIpcClient* client, uint64_t expected_epoch, ModelMetadata meta, ModelLoadOptions opts)
        : client_(client),
          expected_epoch_(expected_epoch),
          meta_(std::move(meta)),
          opts_(std::move(opts)),
          session_id_("mlx-sess-" + std::to_string(g_mlx_session_seq.fetch_add(1, std::memory_order_relaxed))) {
        ctx_capacity_ = (opts_.context_size > 0)
                            ? opts_.context_size
                            : (meta_.context_length > 0 ? std::min<uint32_t>(meta_.context_length, 32768) : 8192);
    }

    bool is_healthy() const override {
        return client_ != nullptr && client_->is_alive() && client_->epoch() == expected_epoch_;
    }

    Result<std::vector<int32_t>> tokenize(
        const std::string& text, bool add_special, bool /*parse_special*/) override {
        auto r = client_->call({
            {"op", "tokenize"},
            {"request_id", client_->next_req_id()},
            {"text", text},
            {"add_special", add_special}
        });
        if (!r.ok()) return r.error();
        std::vector<int32_t> toks;
        if (r.value().contains("tokens") && r.value()["tokens"].is_array()) {
            toks = r.value()["tokens"].get<std::vector<int32_t>>();
        }
        return toks;
    }

    Result<std::string> detokenize(const std::vector<int32_t>& tokens, bool remove_special) override {
        auto r = client_->call({
            {"op", "detokenize"},
            {"request_id", client_->next_req_id()},
            {"tokens", tokens},
            {"remove_special", remove_special}
        });
        if (!r.ok()) return r.error();
        return r.value().value("text", "");
    }

    Result<std::string> apply_chat_template(
        const std::vector<Message>& messages,
        bool add_generation_prompt,
        const std::string& override_template) override {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& m : messages) {
            nlohmann::json jm = {
                {"role", m.role == Role::Developer ? "system" : role_name(m.role)},
                {"content", m.content}
            };
            if (!m.name.empty()) jm["name"] = m.name;
            if (!m.tool_call_id.empty()) jm["tool_call_id"] = m.tool_call_id;
            if (!m.tool_calls.empty()) {
                nlohmann::json tcs = nlohmann::json::array();
                for (const auto& tc : m.tool_calls) {
                    nlohmann::json args_val = tc.arguments_json;
                    if (!tc.arguments_json.empty()) {
                        try {
                            args_val = nlohmann::json::parse(tc.arguments_json);
                        } catch (...) {
                            args_val = tc.arguments_json;
                        }
                    }
                    tcs.push_back({
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", {
                            {"name", tc.name},
                            {"arguments", std::move(args_val)}
                        }}
                    });
                }
                jm["tool_calls"] = std::move(tcs);
            }
            arr.push_back(std::move(jm));
        }
        auto r = client_->call({
            {"op", "apply_chat_template"},
            {"request_id", client_->next_req_id()},
            {"messages", arr},
            {"add_generation_prompt", add_generation_prompt},
            {"override_template", override_template}
        });
        if (!r.ok()) return r.error();
        return r.value().value("prompt", "");
    }

    Result<GenerationResult> generate_prompt(
        const std::string& formatted_prompt,
        const SamplingParams& sampling,
        const CancelToken& cancel,
        const StreamCallback& on_event,
        const SessionGenerateOptions& gen_opts) override {

        if (!is_healthy()) {
            return Error::make(ErrorCode::WorkerCrashed,
                               "MLX session invalidated because worker restarted or exited; reload model");
        }
        if (cancel.is_cancelled()) {
            const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
            return Error::make(code, "MLX generation cancelled before dispatch");
        }
        if (gen_opts.deadline.has_value() && Clock::now() >= *gen_opts.deadline) {
            return Error::make(ErrorCode::InferenceTimeout, "MLX inference deadline expired before dispatch");
        }
        if (!sampling.gbnf_grammar.empty()) {
            return Error::make(
                ErrorCode::InvalidArgument,
                "Raw GBNF grammar is not supported on MLX; use json_schema or response_format_json",
                {},
                "gbnf_grammar");
        }

        const std::string effective_tmpl =
            gen_opts.template_id.empty() ? meta_.chat_template : gen_opts.template_id;
        const std::string kv_cfg = opts_.kv_cache_type_k + "/" + opts_.kv_cache_type_v;
        CacheCompatibilityKey cur_key{
            meta_.id,
            std::to_string(meta_.vocab_size),
            effective_tmpl,
            gen_opts.boundary_id,
            ctx_capacity_,
            kv_cfg,
            session_id_,
            gen_opts.add_bos,
            expected_epoch_
        };
        const bool is_guided = !sampling.json_schema.empty() || sampling.response_format_json;
        const std::string cache_key =
            (gen_opts.prefix_cache_policy == PrefixCachePolicy::SessionScoped && !is_guided)
                ? serialize_cache_key(cur_key)
                : std::string();

        const auto t_start = Clock::now();
        nlohmann::json req = {
            {"op", "generate"},
            {"request_id", client_->next_req_id()},
            {"prompt", formatted_prompt},
            {"max_tokens", sampling.max_tokens},
            {"temperature", sampling.temperature},
            {"top_p", sampling.top_p},
            {"top_k", sampling.top_k},
            {"min_p", sampling.min_p},
            {"repeat_penalty", sampling.repeat_penalty},
            {"repeat_last_n", sampling.repeat_last_n},
            {"frequency_penalty", sampling.frequency_penalty},
            {"presence_penalty", sampling.presence_penalty},
            {"stop_sequences", sampling.stop_sequences},
            {"context_limit", ctx_capacity_},
            {"add_bos", gen_opts.add_bos},
            {"prefix_cache_policy", prefix_cache_policy_name(gen_opts.prefix_cache_policy)},
            {"cache_key", cache_key},
            {"boundary_id", gen_opts.boundary_id},
            {"response_format_json", sampling.response_format_json}
        };
        if (sampling.seed.has_value()) req["seed"] = *sampling.seed;
        if (!gen_opts.images.empty()) {
            nlohmann::json imgs = nlohmann::json::array();
            for (const auto& img : gen_opts.images) {
                if (img && !img->bytes.empty()) {
                    imgs.push_back(encode_base64(img->bytes.data(), img->bytes.size()));
                }
            }
            req["images"] = std::move(imgs);
        }
        if (!sampling.json_schema.empty()) req["json_schema"] = sampling.json_schema;

        auto invalidate_after_failure = [&]() {
            last_cache_key_ = {};
            has_last_cache_key_ = false;
            kv_cache_bytes_ = 0;
            context_used_ = 0;
            if (is_healthy() && client_->supports_prefix_cache()) {
                (void)client_->call({
                    {"op", "reset_context"},
                    {"request_id", client_->next_req_id()}
                });
            }
        };

        std::string full_text;
        double ttft_ms = 0.0;
        bool got_first = false;

        auto r = client_->call_streaming(req, cancel, gen_opts.deadline, [&](const nlohmann::json& chunk) -> bool {
            const std::string delta = chunk.value("text", "");
            if (!got_first) {
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                got_first = true;
            }
            full_text += delta;
            if (on_event && !delta.empty()) {
                GenerationEvent ev;
                ev.type = GenerationEventType::TextDelta;
                ev.text = delta;
                return on_event(ev);
            }
            return true;
        });
        if (!r.ok()) {
            invalidate_after_failure();
            return r.error();
        }

        const auto& done = r.value();
        if (done.value("op", "") == "cancelled") {
            invalidate_after_failure();
            const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
            return Error::make(code, "MLX generation cancelled");
        }

        const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        GenerationResult out;
        out.model = meta_.alias.empty() ? meta_.id : meta_.alias;
        out.backend_name = "mlx";
        out.text = std::move(full_text);

        const std::string fr = done.value("finish_reason", "stop");
        if (fr == "length") out.finish_reason = FinishReason::Length;
        else if (fr == "cancelled") out.finish_reason = FinishReason::Cancelled;
        else out.finish_reason = FinishReason::Stop;
        out.stop_sequence_matched = done.value("stop_sequence", "");

        out.usage.prompt_tokens = done.value("prompt_tokens", 0U);
        out.usage.completion_tokens = done.value("completion_tokens", 0U);
        out.usage.total_tokens = out.usage.prompt_tokens + out.usage.completion_tokens;
        out.usage.cached_tokens = done.value("cached_tokens", 0U);
        context_used_ = out.usage.total_tokens;
        kv_cache_bytes_ = done.value("kv_cache_bytes", 0ULL);

        if (done.contains("prompt_token_ids") && done["prompt_token_ids"].is_array()) {
            out.prompt_token_ids = done["prompt_token_ids"].get<std::vector<int32_t>>();
        }
        if (done.contains("completion_token_ids") && done["completion_token_ids"].is_array()) {
            out.completion_token_ids = done["completion_token_ids"].get<std::vector<int32_t>>();
        }

        out.metrics.ttft_ms = got_first ? ttft_ms : total_ms;
        out.metrics.prompt_eval_ms = done.value("prompt_eval_ms", 0.0);
        out.metrics.generation_ms = done.value("generation_ms", 0.0);
        out.metrics.total_ms = total_ms;
        out.metrics.prefix_cache_reused = done.value("prefix_cache_reused", false);
        out.metrics.full_prefill_reason = done.value("full_prefill_reason", std::string());

        if (out.metrics.prefix_cache_reused) {
            out.metrics.full_prefill_reason.clear();
        } else {
            if (gen_opts.prefix_cache_policy == PrefixCachePolicy::Off) {
                out.metrics.full_prefill_reason = "prefix_cache_disabled";
            } else if (is_guided) {
                out.metrics.full_prefill_reason = "guided_generation_cold_prefill";
            } else if (gen_opts.boundary_id.empty()) {
                out.metrics.full_prefill_reason = "no_session_boundary";
            } else if (has_last_cache_key_ && last_cache_key_.boundary_id != cur_key.boundary_id) {
                out.metrics.full_prefill_reason = "security_boundary_changed";
            } else if (out.metrics.full_prefill_reason.empty()) {
                out.metrics.full_prefill_reason = has_last_cache_key_
                    ? ((last_cache_key_ == cur_key) ? "no_common_token_prefix" : "cache_key_mismatch")
                    : "cold_kv_cache";
            }
        }

        if (gen_opts.prefix_cache_policy == PrefixCachePolicy::SessionScoped &&
            !gen_opts.boundary_id.empty() && !is_guided) {
            last_cache_key_ = std::move(cur_key);
            has_last_cache_key_ = true;
        } else {
            last_cache_key_ = {};
            has_last_cache_key_ = false;
        }

        out.metrics.prompt_tok_per_sec = done.value("prompt_tok_per_sec", 0.0);
        out.metrics.gen_tok_per_sec = done.value("gen_tok_per_sec", 0.0);
        out.metrics.rss_bytes = current_process_rss_bytes();
        out.metrics.vram_bytes = done.value("active_memory_bytes", 0ULL);
        return out;
    }

    Result<EmbeddingResult> embed(
        const std::vector<std::string>&,
        const CancelToken&,
        std::optional<std::chrono::steady_clock::time_point>) override {
        return Error::make(ErrorCode::UnsupportedFeature,
                           "Embeddings are not supported by the native MLX LLM backend");
    }

    Result<void> reset_context() override {
        context_used_ = 0;
        kv_cache_bytes_ = 0;
        last_cache_key_ = {};
        has_last_cache_key_ = false;
        if (is_healthy() && client_->supports_prefix_cache()) {
            auto r = client_->call({
                {"op", "reset_context"},
                {"request_id", client_->next_req_id()}
            });
            if (!r.ok()) return r.error();
        }
        return Result<void>::success();
    }

    uint32_t context_capacity() const override { return ctx_capacity_; }
    uint32_t context_used() const override { return context_used_; }

    SessionMemoryStats memory_stats() const override {
        SessionMemoryStats s;
        s.model_bytes = meta_.file_size_bytes;
        s.kv_cache_bytes = kv_cache_bytes_;
        s.total_rss_bytes = current_process_rss_bytes();
        s.context_used_tokens = context_used_;
        s.context_capacity_tokens = ctx_capacity_;
        return s;
    }

private:
    PipeIpcClient* client_;
    uint64_t expected_epoch_ = 0;
    ModelMetadata meta_;
    ModelLoadOptions opts_;
    std::string session_id_;
    uint32_t ctx_capacity_ = 8192;
    uint32_t context_used_ = 0;
    uint64_t kv_cache_bytes_ = 0;
    CacheCompatibilityKey last_cache_key_;
    bool has_last_cache_key_ = false;
};

class MlxBackend final : public InferenceBackend {
public:
    explicit MlxBackend(std::string worker_path)
        : explicit_worker_path_(std::move(worker_path)),
          client_(std::make_unique<PipeIpcClient>(explicit_worker_path_)) {}

    ~MlxBackend() override { shutdown(); }

    BackendType type() const noexcept override { return BackendType::MLX; }
    std::string name() const override { return "mlx"; }

    Result<void> initialize() override {
        return client_->start();
    }

    void shutdown() override {
        if (client_) {
            if (model_loaded_ && client_->is_alive()) {
                unload_model();
            }
            client_->stop();
        }
        model_loaded_ = false;
        loaded_meta_.reset();
    }

    std::vector<DeviceInfo> discover_devices() const override {
        std::vector<DeviceInfo> devs;
        DeviceInfo d;
        d.id = "mlx-metal-0";
        d.name = "Apple Silicon Metal (MLX)";
        d.vendor = "Apple";
        d.backend = "MLX";
        d.type = "gpu";
        d.unified_memory = true;
        devs.push_back(std::move(d));
        return devs;
    }

    BackendCapabilities capabilities() const override {
        BackendCapabilities c;
        c.backend_name = "mlx (mlx-swift-lm worker)";
        c.backend_version = client_->is_alive() ? client_->worker_version() : "lazy-unstarted";
        c.available = !find_worker_binary(explicit_worker_path_).empty();
        c.supports_streaming = true;
        c.supports_gpu_offload = true;
        c.supports_multi_gpu = false;
        c.supports_mmap = true;
        c.supports_mlock = false;
        c.supports_flash_attention = true;
        c.supports_kv_quantization = false;
        c.supports_context_shift = false;
        c.supports_prefix_cache = true;
        c.supports_structured_output = true;
        c.supports_native_json_schema = true;
        c.supports_grammar = false;
        c.supports_tool_calling = true;
        c.supports_embeddings = false;
        c.supports_cancellation = true;
        c.max_parallel_sessions = 1;
        c.supports_simultaneous_generation = false;
        c.supports_multiple_contexts = false;
        c.supports_continuous_batching = false;
        c.continuous_batching_capacity = 1;
        c.requires_serialized_execution = true;
        if (c.available) {
            c.supported_devices.push_back("mlx-metal-0 (Apple Silicon Unified Memory)");
        }
        return c;
    }

    Result<ModelMetadata> inspect_model(const std::string& path) const override {
        return inspect_mlx_directory(path);
    }

    Result<MemoryEstimate> estimate_memory(
        const ModelMetadata& meta,
        const ModelLoadOptions& opts,
        uint32_t parallel_sessions) const override {
        return estimate_model_memory(meta, opts, parallel_sessions);
    }

    Result<ModelMetadata> load_model(
        const std::string& path,
        const ModelLoadOptions& /*opts*/) override {
        auto meta_res = inspect_mlx_directory(path);
        if (!meta_res.ok()) return meta_res.error();

        if (!client_->is_alive()) {
            auto r = client_->start();
            if (!r.ok()) return r.error();
        }

        const auto t0 = Clock::now();
        auto r = client_->call({
            {"op", "load_model"},
            {"request_id", client_->next_req_id()},
            {"path", meta_res.value().path}
        }, kLoadTimeoutMs);
        last_load_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!r.ok()) return r.error();

        model_loaded_ = true;
        loaded_meta_ = meta_res.value();
        return *loaded_meta_;
    }

    Result<void> unload_model() override {
        if (model_loaded_ && client_ && client_->is_alive()) {
            client_->call({
                {"op", "unload_model"},
                {"request_id", client_->next_req_id()}
            });
        }
        model_loaded_ = false;
        loaded_meta_.reset();
        return Result<void>::success();
    }

    bool is_model_loaded() const override { return model_loaded_ && client_ && client_->is_alive(); }
    const ModelMetadata* loaded_model_metadata() const override {
        return loaded_meta_.has_value() ? &(*loaded_meta_) : nullptr;
    }
    double last_model_load_ms() const override { return last_load_ms_; }

    Result<std::unique_ptr<InferenceSession>> create_session(const ModelLoadOptions& opts) override {
        if (!is_model_loaded() || !loaded_meta_) {
            return Error::make(ErrorCode::SessionCreateFailed, "No MLX model is currently loaded");
        }
        return std::unique_ptr<InferenceSession>(
            new MlxSession(client_.get(), client_->epoch(), *loaded_meta_, opts));
    }

private:
    std::string explicit_worker_path_;
    std::unique_ptr<PipeIpcClient> client_;
    bool model_loaded_ = false;
    std::optional<ModelMetadata> loaded_meta_;
    double last_load_ms_ = 0.0;
};

#else

class UnavailableMlxBackend final : public InferenceBackend {
public:
    BackendType type() const noexcept override { return BackendType::MLX; }
    std::string name() const override { return "mlx"; }
    Result<void> initialize() override {
        return Error::make(ErrorCode::UnsupportedBackend,
                           "MLX backend is only available on Apple Silicon macOS builds with LLMINFER_ENABLE_MLX=ON");
    }
    void shutdown() override {}
    std::vector<DeviceInfo> discover_devices() const override { return {}; }
    BackendCapabilities capabilities() const override {
        BackendCapabilities c;
        c.backend_name = "mlx (unavailable on this build/platform)";
        c.available = false;
        return c;
    }
    Result<ModelMetadata> inspect_model(const std::string& path) const override {
        return inspect_mlx_directory(path);
    }
    Result<MemoryEstimate> estimate_memory(
        const ModelMetadata& meta, const ModelLoadOptions& opts, uint32_t parallel_sessions) const override {
        return estimate_model_memory(meta, opts, parallel_sessions);
    }
    Result<ModelMetadata> load_model(const std::string&, const ModelLoadOptions&) override {
        return Error::make(ErrorCode::UnsupportedBackend, "MLX backend is unavailable in this build");
    }
    Result<void> unload_model() override { return Result<void>::success(); }
    bool is_model_loaded() const override { return false; }
    const ModelMetadata* loaded_model_metadata() const override { return nullptr; }
    double last_model_load_ms() const override { return 0.0; }
    Result<std::unique_ptr<InferenceSession>> create_session(const ModelLoadOptions&) override {
        return Error::make(ErrorCode::UnsupportedBackend, "MLX backend is unavailable in this build");
    }
};

#endif

} // namespace

std::unique_ptr<InferenceBackend> create_mlx_backend(const std::string& explicit_worker_path) {
#if defined(__APPLE__) && defined(LLMINFER_ENABLE_MLX) && LLMINFER_ENABLE_MLX
    return std::make_unique<MlxBackend>(explicit_worker_path);
#else
    (void)explicit_worker_path;
    return std::make_unique<UnavailableMlxBackend>();
#endif
}

} // namespace llminfer
