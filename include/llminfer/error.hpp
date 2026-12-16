#pragma once

#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace llminfer {

enum class ErrorCode {
    Ok = 0,
    InvalidArgument,
    InvalidConfig,
    NotFound,
    ModelNotFound,
    ModelInvalid,
    ShardMissing,
    ShardCorrupted,
    UnsupportedBackend,
    UnsupportedFeature,
    UnsupportedModelArch,
    BackendInitFailed,
    ModelLoadFailed,
    SessionCreateFailed,
    ContextOverflow,
    OutOfMemory,
    InferenceFailed,
    Cancelled,
    ClientDisconnected,
    Timeout,
    QueueTimeout,
    InferenceTimeout,
    QueueFull,
    ServerShuttingDown,
    RateLimited,
    Unauthorized,
    Forbidden,
    PayloadTooLarge,
    SecurityPolicyViolation,
    IpcError,
    WorkerCrashed,
    InternalError,
};

struct Error {
    ErrorCode code = ErrorCode::InternalError;
    std::string message;
    std::string detail;
    std::string param;

    static Error make(ErrorCode c, std::string msg, std::string det = {}, std::string p = {}) {
        return Error{c, std::move(msg), std::move(det), std::move(p)};
    }

    int http_status() const noexcept {
        switch (code) {
            case ErrorCode::Ok: return 200;
            case ErrorCode::InvalidArgument:
            case ErrorCode::InvalidConfig:
            case ErrorCode::ModelInvalid:
            case ErrorCode::ContextOverflow:
            case ErrorCode::UnsupportedFeature:
            case ErrorCode::UnsupportedBackend:
            case ErrorCode::UnsupportedModelArch:
                return 400;
            case ErrorCode::Unauthorized:
                return 401;
            case ErrorCode::Forbidden:
            case ErrorCode::SecurityPolicyViolation:
                return 403;
            case ErrorCode::NotFound:
            case ErrorCode::ModelNotFound:
                return 404;
            case ErrorCode::Timeout:
            case ErrorCode::QueueTimeout:
            case ErrorCode::InferenceTimeout:
                return 408;
            case ErrorCode::PayloadTooLarge:
                return 413;
            case ErrorCode::RateLimited:
                return 429;
            case ErrorCode::Cancelled:
            case ErrorCode::ClientDisconnected:
                return 499;
            case ErrorCode::QueueFull:
            case ErrorCode::ServerShuttingDown:
            case ErrorCode::OutOfMemory:
                return 503;
            default:
                return 500;
        }
    }

    const char* code_str() const noexcept {
        switch (code) {
            case ErrorCode::Ok: return "ok";
            case ErrorCode::InvalidArgument: return "invalid_argument";
            case ErrorCode::InvalidConfig: return "invalid_config";
            case ErrorCode::NotFound: return "not_found";
            case ErrorCode::ModelNotFound: return "model_not_found";
            case ErrorCode::ModelInvalid: return "model_invalid";
            case ErrorCode::ShardMissing: return "shard_missing";
            case ErrorCode::ShardCorrupted: return "shard_corrupted";
            case ErrorCode::UnsupportedBackend: return "unsupported_backend";
            case ErrorCode::UnsupportedFeature: return "unsupported_feature";
            case ErrorCode::UnsupportedModelArch: return "unsupported_model_architecture";
            case ErrorCode::BackendInitFailed: return "backend_init_failed";
            case ErrorCode::ModelLoadFailed: return "model_load_failed";
            case ErrorCode::SessionCreateFailed: return "session_create_failed";
            case ErrorCode::ContextOverflow: return "context_length_exceeded";
            case ErrorCode::OutOfMemory: return "out_of_memory";
            case ErrorCode::InferenceFailed: return "inference_failed";
            case ErrorCode::Cancelled: return "request_cancelled";
            case ErrorCode::ClientDisconnected: return "client_disconnected";
            case ErrorCode::Timeout: return "request_timeout";
            case ErrorCode::QueueTimeout: return "queue_timeout";
            case ErrorCode::InferenceTimeout: return "inference_timeout";
            case ErrorCode::QueueFull: return "server_overloaded";
            case ErrorCode::ServerShuttingDown: return "server_shutting_down";
            case ErrorCode::RateLimited: return "rate_limit_exceeded";
            case ErrorCode::Unauthorized: return "authentication_error";
            case ErrorCode::Forbidden: return "permission_error";
            case ErrorCode::PayloadTooLarge: return "request_too_large";
            case ErrorCode::SecurityPolicyViolation: return "security_policy_violation";
            case ErrorCode::IpcError: return "ipc_error";
            case ErrorCode::WorkerCrashed: return "worker_crashed";
            case ErrorCode::InternalError: return "internal_error";
        }
        return "internal_error";
    }

    const char* openai_type() const noexcept {
        switch (code) {
            case ErrorCode::Unauthorized: return "authentication_error";
            case ErrorCode::Forbidden:
            case ErrorCode::SecurityPolicyViolation: return "permission_error";
            case ErrorCode::RateLimited: return "rate_limit_error";
            case ErrorCode::NotFound:
            case ErrorCode::ModelNotFound: return "not_found_error";
            case ErrorCode::QueueFull:
            case ErrorCode::ServerShuttingDown:
            case ErrorCode::OutOfMemory:
            case ErrorCode::InternalError:
            case ErrorCode::InferenceFailed:
            case ErrorCode::WorkerCrashed:
            case ErrorCode::IpcError:
            case ErrorCode::QueueTimeout:
            case ErrorCode::InferenceTimeout:
            case ErrorCode::Timeout:
                return "server_error";
            default:
                return "invalid_request_error";
        }
    }

    const char* anthropic_type() const noexcept {
        switch (code) {
            case ErrorCode::Unauthorized: return "authentication_error";
            case ErrorCode::Forbidden:
            case ErrorCode::SecurityPolicyViolation: return "permission_error";
            case ErrorCode::NotFound:
            case ErrorCode::ModelNotFound: return "not_found_error";
            case ErrorCode::PayloadTooLarge: return "request_too_large";
            case ErrorCode::RateLimited: return "rate_limit_error";
            case ErrorCode::QueueFull:
            case ErrorCode::ServerShuttingDown:
            case ErrorCode::OutOfMemory: return "overloaded_error";
            case ErrorCode::InvalidArgument:
            case ErrorCode::InvalidConfig:
            case ErrorCode::ContextOverflow:
            case ErrorCode::UnsupportedFeature:
            case ErrorCode::UnsupportedBackend:
            case ErrorCode::UnsupportedModelArch:
            case ErrorCode::ModelInvalid:
                return "invalid_request_error";
            default:
                return "api_error";
        }
    }

    int cli_exit_code() const noexcept {
        switch (code) {
            case ErrorCode::Ok: return 0;
            case ErrorCode::InvalidArgument:
            case ErrorCode::InvalidConfig:
                return 2;
            case ErrorCode::Unauthorized:
            case ErrorCode::Forbidden:
            case ErrorCode::SecurityPolicyViolation:
                return 77;
            case ErrorCode::Timeout:
            case ErrorCode::QueueTimeout:
            case ErrorCode::InferenceTimeout:
                return 124;
            case ErrorCode::Cancelled:
            case ErrorCode::ClientDisconnected:
                return 130;
            default:
                return 1;
        }
    }

    std::string format() const {
        if (detail.empty()) return message;
        return message + " (" + detail + ")";
    }
};

template <typename T>
class Result {
public:
    Result(T val) : data_(std::move(val)) {}
    Result(Error err) : data_(std::move(err)) {}

    bool ok() const noexcept { return std::holds_alternative<T>(data_); }
    explicit operator bool() const noexcept { return ok(); }

    T& value() & { return std::get<T>(data_); }
    const T& value() const& { return std::get<T>(data_); }
    T&& value() && { return std::get<T>(std::move(data_)); }

    const Error& error() const& { return std::get<Error>(data_); }
    Error& error() & { return std::get<Error>(data_); }

private:
    std::variant<T, Error> data_;
};

template <>
class Result<void> {
public:
    Result() : error_(std::nullopt) {}
    Result(Error err) : error_(std::move(err)) {}

    static Result success() { return Result(); }

    bool ok() const noexcept { return !error_.has_value(); }
    explicit operator bool() const noexcept { return ok(); }

    const Error& error() const& { return *error_; }
    Error& error() & { return *error_; }

private:
    std::optional<Error> error_;
};

} // namespace llminfer
