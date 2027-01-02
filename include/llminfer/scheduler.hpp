#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <string>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct SchedulerStats {
    uint64_t total_submitted = 0;
    uint64_t total_completed = 0;
    uint64_t total_failed = 0;
    uint64_t total_cancelled = 0;
    uint64_t total_timed_out = 0;
    uint64_t total_rejected = 0;
    uint32_t active_requests = 0;
    uint32_t queued_requests = 0;
    uint32_t configured_max_parallel = 1;
    uint32_t backend_max_parallel = 1;
    uint32_t max_parallel = 1; // effective = min(configured_max_parallel, backend_max_parallel)
    uint32_t max_queue = 16;
};

// Bounded inference request scheduler supporting explicit backend concurrency caps,
// bounded wait queue, unified monotonic end-to-end deadlines, instant cancel wakeups,
// backpressure, and graceful shutdown drain.
class RequestScheduler {
public:
    using SteadyClock = std::chrono::steady_clock;

    RequestScheduler(uint32_t configured_max_parallel, uint32_t max_queue);
    ~RequestScheduler();

    // Clamps effective execution concurrency to the active backend's verified limit.
    void set_backend_concurrency_limit(uint32_t backend_max_parallel);

    // Acquires an execution slot or returns QueueFull / ServerShuttingDown / Cancelled / QueueTimeout.
    // Passes both queue_wait_ms and the single unified monotonic deadline into `work`.
    Result<void> execute(
        const std::string& request_id,
        const CancelToken& cancel,
        SteadyClock::time_point deadline,
        const std::function<Result<void>(double queue_wait_ms, SteadyClock::time_point deadline)>& work);

    // Convenience overload accepting a duration timeout from now.
    Result<void> execute(
        const std::string& request_id,
        const CancelToken& cancel,
        std::chrono::milliseconds timeout,
        const std::function<Result<void>(double queue_wait_ms)>& work);

    void shutdown();
    // Blocks until all currently executing requests release their slots (or timeout).
    bool wait_idle(std::chrono::milliseconds timeout = std::chrono::milliseconds(30000));
    bool is_shutting_down() const noexcept;
    SchedulerStats stats() const;

    static std::string generate_request_id();

private:
    uint32_t configured_max_parallel_;
    uint32_t backend_max_parallel_ = 1;
    uint32_t effective_max_parallel_ = 1;
    uint32_t max_queue_;
    mutable std::mutex mu_;
    std::condition_variable_any cv_;
    std::condition_variable cv_idle_;
    uint32_t active_ = 0;
    uint32_t queued_ = 0;
    bool shutting_down_ = false;

    std::atomic<uint64_t> total_submitted_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_failed_{0};
    std::atomic<uint64_t> total_cancelled_{0};
    std::atomic<uint64_t> total_timed_out_{0};
    std::atomic<uint64_t> total_rejected_{0};
};

} // namespace llminfer
