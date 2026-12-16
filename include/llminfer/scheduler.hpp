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
    uint64_t total_rejected = 0;
    uint32_t active_requests = 0;
    uint32_t queued_requests = 0;
    uint32_t max_parallel = 1;
    uint32_t max_queue = 16;
};

// Bounded inference request scheduler supporting concurrency limits, bounded wait queue,
// per-request deadlines, cooperative cancellation, backpressure, and graceful shutdown.
class RequestScheduler {
public:
    RequestScheduler(uint32_t max_parallel, uint32_t max_queue);
    ~RequestScheduler();

    // Acquires an execution slot or returns QueueFull / Cancelled / Timeout.
    // Calls `work(queue_wait_ms)` while holding the execution slot and releases via RAII.
    Result<void> execute(
        const std::string& request_id,
        const CancelToken& cancel,
        std::chrono::milliseconds timeout,
        const std::function<Result<void>(double queue_wait_ms)>& work);

    void shutdown();
    bool is_shutting_down() const noexcept;
    SchedulerStats stats() const;

    static std::string generate_request_id();

private:
    uint32_t max_parallel_;
    uint32_t max_queue_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    uint32_t active_ = 0;
    uint32_t queued_ = 0;
    bool shutting_down_ = false;

    std::atomic<uint64_t> total_submitted_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_failed_{0};
    std::atomic<uint64_t> total_cancelled_{0};
    std::atomic<uint64_t> total_rejected_{0};
};

} // namespace llminfer
