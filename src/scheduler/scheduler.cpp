#include "llminfer/scheduler.hpp"

#include <atomic>
#include <iomanip>
#include <random>
#include <sstream>

namespace llminfer {

namespace {

std::atomic<uint64_t> g_req_seq{1};

} // namespace

RequestScheduler::RequestScheduler(uint32_t max_parallel, uint32_t max_queue)
    : max_parallel_(std::max<uint32_t>(1, max_parallel)),
      max_queue_(max_queue) {}

RequestScheduler::~RequestScheduler() {
    shutdown();
}

std::string RequestScheduler::generate_request_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    const uint64_t seq = g_req_seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rnd = rng() & 0xFFFFFFFFULL;
    std::ostringstream oss;
    oss << "req_" << std::hex << std::setw(8) << std::setfill('0') << seq
        << "_" << std::setw(8) << rnd;
    return oss.str();
}

void RequestScheduler::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        shutting_down_ = true;
    }
    cv_.notify_all();
}

bool RequestScheduler::is_shutting_down() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return shutting_down_;
}

SchedulerStats RequestScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    SchedulerStats s;
    s.total_submitted = total_submitted_.load(std::memory_order_relaxed);
    s.total_completed = total_completed_.load(std::memory_order_relaxed);
    s.total_failed = total_failed_.load(std::memory_order_relaxed);
    s.total_cancelled = total_cancelled_.load(std::memory_order_relaxed);
    s.total_rejected = total_rejected_.load(std::memory_order_relaxed);
    s.active_requests = active_;
    s.queued_requests = queued_;
    s.max_parallel = max_parallel_;
    s.max_queue = max_queue_;
    return s;
}

Result<void> RequestScheduler::execute(
    const std::string& request_id,
    const CancelToken& cancel,
    std::chrono::milliseconds timeout,
    const std::function<Result<void>(double queue_wait_ms)>& work) {

    (void)request_id;
    const auto submit_time = std::chrono::steady_clock::now();
    const auto deadline = submit_time + timeout;
    total_submitted_.fetch_add(1, std::memory_order_relaxed);

    {
        std::unique_lock<std::mutex> lock(mu_);
        if (shutting_down_) {
            total_rejected_.fetch_add(1, std::memory_order_relaxed);
            return Error::make(ErrorCode::QueueFull, "Server is shutting down");
        }
        if (cancel.is_cancelled()) {
            total_cancelled_.fetch_add(1, std::memory_order_relaxed);
            return Error::make(ErrorCode::Cancelled, "Request cancelled before queuing");
        }

        if (active_ >= max_parallel_) {
            if (queued_ >= max_queue_) {
                total_rejected_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(
                    ErrorCode::QueueFull,
                    "Inference request queue is full (active=" + std::to_string(active_) +
                    ", queued=" + std::to_string(queued_) + ", max_queue=" + std::to_string(max_queue_) + ")",
                    "Retry later or reduce concurrent requests");
            }
            ++queued_;
            while (active_ >= max_parallel_ && !shutting_down_ && !cancel.is_cancelled()) {
                if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                    if (active_ >= max_parallel_) {
                        --queued_;
                        total_failed_.fetch_add(1, std::memory_order_relaxed);
                        return Error::make(ErrorCode::Timeout, "Request timed out while waiting in queue");
                    }
                    break;
                }
            }
            --queued_;

            if (shutting_down_) {
                total_rejected_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(ErrorCode::QueueFull, "Server shutting down while request was queued");
            }
            if (cancel.is_cancelled()) {
                total_cancelled_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(ErrorCode::Cancelled, "Request cancelled while queued");
            }
        }
        ++active_;
    }

    // RAII slot release guard
    struct SlotGuard {
        RequestScheduler* self;
        ~SlotGuard() {
            {
                std::lock_guard<std::mutex> lk(self->mu_);
                if (self->active_ > 0) --self->active_;
            }
            self->cv_.notify_one();
        }
    } guard{this};

    const double queue_wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - submit_time).count();

    auto res = work(queue_wait_ms);
    if (res.ok()) {
        total_completed_.fetch_add(1, std::memory_order_relaxed);
    } else if (res.error().code == ErrorCode::Cancelled) {
        total_cancelled_.fetch_add(1, std::memory_order_relaxed);
    } else {
        total_failed_.fetch_add(1, std::memory_order_relaxed);
    }
    return res;
}

} // namespace llminfer
