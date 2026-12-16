#include "llminfer/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <iomanip>
#include <random>
#include <sstream>

namespace llminfer {

namespace {

std::atomic<uint64_t> g_req_seq{1};

} // namespace

RequestScheduler::RequestScheduler(uint32_t configured_max_parallel, uint32_t max_queue)
    : configured_max_parallel_(std::max<uint32_t>(1, configured_max_parallel)),
      backend_max_parallel_(configured_max_parallel_),
      effective_max_parallel_(configured_max_parallel_),
      max_queue_(max_queue) {}

RequestScheduler::~RequestScheduler() {
    shutdown();
}

void RequestScheduler::set_backend_concurrency_limit(uint32_t backend_max_parallel) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        backend_max_parallel_ = std::max<uint32_t>(1, backend_max_parallel);
        effective_max_parallel_ = std::min(configured_max_parallel_, backend_max_parallel_);
    }
    cv_.notify_all();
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
    cv_idle_.notify_all();
}

bool RequestScheduler::wait_idle(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_idle_.wait_for(lock, timeout, [&] { return active_ == 0 && queued_ == 0; });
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
    s.total_timed_out = total_timed_out_.load(std::memory_order_relaxed);
    s.total_rejected = total_rejected_.load(std::memory_order_relaxed);
    s.active_requests = active_;
    s.queued_requests = queued_;
    s.configured_max_parallel = configured_max_parallel_;
    s.backend_max_parallel = backend_max_parallel_;
    s.max_parallel = effective_max_parallel_;
    s.max_queue = max_queue_;
    return s;
}

Result<void> RequestScheduler::execute(
    const std::string& request_id,
    const CancelToken& cancel,
    std::chrono::milliseconds timeout,
    const std::function<Result<void>(double queue_wait_ms)>& work) {
    const auto deadline = SteadyClock::now() + timeout;
    return execute(request_id, cancel, deadline, [&](double queue_wait_ms, SteadyClock::time_point) {
        return work(queue_wait_ms);
    });
}

Result<void> RequestScheduler::execute(
    const std::string& request_id,
    const CancelToken& cancel,
    SteadyClock::time_point deadline,
    const std::function<Result<void>(double queue_wait_ms, SteadyClock::time_point deadline)>& work) {

    (void)request_id;
    const auto submit_time = SteadyClock::now();
    total_submitted_.fetch_add(1, std::memory_order_relaxed);

    {
        std::unique_lock<std::mutex> lock(mu_);
        if (shutting_down_) {
            total_rejected_.fetch_add(1, std::memory_order_relaxed);
            return Error::make(ErrorCode::ServerShuttingDown, "Server is shutting down");
        }
        if (cancel.is_cancelled()) {
            total_cancelled_.fetch_add(1, std::memory_order_relaxed);
            const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
            return Error::make(code, "Request cancelled before queuing");
        }
        if (SteadyClock::now() >= deadline) {
            total_timed_out_.fetch_add(1, std::memory_order_relaxed);
            return Error::make(ErrorCode::QueueTimeout, "Request deadline already expired before admission");
        }

        if (active_ >= effective_max_parallel_) {
            if (queued_ >= max_queue_) {
                total_rejected_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(
                    ErrorCode::QueueFull,
                    "Inference request queue is full (active=" + std::to_string(active_) +
                    ", queued=" + std::to_string(queued_) +
                    ", effective_max_parallel=" + std::to_string(effective_max_parallel_) +
                    ", max_queue=" + std::to_string(max_queue_) + ")",
                    "Retry later or reduce concurrent requests");
            }
            ++queued_;

            // Register immediate wakeup on CancelToken so queued cancellation never stalls!
            const uint64_t listener_id = cancel.add_listener([this]() {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                }
                cv_.notify_all();
            });
            struct ListenerGuard {
                const CancelToken& tok;
                uint64_t id;
                ~ListenerGuard() { tok.remove_listener(id); }
            } listener_guard{cancel, listener_id};

            bool timed_out = false;
            while (active_ >= effective_max_parallel_ && !shutting_down_ && !cancel.is_cancelled()) {
                if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                    if (active_ >= effective_max_parallel_) {
                        timed_out = true;
                    }
                    break;
                }
            }
            --queued_;

            if (queued_ == 0 && active_ == 0) {
                cv_idle_.notify_all();
            }

            if (shutting_down_) {
                total_rejected_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(ErrorCode::ServerShuttingDown, "Server shutting down while request was queued");
            }
            if (cancel.is_cancelled()) {
                total_cancelled_.fetch_add(1, std::memory_order_relaxed);
                const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
                return Error::make(code, "Request cancelled while waiting in queue");
            }
            if (timed_out || SteadyClock::now() >= deadline) {
                total_timed_out_.fetch_add(1, std::memory_order_relaxed);
                return Error::make(ErrorCode::QueueTimeout, "Request timed out while waiting in queue");
            }
        }
        ++active_;
    }

    // RAII slot release guard
    struct SlotGuard {
        RequestScheduler* self;
        ~SlotGuard() {
            bool became_idle = false;
            {
                std::lock_guard<std::mutex> lk(self->mu_);
                if (self->active_ > 0) --self->active_;
                became_idle = (self->active_ == 0 && self->queued_ == 0);
            }
            self->cv_.notify_one();
            if (became_idle) {
                self->cv_idle_.notify_all();
            }
        }
    } guard{this};

    const double queue_wait_ms = std::chrono::duration<double, std::milli>(
        SteadyClock::now() - submit_time).count();

    auto res = work(queue_wait_ms, deadline);
    if (res.ok()) {
        total_completed_.fetch_add(1, std::memory_order_relaxed);
    } else if (res.error().code == ErrorCode::Cancelled ||
               res.error().code == ErrorCode::ClientDisconnected) {
        total_cancelled_.fetch_add(1, std::memory_order_relaxed);
    } else if (res.error().code == ErrorCode::Timeout ||
               res.error().code == ErrorCode::QueueTimeout ||
               res.error().code == ErrorCode::InferenceTimeout) {
        total_timed_out_.fetch_add(1, std::memory_order_relaxed);
    } else {
        total_failed_.fetch_add(1, std::memory_order_relaxed);
    }
    return res;
}

} // namespace llminfer
