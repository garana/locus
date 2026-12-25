#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <utility>

namespace locus::server {

/**
 * The share of HTTP workers that requests on the single-model routes
 * may take, holding a model or waiting for one (i#1745). One budget
 * serves every ModelGate of a server, so slow requests on several
 * models together still leave workers for chat, /v1/models and
 * /metrics.
 */
class GateBudget {
  public:
    /** @param cap Workers the gates may take together. */
    explicit GateBudget(std::size_t cap) : cap_(cap) {}

    GateBudget(const GateBudget&) = delete;
    GateBudget& operator=(const GateBudget&) = delete;

    /**
     * The cap for a server of `workers` HTTP workers: all but two, and
     * at least one.
     */
    static std::size_t for_workers(int workers) {
        return static_cast<std::size_t>(std::max(1, workers - 2));
    }

    /** @returns true when a worker was taken (release() it later). */
    bool reserve() {
        std::size_t n = used_.load();
        while (n < cap_) {
            if (used_.compare_exchange_weak(n, n + 1)) return true;
        }
        return false;
    }
    void release() { used_.fetch_sub(1); }
    std::size_t used() const { return used_.load(); }
    std::size_t cap() const { return cap_; }

  private:
    const std::size_t cap_;
    std::atomic<std::size_t> used_{0};
};

/**
 * One model's lock for the routes that run it on an HTTP worker
 * (i#1745). A request takes it once, not once per input. While it is
 * held, up to max_waiters requests wait for it and the rest are told
 * busy at once (the caller answers 503 with Retry-After), so a few
 * slow requests cannot take every worker. A waiter gives up when its
 * client goes away. Each holder and waiter also takes one worker from
 * the server's GateBudget.
 *
 * The lock has no owning thread (a flag under a mutex, not a held
 * mutex): a streamed reply releases it from wherever its body
 * provider ends.
 */
class ModelGate {
  public:
    enum class Outcome {
        kHeld,  ///< the lease holds the model
        kBusy,  ///< held, and no waiter slot or no budget left
        kGone,  ///< the client went away while waiting
    };

    /** Holds the model (and a budget worker) until destroyed. */
    class Lease {
      public:
        Lease() = default;
        Lease(Lease&& o) noexcept
            : gate_(std::exchange(o.gate_, nullptr)),
              budget_(std::exchange(o.budget_, nullptr)) {}
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                reset();
                gate_ = std::exchange(o.gate_, nullptr);
                budget_ = std::exchange(o.budget_, nullptr);
            }
            return *this;
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() { reset(); }

        bool held() const { return gate_ != nullptr; }

        /** Gives the model and the budget worker back. */
        void reset() {
            if (gate_ != nullptr) std::exchange(gate_, nullptr)->release();
            if (budget_ != nullptr) {
                std::exchange(budget_, nullptr)->release();
            }
        }

      private:
        friend class ModelGate;
        Lease(ModelGate* g, GateBudget* b) : gate_(g), budget_(b) {}
        ModelGate* gate_ = nullptr;
        GateBudget* budget_ = nullptr;
    };

    /**
     * @param max_waiters Requests that may wait while it is held (0: a
     *     plain try-lock, for long jobs such as speech).
     * @param budget The server's shared budget; must outlive this.
     */
    ModelGate(std::size_t max_waiters, GateBudget& budget)
        : max_waiters_(max_waiters), budget_(budget) {}

    ModelGate(const ModelGate&) = delete;
    ModelGate& operator=(const ModelGate&) = delete;

    /**
     * Takes the model; when it is held and a waiter slot and a budget
     * worker are free, waits for it, asking `alive` every `tick`.
     *
     * @param alive Whether the client is still there; empty: always.
     * @param out kHeld, or why the lease is empty.
     * @returns The lease; held() is true only when out is kHeld.
     */
    Lease acquire(const std::function<bool()>& alive, Outcome& out,
                  std::chrono::milliseconds tick =
                      std::chrono::milliseconds(250)) {
        if (!budget_.reserve()) {
            out = Outcome::kBusy;
            return {};
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (!busy_) {
            busy_ = true;
            out = Outcome::kHeld;
            return Lease(this, &budget_);
        }
        if (waiters_ >= max_waiters_) {
            lk.unlock();
            budget_.release();
            out = Outcome::kBusy;
            return {};
        }
        ++waiters_;
        for (;;) {
            if (cv_.wait_for(lk, tick, [this] { return !busy_; })) {
                --waiters_;
                busy_ = true;
                out = Outcome::kHeld;
                return Lease(this, &budget_);
            }
            if (alive) {
                lk.unlock();
                const bool gone = !alive();
                lk.lock();
                if (gone) {
                    --waiters_;
                    lk.unlock();
                    budget_.release();
                    out = Outcome::kGone;
                    return {};
                }
            }
        }
    }

    /**
     * Takes the model, waiting as long as it takes, outside the waiter
     * cap and the budget: for tests (test_hold_model_lock).
     */
    Lease hold() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_; });
        busy_ = true;
        return Lease(this, nullptr);
    }

    /** @returns The requests waiting now. */
    std::size_t waiters() {
        std::lock_guard<std::mutex> lk(mu_);
        return waiters_;
    }

  private:
    void release() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
        cv_.notify_one();
    }

    const std::size_t max_waiters_;
    GateBudget& budget_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool busy_ = false;
    std::size_t waiters_ = 0;
};

}  // namespace locus::server
