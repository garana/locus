#include "locus/server/engine_loop.hpp"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "locus/sys/perf_counters.hpp"
#include "locus/sys/thread_name.hpp"

namespace locus::server {

namespace {
// How often wait_done_or_cancel probes its client between progress
// wakes: the bound on noticing a client that left while its request
// makes no progress (queued, or a long prefill).
constexpr auto kAliveProbe = std::chrono::milliseconds(20);
using Clock = std::chrono::steady_clock;
}  // namespace

/** Registers a waiter on a request's progress for its scope. */
class EngineLoop::WatchScope {
  public:
    WatchScope(EngineLoop& l, std::uint64_t id) : l_(l), id_(id) {
        std::lock_guard<std::mutex> pk(l_.pmu_);
        ++l_.watched_[id_].waiters;
    }
    ~WatchScope() {
        std::lock_guard<std::mutex> pk(l_.pmu_);
        const auto it = l_.watched_.find(id_);
        if (it != l_.watched_.end() && --it->second.waiters == 0) {
            l_.watched_.erase(it);
        }
    }
    WatchScope(const WatchScope&) = delete;
    WatchScope& operator=(const WatchScope&) = delete;

  private:
    EngineLoop& l_;
    std::uint64_t id_;
};

EngineLoop::EngineLoop(const model::TransformerModel& m,
                       tok::TokenId eos,
                       engine::Engine::Config cfg, Setup setup)
    : engine_(m, eos, cfg),
      kv_type_(cfg.kv_type),
      thread_init_(std::move(setup.thread_init)),
      pool_(setup.threads > 0
                ? std::make_unique<sys::ThreadPool>(setup.threads - 1)
                : nullptr),
      worker_([this] { run(); }) {
    // So a snapshot read before the worker's first turn has the pool.
    auto lk = lock_turn();
    refresh_stats_locked();
}

EngineLoop::~EngineLoop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    wake();
    worker_.join();
}

void EngineLoop::wake() {
    {
        std::lock_guard<std::mutex> pk(park_mu_);
        wake_ = true;
    }
    park_cv_.notify_one();
}

std::unique_lock<std::mutex> EngineLoop::lock_turn() {
    read_waiters_.fetch_add(1);
    std::unique_lock<std::mutex> lk(mu_);
    read_waiters_.fetch_sub(1);
    return lk;
}

void EngineLoop::publish_locked() {
    refresh_stats_locked();
    bool changed = false;
    queued_ids_.clear();
    {
        std::lock_guard<std::mutex> pk(pmu_);
        for (auto& [id, w] : watched_) {
            const engine::Request* r = engine_.get(id);
            const std::size_t n = r != nullptr ? r->generated.size() : 0;
            const bool done = r == nullptr || engine::is_terminal(r->status);
            if (n != w.generated || done != w.terminal) {
                w.generated = n;
                w.terminal = done;
                changed = true;
            }
        }
        for (auto& [id, f] : followed_) {
            if (queue_locked(id, f)) {
                queued_ids_.push_back(id);
            }
        }
    }
    if (changed) {
        progress_cv_.notify_all();
    }
    if (!queued_ids_.empty() && progress_hook_) {
        progress_hook_(queued_ids_);
    }
}

bool EngineLoop::queue_locked(std::uint64_t id, Follow& f) const {
    if (f.terminal) {
        return false;
    }
    View& p = f.pending;
    const engine::Request* r = engine_.get(id);
    if (r == nullptr) {
        // Released under the follower (as snapshot_locked reports it).
        p.status = engine::Status::kFailed;
        p.error = "unknown request id";
        f.terminal = true;
        f.changed = true;
        return true;
    }
    bool any = false;
    if (r->generated.size() > f.tokens) {
        p.generated.insert(p.generated.end(),
                           r->generated.begin() +
                               static_cast<std::ptrdiff_t>(f.tokens),
                           r->generated.end());
        f.tokens = r->generated.size();
        any = true;
    }
    if (r->logprobs.size() > f.logprobs) {
        p.logprobs.insert(p.logprobs.end(),
                          r->logprobs.begin() +
                              static_cast<std::ptrdiff_t>(f.logprobs),
                          r->logprobs.end());
        f.logprobs = r->logprobs.size();
        any = true;
    }
    if (r->status != p.status || r->error != p.error ||
        r->reused_prefix_tokens != p.reused_prefix_tokens ||
        r->cached_prefix_tokens != p.cached_prefix_tokens) {
        p.status = r->status;
        p.error = r->error;
        p.reused_prefix_tokens = r->reused_prefix_tokens;
        p.cached_prefix_tokens = r->cached_prefix_tokens;
        any = true;
    }
    f.terminal = engine::is_terminal(r->status);
    f.changed = f.changed || any;
    return any;
}

void EngineLoop::follow(std::uint64_t id) {
    auto lk = lock_turn();
    bool news = false;
    {
        std::lock_guard<std::mutex> pk(pmu_);
        const auto [it, fresh] = followed_.try_emplace(id);
        if (fresh) {
            news = queue_locked(id, it->second);
            it->second.changed = true;  // the first take reports the state
        }
    }
    // Progress made before the follow (all of it, for a request already
    // done: no later step queues it) goes to the hook now, as a step's
    // would, with the engine mutex held as there (i#1428).
    if (news && progress_hook_) {
        const std::uint64_t ids[] = {id};
        progress_hook_(ids);
    }
}

bool EngineLoop::take(std::uint64_t id, View& acc) {
    std::lock_guard<std::mutex> pk(pmu_);
    const auto it = followed_.find(id);
    if (it == followed_.end() || !it->second.changed) {
        return false;
    }
    Follow& f = it->second;
    View& p = f.pending;
    acc.generated.insert(acc.generated.end(), p.generated.begin(),
                         p.generated.end());
    p.generated.clear();
    acc.logprobs.insert(acc.logprobs.end(),
                        std::make_move_iterator(p.logprobs.begin()),
                        std::make_move_iterator(p.logprobs.end()));
    p.logprobs.clear();
    acc.status = p.status;
    acc.error = p.error;
    acc.reused_prefix_tokens = p.reused_prefix_tokens;
    acc.cached_prefix_tokens = p.cached_prefix_tokens;
    f.changed = false;
    if (f.terminal) {
        followed_.erase(it);
    }
    return true;
}

void EngineLoop::unfollow(std::uint64_t id) {
    std::lock_guard<std::mutex> pk(pmu_);
    followed_.erase(id);
}

std::size_t EngineLoop::follows() {
    std::lock_guard<std::mutex> pk(pmu_);
    return followed_.size();
}

void EngineLoop::set_progress_hook(ProgressHook hook) {
    auto lk = lock_turn();
    progress_hook_ = std::move(hook);
}

void EngineLoop::wait_watch(std::uint64_t id, std::size_t n_seen,
                            Clock::time_point until) {
    std::unique_lock<std::mutex> pk(pmu_);
    const auto ready = [&] {
        const auto it = watched_.find(id);
        return it == watched_.end() || it->second.terminal ||
               it->second.generated > n_seen;
    };
    if (until == Clock::time_point::max()) {
        progress_cv_.wait(pk, ready);
    } else {
        progress_cv_.wait_until(pk, until, ready);
    }
}

std::string EngineLoop::admit_error(std::uint32_t n_prompt) {
    auto lk = lock_turn();
    return engine_.admit_error(n_prompt);
}

std::uint64_t EngineLoop::submit(
    std::vector<tok::TokenId> prompt, std::uint32_t max_new_tokens,
    model::SamplingParams sampling, std::uint64_t seed,
    std::unique_ptr<model::TokenConstraint> constraint,
    engine::LogprobsOpt logprobs, std::uint64_t scope) {
    std::uint64_t id;
    {
        auto lk = lock_turn();
        id = engine_.submit(std::move(prompt), max_new_tokens,
                            sampling, seed, std::move(constraint),
                            logprobs, scope);
    }
    wake();
    return id;
}

void EngineLoop::run_on_worker(std::function<void()> fn) {
    std::packaged_task<void()> task(std::move(fn));
    std::future<void> done = task.get_future();
    {
        auto lk = lock_turn();
        if (stop_) {
            throw std::runtime_error("engine loop stopped");
        }
        tasks_.push_back(std::move(task));
    }
    wake();
    done.get();
}

void EngineLoop::run() {
    sys::set_thread_name("locus-engine");
    // The engine worker drives the forward pass and runs the inline
    // matvec slice, so register its cache counters for /metrics too (the
    // pool workers cover the fan-out). No-op unless perf is available.
    locus::sys::perf::ThreadCounters perf_counters;
    // One of several engines (i#929): bind this thread to the engine's
    // device, and fan its forwards out to the engine's own pool.
    if (thread_init_) {
        thread_init_();
    }
    std::optional<sys::ThreadPool::Scope> scope;
    if (pool_) {
        scope.emplace(*pool_);
    }
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        // run_on_worker's tasks, between steps. mu_ is released while
        // one runs: only this thread steps engine_, so readers may
        // look at it meanwhile.
        while (!tasks_.empty()) {
            std::packaged_task<void()> task = std::move(tasks_.front());
            tasks_.pop_front();
            lk.unlock();
            task();  // an exception lands in the task's future
            lk.lock();
        }
        // Posted cancels and releases (i#1752), before the step, so the
        // KV blocks a release frees are free for the admission this
        // step does.
        apply_posts_locked();
        if (const long long d = step_delay_ms_.load();
            d > 0 && engine_.has_runnable_work()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(d));
        }
        try {
            engine_.step();
        } catch (const std::exception& e) {
            // A forward that throws (a lost GPU device, i#589) fails the
            // requests it was stepping, with the reason; the server
            // stays up for the others and for /health.
            const std::size_t n = engine_.fail_running(e.what());
            std::fprintf(stderr,
                         "locus-server: a step failed (%s); %zu request(s) "
                         "failed\n",
                         e.what(), n);
        }
        publish_locked();
        // Park unless there is work step() can make progress on now.
        // Gating on has_runnable_work (not just idle) keeps the
        // worker from busy-spinning while HOLDING mu_ on a backlog it
        // cannot admit -- the failure that wedged the whole server.
        if (!engine_.has_runnable_work() && !stop_ && tasks_.empty()) {
            // Park on park_mu_, which no step holds (i#1752): every
            // waker (submit, cancel, post, run_on_worker, stop) sets
            // wake_ under it, so a wake that lands between the check
            // above and the sleep is kept, and a poster never waits for
            // a step. A disk-tier read in flight does not wake: look
            // again after 10 ms then.
            const bool loading = engine_.loading();
            lk.unlock();
            {
                std::unique_lock<std::mutex> pk(park_mu_);
                const auto woken = [this] { return wake_; };
                if (loading) {
                    park_cv_.wait_for(pk, std::chrono::milliseconds(10),
                                      woken);
                } else {
                    park_cv_.wait(pk, woken);
                }
                wake_ = false;
            }
            lk.lock();
        } else if (read_waiters_.load() > 0) {
            // Active generation with a client reading: release mu_ and
            // let every pending reader acquire it before the next
            // step, so wait_progress/view observe each token (SSE
            // streams) instead of blocking behind the whole
            // generation. Spinning until read_waiters_ drains
            // guarantees the reader wins the mu_ race on an unfair
            // std::mutex -- the "at most one step()" contract.
            // Unwatched generation skips this and runs full speed.
            lk.unlock();
            while (read_waiters_.load() > 0) {
                std::this_thread::yield();
            }
            lk.lock();
        }
    }
    // Releases posted before the stop free their KV; the hooks are not
    // run, as their owners may be going away.
    release_hook_ = {};
    progress_hook_ = {};
    apply_posts_locked();
}

void EngineLoop::post(std::uint64_t id, bool cancel, bool release) {
    if (!cancel && !release) return;
    {
        std::lock_guard<std::mutex> qk(posts_mu_);
        posts_.push_back({id, cancel, release});
    }
    wake();
}

void EngineLoop::set_release_hook(ReleaseHook hook) {
    auto lk = lock_turn();
    release_hook_ = std::move(hook);
}

void EngineLoop::apply_posts_locked() {
    std::vector<Post> posts;
    {
        std::lock_guard<std::mutex> qk(posts_mu_);
        if (posts_.empty()) return;
        posts.swap(posts_);
    }
    released_ids_.clear();
    for (const Post& p : posts) {
        if (p.cancel) {
            engine_.cancel(p.id);
        }
        if (p.release && release_locked(p.id)) {
            released_ids_.push_back(p.id);
        }
    }
    // As cancel(): waiters and followers see kCancelled (and released
    // requests as done) without waiting for a step.
    publish_locked();
    if (!released_ids_.empty() && release_hook_) {
        release_hook_(released_ids_);
    }
}

EngineLoop::View EngineLoop::snapshot_locked(
    std::uint64_t id) const {
    View v;
    if (const engine::Request* r = engine_.get(id)) {
        v.status = r->status;
        v.generated = r->generated;
        v.error = r->error;
        v.logprobs = r->logprobs;
        v.reused_prefix_tokens = r->reused_prefix_tokens;
        v.cached_prefix_tokens = r->cached_prefix_tokens;
    } else {
        v.status = engine::Status::kFailed;
        v.error = "unknown request id";
    }
    return v;
}

EngineLoop::View EngineLoop::view(std::uint64_t id) {
    auto lk = lock_turn();
    return snapshot_locked(id);
}

EngineLoop::View EngineLoop::wait_progress(
    std::uint64_t id, std::size_t n_seen, std::chrono::milliseconds max_wait) {
    // Watch first, then snapshot: a step that lands after the snapshot
    // is published to the watch, so the sleep below cannot miss it. The
    // snapshot itself goes through the turnstile (at most one step).
    WatchScope watch(*this, id);
    const auto until = max_wait.count() > 0 ? Clock::now() + max_wait
                                            : Clock::time_point::max();
    for (;;) {
        const View v = view(id);
        if (v.generated.size() > n_seen || engine::is_terminal(v.status) ||
            Clock::now() >= until) {
            return v;
        }
        wait_watch(id, n_seen, until);
    }
}

EngineLoop::Stats EngineLoop::stats() {
    auto lk = lock_turn();
    refresh_stats_locked();
    std::lock_guard<std::mutex> pk(pmu_);
    return stats_;
}

EngineLoop::Stats EngineLoop::stats_snapshot() {
    std::lock_guard<std::mutex> pk(pmu_);
    return stats_;
}

void EngineLoop::refresh_stats_locked() {
    Stats s;
    s.free_blocks = engine_.free_blocks();
    s.total_blocks = engine_.total_blocks();
    s.prefix_reused_tokens = engine_.prefix_reused_tokens();
    s.spec_accepted_tokens = engine_.spec_accepted_tokens();
    s.spec_steps = engine_.spec_steps();
    s.spec_drafted_tokens = engine_.spec_drafted_tokens();
    s.spec_draft_counts = engine_.spec_draft_counts();
    s.disk_hits = engine_.disk_prefix_hits();
    s.disk_loaded_tokens = engine_.disk_prefix_loaded_tokens();
    s.disk_swapped_tokens = engine_.disk_prefix_swapped_tokens();
    s.disk_refused_tokens = engine_.disk_prefix_refused_tokens();
    std::lock_guard<std::mutex> pk(pmu_);
    stats_ = std::move(s);
}

EngineLoop::View EngineLoop::wait_done(std::uint64_t id) {
    WatchScope watch(*this, id);
    for (;;) {
        const View v = view(id);
        if (engine::is_terminal(v.status)) {
            return v;
        }
        wait_watch(id, std::numeric_limits<std::size_t>::max(),
                   Clock::time_point::max());
    }
}

EngineLoop::View EngineLoop::wait_done_or_cancel(
    std::uint64_t id, const std::function<bool()>& alive) {
    WatchScope watch(*this, id);
    for (;;) {
        const View v = view(id);
        if (engine::is_terminal(v.status)) {
            return v;
        }
        // Liveness syscall runs OUTSIDE mu_ so probing the socket never
        // blocks the worker's next step(). A gone client -> cancel and
        // return the now-terminal (kCancelled) snapshot.
        if (alive && !alive()) {
            cancel(id);
            return view(id);
        }
        wait_watch(id, std::numeric_limits<std::size_t>::max(),
                   alive ? Clock::now() + kAliveProbe
                         : Clock::time_point::max());
    }
}

bool EngineLoop::release(std::uint64_t id) {
    auto lk = lock_turn();
    const bool gone = release_locked(id);
    // The worker may be parked: the freed blocks reach the snapshot now.
    refresh_stats_locked();
    return gone;
}

bool EngineLoop::release_locked(std::uint64_t id) {
    const engine::Request* r = engine_.get(id);
    const bool gone = r == nullptr || engine::is_terminal(r->status);
    engine_.release(id);
    if (gone) {
        // The request's record is gone: so is its follow, taken or not.
        std::lock_guard<std::mutex> pk(pmu_);
        followed_.erase(id);
    }
    return gone;
}

void EngineLoop::cancel(std::uint64_t id) {
    // Join the read_waiters_ turnstile, exactly like view()/wait_*: the
    // worker does NOT release mu_ between steps while no reader is
    // pending, so a plain lock here would block until the whole
    // generation finished -- cancellation would never preempt a running
    // request. Announcing intent makes the worker yield mu_ after its
    // current step so cancel lands mid-generation.
    {
        auto lk = lock_turn();
        engine_.cancel(id);
        // A parked worker may not step again (the cancelled request was
        // its only work), so publish here: its waiters see kCancelled.
        publish_locked();
    }
    // Wake the worker so it re-evaluates has_runnable_work and parks if
    // the cancelled request was the only work (harmless if it was not).
    wake();
}

}  // namespace locus::server
