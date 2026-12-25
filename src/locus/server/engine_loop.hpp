#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <span>
#include <unordered_map>
#include <vector>

#include "locus/engine/engine.hpp"
#include "locus/sys/thread_pool.hpp"

namespace locus::server {

/** How an EngineLoop's worker thread runs (i#929), for one of several
 *  engines over one model. The default is one engine on the process's
 *  device and thread pool. At namespace scope, not nested: GCC refuses
 *  a nested struct with member initializers as a default argument of
 *  its enclosing class (CWG 1397). */
struct EngineLoopSetup {
    /** Runs first on the worker thread (e.g. binds it to the Vulkan
     *  device the engine's KV pool was made on). */
    std::function<void()> thread_init;
    /** > 0: the worker's forwards fan out to a pool of its own with
     *  this many threads, the worker included; 0: the process pool. */
    std::size_t threads = 0;
};

/**
 * Thread-safe facade over the single-threaded Engine: one worker
 * thread drives step() while HTTP handler threads submit requests
 * and wait on progress. The engine mutex is held across each
 * step() iteration, so callers block for at most one iteration.
 * Waiters sleep until the worker publishes progress for their request
 * (no polling, i#928).
 */
class EngineLoop {
  public:
    /** Terminal-or-progress snapshot of a request. */
    struct View {
        engine::Status status = engine::Status::kWaiting;
        std::vector<tok::TokenId> generated;
        std::string error;
        /** Per-token logprobs (empty unless requested at submit). */
        std::vector<engine::LogprobEntry> logprobs;
        /** Prompt tokens served from a cached KV prefix (cache_read)
         * and newly written to the cache (cache_creation). */
        std::uint32_t reused_prefix_tokens = 0;
        std::uint32_t cached_prefix_tokens = 0;
    };

    using Setup = EngineLoopSetup;

    /**
     * Makes the engine (and its KV pool) on the calling thread, then
     * starts the worker.
     */
    EngineLoop(const model::TransformerModel& m, tok::TokenId eos,
               engine::Engine::Config cfg, Setup setup = {});
    ~EngineLoop();

    EngineLoop(const EngineLoop&) = delete;
    EngineLoop& operator=(const EngineLoop&) = delete;

    /**
     * Reason a prompt of n_prompt tokens can never be served by the
     * KV pool (empty = admissible); callers reject at the HTTP edge
     * so an oversized request never enters the wait queue.
     */
    std::string admit_error(std::uint32_t n_prompt);

    /** Enqueues a request and wakes the worker. */
    std::uint64_t submit(
        std::vector<tok::TokenId> prompt,
        std::uint32_t max_new_tokens,
        model::SamplingParams sampling = {}, std::uint64_t seed = 0,
        std::unique_ptr<model::TokenConstraint> constraint = nullptr,
        engine::LogprobsOpt logprobs = {}, std::uint64_t scope = 0);

    /** @returns A snapshot of the request's current state. */
    View view(std::uint64_t id);

    /**
     * Blocks until the request has more than n_seen generated
     * tokens or reaches a terminal state, or, with a nonzero
     * max_wait, until that much time has passed (i#619).
     * @returns The latest snapshot; after a timeout it may hold no new
     *     tokens.
     */
    View wait_progress(std::uint64_t id, std::size_t n_seen,
                       std::chrono::milliseconds max_wait = {});

    /** Blocks until the request reaches a terminal state. */
    View wait_done(std::uint64_t id);

    /**
     * Like wait_done, but between polls it checks `alive()` (a client
     * liveness probe); when that returns false the request is
     * cancel()ed and the cancelled snapshot returned, so a request
     * whose client has disconnected stops decoding instead of running
     * to max_tokens. An empty `alive` means "always alive" (behaves
     * exactly like wait_done). The probe is called OUTSIDE the engine
     * mutex so its syscall never stalls the worker.
     * @param id Request id.
     * @param alive Returns true while the client is still connected.
     * @returns The terminal snapshot (kCancelled if the client left).
     */
    View wait_done_or_cancel(std::uint64_t id,
                             const std::function<bool()>& alive);

    /**
     * Follows a request (i#989): after each step the worker queues its
     * new tokens, logprobs and state, which take() collects without
     * waiting on a step. Takes the engine mutex once (at most one step);
     * idempotent. Progress the request made before the follow (all of
     * it, if it is done) is queued at once and goes to the progress hook
     * as a step's would (i#1428). Ends after the take() that reports a
     * terminal state, at unfollow(), or when release() drops the request.
     */
    void follow(std::uint64_t id);

    /**
     * Moves a followed request's queued progress into `acc`: appends
     * the new tokens and logprobs, and sets the status, error and
     * prefix counts. Never waits on a step (only the progress mutex,
     * held for a copy). An id that is not followed leaves acc as is.
     * @param id Request id.
     * @param acc The caller's snapshot, empty at the first take.
     * @returns Whether acc changed.
     */
    bool take(std::uint64_t id, View& acc);

    /** Stops following a request (no-op if it is not followed). */
    void unfollow(std::uint64_t id);

    /** @returns How many requests are followed (tests). */
    std::size_t follows();

    /** A progress hook: the ids of the followed requests whose progress
     *  a step (or a cancel) just queued. */
    using ProgressHook =
        std::function<void(std::span<const std::uint64_t> ids)>;

    /**
     * Sets the hook the worker runs after a step (or a cancel) that
     * queued progress for any followed request, with their ids (i#1005),
     * so an event loop can wake and take() those alone; follow() runs it
     * too, on its caller's thread, for progress made before the follow.
     * It runs with the engine mutex held: it must not block or call into
     * this EngineLoop. Set it before the first follow().
     */
    void set_progress_hook(ProgressHook hook);

    /** Stops a non-terminal request early (client disconnected): the
     * engine drops it and frees its KV. No-op if unknown/terminal. */
    void cancel(std::uint64_t id);

    /** Drops a finished request's record once its result has been
     * delivered to the client (evict-on-consume), and its follow with
     * it: take the final state before release (what a follower has not
     * taken is dropped, and a later take() returns false). No-op if it
     * is not terminal. Call once, after the last view/wait_done/take
     * for the id.
     * @returns Whether the request is gone now (terminal, or unknown):
     *     false when it was still running and was kept. */
    bool release(std::uint64_t id);

    /**
     * cancel(), release() or both (cancel first), posted for the worker
     * to apply before its next step, in post order (i#1752). Never waits
     * for a step, so one thread that serves the replies of every engine
     * (GenPump) does not stall them all behind one engine's long step.
     * A posted cancel publishes kCancelled to waiters and followers as
     * cancel() does; a posted release that drops the request is
     * reported to the release hook.
     * @param id Request id.
     * @param cancel Cancel the request.
     * @param release Release it (after the cancel, when both).
     */
    void post(std::uint64_t id, bool cancel, bool release);

    /** Ids whose posted release dropped the request (gone, as
     *  release() returns). */
    using ReleaseHook =
        std::function<void(std::span<const std::uint64_t> ids)>;

    /**
     * Sets the hook the worker runs after it applied posted releases
     * that dropped requests, with their ids. It runs with the engine
     * mutex held: it must not block or call into this EngineLoop. Set it
     * before the first post().
     */
    void set_release_hook(ReleaseHook hook);

    /** Test seam: the worker sleeps this long, holding the engine
     *  mutex, before each step that has work (a slow step). */
    void set_step_delay_for_test(std::chrono::milliseconds d) {
        step_delay_ms_.store(d.count());
    }

    /**
     * Runs `fn` on the worker thread between two steps and waits for
     * it, so work on this engine's backend (the guard model, i#1106)
     * never runs beside a step from another thread. It sees the
     * worker's device binding and thread pool. An exception from `fn`
     * is rethrown here.
     *
     * @param fn The work. mu_ is free while it runs, so it may read
     *     the loop (view); calling run_on_worker or wait_* from it
     *     deadlocks.
     */
    void run_on_worker(std::function<void()> fn);

    /** Engine gauges for /metrics (snapshotted under the mutex). */
    struct Stats {
        std::uint32_t free_blocks = 0;
        std::uint32_t total_blocks = 0;
        std::uint64_t prefix_reused_tokens = 0;
        std::uint64_t spec_accepted_tokens = 0;
        std::uint64_t spec_steps = 0;
        std::uint64_t spec_drafted_tokens = 0;
        /** Verifies by draft length (Engine::spec_draft_counts). */
        std::vector<std::uint64_t> spec_draft_counts;
        /** The disk prefix tier's counters (Engine::disk_prefix_*). */
        std::uint64_t disk_hits = 0, disk_loaded_tokens = 0,
                      disk_swapped_tokens = 0, disk_refused_tokens = 0;
    };
    /** The exact gauges: waits for the engine mutex (up to one step). */
    Stats stats();
    /**
     * The gauges as of the worker's last turn (or the last release),
     * read under pmu_ only, so it never waits for a step: /metrics
     * uses it (i#1679). free_blocks may be one step old.
     */
    Stats stats_snapshot();
    /** The engine's timing metrics; read without the lock, so
     * /metrics never waits for a step. */
    const engine::EngineMetrics& metrics() const {
        return engine_.metrics();
    }
    /** The engine's KV cache precision (fixed at construction). */
    kv::KvType kv_type() const { return kv_type_; }

  private:
    /** What the worker last published for a watched request. */
    struct Watch {
        std::size_t generated = 0;
        bool terminal = false;
        int waiters = 0;
    };
    /** A followed request: its progress not yet taken. */
    struct Follow {
        View pending;
        std::size_t tokens = 0;    ///< generated tokens queued so far
        std::size_t logprobs = 0;  ///< logprob entries queued so far
        bool changed = false;
        bool terminal = false;
    };
    /** Registers a waiter on a request's progress for its scope. */
    class WatchScope;

    /** Queues id's progress since the last queue into f (call with mu_
     *  and pmu_ held). @returns Whether anything was queued. */
    bool queue_locked(std::uint64_t id, Follow& f) const;

    void run();
    View snapshot_locked(std::uint64_t id) const;
    /** Takes mu_ through the read_waiters_ turnstile, so the worker
     *  hands it over after at most one step. */
    std::unique_lock<std::mutex> lock_turn();
    /** Publishes the watched requests' progress (call with mu_ held)
     *  and wakes their waiters when any changed. */
    void publish_locked();
    /** Reads the engine's gauges into stats_ (call with mu_ held):
     *  counters the engine keeps, so O(1) per turn. */
    void refresh_stats_locked();
    /**
     * Sleeps until the worker has published more than n_seen tokens or
     * a terminal state for id, or until `until` (time_point::max()
     * waits without limit). The caller holds a WatchScope for id.
     */
    void wait_watch(std::uint64_t id, std::size_t n_seen,
                    std::chrono::steady_clock::time_point until);
    /** release() with mu_ held. @returns Whether the request is gone. */
    bool release_locked(std::uint64_t id);
    /** Applies the posted ops (call with mu_ held). */
    void apply_posts_locked();
    /** Wakes the worker if it is parked, or makes its next park return
     *  at once: call after any change that may give it work. */
    void wake();

    /** A posted cancel and/or release (post()). */
    struct Post {
        std::uint64_t id;
        bool cancel;
        bool release;
    };

    std::mutex mu_;
    /** run_on_worker's queue, under mu_. */
    std::deque<std::packaged_task<void()>> tasks_;
    /** post()'s queue, under its own mutex so a post never waits for a
     *  step. Lock order: mu_ before posts_mu_. */
    std::mutex posts_mu_;
    std::vector<Post> posts_;
    /**
     * Where the idle worker parks (i#1752): no step holds park_mu_, so a
     * waker takes it at once. wake_ is set by every waker and cleared by
     * the worker when it parks, so a wake that comes before the park is
     * not lost. Lock order: nothing takes mu_ while holding park_mu_.
     */
    std::mutex park_mu_;
    std::condition_variable park_cv_;
    bool wake_ = false;
    /** Runs after posted releases dropped requests (under mu_). */
    ReleaseHook release_hook_;
    /** The ids one apply_posts_locked dropped, for the hook (under mu_). */
    std::vector<std::uint64_t> released_ids_;
    /** set_step_delay_for_test, in ms (0: none). */
    std::atomic<long long> step_delay_ms_{0};
    /**
     * Progress publication, apart from mu_ so a waiter never sleeps on
     * the engine mutex (whose relock races the worker's). Lock order:
     * mu_ before pmu_; nothing holds pmu_ while taking mu_.
     */
    std::mutex pmu_;
    std::condition_variable progress_cv_;
    std::unordered_map<std::uint64_t, Watch> watched_;
    /** Followed requests (follow()), under pmu_. */
    std::unordered_map<std::uint64_t, Follow> followed_;
    /** stats_snapshot()'s copy, under pmu_. */
    Stats stats_;
    /** Runs after a publish that queued follow progress (under mu_). */
    ProgressHook progress_hook_;
    /** The ids one publish queued, for the hook (under mu_). */
    std::vector<std::uint64_t> queued_ids_;
    /**
     * Count of client threads currently trying to acquire mu_ for a
     * read (view/wait_progress/wait_done/stats). The worker checks it
     * between step()s and yields mu_ until pending readers have been
     * serviced, so a reader is never starved behind a whole generation
     * on the unfair std::mutex -- it waits at most one step().
     */
    std::atomic<int> read_waiters_{0};
    engine::Engine engine_;
    kv::KvType kv_type_;
    bool stop_ = false;
    // Before worker_, which reads them as it starts.
    std::function<void()> thread_init_;
    std::unique_ptr<sys::ThreadPool> pool_;
    std::thread worker_;
};

}  // namespace locus::server
