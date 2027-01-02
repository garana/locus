#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "locus/engine/disk_prefix_store.hpp"
#include "locus/engine/disk_prefix_worker.hpp"
#include "locus/engine/metrics.hpp"
#include "locus/engine/prefix_cache.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/sampling.hpp"
#include "locus/model/speculative.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::engine {

/** Lifecycle of a generation request. */
enum class Status {
    kWaiting,
    /** Admitted; its cached prefix is being read from the disk tier
     * (i#416) into its blocks. Joins prefill when the read ends. */
    kLoading,
    kRunning,
    kDone,
    kFailed,
    /** Stopped early by cancel() (e.g. the client disconnected)
     * rather than reaching EOS/max or erroring. Terminal. */
    kCancelled,
};

/**
 * @returns true for a terminal status -- the request will never be
 * stepped again (kDone, kFailed, kCancelled). The single source of
 * truth so every runnable/terminal check accounts for every state.
 */
inline bool is_terminal(Status s) {
    return s == Status::kDone || s == Status::kFailed ||
           s == Status::kCancelled;
}

/** Per-request logprobs configuration (default: disabled). */
struct LogprobsOpt {
    bool enabled = false;
    /** Alternatives to record per token, highest-probability first. */
    std::uint32_t top = 0;
};

/** Chosen token's log-probability plus its top alternatives. */
struct LogprobEntry {
    tok::TokenId token = 0;
    float logprob = 0.0f;
    std::vector<model::TokenLogprob> top;
};

/** One generation request and its progress. */
struct Request {
    std::uint64_t id = 0;
    std::vector<tok::TokenId> prompt;
    std::uint32_t max_new_tokens = 0;
    std::vector<tok::TokenId> generated;
    Status status = Status::kWaiting;
    std::string error;

    /** Sampling parameters (default: greedy/argmax). */
    model::SamplingParams sampling;
    /** Per-request RNG (seeded at submit) for stochastic sampling. */
    std::mt19937_64 rng;
    /** Optional constrained-decoding filter (e.g. JSON grammar). */
    std::unique_ptr<model::TokenConstraint> constraint;
    /** Logprobs request (disabled by default). */
    LogprobsOpt logprobs_opt;
    /** Prefix-cache scope (i#1748): reuse only this scope's prefixes. */
    std::uint64_t scope = 0;
    /** One entry per generated token when logprobs_opt.enabled. */
    std::vector<LogprobEntry> logprobs;

    /** Cache handle (internal to the engine). */
    kv::PagedKvCache::Seq seq;
    /** Prompt + generated tokens fed through the model so far. */
    std::uint32_t n_fed = 0;
    /** This step's prompt tokens (Engine::share_prefill). */
    std::uint32_t step_share = 0;
    /** Prefill steps in a row this prompt was not fed (aging). */
    std::uint32_t prefill_waits = 0;
    /** Prompt-cache accounting (prefix_cache on). reused = prompt
     * tokens served from a cached KV prefix (skipped prefill), set at
     * adopt time; cached = prompt tokens NEWLY written to the cache at
     * finish (beyond what was reused). Surfaced as the API usage
     * cache_read / cache_creation fields. */
    std::uint32_t reused_prefix_tokens = 0;
    std::uint32_t cached_prefix_tokens = 0;
    /** Speculative decoding: how well this request's drafts pass. */
    model::DraftState spec;
    /** Logits of the last token fed (batched-decode path only,
     * where several sequences' forwards interleave in one step). */
    std::vector<float> logits;

    /** Timestamps for EngineMetrics: submit, first admission (a
     * preempted request keeps its first), first generated token. */
    std::chrono::steady_clock::time_point t_submit{};
    std::chrono::steady_clock::time_point t_admit{};
    std::chrono::steady_clock::time_point t_first{};
};

/**
 * Continuous-batching engine (DESIGN.md 4.2): iteration-level
 * scheduling over the paged cache. Each step() interleaves one
 * decode token per running sequence with a bounded budget of
 * prefill tokens (chunked prefill), admits waiting requests while
 * blocks allow (prompt + decode headroom), and preempts the newest
 * running sequence when the pool runs dry: it recomputes on
 * readmission, or with a disk tier reads its blocks back.
 *
 * Single-threaded by design: callers drive step() from one thread
 * (the M4 server owns that loop).
 */
class Engine {
  public:
    struct Config {
        /** Pool size in blocks; 0 = one full context window. */
        std::uint32_t n_blocks = 0;
        /** KV-cache storage precision (DESIGN.md R14). kF32 default
         * (exact); kF16 (opt-in, #105) halves the cache and runs on
         * the Vulkan GPU path; kQ8/kQ4 shrink it further (Vulkan
         * decodes them for GQA only, token by token). */
        kv::KvType kv_type = kv::KvType::kF32;
        /** Max prompt tokens prefetched per step across seqs;
         * 0 = the model's preferred chunk (prefill_chunk()). Each
         * prompt is fed in the chunks it gets alone (the whole budget,
         * then its remainder), and the prompts with the shortest
         * remainder go first (i#617), so a short prompt behind a long
         * one is fed on the next step, not after the long prefill. */
        std::uint32_t prefill_budget = 0;
        /** A prompt not fed on this many prefill steps in a row goes
         * first on the next (oldest waiter first), so shorter prompts
         * cannot starve a long one whose chunk needs the whole budget.
         * Steps that skip prefill (decode_share) do not count. */
        std::uint32_t prefill_max_wait = 2;
        /** While a request decodes, every other step feeds no prompt
         * (i#617), so decodes behind a long prompt get a decode-only
         * step at least every second step. The prefill loses the
         * decode-only steps' time, about one decode token's each. */
        bool decode_share = true;
        /** Decode headroom required at admission, in tokens. */
        std::uint32_t decode_headroom = 16;
        /** Cap on simultaneously running sequences. */
        std::uint32_t max_running = 64;
        /** Ingest a prompt in one batched forward when the model
         * supports it (R10); byte-identical to per-token prefill,
         * fewer weight reads. Off falls back to per-token. */
        bool batched_prefill = true;
        /** Decode all running sequences in one batched forward per
         * step (R10 4b) -- the continuous-batching throughput win.
         * Byte-identical to the per-token scheduler. Off keeps the
         * per-sequence step(). Default-on since R10's matvec_batch
         * threading fix (07c72f5): measured >= per-token in every
         * regime on both NEON (Pi) and x86/sse4 (vx). Off keeps the
         * per-sequence step(). */
        bool batched_decode = true;
        /** Reuse KV across requests that share a prompt prefix
         * (R12: prefix caching). Byte-exact; off by default. */
        bool prefix_cache = false;
        /** Max cached prompt prefixes (LRU) when prefix_cache is on. */
        std::uint32_t prefix_cache_slots = 32;
        /** Disk tier of the prefix cache (i#416; null = off). Implies
         * prefix_cache. Prefixes evicted from RAM are written back to
         * it, and a prompt whose prefix is longer on disk than in RAM
         * loads it (kLoading) while the other requests step. A
         * preempted sequence's full blocks (prompt and output) are
         * written to it too, and read back on readmission. Its key
         * must match this engine's cache geometry and KV type.
         * Models with per-sequence state outside the KV pool (a DSA
         * indexer, deepseek41) are refused, and so is a model with the
         * MoE hybrid on (i#664). */
        std::shared_ptr<DiskPrefixStore> disk_prefix;
        /** Cap on the bytes of queued write-backs; past it a
         * write-back is dropped, and a preempted sequence's blocks are
         * written at preemption instead (i#642). */
        std::uint64_t disk_write_backlog = 64ull << 20;
        /** Prompt-lookup speculative decoding: draft n-gram tokens
         * from the context and verify them in one batched forward
         * (greedy only). Byte-exact; off by default; uses the
         * per-token scheduler (implies non-batched decode). */
        bool speculative = false;
        /** Trailing n-gram length matched for drafts. */
        std::uint32_t spec_ngram = 3;
        /** Max draft tokens proposed per step. */
        std::uint32_t spec_draft = 8;
        /** Pick each draft's length from the request's accept rate
         * and the measured verify times (model::choose_draft); off
         * drafts spec_draft every time. */
        bool spec_adaptive = true;
        /** Backstop cap on retained TERMINAL request records. The
         * server release()s each record once the client consumes its
         * result; this bounds the leak from ABANDONED requests (an
         * SSE client that disconnects mid-stream never triggers that
         * release), evicting the oldest terminal record past the cap.
         * Records are small post-R2 (heavy buffers already freed).
         * Trade-off: this also bounds how long an UNCONSUMED result is
         * kept -- if more than this many requests finish before a slow
         * client reads its own, that result is evicted and get()/
         * wait_done report "unknown request id" (graceful, not a
         * crash). Raise it to retain unconsumed results longer at the
         * cost of memory. */
        std::uint32_t max_retained_terminal = 1024;
        /** More tokens that end a request, as EOS does, sorted: the
         *  tokenizer's EOG set (i#1955), or a guard's end of turn. */
        std::vector<tok::TokenId> stops;
    };

    /**
     * @param m Loaded model; must outlive the engine.
     * @param eos Token that terminates generation.
     */
    Engine(const model::TransformerModel& m, tok::TokenId eos,
           Config cfg);

    /** Same, with default Config. */
    Engine(const model::TransformerModel& m, tok::TokenId eos);

    /** With a disk tier, writes the RAM prefix cache's entries to it
     *  (blocking, up to its cap) so a restart can read them back. */
    ~Engine();

    /**
     * Enqueues a prompt for generation.
     *
     * @param sampling Sampling params (default greedy/argmax).
     * @param seed RNG seed; 0 draws a nondeterministic one.
     * @param scope The prefix-cache scope (i#1748): a request reuses
     *     cached prefixes (RAM and disk) of its own scope only; 0 is
     *     the shared scope.
     * @returns Request id for get().
     */
    std::uint64_t submit(
        std::vector<tok::TokenId> prompt,
        std::uint32_t max_new_tokens,
        model::SamplingParams sampling = {}, std::uint64_t seed = 0,
        std::unique_ptr<model::TokenConstraint> constraint = nullptr,
        LogprobsOpt logprobs = {}, std::uint64_t scope = 0);

    /**
     * Runs one scheduling iteration.
     *
     * @returns true while waiting or running work remains.
     */
    bool step();

    /** Steps until all submitted requests are done or failed. */
    void run_to_completion();

    /** @returns The request for id, or nullptr. */
    const Request* get(std::uint64_t id) const;

    /**
     * Drops a TERMINAL request record once the client has consumed
     * its result (evict-on-consume). No-op if the id is unknown or
     * still waiting/running. After release, get(id) returns nullptr.
     * @param id Request id from submit().
     */
    void release(std::uint64_t id);

    /**
     * Stops a non-terminal request early: drops it from the wait/run
     * queues, frees its KV blocks, and marks it kCancelled. No-op if
     * the id is unknown or already terminal. A cancelled finish never
     * inserts into the prefix cache (only kDone does). Used when a
     * client disconnects so the engine stops decoding an abandoned
     * request instead of running it to max_tokens.
     * @param id Request id from submit().
     */
    void cancel(std::uint64_t id);

    /** @returns true when nothing is waiting, loading or running. */
    bool idle() const {
        return waiting_.empty() && running_.empty() && loading_.empty();
    }

    /** @returns true while a disk-tier read is in flight (for a
     *  loading request, or one cancelled while loading whose blocks
     *  wait for the read to end); the driver then polls instead of
     *  parking, since a finished read does not wake it. */
    bool loading() const { return !loading_.empty() || !orphans_.empty(); }

    /** Waits until the disk tier's queued reads and writes have run
     *  (tests; no-op without a disk tier). */
    void disk_prefix_drain() {
        if (disk_worker_) {
            disk_worker_->drain();
        }
    }

    /** Prompts whose prefix came from the disk tier, cumulative. */
    std::uint64_t disk_prefix_hits() const { return disk_hits_; }
    /** Prompt positions read from the disk tier, cumulative. */
    std::uint64_t disk_prefix_loaded_tokens() const {
        return disk_loaded_tokens_;
    }
    /** Positions of preempted sequences written to the disk tier
     *  (queued, written at preemption, or already there), cumulative
     *  (i#621, i#642). */
    std::uint64_t disk_prefix_swapped_tokens() const {
        return disk_swapped_tokens_;
    }
    /** Positions of preempted sequences the disk tier refused (its cap
     *  or an I/O error), so they recompute; cumulative (i#642). */
    std::uint64_t disk_prefix_refused_tokens() const {
        return disk_refused_tokens_;
    }
    /** Whether the disk tier closed for this run (disk_open, i#1410). */
    bool disk_prefix_closed() const { return disk_closed_; }

    /** Invoked after each newly sampled token (streaming). */
    std::function<void(const Request&, tok::TokenId)> on_token;

    /**
     * Fails every running request with `why` (frees their blocks).
     * For a step() that threw (a lost GPU, i#589): the requests it was
     * stepping get an error instead of the process ending; waiting
     * ones stay queued.
     * @returns How many requests were failed.
     */
    std::size_t fail_running(const std::string& why);

    std::uint32_t free_blocks() const {
        return cache_.free_blocks();
    }
    std::uint32_t total_blocks() const {
        return cache_.total_blocks();
    }

    /**
     * Reason a fresh prompt of n_prompt tokens can never be served by
     * this engine (empty string = admissible). The whole KV pool may
     * be too small to ever hold prompt + decode headroom, or the
     * prompt may already exceed the context window. Callers reject at
     * submit rather than parking an unsatisfiable request that would
     * otherwise sit in the wait queue forever.
     * @param n_prompt Prompt length in tokens.
     * @returns A human-readable reason, or "" when the request fits.
     */
    std::string admit_error(std::uint32_t n_prompt) const;

    /**
     * @returns true when step() has work it can make progress on
     * right now: a running request, or a waiting request whose blocks
     * fit the currently free pool. The driver parks its worker on
     * this instead of busy-spinning when the only backlog is a
     * request too large for the pool.
     */
    bool has_runnable_work() const;

    /** Prompt positions served from the prefix cache (skipped
     * prefill), cumulative. 0 when prefix_cache is off. */
    std::uint64_t prefix_reused_tokens() const {
        return prefix_reused_tokens_;
    }

    /** Draft tokens accepted by speculative verify, cumulative. */
    std::uint64_t spec_accepted_tokens() const {
        return spec_accepted_;
    }
    /** Speculative verify forwards run, cumulative. */
    std::uint64_t spec_steps() const { return spec_steps_; }
    /** Draft tokens verified, accepted or not, cumulative. */
    std::uint64_t spec_drafted_tokens() const { return spec_drafted_; }
    /** Verify forwards by draft length: entry n counts the verifies
     * of n draft tokens, cumulative. */
    const std::vector<std::uint64_t>& spec_draft_counts() const {
        return spec_drafts_;
    }
    /** Timing and scheduler metrics; safe to read from any thread
     * without the lock that serializes step(). */
    const EngineMetrics& metrics() const { return metrics_; }

  private:
    /** One scheduling iteration (step() times it). */
    bool step_once();
    /** Adds a completed request's phase times to metrics_. */
    void observe_done(const Request& r);
    /** Feeds up to `budget` tokens of r; samples when caught up. */
    void advance(Request& r, std::uint32_t& budget);
    /** Sets every running request's step_share: the prompts still
     * prefilling, the aged ones (prefill_max_wait) first, then the
     * shortest remainder first, each its whole-budget
     * chunk or its whole remainder while the budget lasts (the chunks
     * it gets alone); 0 for the others, and for all of them on every
     * other step while a request decodes (decode_share). */
    void share_prefill();
    /** decode_share: whether this step skipped prefill. */
    bool skip_prefill_ = false;

    /** One iteration with cross-sequence batched decode (R10 4b):
     * prefill -> sample -> one forward_batch_decode for every
     * running sequence with a pending token. */
    bool step_batched();
    /** Feeds r's remaining PROMPT (batched or per-token) into
     * r.logits without sampling; used by step_batched's prefill
     * phase. @returns false if r finished (context overflow). */
    bool prefill_only(Request& r, std::uint32_t& budget);
    /** Samples the next token for r from r.logits, appends it, and
     * finishes r on EOS / max. @returns the sampled token. */
    void sample_from(Request& r, std::span<float> logits);
    /** Tries to admit the FCFS-front waiting request. Adopts its
     * cached prefix first so the pinned prefix cannot be evicted to
     * make room for its own (now smaller) tail; evicts other cache
     * entries only if the tail still does not fit. @returns true if
     * admitted (moved to running_), false if it cannot fit now (the
     * caller must stop admitting to keep FCFS order). */
    bool try_admit_front();
    /** Ensures r.seq can grow by n_more tokens, reclaiming reusable
     * prefix-cache blocks if the pool is otherwise full. A reclaimed
     * prefix entry is only a recomputable cache miss -- strictly
     * cheaper than preempting a running peer -- so decode/prefill
     * growth tries this before preempt/fail, mirroring admission,
     * which already evicts the prefix cache before rejecting.
     * @returns whether the growth now fits. */
    bool reclaim_and_grow(Request& r, std::uint32_t n_more);
    /** Releases r's blocks and moves it back to the wait queue. */
    void preempt(std::uint64_t victim_id);
    void finish(Request& r, Status s, std::string error = "");
    /** @returns Blocks needed to hold n tokens. */
    std::uint32_t blocks_for(std::uint32_t n_tokens) const;
    /** Adopts the longest cached prompt prefix into a fresh request
     * (prefix_cache on), advancing n_fed past the shared blocks. */
    void try_adopt(Request& r);
    /** One prompt-lookup speculative-decode step: verifies drafts in
     * a single batched forward, appending the accepted prefix plus a
     * correction/bonus. @returns false if it could not run (capacity
     * / overflow) so the caller uses the per-token path. */
    bool spec_decode_step(Request& r);
    /** Counts the KV blocks in use by state into metrics_ (each block
     * once: prefilling, else decoding, else cached). */
    void count_block_states();
    /** Starts reading r's prefix from the disk tier when it holds more
     * blocks than the RAM cache gave r. @returns true when r is now
     * kLoading (moved from the wait queue to loading_). */
    bool try_disk_load(Request& r);
    /** Moves finished disk reads' requests to running (or releases a
     * cancelled one's blocks). */
    void absorb_disk_loads();
    /** PrefixCache::on_evict and preempt(): queues the prefix's blocks
     * for the disk tier unless it is already there. @returns false
     * when nothing was written or queued (no blocks, or the backlog
     * cap). */
    bool write_back(std::span<const tok::TokenId> key,
                    const std::vector<kv::BlockId>& blocks,
                    std::uint64_t scope);
    /** @returns false, from then on, once this run computes K/V another
     * way than the store's key says (i#1410): the CUDA prefill GEMM
     * went off or on (cuda_gemm_changes moved), or the KV mirror that
     * device attention read was dropped. The disk tier is then neither
     * read nor written. */
    bool disk_open();
    /** @returns The first n tokens of r's context: prompt, then the
     *  output so far. */
    std::vector<tok::TokenId> context_of(const Request& r,
                                         std::uint32_t n) const;

    /** @returns true when t ends a request: EOS or one of cfg_.stops. */
    bool ends(tok::TokenId t) const {
        return t == eos_ ||
               std::binary_search(cfg_.stops.begin(), cfg_.stops.end(), t);
    }

    const model::TransformerModel& model_;
    tok::TokenId eos_;
    Config cfg_;
    kv::PagedKvCache cache_;
    model::TransformerModel::Workspace ws_;
    std::vector<float> logits_;
    /** n * n_vocab scratch for the batched-decode step. */
    std::vector<float> batched_logits_;

    /** All live requests keyed by id. Terminal records linger until
     * the client consumes them (release) or the cap evicts them; a
     * monotonic next_id_ means ids are never reused, so a stale id
     * can never alias a different request. */
    std::unordered_map<std::uint64_t, std::unique_ptr<Request>>
        requests_;
    std::uint64_t next_id_ = 0;
    /** Terminal ids in the order they finished, for oldest-first cap
     * eviction. May hold already-released (erased) ids; enforcement
     * skips them lazily. */
    std::deque<std::uint64_t> terminal_fifo_;
    std::deque<std::uint64_t> waiting_;
    std::vector<std::uint64_t> running_;

    std::unique_ptr<PrefixCache> prefix_cache_;
    std::uint64_t prefix_reused_tokens_ = 0;
    std::uint64_t spec_accepted_ = 0;
    std::uint64_t spec_steps_ = 0;
    std::uint64_t spec_drafted_ = 0;
    std::vector<std::uint64_t> spec_drafts_;
    /** Forward times by draft length (model::choose_draft). */
    model::DraftCost spec_cost_;
    /** Tokens the model computed in the current step. */
    std::uint32_t step_tokens_ = 0;
    /** One state per pool block, reused by count_block_states. */
    std::vector<std::uint8_t> block_state_;
    EngineMetrics metrics_;

    /** Requests in kLoading, in admission order. */
    std::vector<std::uint64_t> loading_;
    /** Blocks of requests cancelled while loading: the read still
     * writes them, so they are released when it ends. */
    std::unordered_map<std::uint64_t, kv::PagedKvCache::Seq> orphans_;
    std::uint64_t disk_hits_ = 0;
    std::uint64_t disk_loaded_tokens_ = 0;
    std::uint64_t disk_swapped_tokens_ = 0;
    std::uint64_t disk_refused_tokens_ = 0;
    bool disk_closed_ = false;
    /** The model runs on CUDA (disk_open reads the GEMM switch). */
    bool disk_cuda_ = false;
    // After cache_: destroyed first, so a read in flight finishes
    // before the pool it writes goes away.
    std::unique_ptr<DiskPrefixWorker> disk_worker_;
};

}  // namespace locus::engine
