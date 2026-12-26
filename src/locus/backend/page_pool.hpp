#pragma once

#include "locus/backend/pool_env.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace locus::backend {

/** A pool page's key (i#1769): the host pointer and the bytes copied
 *  from it, so a row view of a weight (same pointer, fewer bytes) and
 *  the whole weight are separate pages. */
struct PageKey {
    const void* host = nullptr;
    std::size_t bytes = 0;
    bool operator==(const PageKey&) const = default;
};

struct PageKeyHash {
    std::size_t operator()(const PageKey& k) const noexcept {
        return std::hash<const void*>{}(k.host) ^
               (std::hash<std::size_t>{}(k.bytes) * 0x9e3779b97f4a7c15ull);
    }
};

/**
 * Device weight pool (R8-GPU pager). Caches one device buffer per
 * weight, keyed by host pointer, so a weight is uploaded once and
 * reused across tokens under a byte budget with LRU eviction.
 * acquire() pins the page for the duration of a matvec so a
 * concurrent call cannot evict a weight in use; release() unpins.
 * A weight larger than the whole budget, or when every resident page
 * is pinned, returns nullptr so the caller uses an uncached per-call
 * upload, which keeps the result right on tiny-VRAM hosts. The pool
 * holds the source (quantized) bytes; the kernels dequantize
 * on-device.
 *
 * prefetch() (phase 3) uploads a weight asynchronously on a dedicated
 * non-blocking stream so the copy overlaps the default-stream compute
 * of the current layer/expert; acquire() then waits on that copy's
 * event before handing the pointer to the kernel.
 *
 * Lifetime: a page is keyed by (host address, size) and never compared
 * with the host bytes again, so it trusts that an address keeps its
 * bytes. So the pool makes a page only for bytes whose end it is told
 * of (i#1837): bytes inside one live file mapping (Dev::mapped), whose
 * pages the unmap hook drops (release_range(), i#1164), or inside a
 * range its owner registered (register_range(), a PoolClaim), whose
 * pages unregister_range() drops. Other bytes (a heap buffer that may
 * be freed and its address reused) are refused: acquire() returns
 * nullptr and the caller copies them for that call, slow but right
 * (counted in unpooled()). The check runs only on a miss, before a
 * page is made; a hit needs none, as a page was allowed when it was
 * made and both ends of its range drop it. A smaller request at a
 * resident address is served from that bigger page (a row view,
 * i#1769), so this rule covers it too.
 *
 * Lock order: mu_ is the innermost lock. Dev::mapped (the sys mapping
 * list's lock) is called with mu_ released, and the unmap hook calls
 * release_range with no sys lock held, so no cycle is possible.
 *
 * The device calls go through `Dev` (i#1714), so the logic is tested
 * without a GPU (tests/test_page_pool.cpp); the CUDA backend's Dev is
 * CudaDev in cuda_matvec.cu. The comments name the CUDA calls each Dev
 * call stands for. This header includes no CUDA header.
 *
 * @tparam Dev Default-constructible; its calls may run from several
 *     threads at once, with or without mu_ held. It supplies:
 *     - `Stream`, `Event`: copy stream and event handles; a
 *       value-initialized one (`Stream{}`, `Event{}`) is "none".
 *     - `CopyScope`: built from a Stream around a queued copy (the
 *       CUDA profiler's "prefetch" scope).
 *     - `static constexpr const char* kName`: the stats line's tag.
 *     - `bool malloc(void** p, std::size_t bytes)` (cudaMalloc),
 *       `void free(void* p)` (cudaFree).
 *     - `bool copy(void* d, const void* h, std::size_t bytes)`
 *       (cudaMemcpy, host to device).
 *     - `void stream_create(Stream* s)` (a non-blocking stream).
 *     - `bool event_create(Event* ev)`, `bool event_record(Event,
 *       Stream)`, `void event_sync(Event)`, `void event_destroy(Event)`.
 *     - `bool copy_async(void* d, const void* h, std::size_t bytes,
 *       Stream s)` (cudaMemcpyAsync, host to device).
 *     - `bool mem_info(std::size_t* free_b, std::size_t* total_b)`
 *       (cudaMemGetInfo), `void device_sync()` (cudaDeviceSynchronize).
 *     - `void bind_check(int& device)`: binds the pool to the current
 *       device on its first access (device < 0), else throws when the
 *       current device is another one.
 *     - `void before_budget_read()`: runs before init_budget reads the
 *       free memory (CUDA makes the prefill GEMM's handle there).
 *     - `void note_used(std::size_t used)`: the weights gauge.
 *     - `void set_tight(bool on)`, `void clear_kv_off()`: the prefill
 *       GEMM switches expect() and the resets move.
 *     - `void on_destroy()`, `bool stats_on()`: run by the destructor,
 *       which prints the stats line when stats_on() is true.
 *     - `bool mapped(const void* p, std::size_t n)`: whether [p, p+n)
 *       lies in one live file mapping (sys::in_file_mapping); called
 *       with mu_ released. `std::uint64_t map_gen()`: a count that
 *       moves on each map and unmap (sys::mapping_generation), so a
 *       mapped() answer is cached while it holds.
 *     - `void log_unpooled(std::size_t bytes)`: the first refused
 *       weight of the pool's life (once), with mu_ released.
 */
template <class Dev>
class PagePool {
  public:
    using Stream = typename Dev::Stream;
    using Event = typename Dev::Event;

    /**
     * @returns The device copy of `bytes` from `host`, its page pinned,
     *     or nullptr if it cannot be cached (too big, every page
     *     pinned, or bytes the pool may not keep: see Lifetime above,
     *     counted in unpooled()). The page is the exact one
     *     ({host, bytes}) when resident; else a pinned page of the
     *     same pointer with more bytes, whose first `bytes` are the
     *     same data (a row view of a weight is a prefix of it: pages
     *     are byte copies, see cover_locked); else a new page uploaded
     *     now, after the unpinned pages of that pointer at other sizes
     *     are dropped (drop_others_locked).
     * @param pinned Takes the key of the page that was pinned; pass it
     *     to release() (i#1769).
     */
    const void* acquire(const void* host, std::size_t bytes,
                        PageKey& pinned) {
        std::unique_lock<std::mutex> lk(mu_);
        bind_check_locked();
        if (budget_ == 0) {
            init_budget();
        }
        const std::uint64_t now = ++clock_;
        const PageKey want{host, bytes};
        int mapped = -1;  // Dev::mapped for this call: -1 not asked yet
        for (;;) {
            // The exact page first (the hot path: no ordered-map walk),
            // then a bigger page of the same pointer (i#1769).
            PageKey k = want;
            if (!table_.contains(k) && !cover_locked(host, bytes, k)) {
                // A miss: an unpinned page of this pointer at another
                // size may be a freed buffer's (a heap vector's address
                // reused), so it goes, as before i#1769; then upload.
                Retire stale;
                drop_others_locked(want, stale);
                if (!stale.empty()) {
                    retire_unlocked(lk, stale);
                    continue;  // mu_ was released: look again
                }
                // May these bytes have a page (i#1837)? Only on a miss,
                // and the cheap checks first: a weight too big for any
                // budget streams anyway (alloc), then the registered
                // ranges, then the mapping answer (cached per key).
                if (bytes > std::max(budget_, cap_) ||
                    registered_locked(host, bytes)) {
                    break;
                }
                if (mapped < 0) {
                    mapped = cached_mapped_locked(want);
                }
                if (mapped < 0) {
                    ask_mapped(lk, want, mapped);
                    continue;  // mu_ was released: look again
                }
                if (mapped == 0) {
                    refuse_unlocked(lk, bytes);
                    return nullptr;  // the caller's per-call copy
                }
                break;
            }
            Page& pg = table_.at(k);
            if (pg.loading) {
                // Another thread's upload of this page (or its wait for
                // a prefetch copy) runs unlocked (i#1751): wait for it,
                // then look again (the page, or a miss when that upload
                // failed and the page is gone).
                cv_.wait(lk, [&] {
                    const auto j = table_.find(k);
                    return j == table_.end() || !j->second.loading;
                });
                continue;
            }
            pg.last_use = now;
            pg.pins++;
            hits_++;
            pinned = k;
            if (!pg.inflight) {
                return pg.dptr;
            }
            // A prefetch copy in flight: this thread owns the wait
            // (loading keeps others on cv_ and keeps the page from
            // eviction) and waits for the event with mu_ released.
            pg.loading = true;
            const Event ev = pg.ev;
            void* const d = pg.dptr;
            lk.unlock();
            dev_.event_sync(ev);
            dev_.event_destroy(ev);
            lk.lock();
            // The pin and loading keep the page in the table: eviction,
            // drop and release_range skip it, and reset waits for
            // loading pages first.
            Page& p = table_.at(k);
            p.ev = Event{};
            p.inflight = false;
            p.loading = false;
            cv_.notify_all();
            return d;
        }
        void* dptr = alloc(lk, bytes);  // may release mu_ for a while
        if (dptr == nullptr) {
            return nullptr;  // too big / all pinned: caller demand path
        }
        PageKey other = want;
        if (table_.contains(want) || cover_locked(host, bytes, other)) {
            // Another thread put a page that serves this call while mu_
            // was released: give back this one and use the demand copy
            // for this call (rare: two first uses at once).
            used_ -= bytes;
            note_used();
            lk.unlock();
            dev_.free(dptr);
            return nullptr;
        }
        upload_bytes_ += bytes;
        misses_++;
        Page fresh{dptr, bytes, now, 1, Event{}, false};
        fresh.loading = true;
        insert_locked(want, fresh);
        lk.unlock();
        // The upload runs with mu_ released (i#1751), so other threads'
        // acquires of resident weights do not wait behind it.
        const bool ok = upload(dptr, host, bytes);
        lk.lock();
        const auto it = table_.find(want);  // reset waits for loading
        if (!ok) {
            // Erase the page and wake its waiters: they miss and take
            // their demand copy, never a page without its bytes.
            if (it != table_.end() && it->second.dptr == dptr) {
                used_ -= bytes;
                note_used();
                erase_locked(it);
            }
            cv_.notify_all();
            lk.unlock();
            dev_.free(dptr);
            return nullptr;
        }
        if (it != table_.end() && it->second.dptr == dptr) {
            it->second.loading = false;
        }
        cv_.notify_all();
        pinned = want;
        return dptr;
    }

    /** Fire-and-forget async upload into the pool (Ops.prefetch). */
    void prefetch(const void* host, std::size_t bytes) {
        std::unique_lock<std::mutex> lk(mu_);
        bind_check_locked();
        if (budget_ == 0) {
            init_budget();
        }
        const std::uint64_t now = ++clock_;
        const PageKey want{host, bytes};
        // Resident or in flight, as the exact page or a bigger one of
        // the same pointer (i#1769): only refresh its LRU stamp.
        if (PageKey k = want;
            table_.contains(k) || cover_locked(host, bytes, k)) {
            table_.at(k).last_use = now;
            return;
        }
        // A miss: drop a possible freed buffer's pages first, as acquire
        // does (the checks after alloc look at the table again).
        Retire stale;
        drop_others_locked(want, stale);
        retire_unlocked(lk, stale);
        // Bytes the pool may not keep get no page (i#1837); the matvec
        // copies them for its call (not counted here: it counts them).
        if (!registered_locked(host, bytes)) {
            int mapped = cached_mapped_locked(want);
            if (mapped < 0) {
                ask_mapped(lk, want, mapped);  // the checks below look
            }                                  // at the table again
            if (mapped == 0 && !registered_locked(host, bytes)) {
                return;
            }
        }
        ensure_stream();
        void* dptr = alloc(lk, bytes);  // may release mu_ for a while
        PageKey other = want;
        if (dptr == nullptr || table_.contains(want) ||
            cover_locked(host, bytes, other)) {
            // No room now (matvec will demand-load it), or another
            // thread put a page that serves it while mu_ was released.
            if (dptr != nullptr) {
                used_ -= bytes;
                note_used();
                lk.unlock();
                dev_.free(dptr);
            }
            return;
        }
        // Reserved as loading, then the copy is queued with mu_
        // released (i#1751): a copy from pageable memory can block the
        // host while it stages.
        Page fresh{dptr, bytes, now, 0, Event{}, false};
        fresh.loading = true;
        insert_locked(want, fresh);
        const Stream stream = stream_;
        lk.unlock();
        Event ev{};
        bool queued = false;
        if (stream != Stream{} && dev_.event_create(&ev)) {
            // The copy stream: timed on its own, so a copy that runs
            // beside a kernel shares that time with it (i#1394).
            const typename Dev::CopyScope prof(stream);
            queued = upload_hook_.load() == nullptr &&
                     dev_.copy_async(dptr, host, bytes, stream) &&
                     dev_.event_record(ev, stream);
        }
        bool ok = queued;
        if (!queued) {
            // Async path unavailable: a synchronous upload keeps the
            // page valid and reusable.
            if (ev != Event{}) {
                dev_.event_sync(ev);  // a recorded event may run
                dev_.event_destroy(ev);
                ev = Event{};
            }
            ok = upload(dptr, host, bytes);
        }
        lk.lock();
        Page& p = table_.at(want);  // loading: nobody erases it
        if (!ok) {
            used_ -= bytes;
            note_used();
            erase_locked(table_.find(want));
            cv_.notify_all();
            lk.unlock();
            dev_.free(dptr);
            return;
        }
        upload_bytes_ += bytes;
        prefetches_++;
        p.ev = ev;
        p.inflight = queued;
        p.loading = false;
        cv_.notify_all();
    }

    /** Unpins the page acquire() pinned. @param pinned acquire()'s key. */
    void release(const PageKey& pinned) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = table_.find(pinned);
            it != table_.end() && it->second.pins > 0) {
            it->second.pins--;
        }
    }

    /** Frees every page of `host` now, of any size (Ops.evict). A
     *  pinned or loading page stays; LRU frees it later. */
    void drop(const void* host) {
        std::unique_lock<std::mutex> lk(mu_);
        const auto h = by_host_.find(host);
        if (h == by_host_.end()) {
            return;
        }
        Retire freed;
        const std::vector<std::size_t> sizes = h->second;  // erase edits it
        for (const std::size_t b : sizes) {
            const auto it = table_.find(PageKey{host, b});
            if (it == table_.end() || it->second.pins != 0 ||
                it->second.loading) {
                continue;
            }
            freed.add(it->second);  // its copy waited on before the free
            used_ -= it->second.bytes;
            drops_++;
            erase_locked(it);
        }
        note_used();
        lk.unlock();
        freed.run(dev_);
    }

    /**
     * Frees every page whose host address lies in [p, p + n): a mapped
     * model file is going away (sys::add_unmap_hook, i#1164). Its pages
     * would otherwise hold device memory for the rest of the process,
     * and a later mapping at a reused address would be served the old
     * model's copies (pages are keyed by host address). A page still
     * pinned means a kernel may read it, so the device is synchronized
     * first; unmapping a model while it runs is the caller's bug.
     * The hook runs on whatever thread unmaps the file, whose CUDA
     * device may never have been set (cuda_set_device is per thread):
     * with one GPU that is device 0 anyway, but once several GPUs share
     * the process (i#924) cudaFree and cudaDeviceSynchronize here need
     * the pool's device_ set first. A page whose upload runs (loading)
     * is waited for first: its copy reads the mapping going away.
     */
    void release_range(const void* p, std::size_t n) {
        std::unique_lock<std::mutex> lk(mu_);
        const auto* lo = static_cast<const char*>(p);
        release_range_locked(lk, lo, lo + n, false);
    }

    /**
     * Lets the pool keep pages of the bytes in [p, p + n), which the
     * caller owns and keeps unchanged until unregister_range(p, n)
     * (i#1837; PoolClaim does both). A range inside one live file
     * mapping needs none: nothing is recorded and false is returned.
     * The same range again counts once more (unregister it as often);
     * a range that overlaps another registered one but is not the
     * same is refused (false), so its bytes outside the other stay
     * unpooled. Dev::mapped runs before mu_ is taken (lock order).
     * @returns Whether the range was recorded.
     */
    bool register_range(const void* p, std::size_t n) {
        if (p == nullptr || n == 0 || dev_.mapped(p, n)) {
            return false;
        }
        const auto* lo = static_cast<const char*>(p);
        const char* hi = lo + n;
        std::lock_guard<std::mutex> lk(mu_);
        auto next = regs_.lower_bound(lo);
        if (next != regs_.end() && next->first == lo &&
            next->second.end == hi) {
            next->second.refs++;
            return true;
        }
        if ((next != regs_.end() && next->first < hi) ||
            (next != regs_.begin() && std::prev(next)->second.end > lo)) {
            return false;  // overlaps another range
        }
        regs_.emplace(lo, Reg{hi, 1});
        return true;
    }

    /**
     * Ends one register_range(p, n) of this exact range; at the last
     * one, frees every page that lies wholly in it, as an unmap does
     * (a pinned page waits for the device first). Call it before the
     * bytes are freed or changed, and not while a matvec uses them.
     * A range never recorded is a no-op.
     * @returns Whether a recorded range was found.
     */
    bool unregister_range(const void* p, std::size_t n) {
        const auto* lo = static_cast<const char*>(p);
        const char* hi = lo + n;
        std::unique_lock<std::mutex> lk(mu_);
        const auto it = regs_.find(lo);
        if (it == regs_.end() || it->second.end != hi) {
            return false;
        }
        if (--it->second.refs > 0) {
            return true;
        }
        regs_.erase(it);
        release_range_locked(lk, lo, hi, true);
        return true;
    }

    /**
     * Whether [p, p + n) lies wholly in one registered range (i#1844);
     * a range that overlaps one only in part is not. Takes mu_ and
     * releases it, so a caller may then acquire().
     * @returns Whether the pool may keep pages of these bytes as a
     *  registered range.
     */
    bool registered(const void* p, std::size_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        return registered_locked(p, n);
    }

    /** @returns The acquires refused because their bytes may not have
     *  a page (i#1837), since the pool was made. */
    std::uint64_t unpooled() {
        std::lock_guard<std::mutex> lk(mu_);
        return unpooled_;
    }

  private:
    /**
     * release_range's work, with mu_ held by `lk` (released while the
     * freed pages are freed). Frees the pages whose pointer lies in
     * [lo, hi); with `whole`, only those whose bytes end by hi too.
     */
    void release_range_locked(std::unique_lock<std::mutex>& lk,
                              const char* lo, const char* hi, bool whole) {
        if (table_.empty()) {
            return;
        }
        // The pages whose pointer lies in [lo, hi), through the ordered
        // index: O(log n + pages in range) per unmap (i#1769).
        const auto range_keys = [&] {
            std::vector<PageKey> keys;
            for (auto h = by_host_.lower_bound(lo);
                 h != by_host_.end() &&
                 static_cast<const char*>(h->first) < hi;
                 ++h) {
                const auto* at = static_cast<const char*>(h->first);
                for (const std::size_t b : h->second) {
                    if (!whole || b <= static_cast<std::size_t>(hi - at)) {
                        keys.push_back(PageKey{h->first, b});
                    }
                }
            }
            return keys;
        };
        cv_.wait(lk, [&] {
            for (const PageKey& k : range_keys()) {
                if (table_.at(k).loading) {
                    return false;
                }
            }
            return true;
        });
        bool pinned = false;
        Retire freed;
        for (const PageKey& k : range_keys()) {
            const auto it = table_.find(k);
            pinned = pinned || it->second.pins != 0;
            freed.add(it->second);  // its copy waited on before the free
            used_ -= it->second.bytes;
            drops_++;
            erase_locked(it);
        }
        note_used();
        lk.unlock();
        if (pinned) {
            dev_.device_sync();
        }
        freed.run(dev_);
    }

  public:
    /** @returns The pages resident and their bytes (tests). */
    std::pair<std::size_t, std::size_t> resident() {
        std::lock_guard<std::mutex> lk(mu_);
        return {table_.size(), used_};
    }

    /** Sets the byte budget; 0 takes it from free VRAM again (tests). */
    void set_budget(std::size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        budget_ = bytes;
        cap_ = bytes;
        expect_ = 0;  // a new budget forgets what the models expected
        claims_.clear();
        dev_.set_tight(false);
        dev_.clear_kv_off();
        if (budget_ == 0) {
            init_budget();
        }
    }

    /** @returns The bytes uploaded into pages so far (tests). */
    std::uint64_t uploaded() {
        std::lock_guard<std::mutex> lk(mu_);
        return upload_bytes_;
    }

    /** The pool's counters (tests; the destructor prints them). */
    struct Stats {
        std::uint64_t hits = 0, misses = 0, evictions = 0, drops = 0;
        std::uint64_t prefetches = 0;
        /** Allocs declined to keep a cycle's set (the cold rule). */
        std::uint64_t streams = 0;
        /** Acquires refused: bytes the pool may not keep (i#1837). */
        std::uint64_t unpooled = 0;
    };

    /** @returns The counters now (tests). */
    Stats stats() {
        std::lock_guard<std::mutex> lk(mu_);
        return Stats{hits_,       misses_,  evictions_, drops_,
                     prefetches_, streams_, unpooled_};
    }

    /** @returns The device calls (tests reach a fake device's counts). */
    Dev& dev() { return dev_; }

    /** @returns The byte budget (Ops.pool_budget). */
    std::size_t budget() {
        std::lock_guard<std::mutex> lk(mu_);
        bind_check_locked();
        if (budget_ == 0) {
            init_budget();
        }
        return budget_;
    }

    /**
     * The model's weight bytes (Ops.pool_expect, i#1407). The 80% budget
     * leaves about a fifth of the free VRAM for scratch, which on a small
     * card is more than the scratch needs: Llama 3.2 1B Q8_0 (1.25 GB)
     * missed a 1.14 GB budget on a 2 GB card by 115 MB and streamed its
     * head every step. When the card holds the weights and kScratchFloor
     * besides, the budget rises to them. LOCUS_GPU_POOL_MB still rules.
     */
    /** Each live model's claim (`owner`) counts, and the pool settles on
     *  the largest (i#1436): with two models on one card a forward of
     *  either does not move the budget or the GEMM switch.
     *  @returns true when the fit turned tight (g_gemm_tight set): the
     *  caller frees the cuBLAS handle, outside this lock. */
    bool expect(const void* owner, std::size_t weight_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        bind_check_locked();
        claims_[owner] = weight_bytes;
        return settle_locked();
    }

    /** Drops `owner`'s claim, when its model goes: a smaller model left
     *  gets the GEMM back. @returns as expect. */
    bool forget(const void* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        if (claims_.erase(owner) == 0) {
            return false;
        }
        return settle_locked();
    }

    /** Sets the budget and the GEMM switch for the largest claim, when
     *  it changed. @returns true when the fit turned tight. */
    bool settle_locked() {
        std::size_t weight_bytes = 0;
        for (const auto& [o, b] : claims_) {
            weight_bytes = std::max(weight_bytes, b);
        }
        if (weight_bytes == expect_) {
            return false;
        }
        expect_ = weight_bytes;
        // The flag follows the largest claim now: a smaller model left
        // after a tight one goes gets the GEMM back.
        dev_.set_tight(false);
        dev_.clear_kv_off();
        if (budget_ == 0) {
            init_budget();
        }
        if (sys::env_str("LOCUS_GPU_POOL_MB").has_value() ||
            weight_bytes <= budget_) {
            return false;
        }
        std::size_t free_b = 0, total_b = 0;
        if (!dev_.mem_info(&free_b, &total_b)) {
            return false;
        }
        // Room for pages: what they hold now plus what is free, less the
        // scratch floor.
        const std::size_t room = used_ + free_b;
        if (room >= weight_bytes + kScratchFloor) {
            budget_ = weight_bytes;
            cap_ = std::max(cap_, budget_);
            // A fit this tight leaves no room for the prefill GEMM's
            // handle and scratch beside the forward's buffers: they
            // squeezed them (Llama 1B Q8_0, 167 MB spare: prefill 43
            // tok/s with the GEMM, 138 without). The tile kernels run.
            if (room - weight_bytes < kScratchFloor + kGemmSpare) {
                dev_.set_tight(true);
                return true;
            }
        }
        return false;
    }

    /**
     * Whether `bytes` more of scratch leaves the free VRAM the expected
     * weights not uploaded yet need (i#1407): the prefill GEMM's
     * dequantize buffer (up to kGemmMaxBytes) must not take the room a
     * weight then fails to get, which lowers the budget and streams that
     * weight on every step after. True when nothing is expected.
     */
    bool scratch_room(std::size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (expect_ == 0) {
            return true;
        }
        const std::size_t want = std::min(expect_, budget_);
        const std::size_t left = want > used_ ? want - used_ : 0;
        std::size_t free_b = 0, total_b = 0;
        if (!dev_.mem_info(&free_b, &total_b)) {
            return true;
        }
        // And headroom for the forward's own buffers: without it Llama
        // 1B Q8_0 at a 4096-token KV took the GEMM with 167 MB left and
        // prefilled at 41 tok/s, against 138 with the tile kernel.
        return free_b >= left + bytes + kGemmHeadroom;
    }

    /**
     * Evicts unpinned pages, least recently used first, until `bytes`
     * fit in free device memory with kGemmHeadroom to spare, or none is
     * left to evict (i#1659: a VAE conv's activations on a card the
     * weights fill). An evicted weight uploads again at its next use.
     * @returns Whether `bytes` fit now.
     */
    bool make_room(std::size_t bytes) {
        std::unique_lock<std::mutex> lk(mu_);
        Retire freed;
        for (;;) {
            // The evicted page is freed (unlocked) before free VRAM is
            // read again, or the read would not see it (i#1751).
            retire_unlocked(lk, freed);
            std::size_t free_b = 0, total_b = 0;
            if (!dev_.mem_info(&free_b, &total_b)) {
                return false;
            }
            if (free_b >= bytes + kGemmHeadroom) {
                return true;
            }
            if (!evict_one(freed)) {
                return false;
            }
        }
    }

    /** Frees every resident page and empties the table. For tests:
     *  the pool keys weights by host pointer (valid only while that
     *  buffer is live), so transient test weights whose addresses get
     *  recycled across unrelated cases would otherwise alias. Not used
     *  in inference, where weight pointers are stable for the run. */
    void reset() {
        std::unique_lock<std::mutex> lk(mu_);
        // An upload running unlocked (i#1751) owns its page until it
        // ends; wait for those, then free the rest.
        cv_.wait(lk, [&] {
            for (const auto& [host, pg] : table_) {
                if (pg.loading) {
                    return false;
                }
            }
            return true;
        });
        Retire freed;
        for (auto& [host, pg] : table_) {
            freed.add(pg);
        }
        table_.clear();
        by_host_.clear();
        // The registered ranges stay: their owners (PoolClaim) end them.
        verdicts_.clear();
        cv_.notify_all();  // waiters see their page gone and miss
        freed.run(dev_);  // under mu_: reset is a test call, not a hot path
        used_ = 0;
        expect_ = 0;
        claims_.clear();
        dev_.set_tight(false);
        dev_.clear_kv_off();
        note_used();
        device_ = -1;  // next access re-binds (i#24): a reset may precede
                       // a rebind to a different device; a stale device_
                       // would make bind_check_locked throw spuriously.
    }

    ~PagePool() {
        dev_.on_destroy();
        if (!dev_.stats_on()) {
            return;
        }
        const std::uint64_t tot = hits_ + misses_;
        std::fprintf(
            stderr,
            "[%s] budget=%zuMB resident=%zuMB hits=%llu "
            "misses=%llu hit_rate=%.1f%% prefetches=%llu "
            "evictions=%llu drops=%llu streams=%llu unpooled=%llu "
            "uploaded=%lluMB\n",
            Dev::kName, budget_ >> 20, used_ >> 20,
            static_cast<unsigned long long>(hits_),
            static_cast<unsigned long long>(misses_),
            tot ? 100.0 * static_cast<double>(hits_) /
                      static_cast<double>(tot)
                : 0.0,
            static_cast<unsigned long long>(prefetches_),
            static_cast<unsigned long long>(evictions_),
            static_cast<unsigned long long>(drops_),
            static_cast<unsigned long long>(streams_),
            static_cast<unsigned long long>(unpooled_),
            static_cast<unsigned long long>(upload_bytes_ >> 20));
        // Process exit frees the device; skip cudaFree to avoid
        // ordering issues with CUDA context teardown.
    }

  private:
    struct Page {
        void* dptr;
        std::size_t bytes;
        std::uint64_t last_use;
        int pins;
        Event ev;   // set while an async prefetch is in flight
        bool inflight;
        /** Reserved, its upload running with mu_ released (i#1751):
         *  not evictable; a thread that needs it waits on cv_. */
        bool loading = false;
    };

    /**
     * Pages taken out of the table, freed after mu_ is released
     * (i#1751): cudaFree and cudaEventSynchronize wait for the device,
     * and other threads' acquires of resident pages must not wait
     * behind them. A prefetch event is waited on before its page is
     * freed, so no copy writes into freed memory.
     */
    struct Retire {
        std::vector<void*> ptrs;
        std::vector<Event> evs;
        /** Takes `pg`'s pointer and in-flight event. Caller holds mu_. */
        void add(Page& pg) {
            if (pg.inflight) {
                evs.push_back(pg.ev);
                pg.ev = Event{};
                pg.inflight = false;
            }
            ptrs.push_back(pg.dptr);
        }
        /** Waits and frees. Caller does NOT hold mu_. */
        void run(Dev& dev) {
            for (Event ev : evs) {
                dev.event_sync(ev);
                dev.event_destroy(ev);
            }
            for (void* p : ptrs) {
                dev.free(p);
            }
            evs.clear();
            ptrs.clear();
        }
        bool empty() const { return ptrs.empty() && evs.empty(); }
    };

    /** Runs `r` with mu_ released, then takes mu_ again. */
    void retire_unlocked(std::unique_lock<std::mutex>& lk, Retire& r) {
        if (r.empty()) {
            return;
        }
        lk.unlock();
        r.run(dev_);
        lk.lock();
    }

    /** One host-to-device copy of a page, outside mu_; the test hook
     *  (upload_hook_) runs first and can fail it. */
    bool upload(void* dptr, const void* host, std::size_t bytes) {
        if (const auto hook = upload_hook_.load();
            hook != nullptr && !hook(host)) {
            return false;
        }
        return dev_.copy(dptr, host, bytes);
    }

    void ensure_stream() {
        if (stream_ == Stream{}) {
            dev_.stream_create(&stream_);
        }
    }

    void init_budget() {
        if (const auto b = gpu_pool_mb_env()) {
            budget_ = *b;
        }
        if (budget_ == 0) {
            // CUDA makes the prefill GEMM's cuBLAS handle here, so the
            // free VRAM read below is what is left after it (i#1286).
            dev_.before_budget_read();
            std::size_t free_b = 0, total_b = 0;
            budget_ = dev_.mem_info(&free_b, &total_b)
                          ? free_b / 5 * 4  // ~80% of free VRAM
                          : (std::size_t{512} << 20);
        }
        cap_ = budget_;
    }

    /**
     * Raises a budget that a cudaMalloc failure lowered (alloc) back
     * toward cap_ once the card has room again: the first failure can
     * come while a prefill's GEMM scratch is out, and a budget left at
     * that low point streams the overflow every step after (i#1290).
     * Reads free VRAM at most once a pass over the resident pages.
     */
    void regrow() {
        if (budget_ >= cap_ ||
            clock_ - probe_clock_ <= std::uint64_t{table_.size()}) {
            return;
        }
        probe_clock_ = clock_;
        std::size_t free_b = 0, total_b = 0;
        if (dev_.mem_info(&free_b, &total_b)) {
            budget_ = std::max(budget_,
                               std::min(cap_, used_ + free_b / 5 * 4));
        }
    }

    /**
     * Reserves room (evicting LRU) then cudaMallocs `bytes`; nullptr when
     * it cannot fit, so the caller uploads the weight for that call
     * alone. Updates used_ on success.
     *
     * A dense model reads its weights in the same order every step, a
     * cycle. When that cycle is a little larger than the pool, the LRU
     * page is always the next one the cycle needs, so evicting it misses
     * on every page (i#1286: 14 MB short, 46% hits, 1.3 GB uploaded a
     * step). So a page used within the last two passes over the
     * resident set is not evicted: the weight that does not fit is
     * streamed, and only the overflow moves each step. A cudaMalloc that
     * fails within the budget (the card has less free than the budget
     * assumed) lowers the budget to what is resident, under the same
     * rule, instead of evicting every page and retrying.
     */
    void* alloc(std::unique_lock<std::mutex>& lk, std::size_t bytes) {
        regrow();
        if (bytes > budget_) {
            return nullptr;
        }
        Retire freed;
        while (used_ + bytes > budget_) {
            if (!evict_cold(freed)) {
                retire_unlocked(lk, freed);
                return nullptr;
            }
        }
        // Reserved in used_ while mu_ is released (i#1751): the frees
        // (which wait for the device) and cudaMalloc run unlocked, and
        // the frees come first, so the cudaMalloc sees their memory.
        used_ += bytes;
        note_used();
        void* p = nullptr;
        // Each failure lowers the budget to what is resident, after
        // every eviction too, so it ends at the lowest used_ seen and
        // the page that then fits leaves used_ above it; regrow lifts
        // it back toward cap_ a pass later. The loop ends on a
        // cudaMalloc success or when no cold page is left (streams).
        // One allocation a page (256-byte aligned): the Q4_K / Q5_K
        // lanes read each block's first 16 bytes as one uint4
        // (k4_pair_scales_h), so a page packed at an offset that is not
        // a multiple of 16 would fault the GPU.
        for (;;) {
            lk.unlock();
            freed.run(dev_);
            const bool ok = dev_.malloc(&p, bytes);
            lk.lock();
            if (ok) {
                return p;
            }
            budget_ = std::max<std::size_t>(used_ - bytes, 1);
            if (!evict_cold(freed)) {
                used_ -= bytes;
                note_used();
                retire_unlocked(lk, freed);
                return nullptr;
            }
        }
    }

    /** evict_one when the LRU page is cold: not used within the last
     *  two passes over the resident pages (see alloc). */
    bool evict_cold(Retire& freed) {
        std::uint64_t oldest = UINT64_MAX;
        for (const auto& [host, pg] : table_) {
            if (pg.pins == 0 && !pg.loading) {
                oldest = std::min(oldest, pg.last_use);
            }
        }
        if (oldest == UINT64_MAX ||
            clock_ - oldest <= 2 * std::uint64_t{table_.size()}) {
            streams_++;
            return false;
        }
        return evict_one(freed);
    }

    /**
     * Records the device the pool first bound to (its first access) and
     * throws if a later access runs on a DIFFERENT current device: a
     * device misbinding, e.g. cudaSetDevice ran too late or on the wrong
     * thread. Dev::bind_check does the check (CudaDev: i#24 inc 4).
     * Caller holds mu_.
     */
    void bind_check_locked() { dev_.bind_check(device_); }

    /** Evicts the LRU unpinned page that is not loading; its device
     *  pointer goes to `freed`, which the caller frees outside mu_
     *  (i#1751). Caller holds mu_. */
    bool evict_one(Retire& freed) {
        auto victim = table_.end();
        std::uint64_t oldest = UINT64_MAX;
        for (auto it = table_.begin(); it != table_.end(); ++it) {
            if (it->second.pins == 0 && !it->second.loading &&
                it->second.last_use < oldest) {
                oldest = it->second.last_use;
                victim = it;
            }
        }
        if (victim == table_.end()) {
            return false;  // everything pinned or loading
        }
        freed.add(victim->second);  // its copy waited on before free
        used_ -= victim->second.bytes;
        note_used();
        evictions_++;
        erase_locked(victim);
        return true;
    }

    /** Mirrors used_ into the weights gauge (Dev::note_used). */
    void note_used() { dev_.note_used(used_); }

    using Table = std::unordered_map<PageKey, Page, PageKeyHash>;
    Table table_;
    /** The sizes each host pointer has pages of (i#1769), ordered by
     *  pointer so release_range walks only its range; kept beside
     *  table_ by insert_locked and erase_locked. */
    std::map<const void*, std::vector<std::size_t>> by_host_;

    void insert_locked(const PageKey& k, const Page& pg) {
        table_.emplace(k, pg);
        by_host_[k.host].push_back(k.bytes);
    }

    void erase_locked(typename Table::iterator it) {
        const PageKey k = it->first;
        table_.erase(it);
        const auto h = by_host_.find(k.host);
        std::erase(h->second, k.bytes);
        if (h->second.empty()) {
            by_host_.erase(h);
        }
    }

    /**
     * Finds a pinned page of `host` with more than `bytes`, to serve a
     * row view of that weight: the smallest such (i#1769). Right
     * because a page is a byte copy of its host buffer (upload() is one
     * cudaMemcpy, no repack), and a weight's rows are contiguous, so
     * its first `bytes` are the view's rows. Only a pinned page: a pin
     * means its weight is in use now, so its buffer is live and the
     * view is of it; an unpinned one may be a freed buffer's whose
     * address now holds a smaller, unrelated tensor. A type repacked
     * at upload must not be served here.
     * @param k Takes the page's key when one is found.
     * @returns Whether one was found.
     */
    bool cover_locked(const void* host, std::size_t bytes, PageKey& k) const {
        const auto h = by_host_.find(host);
        if (h == by_host_.end()) {
            return false;
        }
        std::size_t best = 0;
        for (const std::size_t b : h->second) {
            if (b > bytes && (best == 0 || b < best) &&
                table_.at(PageKey{host, b}).pins > 0) {
                best = b;
            }
        }
        if (best == 0) {
            return false;
        }
        k = PageKey{host, best};
        return true;
    }

    /**
     * Takes out every unpinned, settled page of `want.host` whose size
     * is not `want.bytes`: on a miss such a page may be a freed buffer's
     * copy (a heap vector's address reused for another tensor), so it
     * is dropped, as the pool did before i#1769 keyed pages by size.
     * A pinned page stays (its buffer is in use, so live).
     * @param freed Takes the pages' memory, to free with mu_ released.
     */
    void drop_others_locked(const PageKey& want, Retire& freed) {
        const auto h = by_host_.find(want.host);
        if (h == by_host_.end()) {
            return;
        }
        const std::vector<std::size_t> sizes = h->second;  // erase edits it
        for (const std::size_t b : sizes) {
            const auto it = table_.find(PageKey{want.host, b});
            if (b == want.bytes || it == table_.end() ||
                it->second.pins != 0 || it->second.loading) {
                continue;
            }
            freed.add(it->second);
            used_ -= it->second.bytes;
            drops_++;
            erase_locked(it);
        }
        note_used();
    }

    /** A registered range's end and its count (register_range). */
    struct Reg {
        const char* end;
        int refs;
    };

    /** @returns Whether [host, host + bytes) lies in one registered
     *  range: O(log ranges). Caller holds mu_. */
    bool registered_locked(const void* host, std::size_t bytes) const {
        const auto* lo = static_cast<const char*>(host);
        auto it = regs_.upper_bound(lo);  // the first range after lo
        if (it == regs_.begin()) {
            return false;
        }
        --it;  // the last range that starts at or before lo
        return bytes <= static_cast<std::size_t>(
                            std::max(it->second.end, lo) - lo);
    }

    /** @returns The cached Dev::mapped answer for `k` (1 or 0), or -1
     *  when there is none under the current map_gen(). Caller holds
     *  mu_. */
    int cached_mapped_locked(const PageKey& k) {
        const std::uint64_t g = dev_.map_gen();
        if (g != verdicts_gen_) {
            verdicts_.clear();
            verdicts_gen_ = g;
        }
        const auto it = verdicts_.find(k);
        return it == verdicts_.end() ? -1 : (it->second ? 1 : 0);
    }

    /**
     * Asks Dev::mapped about `k` with mu_ released (lock order: the
     * sys mapping list's lock is never taken under mu_), then caches
     * the answer when no map or unmap ran meanwhile. Sets `mapped` to
     * 1 or 0 for this call either way.
     */
    void ask_mapped(std::unique_lock<std::mutex>& lk, const PageKey& k,
                    int& mapped) {
        const std::uint64_t g = dev_.map_gen();
        lk.unlock();
        const bool m = dev_.mapped(k.host, k.bytes);
        lk.lock();
        mapped = m ? 1 : 0;
        if (dev_.map_gen() != g) {
            // The answer may be stale: use it for this call only, not
            // cached. Safe, with no retry: the only way this call makes a
            // page for bytes no longer mapped is a caller reading a
            // weight while its own file is being unmapped, which is
            // already a use after unmap (the upload reads the gone
            // bytes). Any other map or unmap only moves the generation,
            // and the unmap hook drops that file's pages as before.
            return;
        }
        if (g != verdicts_gen_ || verdicts_.size() >= kMaxVerdicts) {
            verdicts_.clear();
            verdicts_gen_ = g;
        }
        verdicts_[k] = m;
    }

    /** Counts a refused acquire and releases mu_; the first refusal of
     *  the pool's life is logged (Dev::log_unpooled), unlocked. */
    void refuse_unlocked(std::unique_lock<std::mutex>& lk,
                         std::size_t bytes) {
        unpooled_++;
        const bool first = !unpooled_logged_;
        unpooled_logged_ = true;
        lk.unlock();
        if (first) {
            dev_.log_unpooled(bytes);
        }
    }

    /** Registered ranges by their first byte; they never overlap. */
    std::map<const char*, Reg> regs_;
    /** Dev::mapped answers by key, valid while map_gen() is
     *  verdicts_gen_; emptied past kMaxVerdicts keys. */
    std::unordered_map<PageKey, bool, PageKeyHash> verdicts_;
    std::uint64_t verdicts_gen_ = 0;
    static constexpr std::size_t kMaxVerdicts = 4096;
    std::uint64_t unpooled_ = 0;
    bool unpooled_logged_ = false;

    Dev dev_;
    Stream stream_{};
    int device_ = -1;  // device the pool bound to (i#24, bind_check_locked)
    std::size_t budget_ = 0;
    std::size_t expect_ = 0;  // the largest claim's weight bytes (expect)
    /** Each live model's weight bytes, by its claim (expect, forget). */
    std::unordered_map<const void*, std::size_t> claims_;
    /** VRAM kept beside the weights when expect() raises the budget: the
     *  activation and attention scratch of a prefill chunk (a 1260 MB
     *  pool beside about 160 MB of it ran Llama 1B Q8_0 at full speed on
     *  a 2 GB card). The GEMM's scratch comes on top, by scratch_room. */
    static constexpr std::size_t kScratchFloor = std::size_t{128} << 20;
    /** Free VRAM the GEMM's scratch must leave besides (scratch_room). */
    static constexpr std::size_t kGemmHeadroom = std::size_t{64} << 20;
    /** Spare beyond kScratchFloor a tight fit needs to keep the GEMM:
     *  its handle's workspace and a scratch (Llama 1B Q8_0 kept it with
     *  263 MB spare, 406 tok/s, and lost to it with 167 MB). */
    static constexpr std::size_t kGemmSpare = std::size_t{128} << 20;
    std::size_t cap_ = 0;  // the budget as set; regrow's ceiling
    std::uint64_t probe_clock_ = 0;  // clock_ at regrow's last read
    std::size_t used_ = 0;
    std::uint64_t clock_ = 0;
    std::uint64_t hits_ = 0, misses_ = 0, evictions_ = 0, drops_ = 0;
    std::uint64_t prefetches_ = 0;
    std::uint64_t upload_bytes_ = 0;
    std::uint64_t streams_ = 0;  // allocs declined to keep a cycle's set
    std::mutex mu_;
    /** Signals a loading page that finished (ready or failed), so the
     *  threads waiting for it go on (i#1751). */
    std::condition_variable cv_;

  public:
    /** Test seam (cuda_pool_set_upload_hook, i#1751): runs before each
     *  page upload, outside mu_; false fails that upload. With a hook
     *  set, prefetch copies synchronously, so the hook sees them. */
    std::atomic<bool (*)(const void*)> upload_hook_{nullptr};
};

}  // namespace locus::backend
