#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/page_pool.hpp"

using locus::backend::PageKey;
using locus::backend::PagePool;

namespace {

/**
 * A device for PagePool with no GPU: host memory under a byte limit.
 * It counts allocs, frees and copies, can fail the next copies, and can
 * hold a copy at a gate until the test opens it. Its calls may run from
 * several threads at once.
 */
struct FakeDev {
    using Stream = void*;
    using Event = void*;
    static constexpr const char* kName = "fake-pool";

    struct CopyScope {
        explicit CopyScope(Stream) {}
    };

    /** Device bytes; malloc fails past it. */
    std::atomic<std::size_t> cap{std::size_t{1} << 20};
    std::atomic<int> allocs{0}, frees{0}, copies{0};
    /** The next copies that fail (after the gate). */
    std::atomic<int> fail_copies{0};

    ~FakeDev() {
        for (const auto& [p, n] : sizes_) {
            std::free(p);
        }
    }

    bool malloc(void** p, std::size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (live_ + bytes > cap.load()) {
            return false;
        }
        *p = std::malloc(bytes);
        sizes_[*p] = bytes;
        live_ += bytes;
        allocs++;
        return true;
    }
    void free(void* p) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = sizes_.find(p);
        live_ -= it->second;
        sizes_.erase(it);
        std::free(p);
        frees++;
    }
    bool copy(void* d, const void* h, std::size_t bytes) {
        copies++;
        {
            std::unique_lock<std::mutex> lk(gate_mu_);
            in_copy_ = true;
            gate_cv_.notify_all();
            gate_cv_.wait(lk, [&] { return !gate_closed_; });
        }
        if (int f = fail_copies.load();
            f > 0 && fail_copies.compare_exchange_strong(f, f - 1)) {
            return false;
        }
        std::memcpy(d, h, bytes);
        return true;
    }
    bool copy_async(void* d, const void* h, std::size_t bytes, Stream) {
        return copy(d, h, bytes);
    }
    void stream_create(Stream*) {}  // none: prefetch copies at once
    bool event_create(Event*) { return false; }
    bool event_record(Event, Stream) { return false; }
    void event_sync(Event) {}
    void event_destroy(Event) {}
    bool mem_info(std::size_t* free_b, std::size_t* total_b) {
        std::lock_guard<std::mutex> lk(mu_);
        *total_b = cap.load();
        *free_b = *total_b > live_ ? *total_b - live_ : 0;
        return true;
    }
    void device_sync() {}
    void bind_check(int& device) { device = 0; }
    void before_budget_read() {}
    void note_used(std::size_t) {}
    void set_tight(bool) {}
    void clear_kv_off() {}
    void on_destroy() {}
    bool stats_on() { return false; }

    /** The pool's policy seam (i#1837): with map_all every pointer
     *  counts as in a live file mapping (the cases before i#1837);
     *  else only the ranges map() added. */
    bool mapped(const void* p, std::size_t n) {
        mapped_calls++;
        if (map_all.load()) {
            return true;
        }
        const auto* lo = static_cast<const char*>(p);
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& [b, e] : maps_) {
            if (lo >= b && lo <= e &&
                n <= static_cast<std::size_t>(e - lo)) {
                return true;
            }
        }
        return false;
    }
    std::uint64_t map_gen() { return gen.load(); }
    void log_unpooled(std::size_t) { unpooled_logs++; }

    /** Adds [p, p + n) as a mapped range and moves the count. */
    void map(const void* p, std::size_t n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto* b = static_cast<const char*>(p);
            maps_.emplace_back(b, b + n);
        }
        gen++;
    }

    std::atomic<bool> map_all{true};
    std::atomic<std::uint64_t> gen{0};
    std::atomic<int> mapped_calls{0}, unpooled_logs{0};

    /** Holds every copy that starts from now on, until open_gate. */
    void close_gate() {
        std::lock_guard<std::mutex> lk(gate_mu_);
        gate_closed_ = true;
        in_copy_ = false;
    }
    /** Waits until a copy reached the gate. */
    void wait_in_copy() {
        std::unique_lock<std::mutex> lk(gate_mu_);
        gate_cv_.wait(lk, [&] { return in_copy_; });
    }
    void open_gate() {
        std::lock_guard<std::mutex> lk(gate_mu_);
        gate_closed_ = false;
        gate_cv_.notify_all();
    }

  private:
    std::mutex mu_;
    std::map<void*, std::size_t> sizes_;
    std::vector<std::pair<const char*, const char*>> maps_;
    std::size_t live_ = 0;
    std::mutex gate_mu_;
    std::condition_variable gate_cv_;
    bool gate_closed_ = false;
    bool in_copy_ = false;
};

using Pool = PagePool<FakeDev>;

/** Acquires and releases at once. @returns acquire()'s pointer. */
const void* touch(Pool& pool, const void* host, std::size_t bytes) {
    PageKey k;
    const void* d = pool.acquire(host, bytes, k);
    if (d != nullptr) {
        pool.release(k);
    }
    return d;
}

using Resident = std::pair<std::size_t, std::size_t>;

}  // namespace

TEST_CASE("page pool evicts the LRU page only when it is cold",
          "[pool]") {
    Pool pool;
    pool.set_budget(30);  // three 10-byte pages
    char a[10] = {}, b[10] = {}, c[10] = {}, d[10] = {};
    REQUIRE(touch(pool, a, 10) != nullptr);  // clock 1
    REQUIRE(touch(pool, b, 10) != nullptr);
    REQUIRE(touch(pool, c, 10) != nullptr);
    // Clock 4: the LRU page (a, used at 1) is within two passes over
    // the three pages (4 - 1 <= 6), so d streams and nothing goes.
    REQUIRE(touch(pool, d, 10) == nullptr);
    REQUIRE(pool.stats().streams == 1);
    REQUIRE(pool.stats().evictions == 0);
    REQUIRE(pool.resident() == Resident{3, 30});
    for (int i = 0; i < 5; ++i) {
        REQUIRE(touch(pool, c, 10) != nullptr);  // clocks 5..9
    }
    // Clock 10: a is cold now (10 - 1 > 6), and it is the LRU page.
    REQUIRE(touch(pool, d, 10) != nullptr);
    REQUIRE(pool.stats().evictions == 1);
    REQUIRE(pool.dev().frees == 1);
    REQUIRE(pool.resident() == Resident{3, 30});
    const auto hits = pool.stats().hits;
    REQUIRE(touch(pool, b, 10) != nullptr);  // b stayed: a hit
    REQUIRE(pool.stats().hits == hits + 1);
    touch(pool, a, 10);  // a went: no hit
    REQUIRE(pool.stats().hits == hits + 1);
}

TEST_CASE("page pool lowers its budget on a failed alloc and regrows",
          "[pool]") {
    Pool pool;
    pool.set_budget(100);
    pool.dev().cap = 25;  // the card has less than the budget says
    char a[10] = {}, b[10] = {}, c[10] = {}, d[10] = {};
    REQUIRE(touch(pool, a, 10) != nullptr);
    REQUIRE(touch(pool, b, 10) != nullptr);
    // The malloc for c fails: the budget drops to what is resident, and
    // no page is cold enough to evict, so c streams.
    REQUIRE(touch(pool, c, 10) == nullptr);
    REQUIRE(pool.budget() == 20);
    REQUIRE(pool.dev().allocs == 2);
    REQUIRE(pool.resident() == Resident{2, 20});
    // The card has room again: the next alloc reads the free memory
    // (a pass over the pages later) and lifts the budget to its cap.
    pool.dev().cap = 1000;
    REQUIRE(touch(pool, d, 10) != nullptr);
    REQUIRE(pool.budget() == 100);
    REQUIRE(pool.resident() == Resident{3, 30});
}

TEST_CASE("page pool erases a page whose upload failed and wakes its "
          "waiter",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    char a[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    pool.dev().close_gate();
    pool.dev().fail_copies = 1;
    static const char unset = 0;
    const void* ra = &unset;  // not nullptr until the thread sets it
    const void* rb = nullptr;
    std::thread ta([&] { ra = touch(pool, a, 10); });
    pool.dev().wait_in_copy();  // a's page is in the table, loading
    std::thread tb([&] { rb = touch(pool, a, 10); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    pool.dev().open_gate();
    ta.join();
    tb.join();
    // The first upload failed: its page is gone and its memory freed.
    // The waiter woke, missed, and uploaded the page itself.
    REQUIRE(ra == nullptr);
    REQUIRE(rb != nullptr);
    REQUIRE(std::memcmp(rb, a, sizeof a) == 0);
    REQUIRE(pool.dev().copies == 2);
    REQUIRE(pool.dev().frees == 1);
    REQUIRE(pool.resident() == Resident{1, 10});
}

TEST_CASE("page pool shares one upload between two first uses",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    char a[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    pool.dev().close_gate();
    const void* ra = nullptr;
    const void* rb = nullptr;
    std::thread ta([&] { ra = touch(pool, a, 10); });
    pool.dev().wait_in_copy();
    std::thread tb([&] { rb = touch(pool, a, 10); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    pool.dev().open_gate();
    ta.join();
    tb.join();
    REQUIRE(ra != nullptr);
    REQUIRE(rb == ra);
    REQUIRE(std::memcmp(ra, a, sizeof a) == 0);
    REQUIRE(pool.dev().copies == 1);
    REQUIRE(pool.dev().allocs == 1);
    REQUIRE(pool.stats().misses == 1);
    REQUIRE(pool.stats().hits == 1);
}

TEST_CASE("page pool serves a row view from a pinned bigger page only",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    char w[100];
    for (int i = 0; i < 100; ++i) {
        w[i] = static_cast<char>(i);
    }
    PageKey k1;
    const void* whole = pool.acquire(w, 100, k1);
    REQUIRE(whole != nullptr);
    PageKey k2;
    const void* view = pool.acquire(w, 40, k2);  // the whole is pinned
    REQUIRE(view == whole);
    REQUIRE(k2.bytes == 100);
    REQUIRE(pool.dev().copies == 1);
    pool.release(k2);
    pool.release(k1);
    // Unpinned, the 100-byte page may be a freed buffer's whose address
    // now holds a smaller tensor (PR#1828): the miss drops it and
    // uploads the 40 bytes as a page of their own.
    PageKey k3;
    const void* fresh = pool.acquire(w, 40, k3);
    REQUIRE(fresh != nullptr);
    REQUIRE(k3.bytes == 40);
    REQUIRE(std::memcmp(fresh, w, 40) == 0);
    REQUIRE(pool.dev().copies == 2);
    REQUIRE(pool.dev().frees == 1);
    REQUIRE(pool.stats().drops == 1);
    REQUIRE(pool.resident() == Resident{1, 40});
    pool.release(k3);
}

TEST_CASE("page pool drop and release_range free every size",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    char buf[256] = {};
    char other[16] = {};
    // Two sizes of one pointer: the 40-byte page is pinned when the
    // 100-byte one misses, so it stays.
    const auto two_sizes = [&] {
        PageKey k1;
        REQUIRE(pool.acquire(buf, 40, k1) != nullptr);
        PageKey k2;
        REQUIRE(pool.acquire(buf, 100, k2) != nullptr);
        pool.release(k2);
        pool.release(k1);
    };
    two_sizes();
    REQUIRE(touch(pool, other, 16) != nullptr);
    REQUIRE(pool.resident() == Resident{3, 156});
    pool.drop(buf);
    REQUIRE(pool.resident() == Resident{1, 16});
    REQUIRE(pool.dev().frees == 2);
    REQUIRE(pool.stats().drops == 2);

    two_sizes();
    REQUIRE(touch(pool, buf + 128, 50) != nullptr);
    REQUIRE(pool.resident() == Resident{4, 206});
    pool.release_range(buf, sizeof buf);
    REQUIRE(pool.resident() == Resident{1, 16});  // `other` stays
    REQUIRE(pool.dev().frees == 5);
    REQUIRE(touch(pool, other, 16) != nullptr);
    REQUIRE(pool.stats().hits >= 1);
}

// i#1837: bytes not in a mapping nor a registered range get no page;
// the caller copies them for its call. The mapping answer is cached
// until a map or unmap moves the count.
TEST_CASE("page pool refuses bytes it may not keep", "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    pool.dev().map_all = false;
    char a[10] = {};
    REQUIRE(touch(pool, a, 10) == nullptr);
    REQUIRE(pool.resident() == Resident{0, 0});
    REQUIRE(pool.dev().allocs == 0);
    REQUIRE(pool.unpooled() == 1);
    REQUIRE(pool.stats().unpooled == 1);
    REQUIRE(pool.dev().unpooled_logs == 1);
    REQUIRE(pool.dev().mapped_calls == 1);
    REQUIRE(touch(pool, a, 10) == nullptr);
    REQUIRE(pool.unpooled() == 2);
    REQUIRE(pool.dev().unpooled_logs == 1);  // logged once
    REQUIRE(pool.dev().mapped_calls == 1);   // the cached answer
    pool.prefetch(a, 10);                     // no page, not counted
    REQUIRE(pool.resident() == Resident{0, 0});
    REQUIRE(pool.unpooled() == 2);
    REQUIRE(pool.dev().mapped_calls == 1);
    // A map moves the count: the pool asks again, and keeps a page.
    pool.dev().map(a, sizeof a);
    REQUIRE(touch(pool, a, 10) != nullptr);
    REQUIRE(pool.dev().mapped_calls == 2);
    REQUIRE(pool.resident() == Resident{1, 10});
    REQUIRE(pool.unpooled() == 2);
}

TEST_CASE("page pool keeps pages of a registered range until it ends",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    pool.dev().map_all = false;
    char buf[100] = {};
    REQUIRE(pool.register_range(buf, 100));
    REQUIRE(touch(pool, buf + 20, 30) != nullptr);  // inside the range
    REQUIRE(touch(pool, buf + 90, 20) == nullptr);  // past its end
    REQUIRE(pool.unpooled() == 1);
    REQUIRE(pool.resident() == Resident{1, 30});
    REQUIRE(pool.unregister_range(buf, 100));
    REQUIRE(pool.resident() == Resident{0, 0});
    REQUIRE(pool.dev().frees == 1);
    REQUIRE(touch(pool, buf + 20, 30) == nullptr);  // refused now
    REQUIRE(pool.unpooled() == 2);
    REQUIRE_FALSE(pool.unregister_range(buf, 100));  // not recorded now
}

TEST_CASE("page pool unregister frees only the pages wholly in its range",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    pool.dev().map_all = false;
    char buf[64] = {};
    // Two registered neighbours: ending one keeps the other's page.
    REQUIRE(pool.register_range(buf, 32));
    REQUIRE(pool.register_range(buf + 32, 32));
    REQUIRE(touch(pool, buf, 32) != nullptr);
    REQUIRE(touch(pool, buf + 32, 32) != nullptr);
    REQUIRE(pool.resident() == Resident{2, 64});
    REQUIRE(pool.unregister_range(buf, 32));
    REQUIRE(pool.resident() == Resident{1, 32});
    const auto hits = pool.stats().hits;
    REQUIRE(touch(pool, buf + 32, 32) != nullptr);
    REQUIRE(pool.stats().hits == hits + 1);
    REQUIRE(pool.unregister_range(buf + 32, 32));
    REQUIRE(pool.resident() == Resident{0, 0});
    // A page that starts in the range but ends past it (kept by a
    // mapping there) stays when the range ends.
    char two[64] = {};
    pool.dev().map(two + 16, 48);
    REQUIRE(pool.register_range(two, 32));
    REQUIRE(touch(pool, two, 16) != nullptr);       // registered
    REQUIRE(touch(pool, two + 16, 40) != nullptr);  // mapped
    REQUIRE(pool.resident() == Resident{2, 56});
    REQUIRE(pool.unregister_range(two, 32));
    REQUIRE(pool.resident() == Resident{1, 40});
}

TEST_CASE("page pool counts a repeated range and refuses an overlap",
          "[pool]") {
    Pool pool;
    pool.set_budget(1000);
    pool.dev().map_all = false;
    char buf[64] = {};
    REQUIRE(pool.register_range(buf, 32));
    REQUIRE(pool.register_range(buf, 32));  // the same range: counted
    REQUIRE_FALSE(pool.register_range(buf + 16, 32));  // overlaps
    REQUIRE_FALSE(pool.register_range(buf, 16));       // overlaps
    REQUIRE(touch(pool, buf, 32) != nullptr);
    REQUIRE(touch(pool, buf + 32, 16) == nullptr);  // the refused range
    REQUIRE(pool.unregister_range(buf, 32));
    REQUIRE(pool.resident() == Resident{1, 32});  // one count left
    REQUIRE(pool.unregister_range(buf, 32));
    REQUIRE(pool.resident() == Resident{0, 0});
    // A range in a live mapping needs no registration: none is recorded
    // and its pages come from the mapping.
    pool.dev().map(buf, sizeof buf);
    REQUIRE_FALSE(pool.register_range(buf, sizeof buf));
    REQUIRE(touch(pool, buf, sizeof buf) != nullptr);
    REQUIRE_FALSE(pool.unregister_range(buf, sizeof buf));
    REQUIRE(pool.resident() == Resident{1, sizeof buf});
}

TEST_CASE("page pool registered() answers for a whole range only",
          "[pool]") {
    Pool pool;
    pool.dev().map_all = false;
    char buf[96] = {};
    REQUIRE(pool.register_range(buf + 16, 32));
    CHECK(pool.registered(buf + 16, 32));       // the range itself
    CHECK(pool.registered(buf + 20, 8));        // inside it
    CHECK_FALSE(pool.registered(buf + 8, 16));  // starts before it
    CHECK_FALSE(pool.registered(buf + 40, 16)); // ends past it
    CHECK_FALSE(pool.registered(buf + 64, 8));  // past it
    CHECK_FALSE(pool.registered(buf, 8));       // before it
    // Two neighbours: a range over both is in neither one whole.
    REQUIRE(pool.register_range(buf + 48, 32));
    CHECK(pool.registered(buf + 48, 32));
    CHECK_FALSE(pool.registered(buf + 40, 16));
    REQUIRE(pool.unregister_range(buf + 16, 32));
    CHECK_FALSE(pool.registered(buf + 16, 32));  // ended
    CHECK(pool.registered(buf + 48, 32));
    REQUIRE(pool.unregister_range(buf + 48, 32));
    // A mapped range is not recorded, so it is not registered: the
    // mapping, not the table, lets the pool keep it.
    pool.dev().map(buf, sizeof buf);
    REQUIRE_FALSE(pool.register_range(buf, sizeof buf));
    CHECK_FALSE(pool.registered(buf, sizeof buf));
}
