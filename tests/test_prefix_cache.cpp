#include <chrono>
#include <cstdint>
#include <list>
#include <random>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/engine/prefix_cache.hpp"
#include "locus/kv/paged_cache.hpp"

using locus::engine::PrefixCache;
using locus::kv::PagedKvCache;
using locus::tok::TokenId;

namespace {
PagedKvCache::Geometry geom() {
    PagedKvCache::Geometry g;
    g.n_layers = 1;
    g.kv_dim = 4;
    g.block_tokens = 4;
    g.n_blocks = 8;
    return g;
}
std::vector<locus::kv::BlockId> alloc_blocks(PagedKvCache& c,
                                             std::uint32_t n) {
    PagedKvCache::Seq s;
    REQUIRE(c.ensure_capacity(s, n * 4));
    return s.blocks;
}
}  // namespace

TEST_CASE("PrefixCache matches the longest cached prefix",
          "[prefix]") {
    PagedKvCache cache(geom());
    PrefixCache pc(cache, /*slots=*/4);
    auto blocks = alloc_blocks(cache, 2);  // 2 blocks = 8 tokens

    // 10-token prompt -> 2 full blocks cached (8 tokens).
    std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    pc.insert(prompt, blocks);

    SECTION("a superset prompt matches the cached prefix") {
        std::vector<TokenId> longer = prompt;
        longer.push_back(99);
        auto m = pc.match(longer);
        REQUIRE(m.size() == 2);
        REQUIRE(m[0] == blocks[0]);
        REQUIRE(m[1] == blocks[1]);
    }
    SECTION("a divergent prompt does not match") {
        std::vector<TokenId> other{42, 42, 42, 42, 42};
        REQUIRE(pc.match(other).empty());
    }
    SECTION("a prompt shorter than the cached prefix misses") {
        std::vector<TokenId> shortp{1, 2, 3};
        REQUIRE(pc.match(shortp).empty());
    }
}

TEST_CASE("PrefixCache evicts LRU beyond its slot budget",
          "[prefix]") {
    PagedKvCache cache(geom());
    PrefixCache pc(cache, /*slots=*/1);
    auto ba = alloc_blocks(cache, 2);
    auto bb = alloc_blocks(cache, 2);
    std::vector<TokenId> a{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<TokenId> b{9, 10, 11, 12, 13, 14, 15, 16};

    pc.insert(a, ba);
    REQUIRE(pc.match(a).size() == 2);
    pc.insert(b, bb);  // slots=1 -> evicts a
    REQUIRE(pc.match(a).empty());
    REQUIRE(pc.match(b).size() == 2);
}

// i#1747: reclaimable() counts the blocks only cache entries hold, once
// each (nested prefixes share their leading blocks), and
// evict_until_free keeps every entry when even emptying the cache could
// not reach the need.
TEST_CASE("PrefixCache keeps its entries when eviction cannot cover the need",
          "[prefix]") {
    PagedKvCache cache(geom());  // 8 blocks of 4 tokens
    PrefixCache pc(cache, /*slots=*/4);
    // Nested entries from one sequence: 2 blocks, then 3 (sharing the
    // first 2). Once the sequence goes, only the entries hold them.
    PagedKvCache::Seq s;
    REQUIRE(cache.ensure_capacity(s, 12));
    const std::vector<TokenId> p2{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<TokenId> p3{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    pc.insert(p2, s.blocks);
    pc.insert(p3, s.blocks);
    CHECK(pc.reclaimable() == 0);  // the sequence still holds them
    const std::vector<locus::kv::BlockId> sb = s.blocks;
    cache.release(s);
    CHECK(cache.block_refs(sb[0]) == 2);  // two entries
    CHECK(cache.block_refs(sb[2]) == 1);  // the 3-block entry only
    CHECK(pc.reclaimable() == 3);  // blocks 0 and 1 counted once
    CHECK(cache.free_blocks() == 5);
    // A live sequence's blocks stay out: 2 more blocks held by t and
    // by an entry.
    PagedKvCache::Seq t;
    REQUIRE(cache.ensure_capacity(t, 8));
    const std::vector<TokenId> q{20, 21, 22, 23, 24, 25, 26, 27};
    pc.insert(q, t.blocks);
    CHECK(pc.reclaimable() == 3);
    CHECK(cache.free_blocks() == 3);
    // free 3 + reclaimable 3 = 6 < 7: nothing is evicted.
    CHECK(pc.evict_until_free(7) == 0);
    CHECK(pc.match(p3).size() == 3);
    CHECK(pc.match(q).size() == 2);
    // 6 is reachable: the LRU entries go until it is (p2, then p3),
    // t's entry stays (it frees nothing, but is not reached).
    CHECK(pc.evict_until_free(6) == 3);
    CHECK(cache.free_blocks() == 6);
    CHECK(pc.match(p3).empty());
    cache.release(t);
}

// i#1748: an entry matches only its own scope (0 is the shared one), so
// one caller's prompts are not visible to another's lookups; the same
// tokens can be cached once per scope.
TEST_CASE("PrefixCache matches only within a scope", "[prefix]") {
    PagedKvCache cache(geom());
    PrefixCache pc(cache, /*slots=*/4);
    const std::vector<TokenId> p{1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto ba = alloc_blocks(cache, 2);
    pc.insert(p, ba, /*scope=*/11);
    CHECK(pc.match(p, 11).size() == 2);
    CHECK(pc.match(p, 22).empty());
    CHECK(pc.match(p).empty());  // the shared scope
    auto bb = alloc_blocks(cache, 2);
    CHECK(pc.insert(p, bb, 22) == 8);  // a second entry, scope 22
    CHECK(pc.match(p, 22) == std::vector<locus::kv::BlockId>(
                                 bb.begin(), bb.begin() + 2));
    CHECK(pc.match(p, 11) == std::vector<locus::kv::BlockId>(
                                 ba.begin(), ba.begin() + 2));
    CHECK(pc.insert(p, ba, 11) == 0);  // already cached in scope 11
}

// ---- issue 65: the digest index must not change behaviour ----

namespace {

// Reference implementation: the linear longest-prefix scan the digest
// index replaces, kept deliberately dumb. The differential test below
// drives both and requires identical answers, which is the real proof
// that indexing changed lookup cost and nothing else.
struct Oracle {
    struct Ent {
        std::vector<TokenId> key;
        std::vector<locus::kv::BlockId> blocks;
    };
    std::uint32_t block_tokens;
    std::uint32_t slots;
    std::list<Ent> entries;  // front = MRU

    std::vector<locus::kv::BlockId> match(
        const std::vector<TokenId>& prompt) const {
        std::vector<locus::kv::BlockId> best;
        std::size_t best_len = 0;
        for (const Ent& e : entries) {
            if (e.key.size() <= prompt.size() && e.key.size() > best_len &&
                std::equal(e.key.begin(), e.key.end(), prompt.begin())) {
                best = e.blocks;
                best_len = e.key.size();
            }
        }
        return best;
    }
    std::uint32_t insert(const std::vector<TokenId>& prompt,
                         const std::vector<locus::kv::BlockId>& blocks) {
        const std::size_t full = prompt.size() / block_tokens;
        if (full == 0 || full > blocks.size()) {
            return 0;
        }
        const std::size_t klen = full * block_tokens;
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->key.size() == klen &&
                std::equal(it->key.begin(), it->key.end(), prompt.begin())) {
                entries.splice(entries.begin(), entries, it);
                return 0;
            }
        }
        Ent e;
        e.key.assign(prompt.begin(), prompt.begin() + klen);
        e.blocks.assign(blocks.begin(), blocks.begin() + full);
        entries.push_front(std::move(e));
        while (entries.size() > slots) {
            entries.pop_back();
        }
        return static_cast<std::uint32_t>(klen);
    }
};

}  // namespace

// A tiny token alphabet makes shared prefixes and near-misses the common
// case rather than a rarity, which is what stresses longest-prefix and
// the digest's candidate narrowing.
TEST_CASE("PrefixCache digest index matches the linear scan exactly",
          "[prefix]") {
    PagedKvCache::Geometry g;
    g.n_layers = 1;
    g.kv_dim = 4;
    g.block_tokens = 2;
    // Big enough that 4000 steps of inserts cannot exhaust the pool:
    // each test seq is allocated and never released, so the comparison
    // stays about lookup answers rather than pool accounting.
    g.n_blocks = 8192;
    PagedKvCache cache(g);
    PrefixCache pc(cache, /*slots=*/6);
    Oracle oracle{g.block_tokens, 6, {}};

    std::mt19937 rng(20251007);
    std::uint32_t inserts = 0, hits = 0, misses = 0;
    for (int step = 0; step < 4000; ++step) {
        // Prompts over {1,2,3} so prefixes collide often.
        std::vector<TokenId> prompt;
        const std::size_t n = 1 + rng() % 9;
        for (std::size_t i = 0; i < n; ++i) {
            prompt.push_back(static_cast<TokenId>(1 + rng() % 3));
        }
        if (rng() % 2) {
            // Insert: give both the SAME block ids so the comparison is
            // about which entry is chosen, not about allocation.
            const std::size_t full = prompt.size() / g.block_tokens;
            std::vector<locus::kv::BlockId> blocks;
            for (std::size_t i = 0; i < full; ++i) {
                blocks.push_back(static_cast<locus::kv::BlockId>(
                    1000 + step * 10 + i));
            }
            if (!blocks.empty()) {
                // PrefixCache retains/releases real blocks, so hand it
                // ids it owns; the oracle only needs the same vector.
                PagedKvCache::Seq s;
                REQUIRE(cache.ensure_capacity(
                    s, static_cast<std::uint32_t>(full * g.block_tokens)));
                const std::uint32_t a = pc.insert(prompt, s.blocks);
                const std::uint32_t b = oracle.insert(prompt, s.blocks);
                REQUIRE(a == b);  // the usage-cache number must agree
                inserts += (a > 0) ? 1 : 0;
            }
        } else {
            const auto got = pc.match(prompt);
            const auto want = oracle.match(prompt);
            REQUIRE(got == want);
            (got.empty() ? misses : hits)++;
        }
    }
    // The run must actually exercise both outcomes, or it proves little.
    REQUIRE(inserts > 50);
    REQUIRE(hits > 50);
    REQUIRE(misses > 50);
}

// The digest narrows candidates; the token sequence decides. Two keys of
// the SAME length that differ must never be confused, which is the
// property that makes a collision harmless.
TEST_CASE("PrefixCache verifies tokens (not just the digest)",
          "[prefix]") {
    PagedKvCache cache(geom());
    PrefixCache pc(cache, /*slots=*/4);
    auto ba = alloc_blocks(cache, 1);
    auto bb = alloc_blocks(cache, 1);

    std::vector<TokenId> a{1, 2, 3, 4};
    std::vector<TokenId> b{1, 2, 3, 5};  // same length, last token differs
    pc.insert(a, ba);
    pc.insert(b, bb);

    REQUIRE(pc.match(a) == ba);
    REQUIRE(pc.match(b) == bb);
    // A third key of the same length that was never inserted must miss,
    // however similar it looks.
    std::vector<TokenId> c{1, 2, 3, 6};
    REQUIRE(pc.match(c).empty());
}

// Eviction must drop the index entry too: a re-inserted key has to come
// back as a fresh entry rather than resurrect a stale iterator.
TEST_CASE("PrefixCache index survives evict and re-insert",
          "[prefix]") {
    PagedKvCache cache(geom());
    PrefixCache pc(cache, /*slots=*/1);
    PagedKvCache::Seq sa;  // kept, so its reference can be dropped below
    REQUIRE(cache.ensure_capacity(sa, 4));
    const auto ba = sa.blocks;
    auto bb = alloc_blocks(cache, 1);
    std::vector<TokenId> a{7, 7, 7, 7};
    std::vector<TokenId> b{8, 8, 8, 8};

    pc.insert(a, ba);
    REQUIRE(pc.match(a) == ba);
    pc.insert(b, bb);          // evicts a, and must unindex it
    REQUIRE(pc.match(a).empty());
    pc.insert(a, ba);          // evicts b, re-indexes a
    REQUIRE(pc.match(a) == ba);
    REQUIRE(pc.match(b).empty());
    // And evict_until_free must also keep the index consistent. With
    // the caller's own reference dropped, a's block is reclaimable, so
    // a need one past the free count is covered and a goes (i#1747: a
    // need eviction cannot cover evicts nothing).
    cache.release(sa);
    CHECK(pc.evict_until_free(cache.free_blocks() + 1) == 1);
    REQUIRE(pc.match(a).empty());
}

// i#1799: reclaimable() walks a held-block list kept by insert and
// eviction (no map per call). Over a random run of inserts, evictions,
// sequences that come and go, and nested prefixes, it equals the old
// map count after every step, reclaimable_at_least stops at its target,
// and evicting every entry leaves no holder behind.
TEST_CASE("PrefixCache reclaimable equals the map count over random steps",
          "[prefix]") {
    PagedKvCache::Geometry g = geom();
    g.n_blocks = 64;
    PagedKvCache cache(g);
    PrefixCache pc(cache, /*slots=*/12);
    std::mt19937 rng(1799);
    std::vector<PagedKvCache::Seq> live;
    for (int step = 0; step < 2000; ++step) {
        const int op = static_cast<int>(rng() % 4);
        if (op == 0 && live.size() < 6) {
            // A sequence of 1 to 4 blocks, its prompt cached (and a
            // nested shorter prefix, sharing its leading blocks).
            PagedKvCache::Seq s;
            const std::uint32_t nb = 1 + rng() % 4;
            if (cache.ensure_capacity(s, nb * 4)) {
                std::vector<TokenId> p(nb * 4);
                for (auto& t : p) t = static_cast<TokenId>(rng() % 5);
                pc.insert(p, s.blocks);
                if (nb > 1) {
                    p.resize((nb - 1) * 4);
                    pc.insert(p, s.blocks);
                }
                live.push_back(std::move(s));
            }
        } else if (op == 1 && !live.empty()) {
            // A sequence ends: only the cache holds its blocks then.
            const std::size_t i = rng() % live.size();
            cache.release(live[i]);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
        } else if (op == 2) {
            pc.evict_until_free(1 + rng() % 16);
        } else {
            std::vector<TokenId> q(4 * (1 + rng() % 4));
            for (auto& t : q) t = static_cast<TokenId>(rng() % 5);
            pc.match(q);
        }
        const std::uint32_t want = pc.reclaimable_by_map_for_test();
        INFO("step " << step);
        REQUIRE(pc.reclaimable() == want);
        REQUIRE(pc.reclaimable_at_least(want / 2) == want / 2);
    }
    for (auto& s : live) cache.release(s);
    pc.evict_until_free(g.n_blocks);
    REQUIRE(cache.free_blocks() == g.n_blocks);
    for (locus::kv::BlockId b = 0; b < g.n_blocks; ++b) {
        REQUIRE(pc.holders_for_test(b) == 0);
    }
    CHECK(pc.reclaimable() == 0);
}

// i#1799 timing (hidden): reclaimable() against the old map count, for
// many long entries and for a big pool with a small cache.
TEST_CASE("PrefixCache reclaimable timing", "[.][bench][prefix]") {
    struct Shape {
        const char* name;
        std::uint32_t n_blocks, entries, blocks_each;
    };
    const Shape shapes[] = {{"64 x 2048 in 131072", 131072, 64, 2048},
                            {"4 x 64 in 65536", 65536, 4, 64}};
    for (const Shape& sh : shapes) {
        PagedKvCache::Geometry g = geom();
        g.kv_dim = 1;
        g.n_blocks = sh.n_blocks;
        PagedKvCache cache(g);
        PrefixCache pc(cache, sh.entries);
        for (std::uint32_t e = 0; e < sh.entries; ++e) {
            PagedKvCache::Seq s;
            REQUIRE(cache.ensure_capacity(s, sh.blocks_each * 4));
            std::vector<TokenId> p(sh.blocks_each * 4,
                                   static_cast<TokenId>(e + 1));
            pc.insert(p, s.blocks);
            cache.release(s);
        }
        const auto time = [](auto&& f) {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint64_t sum = 0;
            for (int i = 0; i < 200; ++i) sum += f();
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              200;
            return std::pair{us, sum};
        };
        const auto [after, a] = time([&] { return pc.reclaimable(); });
        const auto [before, b] =
            time([&] { return pc.reclaimable_by_map_for_test(); });
        CHECK(a == b);
        WARN(sh.name << ": map " << before << " us, held list " << after
                     << " us a call");
    }
}
