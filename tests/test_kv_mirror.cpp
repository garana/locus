// Device mirror of the paged KV pool (i#466): the mirror must hold the
// host pool's bits at the same offsets after every synced write (an F16
// pool's halves as stored, i#1420).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"

using locus::kv::PagedKvCache;
using Seq = PagedKvCache::Seq;

namespace {

/** Stores left before the fake mirror fails one (negative: never). */
int g_fail_after = -1;

/** A host-memory mirror of an F32 pool. */
bool fake_store(void* dev, std::size_t off, const void* src,
                std::size_t n) {
    if (g_fail_after == 0) {
        return false;
    }
    if (g_fail_after > 0) {
        --g_fail_after;
    }
    auto& v = *static_cast<std::vector<float>*>(dev);
    REQUIRE(off + n <= v.size());
    std::memcpy(v.data() + off, src, n * sizeof(float));
    return true;
}

void fake_release(void* dev) { delete static_cast<std::vector<float>*>(dev); }

PagedKvCache::Geometry small_geom() {
    PagedKvCache::Geometry g;
    g.n_layers = 2;
    g.kv_dim = 4;
    g.block_tokens = 4;
    g.n_blocks = 8;
    return g;
}

/** Attaches a host-memory mirror and @returns its storage. */
const std::vector<float>& attach_fake(PagedKvCache& cache) {
    auto* v = new std::vector<float>(
        PagedKvCache::pool_floats(cache.geometry()), 0.0f);
    cache.attach_mirror({v, &fake_store, &fake_release});
    return *v;
}

/** Writes distinct K and V values for positions [pos, pos + n). */
void write_rows(PagedKvCache& cache, const Seq& seq, std::uint32_t layer,
                std::uint32_t pos, std::uint32_t n, float base) {
    const std::uint32_t d = cache.geometry().kv_dim;
    for (std::uint32_t p = pos; p < pos + n; ++p) {
        for (std::uint32_t i = 0; i < d; ++i) {
            cache.k(seq, layer, p)[i] = base + p * 10.0f + i;
            cache.v(seq, layer, p)[i] = -(base + p * 10.0f + i);
        }
    }
}

/** @returns true when the mirror holds the host pool's exact bits. */
bool same_bits(const PagedKvCache& cache, const float* mirror) {
    return std::memcmp(cache.pool_data(), mirror,
                       PagedKvCache::pool_floats(cache.geometry()) *
                           sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("kv mirror: synced rows match the host pool", "[kv][mirror]") {
    PagedKvCache cache(small_geom());
    REQUIRE(cache.mirror_data() == nullptr);
    const auto& m = attach_fake(cache);
    REQUIRE(cache.mirror_data() == &m);
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 11));

    // A range that crosses two block boundaries (block_tokens 4).
    write_rows(cache, seq, 1, 2, 9, 1.0f);
    REQUIRE_FALSE(same_bits(cache, m.data()));
    cache.sync_rows(seq, 1, 2, 9);
    REQUIRE(same_bits(cache, m.data()));

    // A row rewritten after a rollback (speculative decode) is pushed
    // again by its sync.
    write_rows(cache, seq, 1, 5, 1, 100.0f);
    REQUIRE_FALSE(same_bits(cache, m.data()));
    cache.sync_rows(seq, 1, 5, 1);
    REQUIRE(same_bits(cache, m.data()));

    // Layer 0 rows land at their own offsets.
    write_rows(cache, seq, 0, 0, 3, 7.0f);
    cache.sync_rows(seq, 0, 0, 3);
    REQUIRE(same_bits(cache, m.data()));
}

TEST_CASE("kv mirror: fork pushes the copied tail block", "[kv][mirror]") {
    PagedKvCache cache(small_geom());
    const auto& m = attach_fake(cache);
    Seq parent;
    REQUIRE(cache.ensure_capacity(parent, 6));
    for (std::uint32_t l = 0; l < 2; ++l) {
        write_rows(cache, parent, l, 0, 6, 1.0f + l);
        cache.sync_rows(parent, l, 0, 6);
    }
    parent.n_tokens = 6;
    REQUIRE(same_bits(cache, m.data()));

    Seq child;
    REQUIRE(cache.fork(parent, child));
    REQUIRE(child.blocks[1] != parent.blocks[1]);  // the copied tail
    REQUIRE(same_bits(cache, m.data()));
}

TEST_CASE("kv mirror: a failed store drops the mirror", "[kv][mirror]") {
    PagedKvCache cache(small_geom());
    attach_fake(cache);
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 4));
    write_rows(cache, seq, 0, 0, 4, 1.0f);
    g_fail_after = 1;  // the K store succeeds, the V store fails
    cache.sync_rows(seq, 0, 0, 4);
    g_fail_after = -1;
    REQUIRE(cache.mirror_data() == nullptr);
    cache.sync_rows(seq, 0, 0, 4);  // no mirror: a no-op
    REQUIRE(cache.mirror_data() == nullptr);
}

namespace {

/** Float ranges the fake commit was asked to back, and whether the next
 *  one fails. */
std::vector<std::pair<std::size_t, std::size_t>> g_commits;
bool g_commit_fails = false;

bool fake_commit(void*, std::size_t off, std::size_t n) {
    if (g_commit_fails) {
        return false;
    }
    g_commits.emplace_back(off, n);
    return true;
}

}  // namespace

// i#1411: a mirror that backs its range as blocks are handed out gets
// each new block backed before use, once, from the end of the backed
// part; a failed commit drops the mirror.
TEST_CASE("kv mirror: blocks are committed as the cache hands them out",
          "[kv][mirror]") {
    PagedKvCache cache(small_geom());
    auto* v = new std::vector<float>(
        PagedKvCache::pool_floats(cache.geometry()), 0.0f);
    g_commits.clear();
    g_commit_fails = false;
    cache.attach_mirror({v, &fake_store, &fake_release, &fake_commit});
    REQUIRE(g_commits.empty());  // no block in use yet
    const std::size_t bs = PagedKvCache::pool_floats(cache.geometry()) /
                           cache.geometry().n_blocks;
    Seq a, b;
    REQUIRE(cache.ensure_capacity(a, 6));  // blocks 0 and 1
    REQUIRE(g_commits.size() == 2);
    CHECK(g_commits[0] == std::pair<std::size_t, std::size_t>{0, bs});
    CHECK(g_commits[1] == std::pair<std::size_t, std::size_t>{bs, bs});
    a.n_tokens = 6;
    REQUIRE(cache.fork(a, b));  // the tail copy takes block 2
    REQUIRE(g_commits.size() == 3);
    CHECK(g_commits[2] == std::pair<std::size_t, std::size_t>{2 * bs, bs});
    cache.release(b);  // block 2 back to the free list: still backed
    Seq c;
    REQUIRE(cache.ensure_capacity(c, 4));  // reuses block 2
    REQUIRE(c.blocks == std::vector<locus::kv::BlockId>{2});
    CHECK(g_commits.size() == 3);
    c.n_tokens = 4;
    g_commit_fails = true;
    REQUIRE(cache.ensure_capacity(c, 4));  // block 3: the device is full
    g_commit_fails = false;
    CHECK(cache.mirror_data() == nullptr);
    c.n_tokens = 8;
    REQUIRE(cache.ensure_capacity(c, 4));  // no mirror: nothing to back
    CHECK(g_commits.size() == 3);
}

TEST_CASE("kv mirror: attach rejects a Q8 / Q4 cache or a bad mirror",
          "[kv][mirror]") {
    std::vector<float> dev(16);
    for (const auto t : {locus::kv::KvType::kQ8, locus::kv::KvType::kQ4}) {
        auto g = small_geom();
        g.kv_dim = 32;
        g.kv_type = t;
        REQUIRE_FALSE(PagedKvCache::mirrorable(t));
        PagedKvCache q(g);
        REQUIRE_THROWS_AS(q.attach_mirror({&dev, &fake_store, nullptr}),
                          std::invalid_argument);
    }
    {
        // An F16 cache keeps a mirror of halves (i#1420).
        auto g = small_geom();
        g.kv_dim = 32;
        g.kv_type = locus::kv::KvType::kF16;
        PagedKvCache h(g);
        REQUIRE(h.mirror_elem_bytes() == 2);
        REQUIRE(h.mirror_half());
        auto* v = new std::vector<float>(1);
        h.attach_mirror({v, &fake_store, &fake_release});
        REQUIRE(h.mirror_data() == v);
    }
    PagedKvCache cache(small_geom());
    REQUIRE_THROWS_AS(cache.attach_mirror({nullptr, &fake_store, nullptr}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(cache.attach_mirror({&dev, nullptr, nullptr}),
                      std::invalid_argument);
    REQUIRE(cache.mirror_data() == nullptr);
}

namespace {

/** @returns the CUDA mirror's contents: its backed part (i#1411), the
 *  rest the host pool's (unused blocks, which nothing reads). */
std::vector<float> load_mirror(const PagedKvCache& cache) {
    const float* host = cache.pool_data();
    std::vector<float> out(host,
                           host + PagedKvCache::pool_floats(cache.geometry()));
    const std::size_t backed = std::min(
        out.size(), locus::backend::cuda_kv_mirror_backed(cache.mirror_data()) /
                        sizeof(float));
    REQUIRE(locus::backend::cuda_kv_mirror_load(cache.mirror_data(), 0,
                                                out.data(), backed));
    return out;
}

/** @returns Whether the CUDA mirror of an F16 cache holds the host
 *  pool's halves bit for bit (its backed part; the rest is unused). */
bool mirror_holds_host_halves(const PagedKvCache& cache) {
    const std::size_t n = PagedKvCache::pool_floats(cache.geometry());
    const auto* host =
        reinterpret_cast<const std::uint16_t*>(cache.qpool_data());
    std::vector<std::uint16_t> out(host, host + n);
    const std::size_t backed = std::min(
        n, locus::backend::cuda_kv_mirror_backed(cache.mirror_data()) /
               sizeof(std::uint16_t));
    REQUIRE(locus::backend::cuda_kv_mirror_load(cache.mirror_data(), 0,
                                                out.data(), backed));
    return std::memcmp(out.data(), host, n * sizeof(std::uint16_t)) == 0;
}

}  // namespace

TEST_CASE("kv mirror: an F16 cache's CUDA mirror holds the stored halves",
          "[kv][mirror][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    auto g = small_geom();
    g.kv_dim = 32;
    g.kv_type = locus::kv::KvType::kF16;
    PagedKvCache cache(g);
    void* dev = locus::backend::cuda_kv_mirror_alloc(
        PagedKvCache::pool_floats(g), cache.mirror_elem_bytes());
    REQUIRE(dev != nullptr);
    cache.attach_mirror({dev, &locus::backend::cuda_kv_mirror_store,
                         &locus::backend::cuda_kv_mirror_free,
                         &locus::backend::cuda_kv_mirror_commit});
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 7));
    std::mt19937 rng(1420);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> k(g.kv_dim), v(g.kv_dim);
    for (std::uint32_t l = 0; l < 2; ++l) {
        for (std::uint32_t p = 0; p < 7; ++p) {
            for (std::uint32_t i = 0; i < g.kv_dim; ++i) {
                k[i] = ud(rng);
                v[i] = ud(rng);
            }
            cache.store_row(seq, l, p, false, k);
            cache.store_row(seq, l, p, true, v);
        }
        cache.sync_rows(seq, l, 0, 7);
    }
    REQUIRE(mirror_holds_host_halves(cache));
}

TEST_CASE("kv mirror: the CUDA mirror holds the stored bits",
          "[kv][mirror][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    PagedKvCache cache(small_geom());
    void* dev = locus::backend::cuda_kv_mirror_alloc(
        PagedKvCache::pool_floats(cache.geometry()), sizeof(float));
    REQUIRE(dev != nullptr);
    cache.attach_mirror({dev, &locus::backend::cuda_kv_mirror_store,
                         &locus::backend::cuda_kv_mirror_free,
                         &locus::backend::cuda_kv_mirror_commit});
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 7));
    std::mt19937 rng(466);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (std::uint32_t l = 0; l < 2; ++l) {
        for (std::uint32_t p = 0; p < 7; ++p) {
            for (std::uint32_t i = 0; i < 4; ++i) {
                cache.k(seq, l, p)[i] = ud(rng);
                cache.v(seq, l, p)[i] = ud(rng);
            }
        }
        cache.sync_rows(seq, l, 0, 7);
    }
    REQUIRE(same_bits(cache, load_mirror(cache).data()));
}

// i#1411: on a device with virtual memory management the CUDA mirror
// reserves the pool and backs it granule by granule as blocks are
// handed out; a copy into the part not backed yet is refused, not run.
TEST_CASE("kv mirror: the CUDA mirror is backed as blocks fill",
          "[kv][mirror][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    PagedKvCache::Geometry g;
    g.n_layers = 2;
    g.kv_dim = 512;
    g.block_tokens = 16;
    g.n_blocks = 64;  // 128 KB blocks, an 8 MB pool
    PagedKvCache cache(g);
    const std::size_t pool = PagedKvCache::pool_floats(g);
    const std::size_t bs = pool / g.n_blocks;
    void* dev = locus::backend::cuda_kv_mirror_alloc(pool, sizeof(float));
    REQUIRE(dev != nullptr);
    cache.attach_mirror({dev, &locus::backend::cuda_kv_mirror_store,
                         &locus::backend::cuda_kv_mirror_free,
                         &locus::backend::cuda_kv_mirror_commit});
    if (locus::backend::cuda_kv_mirror_backed(dev) == SIZE_MAX) {
        SKIP("the device has no virtual memory management");
    }
    CHECK(locus::backend::cuda_kv_mirror_backed(dev) == 0);
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 16));  // block 0
    const std::size_t first = locus::backend::cuda_kv_mirror_backed(dev);
    CHECK(first >= bs * sizeof(float));
    CHECK(first < pool * sizeof(float));
    // The last block is not backed: its copy is refused.
    std::vector<float> row(bs, 1.0f);
    CHECK_FALSE(locus::backend::cuda_kv_mirror_store(
        dev, pool - bs, row.data(), bs));
    // 40 blocks (5 MB) need more granules; their rows reach the device.
    // Committed from a fresh thread, as an engine thread whose first
    // CUDA work is a commit: it has no current context of its own.
    seq.n_tokens = 16;
    bool grown = false;
    std::thread([&] { grown = cache.ensure_capacity(seq, 39 * 16); }).join();
    REQUIRE(grown);
    REQUIRE(cache.mirror_data() != nullptr);
    seq.n_tokens = 40 * 16;
    CHECK(locus::backend::cuda_kv_mirror_backed(dev) >=
          40 * bs * sizeof(float));
    std::mt19937 rng(1411);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (std::uint32_t l = 0; l < g.n_layers; ++l) {
        for (std::uint32_t p = 0; p < seq.n_tokens; ++p) {
            for (std::uint32_t i = 0; i < g.kv_dim; ++i) {
                cache.k(seq, l, p)[i] = ud(rng);
                cache.v(seq, l, p)[i] = ud(rng);
            }
        }
        cache.sync_rows(seq, l, 0, seq.n_tokens);
    }
    REQUIRE(cache.mirror_data() != nullptr);
    REQUIRE(same_bits(cache, load_mirror(cache).data()));
}

// i#1420: a commit on a full card turns the prefill GEMM off to make
// room (free_vram_for_kv); once the cache drops that mirror and it frees
// its memory, the GEMM comes back, or the rest of a long prefill runs
// the tile kernels.
TEST_CASE("kv mirror: freeing a mirror that filled the card gives the "
          "prefill GEMM back",
          "[kv][mirror][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    locus::backend::cuda_pool_set_budget(0);  // clears the GEMM flags
    REQUIRE_FALSE(locus::backend::cuda_gemm_tight());
    // The budget is about 80% of the free VRAM: halves for twice that.
    const std::size_t n = locus::backend::cuda_pool_budget() / 4 * 5;
    void* dev = locus::backend::cuda_kv_mirror_alloc(n, 2);
    REQUIRE(dev != nullptr);
    if (locus::backend::cuda_kv_mirror_backed(dev) == SIZE_MAX) {
        locus::backend::cuda_kv_mirror_free(dev);
        SKIP("the device has no virtual memory management");
    }
    CHECK_FALSE(locus::backend::cuda_kv_mirror_commit(dev, 0, n));
    CHECK(locus::backend::cuda_gemm_tight());  // turned off for the KV
    // i#1436: another cache's mirror, still there, keeps it off.
    void* other = locus::backend::cuda_kv_mirror_alloc(1024, 2);
    REQUIRE(other != nullptr);
    locus::backend::cuda_kv_mirror_free(dev);
    CHECK(locus::backend::cuda_gemm_tight());
    locus::backend::cuda_kv_mirror_free(other);
    CHECK_FALSE(locus::backend::cuda_gemm_tight());
    locus::backend::cuda_pool_set_budget(0);
}

TEST_CASE("kv mirror: CUDA forwards keep the mirror equal to the host",
          "[kv][mirror][cuda]") {
    const auto* cuda = locus::backend::find_backend("cuda");
    if (cuda == nullptr || !cuda->available) {
        SKIP("no usable CUDA backend");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP(path + " absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*cuda);
    auto cache = model.make_cache(16);
    REQUIRE(cache.mirror_data() != nullptr);
    auto ws = model.make_workspace();
    const std::uint32_t nv = model.hparams().n_vocab;
    std::vector<float> logits(2 * nv);

    // Prefill a prompt, decode on it, fork it, then decode both
    // sequences in one batch: every path that writes K/V rows.
    Seq a;
    const std::vector<locus::tok::TokenId> prompt{1, 403, 407, 261, 89};
    REQUIRE(cache.ensure_capacity(a, 64));
    model.forward_batch(prompt, cache, a, ws, {logits.data(), nv});
    model.forward(17, cache, a, ws, {logits.data(), nv});
    Seq b;
    REQUIRE(cache.fork(a, b));
    REQUIRE(cache.ensure_capacity(b, 8));
    Seq* seqs[] = {&a, &b};
    const std::vector<locus::tok::TokenId> step{23, 42};
    model.forward_batch_decode(step, cache, seqs, ws, logits);
    REQUIRE(a.n_tokens == 7);
    REQUIRE(b.n_tokens == 7);
    REQUIRE(same_bits(cache, load_mirror(cache).data()));

    // An F16 cache (i#1420): the device scatter rounds the rows as the
    // host's store_row does, so the mirror holds the host's halves.
    auto hcache = model.make_cache(16, locus::kv::KvType::kF16);
    REQUIRE(hcache.mirror_data() != nullptr);
    Seq c;
    REQUIRE(hcache.ensure_capacity(c, 64));
    model.forward_batch(prompt, hcache, c, ws, {logits.data(), nv});
    model.forward(17, hcache, c, ws, {logits.data(), nv});
    Seq d;
    REQUIRE(hcache.fork(c, d));
    REQUIRE(hcache.ensure_capacity(d, 8));
    Seq* hseqs[] = {&c, &d};
    model.forward_batch_decode(step, hcache, hseqs, ws, logits);
    REQUIRE(c.n_tokens == 7);
    REQUIRE(d.n_tokens == 7);
    REQUIRE(mirror_holds_host_halves(hcache));
}
