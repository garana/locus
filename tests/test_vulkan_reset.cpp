#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"

namespace {

// #56: the Vulkan backend keeps a process-lifetime State singleton
// whose weight pool is unbounded (never evicts); its GPU-mapped KV
// pools go with their caches (i#428), but the weights stay. A test
// process that runs many models across many cases therefore
// accumulates device allocations until
// V3DV (or any Vulkan device) runs out -- surfacing as
// "vulkan: allocate memory" in a later case (deterministic on the
// 4GB Pi, a rare 1-assertion-short flake on 32GB MoltenVK). Free
// that state after EVERY test case so allocations do not pile up
// across the run; a listener covers new vulkan tests automatically.
// Mirrors the CUDA reset (505805d). Test lifecycle only -- in
// production the resident pool is the intended per-process working
// set, so the reset is not wired into forward()/make_cache().
struct VulkanResetListener : Catch::EventListenerBase {
    using Catch::EventListenerBase::EventListenerBase;

    void testCaseEnded(Catch::TestCaseStats const&) override {
        if (locus::backend::vulkan_backend_usable()) {
            locus::backend::vulkan_reset_state();
        }
    }
};

}  // namespace

CATCH_REGISTER_LISTENER(VulkanResetListener)

// i#428: a KV cache built on the Vulkan backend frees its GPU pool when
// it is destroyed (a moved-from cache does not free it twice), so a
// process that builds caches again and again does not run out.
TEST_CASE("vulkan KV pools are freed with their cache", "[vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(locus::backend::resolve_backend("vulkan"));
    const std::size_t base = locus::backend::vulkan_kv_pool_count();
    for (int i = 0; i < 20; ++i) {
        auto a = model.make_cache(8);
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base + 1);
        auto b = std::move(a);  // ownership moves; still one pool
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base + 1);
    }
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base);

    // i#445: a reset keeps a live cache's pool, and the cache still
    // frees it afterwards.
    {
        auto c = model.make_cache(8);
        locus::backend::vulkan_reset_state();
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base + 1);
    }
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base);
}

// i#1673: a KV pool past the device's maxStorageBufferRange (the forwards
// bind it whole and index it with 32-bit offsets) is refused, and the
// model's cache then lives in host memory: vulkan_alloc_kv returns
// nullptr, no device pool is kept, and the cache still works.
TEST_CASE("vulkan_alloc_kv refuses a pool past the storage-buffer limit",
          "[vulkan][kv]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("stories260K.gguf absent");
    }
    struct Restore {
        ~Restore() { locus::backend::vulkan_set_max_storage_range_for_test(0); }
    } restore;
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 20;  // 1 MiB
    locus::backend::vulkan_set_max_storage_range_for_test(kLimit);
    const std::size_t base = locus::backend::vulkan_kv_pool_count();

    // The edge: the largest pool whose bound range (its bytes plus the
    // buffer slack, i#1814) is the limit is kept, one float more is
    // refused, with nothing left behind.
    constexpr std::size_t kEdge =
        (kLimit - locus::backend::vk::VulkanContext::kBufferSlack) / 4;
    static_assert(locus::backend::vk::VulkanContext::bound_bytes(kEdge * 4) ==
                  kLimit);
    float* at = locus::backend::vulkan_alloc_kv(kEdge);
    REQUIRE(at != nullptr);
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base + 1);
    locus::backend::vulkan_free_kv(at);
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base);
    REQUIRE(locus::backend::vulkan_alloc_kv(kEdge + 1) == nullptr);
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base);

    // A model whose pool is over the limit gets a host pool (F32 and
    // Q8), and a small one still gets a device pool.
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(locus::backend::resolve_backend("vulkan"));
    std::uint32_t big = 8;
    while (model.kv_pool_bytes(big) <= kLimit) {
        big *= 2;
    }
    {
        auto host = model.make_cache(big);
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base);
        REQUIRE(host.pool_data() != nullptr);
        std::uint32_t bigq = big;
        while (model.kv_pool_bytes(bigq, locus::kv::KvType::kQ8) <= kLimit) {
            bigq *= 2;
        }
        auto hostq = model.make_cache(bigq, locus::kv::KvType::kQ8);
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base);
        auto small = model.make_cache(1);
        REQUIRE(model.kv_pool_bytes(1) <= kLimit);
        REQUIRE(locus::backend::vulkan_kv_pool_count() == base + 1);
    }
    REQUIRE(locus::backend::vulkan_kv_pool_count() == base);
}

namespace {

/** Restores the device's storage-buffer limit when a case ends. */
struct RestoreStorageRange {
    RestoreStorageRange() = default;
    RestoreStorageRange(const RestoreStorageRange&) = delete;
    RestoreStorageRange& operator=(const RestoreStorageRange&) = delete;
    ~RestoreStorageRange() {
        locus::backend::vulkan_set_max_storage_range_for_test(0);
    }
};

/** @returns The "weight past the storage-buffer limit" CPU fallbacks
 *  counted so far. */
std::uint64_t past_limit_fallbacks() {
    std::uint64_t n = 0;
    locus::backend::for_each_fallback([&](const locus::backend::Fallback& f) {
        if (f.from == "vulkan" &&
            f.reason == "weight past the storage-buffer limit") {
            n += f.n.load();
        }
    });
    return n;
}

}  // namespace

// i#1845: a weight whose buffer, bound whole, passes the storage-buffer
// limit stays on the GPU: matvec_vulkan binds it in row slices, each
// within the limit, and counts no CPU fallback. Its result matches the
// whole binding's (same kernel) and the CPU's. A weight whose one row
// cannot fit a slice still runs on the CPU (i#1818), a fallback counted.
TEST_CASE("a weight past the storage-buffer limit runs in row slices",
          "[vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    using locus::backend::Mat;
    RestoreStorageRange restore;
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 20;  // 1 MiB
    constexpr std::uint32_t cols = 512;
    std::mt19937 rng(1845);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = d(rng);
    }
    struct Case {
        locus::gguf::TensorType type;
        std::uint32_t rows;
        std::uint64_t past;  // the CPU fallbacks it counts under kLimit
    };
    // F32 rows are 2 KiB: 511 fit a slice, so 600 rows (1.2 MB) take a
    // slice and a ragged one of 89, 1100 rows take 511 + 511 + 78, and
    // 200 rows (400 KB) bind whole. Q8_0 rows are 544 bytes: 2500 rows
    // (1.36 MB) take 1927 + 573, and the second slice starts 224 bytes
    // past an aligned offset.
    const Case cases[] = {{locus::gguf::TensorType::kF32, 600, 0},
                          {locus::gguf::TensorType::kF32, 1100, 0},
                          {locus::gguf::TensorType::kF32, 200, 0},
                          {locus::gguf::TensorType::kQ8_0, 2500, 0}};
    for (const Case& c : cases) {
        const bool f32 = c.type == locus::gguf::TensorType::kF32;
        const std::size_t row_bytes = f32 ? cols * 4 : cols / 32 * 34;
        std::vector<std::byte> w(row_bytes * c.rows);
        if (f32) {
            for (std::size_t i = 0; i < w.size() / 4; ++i) {
                const float v = d(rng);
                std::memcpy(w.data() + i * 4, &v, 4);
            }
        } else {
            for (std::size_t b = 0; b < w.size() / 34; ++b) {
                std::byte* blk = w.data() + b * 34;
                const std::uint16_t s = locus::backend::f32_to_f16(0.01f);
                std::memcpy(blk, &s, 2);
                for (int i = 0; i < 32; ++i) {
                    blk[2 + i] = static_cast<std::byte>(
                        static_cast<std::int8_t>(qd(rng)));
                }
            }
        }
        const Mat m{c.type, w.data(), c.rows, cols};
        std::vector<float> want(c.rows), whole(c.rows), got(c.rows);
        locus::backend::matvec(m, x, want);
        locus::backend::vulkan_set_max_storage_range_for_test(0);
        locus::backend::matvec_vulkan(m, x, whole);
        locus::backend::vulkan_set_max_storage_range_for_test(kLimit);
        const std::uint64_t before = past_limit_fallbacks();
        locus::backend::matvec_vulkan(m, x, got);
        INFO("type " << static_cast<int>(c.type) << ", rows " << c.rows);
        CHECK(past_limit_fallbacks() - before == c.past);
        for (std::uint32_t r = 0; r < c.rows; ++r) {
            INFO("row " << r);
            REQUIRE(got[r] ==
                    Catch::Approx(whole[r]).margin(1e-5).epsilon(1e-5));
            // The CPU's Q8_0 matvec may quantize x: a looser bound.
            REQUIRE(got[r] == Catch::Approx(want[r])
                                  .margin(f32 ? 1e-4 : 0.3)
                                  .epsilon(f32 ? 1e-4 : 2e-2));
        }
        // The pool keys a weight by its address: the next case's buffer
        // may reuse it.
        locus::backend::vulkan_release_weights(w.data(), w.size());
    }

    // A 2 KiB limit cannot hold one 2 KiB F32 row plus the slack: the
    // weight runs on the CPU, a fallback counted.
    std::vector<float> w(std::size_t{4} * cols);
    for (auto& v : w) {
        v = d(rng);
    }
    const Mat m{locus::gguf::TensorType::kF32,
                reinterpret_cast<const std::byte*>(w.data()), 4, cols};
    std::vector<float> want(4), got(4);
    locus::backend::matvec(m, x, want);
    locus::backend::vulkan_set_max_storage_range_for_test(cols * 4);
    const std::uint64_t before = past_limit_fallbacks();
    locus::backend::matvec_vulkan(m, x, got);
    CHECK(past_limit_fallbacks() - before == 1);
    for (std::uint32_t r = 0; r < 4; ++r) {
        REQUIRE(got[r] == Catch::Approx(want[r]).margin(1e-4));
    }
}

// i#1845: a model whose output head passes the storage-buffer limit
// keeps the GPU forwards, its head bound in row slices. stories260K's
// head (output.weight, 512 x 64 F32, 128 KiB) passes 64 KiB: the
// single-token forward (whole head and a row range across a slice
// edge), the batched prefill and the multi-sequence forward give the
// logits of the unlowered run. A layer weight past the limit still
// declines the model (i#1818).
TEST_CASE("a model whose head passes the storage-buffer limit keeps the "
          "GPU forward",
          "[vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("stories260K.gguf absent");
    }
    RestoreStorageRange restore;
    constexpr std::uint64_t kLimit = std::uint64_t{64} << 10;
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(locus::backend::resolve_backend("vulkan"));
    const std::uint32_t n_vocab = model.hparams().n_vocab;
    const locus::backend::Mat& head = model.output_weight();
    REQUIRE(locus::backend::mat_row_bytes(head) * head.rows > kLimit);
    // Caches whose pools fit the lowered limit, so they stay on the GPU.
    std::uint32_t blocks = 1;
    while (blocks < 8 && model.kv_pool_bytes(blocks * 2) <= kLimit) {
        blocks *= 2;
    }
    REQUIRE(model.kv_pool_bytes(blocks) <= kLimit);
    REQUIRE(model.cache_tokens(blocks) >= 8);
    const std::vector<locus::tok::TokenId> toks = {1, 50, 100, 200};
    const auto n_toks = static_cast<std::uint32_t>(toks.size());
    // Rows [100, 400) cross the first slice's end (254 rows of 256 B).
    constexpr std::uint32_t kRowBegin = 100, kRowEnd = 400;

    struct Logits {
        std::vector<float> single, part, batch, multi0, multi1;
        bool multi = false;
    };
    const auto run = [&] {
        Logits o;
        o.single.resize(n_vocab);
        o.part.resize(n_vocab);
        o.batch.resize(std::size_t{n_vocab} * toks.size());
        o.multi0.resize(n_vocab);
        o.multi1.resize(n_vocab);
        {
            auto c = model.make_cache(blocks);
            locus::kv::PagedKvCache::Seq s;
            REQUIRE(c.ensure_capacity(s, n_toks));
            for (const auto t : toks) {
                REQUIRE(locus::backend::vulkan_forward(model, t, c, s,
                                                       o.single));
            }
            c.release(s);
        }
        {
            auto c = model.make_cache(blocks);
            locus::kv::PagedKvCache::Seq s;
            REQUIRE(c.ensure_capacity(s, n_toks));
            for (const auto t : toks) {
                REQUIRE(locus::backend::vulkan_forward(
                    model, t, c, s, o.part, kRowBegin, kRowEnd));
            }
            c.release(s);
        }
        {
            auto c = model.make_cache(blocks);
            locus::kv::PagedKvCache::Seq s;
            REQUIRE(c.ensure_capacity(s, n_toks));
            REQUIRE(locus::backend::vulkan_forward_batch(model, toks, c, s,
                                                         o.batch, true));
            c.release(s);
        }
        {
            auto c = model.make_cache(blocks);
            locus::kv::PagedKvCache::Seq s0, s1;
            REQUIRE(c.ensure_capacity(s0, 1));
            REQUIRE(c.ensure_capacity(s1, 1));
            // The multi forward writes each step's normed state too.
            std::vector<float> normed(std::size_t{2} * model.hparams().n_embd);
            const std::span<float> n0 =
                std::span(normed).first(model.hparams().n_embd);
            const std::span<float> n1 =
                std::span(normed).last(model.hparams().n_embd);
            const locus::model::EmbedStep steps[] = {
                {toks[0], {}, &s0, o.multi0, n0},
                {toks[1], {}, &s1, o.multi1, n1}};
            o.multi = locus::backend::vulkan_forward_multi(model, steps, c, 0,
                                                           n_vocab);
            c.release(s0);
            c.release(s1);
        }
        return o;
    };
    const auto same = [](std::span<const float> a, std::span<const float> b) {
        REQUIRE(a.size() == b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            INFO("logit " << i);
            REQUIRE(a[i] == Catch::Approx(b[i]).margin(1e-4).epsilon(1e-4));
        }
    };

    REQUIRE(locus::backend::vulkan_forward_supported(model));
    const Logits want = run();
    locus::backend::vulkan_set_max_storage_range_for_test(kLimit);
    REQUIRE(locus::backend::vulkan_forward_supported(model));
    const std::uint64_t before = past_limit_fallbacks();
    const Logits got = run();
    CHECK(past_limit_fallbacks() == before);
    same(got.single, want.single);
    same(std::span(got.part).subspan(kRowBegin, kRowEnd - kRowBegin),
         std::span(want.part).subspan(kRowBegin, kRowEnd - kRowBegin));
    same(got.batch, want.batch);
    REQUIRE(got.multi == want.multi);
    if (got.multi) {
        same(got.multi0, want.multi0);
        same(got.multi1, want.multi1);
    }

    // A layer weight past the limit (layer 0's wq, bound whole with the
    // slack) still declines the model.
    const locus::backend::Mat& wq = model.layers()[0].wq;
    locus::backend::vulkan_set_max_storage_range_for_test(
        locus::backend::mat_row_bytes(wq) * wq.rows);
    CHECK_FALSE(locus::backend::vulkan_forward_supported(model));
}
