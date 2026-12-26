#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"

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

// i#1818: a weight whose buffer, bound whole, passes the storage-buffer
// limit is never bound: matvec_vulkan runs it on the CPU (a fallback
// counted), a smaller one stays on the GPU, and the GPU forwards
// decline a model holding such a weight (it then runs per op).
TEST_CASE("a weight past the storage-buffer limit runs on the CPU",
          "[vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    using locus::backend::Mat;
    struct Restore {
        ~Restore() { locus::backend::vulkan_set_max_storage_range_for_test(0); }
    } restore;
    const auto past_limit = [] {
        std::uint64_t n = 0;
        locus::backend::for_each_fallback(
            [&](const locus::backend::Fallback& f) {
                if (f.from == "vulkan" &&
                    f.reason == "weight past the storage-buffer limit") {
                    n += f.n.load();
                }
            });
        return n;
    };
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 20;  // 1 MiB
    locus::backend::vulkan_set_max_storage_range_for_test(kLimit);
    constexpr std::uint32_t cols = 512;
    std::mt19937 rng(1818);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = d(rng);
    }
    // 600 F32 rows (1.2 MB) are past the limit; 200 (400 KB) are not.
    for (const std::uint32_t rows : {600u, 200u}) {
        std::vector<float> w(std::size_t{rows} * cols);
        for (auto& v : w) {
            v = d(rng);
        }
        const Mat m{locus::gguf::TensorType::kF32,
                    reinterpret_cast<const std::byte*>(w.data()), rows, cols};
        std::vector<float> want(rows), got(rows);
        locus::backend::matvec(m, x, want);
        const std::uint64_t before = past_limit();
        locus::backend::matvec_vulkan(m, x, got);
        INFO("rows " << rows);
        CHECK(past_limit() - before == (rows == 600u ? 1u : 0u));
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[r] == Catch::Approx(want[r]).margin(1e-4));
        }
    }

    // stories260K: its largest GPU weight (output.weight, 512 x 64 F32,
    // 128 KiB) fits 1 MiB, not 64 KiB.
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        return;
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(locus::backend::resolve_backend("vulkan"));
    CHECK(locus::backend::vulkan_forward_supported(model));
    locus::backend::vulkan_set_max_storage_range_for_test(64 << 10);
    CHECK_FALSE(locus::backend::vulkan_forward_supported(model));
}
