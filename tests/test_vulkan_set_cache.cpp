// i#1703: destroy_buffer drops only the cached descriptor sets that bind
// the destroyed buffer; every other set is reused, the reverse index
// leaves nothing behind, and the dropped sets (still allocated) count
// toward the cap that resets the pools.

#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/vulkan/context.hpp"

using locus::backend::vk::Kernel;
using locus::backend::vk::VulkanContext;

namespace {

constexpr std::uint32_t kRows = 8, kCols = 32;

/** A random F32 weight matrix in a new buffer; its values in `w`. */
VulkanContext::Buffer weight(VulkanContext& ctx, std::vector<float>& w,
                             std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    w.resize(std::size_t{kRows} * kCols);
    for (auto& v : w) {
        v = d(rng);
    }
    auto b = ctx.create_buffer(w.size() * 4);
    ctx.write_buffer(b, std::as_bytes(std::span(w)));
    return b;
}

/** Records one kMatvecF32 of w, x into o. */
void matvec(VulkanContext& ctx, VulkanContext::Buffer w,
            VulkanContext::Buffer x, VulkanContext::Buffer o) {
    const VulkanContext::Buffer bufs[] = {w, x, o};
    const std::uint32_t push[] = {kRows, kCols, 0, 0, 0, 0,
                                  std::bit_cast<std::uint32_t>(1.0f)};
    ctx.dispatch(Kernel::kMatvecF32, bufs, push,
                 VulkanContext::matvec_groups(Kernel::kMatvecF32, kRows));
}

/** Checks o against w * x on the host. */
void check_out(VulkanContext& ctx, VulkanContext::Buffer o,
               const std::vector<float>& w, const std::vector<float>& x) {
    std::vector<float> got(kRows);
    ctx.read_buffer(o, std::as_writable_bytes(std::span(got)));
    for (std::uint32_t r = 0; r < kRows; ++r) {
        float want = 0.0f;
        for (std::uint32_t c = 0; c < kCols; ++c) {
            want += w[std::size_t{r} * kCols + c] * x[c];
        }
        INFO("row " << r);
        REQUIRE(std::fabs(got[r] - want) <= 1e-4f * (1.0f + std::fabs(want)));
    }
}

}  // namespace

TEST_CASE("vulkan destroy_buffer keeps the other buffers' descriptor sets",
          "[vulkan][set-cache]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(1703);
    std::vector<float> w1, w2, w3, x(kCols);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) {
        v = d(rng);
    }
    auto xb = ctx.create_buffer(x.size() * 4);
    ctx.write_buffer(xb, std::as_bytes(std::span(x)));
    auto ob = ctx.create_buffer(kRows * 4);
    auto a = weight(ctx, w1, rng);
    auto b = weight(ctx, w2, rng);

    // Relative to what the context cached on its own before.
    const auto base = ctx.set_cache_stats();
    ctx.begin_batch();
    matvec(ctx, a, xb, ob);
    matvec(ctx, b, xb, ob);
    ctx.end_batch();
    const auto s0 = ctx.set_cache_stats();
    REQUIRE(s0.cached == base.cached + 2);
    REQUIRE(s0.indexed == base.indexed + 4);  // a, b, x, o

    // B goes: its set goes, A's stays and is reused (no new set).
    ctx.destroy_buffer(b);
    const auto s1 = ctx.set_cache_stats();
    CHECK(s1.cached == base.cached + 1);
    CHECK(s1.indexed == base.indexed + 3);  // a, x, o
    CHECK(s1.allocated == s0.allocated);  // still allocated in the pool
    ctx.begin_batch();
    matvec(ctx, a, xb, ob);
    ctx.end_batch();
    CHECK(ctx.set_cache_stats().allocated == s0.allocated);
    check_out(ctx, ob, w1, x);

    // A new buffer (it may get B's old handle) gets a new set, and the
    // result is its own, not B's.
    auto c = weight(ctx, w3, rng);
    ctx.begin_batch();
    matvec(ctx, c, xb, ob);
    ctx.end_batch();
    CHECK(ctx.set_cache_stats().allocated == s0.allocated + 1);
    check_out(ctx, ob, w3, x);

    // A key that binds two buffers: dropping one buffer drops the key
    // from the other's entry too, and the second destroy finds nothing
    // left (no dangling key, no empty entry).
    ctx.destroy_buffer(xb);  // in A's and C's keys
    const auto s2 = ctx.set_cache_stats();
    CHECK(s2.cached == base.cached);
    CHECK(s2.indexed == base.indexed);
    ctx.destroy_buffer(a);
    ctx.destroy_buffer(c);
    CHECK(ctx.set_cache_stats().indexed == base.indexed);
    ctx.destroy_buffer(ob);
}

TEST_CASE("vulkan dropped descriptor sets count toward the pool reset",
          "[vulkan][set-cache]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    constexpr std::size_t kCap = 64;
    ctx.set_descriptor_set_cap_for_test(kCap);
    std::mt19937 rng(17031);
    std::vector<float> w, x(kCols, 0.5f);
    auto xb = ctx.create_buffer(x.size() * 4);
    ctx.write_buffer(xb, std::as_bytes(std::span(x)));
    auto ob = ctx.create_buffer(kRows * 4);
    // A transient weight a batch, as a spilling weight pool does: each
    // batch orphans one set.
    std::size_t peak = 0;
    bool reset = false;
    const auto base = ctx.set_cache_stats();
    std::size_t last = base.allocated;
    for (int i = 0; i < 3 * static_cast<int>(kCap); ++i) {
        auto t = weight(ctx, w, rng);
        ctx.begin_batch();
        matvec(ctx, t, xb, ob);
        ctx.end_batch();
        if (i % 50 == 0) {
            check_out(ctx, ob, w, x);
        }
        ctx.destroy_buffer(t);
        const auto s = ctx.set_cache_stats();
        peak = std::max(peak, s.allocated);
        reset = reset || s.allocated < last;
        last = s.allocated;
        // The index holds only live keys' buffers: the transient's key
        // left x's and o's entries with it. A pool reset also drops the
        // context's own sets, so the counts may fall below the base.
        REQUIRE(s.indexed <= base.indexed);
        REQUIRE(s.cached <= base.cached);
    }
    CHECK(reset);
    CHECK(peak <= kCap);
    ctx.destroy_buffer(xb);
    ctx.destroy_buffer(ob);
}
