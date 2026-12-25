// i#1686: on a discrete GPU each weight goes to device-local memory
// through a host-visible staging buffer. A batch holds at most the
// staging cap of it (past the cap, pending copies go in a one-shot
// submit), and a failed staging allocation does not read as a full
// device.

#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/vulkan/context.hpp"

using locus::backend::MemKind;
using locus::backend::vk::Kernel;
using locus::backend::vk::VulkanContext;

namespace {

constexpr std::uint32_t kRows = 64, kCols = 256;
constexpr std::size_t kWeightBytes = std::size_t{kRows} * kCols * 4;

/** Weight w's values: distinct per weight, small and exact in F32. */
std::vector<float> weight(int w) {
    std::vector<float> v(std::size_t{kRows} * kCols);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i + w) % 7) - 3) * 0.25f;
    }
    return v;
}

/** A device-local (or fallback) weight buffer holding weight(w). */
VulkanContext::Buffer make_weight(VulkanContext& ctx, int w) {
    const auto v = weight(w);
    auto b = ctx.create_buffer(kWeightBytes, MemKind::kWeights);
    std::memcpy(ctx.mapped(b), v.data(), kWeightBytes);
    return b;
}

/** Records out = weight * x for one weight into the open batch. */
void record_matvec(VulkanContext& ctx, VulkanContext::Buffer wb,
                   VulkanContext::Buffer xb, VulkanContext::Buffer ob) {
    const VulkanContext::Buffer bufs[] = {wb, xb, ob};
    const std::uint32_t push[] = {
        kRows, kCols, 0, 0, 0, 0, std::bit_cast<std::uint32_t>(1.0f)};
    ctx.dispatch(Kernel::kMatvecF32, bufs, push,
                 VulkanContext::matvec_groups(Kernel::kMatvecF32, kRows));
}

/** Checks ob against weight(w) * x. */
void check_out(VulkanContext& ctx, VulkanContext::Buffer ob, int w,
               const std::vector<float>& x) {
    const auto v = weight(w);
    const auto* got = static_cast<const float*>(ctx.mapped(ob));
    for (std::uint32_t r = 0; r < kRows; ++r) {
        float want = 0.0f;
        for (std::uint32_t c = 0; c < kCols; ++c) {
            want += v[std::size_t{r} * kCols + c] * x[c];
        }
        REQUIRE(got[r] == Catch::Approx(want).margin(1e-3));
    }
}

/** Uploads `n` weights inside one batch, one dispatch each (as a first
 *  forward does), and checks every output. @returns the peak staging. */
std::size_t one_batch(VulkanContext& ctx, int n) {
    std::vector<float> x(kCols);
    for (std::uint32_t i = 0; i < kCols; ++i) {
        x[i] = static_cast<float>(i % 5) - 2.0f;
    }
    auto xb = ctx.create_buffer(x.size() * 4);
    std::memcpy(ctx.mapped(xb), x.data(), x.size() * 4);
    std::vector<VulkanContext::Buffer> ws, outs;
    ctx.reset_stage_peak_for_test();
    ctx.begin_batch();
    for (int w = 0; w < n; ++w) {
        ws.push_back(make_weight(ctx, w));
        outs.push_back(ctx.create_buffer(std::size_t{kRows} * 4));
        record_matvec(ctx, ws.back(), xb, outs.back());
    }
    ctx.end_batch();
    const std::size_t peak = ctx.stage_peak_bytes();
    for (int w = 0; w < n; ++w) {
        CAPTURE(w);
        REQUIRE(ctx.device_local(ws[w]));
        check_out(ctx, outs[w], w, x);
    }
    for (auto b : ws) ctx.destroy_buffer(b);
    for (auto b : outs) ctx.destroy_buffer(b);
    ctx.destroy_buffer(xb);
    return peak;
}

}  // namespace

TEST_CASE("vulkan staging stays under its cap in a first batch",
          "[vulkan][staging]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    if (!ctx.device_local_weights()) {
        SKIP("unified memory: weights are mapped in place, with no "
             "staging buffer to bound (i#1686)");
    }
    const std::size_t saved = ctx.stage_cap();
    struct Restore {
        VulkanContext& ctx;
        std::size_t cap;
        ~Restore() { ctx.set_stage_cap_for_test(cap); }
    } restore{ctx, saved};
    constexpr int kWeights = 12;
    // No cap in effect: the batch holds every weight's staging, as
    // before i#1686.
    ctx.set_stage_cap_for_test(std::size_t{1} << 40);
    CHECK(one_batch(ctx, kWeights) == kWeights * kWeightBytes);
    // A cap of three weights: past it the pending copies go at once, so
    // the batch never holds more than the cap plus the weight being
    // made, and every output still matches.
    ctx.set_stage_cap_for_test(3 * kWeightBytes);
    CHECK(one_batch(ctx, kWeights) <= 4 * kWeightBytes);
    // A cap under one weight: every copy goes on its own.
    ctx.set_stage_cap_for_test(1);
    CHECK(one_batch(ctx, kWeights) <= 2 * kWeightBytes);
}

TEST_CASE("vulkan staging failure does not read as a full device",
          "[vulkan][staging]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    if (!ctx.device_local_weights()) {
        SKIP("unified memory: weights are mapped in place, with no "
             "staging buffer to fail (i#1686)");
    }
    // Nothing pending to flush, so there is no retry: the weight falls
    // back to mappable memory, marked as a staging failure, not a full
    // device (the weight pool's spilled() is !device_local &&
    // !staging_failed).
    ctx.fail_staging_for_test(1);
    auto fell = make_weight(ctx, 0);
    CHECK_FALSE(ctx.device_local(fell));
    CHECK(ctx.staging_failed(fell));
    // The next weight goes to the device again.
    auto next = make_weight(ctx, 1);
    CHECK(ctx.device_local(next));
    CHECK_FALSE(ctx.staging_failed(next));
    // With weights pending (`next` and `pending`, never recorded), a
    // failed staging flushes them and retries: the retry succeeds, so
    // the new weight is device-local too.
    auto pending = make_weight(ctx, 2);
    ctx.fail_staging_for_test(1);
    auto retried = make_weight(ctx, 3);
    CHECK(ctx.device_local(retried));
    CHECK_FALSE(ctx.staging_failed(retried));
    ctx.fail_staging_for_test(0);
    // Every weight still computes right, the fallback one included.
    std::vector<float> x(kCols);
    for (std::uint32_t i = 0; i < kCols; ++i) {
        x[i] = static_cast<float>(i % 3) - 1.0f;
    }
    auto xb = ctx.create_buffer(x.size() * 4);
    std::memcpy(ctx.mapped(xb), x.data(), x.size() * 4);
    const VulkanContext::Buffer ws[] = {fell, next, pending, retried};
    std::vector<VulkanContext::Buffer> outs;
    ctx.begin_batch();
    for (auto wb : ws) {
        outs.push_back(ctx.create_buffer(std::size_t{kRows} * 4));
        record_matvec(ctx, wb, xb, outs.back());
    }
    ctx.end_batch();
    for (int w = 0; w < 4; ++w) {
        CAPTURE(w);
        check_out(ctx, outs[w], w, x);
    }
    for (auto b : ws) ctx.destroy_buffer(b);
    for (auto b : outs) ctx.destroy_buffer(b);
    ctx.destroy_buffer(xb);
}
