// Ideogram 4.6's edit post-process diff_snapback (i#1552) against the
// reference (scripts/image/make-ideogram46-snapback-golden.py, OpenCV
// 4.13).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/image/snapback.hpp"

using locus::image::diff_snapback;
using locus::image::Rgb8;

namespace {

constexpr std::uint32_t kW = 192, kH = 160;

/** The golden script's inputs: a reference, and an output that is the
 *  reference shifted by +6 plus noise in [-3, 3], with the rectangle
 *  [60, 130) x [50, 110) inverted. */
void inputs(Rgb8& ref, Rgb8& out) {
    ref = {kW, kH, std::vector<std::uint8_t>(kW * kH * 3)};
    out = ref;
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                const std::uint32_t r =
                    (x * 7 + y * 13 + c * 50 + ((x * y) >> 5)) & 255;
                const std::uint32_t hsh = (x * 73856093u) ^
                                          (y * 19349663u) ^ (c * 83492791u);
                const int noise = static_cast<int>(hsh % 7) - 3;
                int o = std::clamp(static_cast<int>(r) + 6 + noise, 0, 255);
                if (y >= 50 && y < 110 && x >= 60 && x < 130) {
                    o = 255 - static_cast<int>(r);
                }
                const std::size_t i = (std::size_t{y} * kW + x) * 3 + c;
                ref.rgb[i] = static_cast<std::uint8_t>(r);
                out.rgb[i] = static_cast<std::uint8_t>(o);
            }
        }
    }
}

}  // namespace

TEST_CASE("ideogram46 snapback matches the reference", "[ideogram46]") {
    std::ifstream f(std::string(LOCUS_SOURCE_DIR) +
                        "/tests/golden/ideogram46_snapback.bin",
                    std::ios::binary);
    REQUIRE(f.good());
    const std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
    const std::size_t np = std::size_t{kW} * kH;
    REQUIRE(blob.size() == np * 3 + np * 4);
    std::vector<float> want_a(np);
    std::memcpy(want_a.data(), blob.data() + np * 3, np * 4);

    Rgb8 ref, out;
    inputs(ref, out);
    std::vector<float> a;
    const Rgb8 got = diff_snapback(out, ref, {}, &a);
    REQUIRE(got.w == kW);
    REQUIRE(got.h == kH);

    // The blend weight: the blur, the threshold and the chamfer distance.
    double worst_a = 0;
    for (std::size_t i = 0; i < np; ++i) {
        worst_a = std::max(worst_a, double(std::abs(a[i] - want_a[i])));
    }
    // The result, byte by byte.
    int worst = 0;
    std::size_t off = 0;
    for (std::size_t i = 0; i < np * 3; ++i) {
        const int e = std::abs(int(got.rgb[i]) -
                               int(static_cast<std::uint8_t>(blob[i])));
        worst = std::max(worst, e);
        off += e > 0 ? 1 : 0;
    }
    WARN("snapback: weight max |diff| " << worst_a << ", bytes off " << off
                                        << " of " << np * 3 << ", max "
                                        << worst);
    // OpenCV's float RGB -> Lab runs through its packed 33^3 fixed-point
    // table (a and b in steps of 1 / 64, up to 0.47 from the formulas
    // used here), so the color match moves bytes by 1 (10.7% of them on
    // the M4).
    CHECK(worst_a <= 1e-5);
    CHECK(worst <= 1);
    CHECK(off <= np * 3 * 15 / 100);
}

// i#1552: snapback on a 1024 x 1024 edit (the reference's default
// output size), best of 3.
TEST_CASE("bench: ideogram46 snapback at 1024 px", "[.bench][ideogram46]") {
    constexpr std::uint32_t n = 1024;
    Rgb8 ref{n, n, std::vector<std::uint8_t>(std::size_t{n} * n * 3)};
    Rgb8 out = ref;
    for (std::uint32_t y = 0; y < n; ++y) {
        for (std::uint32_t x = 0; x < n; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                const std::size_t i = (std::size_t{y} * n + x) * 3 + c;
                ref.rgb[i] = static_cast<std::uint8_t>(x * 3 + y * 5 + c * 40);
                const bool edit = x >= 300 && x < 700 && y >= 200 && y < 600;
                out.rgb[i] = edit ? static_cast<std::uint8_t>(255 - ref.rgb[i])
                                  : static_cast<std::uint8_t>(
                                        std::min(255, ref.rgb[i] + 5));
            }
        }
    }
    double best = 1e30;
    for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)diff_snapback(out, ref);
        const std::chrono::duration<double, std::milli> dt =
            std::chrono::steady_clock::now() - t0;
        best = std::min(best, dt.count());
    }
    std::printf("ideogram46 snapback 1024 x 1024: %.0f ms\n", best);
}

TEST_CASE("ideogram46 snapback keeps an unchanged image", "[ideogram46]") {
    Rgb8 ref, out;
    inputs(ref, out);
    // No pixel changes enough: nothing of the output is kept.
    const Rgb8 same = diff_snapback(ref, ref);
    CHECK(same.rgb == ref.rgb);
    Rgb8 shifted = ref;
    for (auto& v : shifted.rgb) {
        v = static_cast<std::uint8_t>(std::min(255, v + 4));
    }
    CHECK(diff_snapback(shifted, ref).rgb == ref.rgb);
    // Sizes must match.
    Rgb8 small{kW - 1, kH, std::vector<std::uint8_t>((kW - 1) * kH * 3)};
    CHECK_THROWS_AS(diff_snapback(small, ref), std::invalid_argument);
}
