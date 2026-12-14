// Qwen3-VL's vision tower, as HiDream-O1-Image's edits use it (i#1511).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/qwen3_vision.hpp"

using locus::image::Qwen3Vision;

namespace {

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

/** rms(got - want) / rms(want). */
double rel_err(const float* got, const float* want, std::size_t n) {
    double e = 0.0, r = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        e += (double{got[i]} - want[i]) * (double{got[i]} - want[i]);
        r += double{want[i]} * want[i];
    }
    return std::sqrt(e / r);
}

}  // namespace

// i#1511: the processor's patches, the tower's tokens and the deepstack
// feature against transformers' Qwen2VLImageProcessor (resize off) and
// Qwen3VLVisionModel on the real weights, cut to 9 blocks
// (scripts/image/make-hidream-vision-golden.py; keep the image and the
// cut in sync).
TEST_CASE("qwen3 vision tower matches transformers on real weights",
          "[hidream][image]") {
    const std::string path = kDir + "models/hidream-o1-vision-9b-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP(path + " absent; see scripts/image/convert-hidream-o1.py "
                    "--vision-only --vision-blocks 9");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(Qwen3Vision::present(g));
    const auto v = Qwen3Vision::load(g);
    REQUIRE(v.patch_size() == 16);
    REQUIRE(v.out_dim() == 4096);
    REQUIRE(v.deepstack_layers() == std::vector<std::uint32_t>{8});

    constexpr std::uint32_t kH = 64, kW = 96;
    std::vector<std::uint8_t> rgb(std::size_t{kH} * kW * 3);
    for (std::uint32_t y = 0; y < kH; ++y) {
        for (std::uint32_t x = 0; x < kW; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                rgb[(std::size_t{y} * kW + x) * 3 + c] =
                    static_cast<std::uint8_t>((y * 7 + x * 13 + c * 61) %
                                              256);
            }
        }
    }
    const std::size_t np = (kH / 16) * (kW / 16), nt = np / 4;
    const auto ref = read_f32(kDir + "golden/hidream_o1_vision_9b.f32");
    REQUIRE(ref.size() == np * v.patch_dim() + 2 * nt * 4096);
    const float* ref_patches = ref.data();
    const float* ref_embeds = ref_patches + np * v.patch_dim();
    const float* ref_ds = ref_embeds + nt * 4096;

    const auto patches = v.patches(rgb, kH, kW);
    REQUIRE(patches.size() == np * v.patch_dim());
    // The processor's rescale and normalize in float32: a rounding apart.
    double worst = 0.0;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        worst = std::max(worst, std::abs(double{patches[i]} - ref_patches[i]));
    }
    CHECK(worst <= 1e-6);

    const auto out = v.encode(patches, kH / 16, kW / 16,
                              locus::backend::best_backend().ops);
    REQUIRE(out.embeds.size() == nt * 4096);
    REQUIRE(out.deepstack.size() == 1);
    REQUIRE(out.deepstack[0].size() == nt * 4096);
    const double e = rel_err(out.embeds.data(), ref_embeds, nt * 4096);
    const double d = rel_err(out.deepstack[0].data(), ref_ds, nt * 4096);
    WARN("embeds error " << e << ", deepstack error " << d
                         << " (relative rms)");
    CHECK(e <= 1e-4);
    CHECK(d <= 1e-4);

    REQUIRE_THROWS_AS(v.patches(rgb, kH, kW - 16), std::invalid_argument);
    REQUIRE_THROWS_AS(v.encode(patches, kH / 16, kW / 16 - 1,
                               locus::backend::best_backend().ops),
                      std::invalid_argument);
}
