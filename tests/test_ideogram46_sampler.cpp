// Ideogram 4.6 dev's CFG-free sampler (i#1545).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_sampler.hpp"

using locus::image::Ideogram46Sampler;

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

}  // namespace

// i#1545: the schedule against the reference's get_schedule_for_resolution
// at make_step_intervals, with the V4_6_TURBO_12 preset
// (scripts/image/make-ideogram46-sampler-golden.py; keep CASES in sync),
// at 1e-6 relative per time (float32 rounding of the same float64
// value, ndtri computed another way).
TEST_CASE("ideogram46 sampler times match the reference",
          "[ideogram46][image]") {
    const auto gold = read_f32(kDir + "golden/ideogram46_sampler.f32");
    struct Case {
        std::uint32_t steps, h, w;
    };
    const Case cases[] = {{12, 1024, 1024}, {12, 512, 768}, {4, 256, 256}};
    const Ideogram46Sampler s;
    std::size_t at = 0;
    for (const Case& c : cases) {
        CAPTURE(c.steps, c.h, c.w);
        const auto t = s.times(c.steps, c.h, c.w);
        REQUIRE(t.size() == c.steps + 1);
        REQUIRE(at + t.size() <= gold.size());
        for (std::size_t k = 0; k < t.size(); ++k) {
            CAPTURE(k);
            const float want = gold[at + k];
            CHECK(std::abs(t[k] - want) <= 1e-6f * std::abs(want));
        }
        // From t_max down to t_min.
        CHECK(t.front() > t.back());
        at += t.size();
    }
    CHECK(at == gold.size());
    // The preset's 12 steps when none are asked.
    CHECK(s.times(0, 1024, 1024).size() == 13);
    REQUIRE_THROWS_AS(s.times(12, 0, 1024), std::invalid_argument);
}

TEST_CASE("ideogram46 sampler ndtri and linspace", "[ideogram46][image]") {
    // Known quantiles of the standard normal.
    CHECK(Ideogram46Sampler::ndtri(0.5) == 0.0);
    CHECK(std::abs(Ideogram46Sampler::ndtri(0.975) - 1.959963984540054) <
          1e-14);
    CHECK(std::abs(Ideogram46Sampler::ndtri(1e-10) + 6.361340902404056) <
          1e-12);
    CHECK(std::isinf(Ideogram46Sampler::ndtri(0.0)));
    CHECK(std::isinf(Ideogram46Sampler::ndtri(1.0)));
    const auto u = Ideogram46Sampler::linspace01(13);
    REQUIRE(u.size() == 13);
    CHECK(u.front() == 0.0f);
    CHECK(u.back() == 1.0f);
    for (std::size_t i = 0; i < u.size(); ++i) {
        CHECK(std::abs(u[i] - static_cast<float>(i) / 12.0f) < 1e-7f);
    }
}

// The sampler keys convert-ideogram46.py writes: read back as written;
// missing keys keep the preset; a bad value is refused.
TEST_CASE("ideogram46 sampler reads its gguf keys", "[ideogram46][image]") {
    const std::string p = "ideogram46.sampler.";
    const auto parse = [](const GgufBuilder& b) {
        return std::vector<std::byte>(b.bytes().begin(), b.bytes().end());
    };
    GgufBuilder b;
    b.header(0, 4)
        .kv_u32(p + "steps", 8)
        .kv_f64(p + "mu", 1.5)
        .kv_f64(p + "std", 2.0)
        .kv_f64(p + "alpha", 0.5);
    const auto img = parse(b);
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto s = Ideogram46Sampler::load(g);
    CHECK(s.steps == 8);
    CHECK(s.mu == 1.5);
    CHECK(s.std_dev == 2.0);
    CHECK(s.alpha == 0.5);
    CHECK(s.logsnr_min == -15.0);
    CHECK(s.logsnr_max == 18.0);
    CHECK(s.known_side == 512);

    GgufBuilder bad;
    bad.header(0, 1).kv_f64(p + "std", 0.0);
    const auto bad_img = parse(bad);
    const auto bg = locus::gguf::GgufFile::parse(bad_img);
    REQUIRE_THROWS_AS(Ideogram46Sampler::load(bg), locus::gguf::Error);
}

// The loop: z moves by v (s - t) from t = times[steps] towards times[0];
// with v = 1 everywhere, z gains times[0] - times[steps] in total, and a
// model returning nothing cancels it.
TEST_CASE("ideogram46 sampler loop steps from noise to image",
          "[ideogram46][image]") {
    const Ideogram46Sampler s;
    const auto t = s.times(4, 256, 256);
    std::vector<float> z(3, 0.0f);
    std::vector<float> seen;
    const bool ok = Ideogram46Sampler::run(
        z, t, [&](const std::vector<float>& zz, float tt) {
            seen.push_back(tt);
            return std::vector<float>(zz.size(), 1.0f);
        });
    CHECK(ok);
    REQUIRE(seen.size() == 4);
    CHECK(seen.front() == t[4]);
    CHECK(seen.back() == t[1]);
    for (const float v : z) {
        CHECK(std::abs(v - (t[0] - t[4])) < 1e-6f);
    }
    std::vector<float> z2(3, 0.0f);
    CHECK_FALSE(Ideogram46Sampler::run(
        z2, t, [](const std::vector<float>&, float) {
            return std::vector<float>{};
        }));
}
