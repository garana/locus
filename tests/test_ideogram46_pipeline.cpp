// Ideogram 4.6 dev text to image (i#1546).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_pipeline.hpp"

using locus::image::Ideogram46Pipeline;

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

// i#1546: text to image on small real parts against the reference
// pipeline's __call__ steps (scripts/image/make-ideogram46-pipeline-golden.py;
// keep the prompt, size, steps, taps, seed and scale in sync): the text
// encoder cut to 4 layers with 13 repeated taps, the DiT cut to 2
// blocks, the whole VAE, 256 x 256, 2 steps; the decoded image clamped
// to [-1, 1].
TEST_CASE("ideogram46 pipeline matches the reference on small real parts",
          "[ideogram46][image][e2e]") {
    const std::string text_p = kDir + "models/ideogram46-text-4l-bf16.gguf";
    const std::string dit_p = kDir + "models/ideogram46-2b-bf16.gguf";
    const std::string vae_p = kDir + "models/ideogram46-vae.gguf";
    for (const auto* p : {&text_p, &dit_p, &vae_p}) {
        if (!std::filesystem::exists(*p)) {
            SKIP(*p + " absent; see scripts/image/convert-ideogram46.py");
        }
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const auto p = Ideogram46Pipeline::from_parts(tg, dg, vg);

    Ideogram46Pipeline::Request req;
    req.prompt = "A red fox reading a map, poster with the word ATLAS";
    req.width = 256;
    req.height = 256;
    req.steps = 2;
    req.text_taps = {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4};
    const auto ref = read_f32(kDir + "golden/ideogram46_pipeline.f32");
    const std::size_t plane = std::size_t{256} * 256;
    REQUIRE(ref.size() == 2 + 3 * plane);
    REQUIRE(ref[0] == 256.0f);
    REQUIRE(ref[1] == 256.0f);

    const std::uint32_t n_img = (256 / 16) * (256 / 16);
    std::vector<float> noise(std::size_t{n_img} * p->channels());
    std::uint32_t s = 4646;
    for (float& x : noise) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const auto img = p->generate_from(noise, req,
                                      locus::backend::best_backend().ops, {});
    REQUIRE(img.size() == 3 * plane);
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < img.size(); ++i) {
        const double got = std::clamp(img[i], -1.0f, 1.0f);
        const double want = ref[2 + i];
        err += (got - want) * (got - want);
        norm += want * want;
    }
    const double rel = std::sqrt(err / norm);
    WARN("image error " << rel << " relative rms");
    CHECK(rel <= 1e-4);

    // A cancelled run returns nothing.
    CHECK(p->generate_from(noise, req, locus::backend::best_backend().ops,
                           [] { return false; })
              .empty());
}

// The reference's size rules, and the VAE's decode limit.
TEST_CASE("ideogram46 pipeline validates sizes", "[ideogram46][image]") {
    Ideogram46Pipeline::Request r;
    r.width = 1024;
    r.height = 1024;
    CHECK_NOTHROW(Ideogram46Pipeline::validate(r));
    for (const auto& [w, h] : std::vector<std::pair<std::uint32_t,
                                                    std::uint32_t>>{
             {1000, 1024},  // not a multiple of 16
             {240, 1024},   // a side under 256
             {256, 1792},   // aspect over 6
             {2048, 2048},  // past the VAE's decode area
         }) {
        CAPTURE(w, h);
        r.width = w;
        r.height = h;
        CHECK_THROWS_AS(Ideogram46Pipeline::validate(r),
                        std::invalid_argument);
    }
    r.width = 1024;
    r.height = 1024;
    r.steps = 101;
    CHECK_THROWS_AS(Ideogram46Pipeline::validate(r), std::invalid_argument);
}
