// FLUX.2 klein's pipeline (i#1506).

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
#include "locus/image/flux2_pipeline.hpp"
#include "locus/image/flux_sampler.hpp"

using locus::image::Flux2Pipeline;
using locus::image::FluxSampler;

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

// i#1506: compute_empirical_mu's two branches (diffusers 0.37.0's
// Flux2KleinPipeline, its constants) and the schedule's shape: 1 first,
// 0 last, decreasing. The values against the scheduler's are checked
// end to end by the pipeline test below.
TEST_CASE("flux2 empirical mu and dynamic sigmas", "[flux2][image]") {
    // Under 4300 tokens: interpolated between the 10- and 200-step lines.
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927, b2 = 0.45666666;
    const double m200 = a2 * 4096 + b2, m10 = a1 * 4096 + b1;
    const double a = (m200 - m10) / 190.0;
    CHECK(FluxSampler::empirical_mu(4096, 4) ==
          Catch::Approx(a * 4 + (m200 - 200.0 * a)).epsilon(1e-15));
    // Past 4300: the 200-step line, whatever the steps.
    CHECK(FluxSampler::empirical_mu(5000, 4) ==
          Catch::Approx(a2 * 5000 + b2).epsilon(1e-15));
    CHECK(FluxSampler::empirical_mu(5000, 50) ==
          FluxSampler::empirical_mu(5000, 4));
    const auto s = FluxSampler::dynamic_sigmas(4, 1.0);
    REQUIRE(s.size() == 5);
    CHECK(s.front() == 1.0f);
    CHECK(s.back() == 0.0f);
    CHECK(std::is_sorted(s.rbegin(), s.rend()));
    REQUIRE_THROWS_AS(FluxSampler::dynamic_sigmas(0, 1.0),
                      std::invalid_argument);
}

// i#1506: diffusers 0.37.0's Flux2KleinPipeline.__call__ end to end
// (scripts/image/make-flux2-pipeline-golden.py; keep the prompt, the
// size, the steps, the length, the taps and the seed in sync) on small
// real-weight parts: the text encoder cut to 10 layers (taps 3, 6, 9,
// prompt padded to 32), the DiT cut to one double and one single block,
// the whole VAE, given start noise; the output image ([H][W][3] in
// [0, 1]).
TEST_CASE("flux2 pipeline matches diffusers on small real parts",
          "[flux2][image][e2e]") {
    const std::string text_p = kDir + "models/flux2-klein-text-10l-bf16.gguf";
    const std::string dit_p = kDir + "models/flux2-klein-1x1-bf16.gguf";
    const std::string vae_p = kDir + "models/flux2-klein-vae.gguf";
    for (const auto* p : {&text_p, &dit_p, &vae_p}) {
        if (!std::filesystem::exists(*p)) {
            SKIP(*p + " absent; see scripts/image/convert-flux2.py");
        }
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const auto p = Flux2Pipeline::from_parts(tg, dg, vg);

    Flux2Pipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.width = 96;
    req.height = 64;
    req.steps = 2;
    req.max_sequence_length = 32;
    req.text_taps = {3, 6, 9};
    const auto ref = read_f32(kDir + "golden/flux2_klein_pipeline.f32");
    REQUIRE(ref.size() == 2 + std::size_t{64} * 96 * 3);
    REQUIRE(ref[0] == 64.0f);
    REQUIRE(ref[1] == 96.0f);

    const std::uint32_t n_img = (64 / 16) * (96 / 16);
    std::vector<float> noise(std::size_t{n_img} * p->channels());
    std::uint32_t s = 4242;
    for (float& x : noise) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const auto img = p->generate_from(noise, req,
                                      locus::backend::best_backend().ops, {});
    REQUIRE(img.size() == std::size_t{3} * 64 * 96);
    // The pipeline's postprocess: clamp(y / 2 + 0.5, 0, 1), then HWC.
    double err = 0.0, norm = 0.0;
    const std::size_t plane = std::size_t{64} * 96;
    for (std::size_t px = 0; px < plane; ++px) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double got =
                std::clamp(img[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
            const double want = ref[2 + px * 3 + c];
            err += (got - want) * (got - want);
            norm += want * want;
        }
    }
    err = std::sqrt(err / static_cast<double>(plane * 3));
    norm = std::sqrt(norm / static_cast<double>(plane * 3));
    WARN("error rms " << err << ", reference rms " << norm);
    CHECK(err <= 1e-4 * norm);
    // A cancelled run returns nothing; a bad size is refused.
    CHECK(p->generate_from(noise, req, locus::backend::best_backend().ops,
                           [] { return false; })
              .empty());
    req.width = 100;
    REQUIRE_THROWS_AS(
        p->generate_from(noise, req, locus::backend::best_backend().ops, {}),
        std::invalid_argument);
}
