// Qwen-Image 2.1 (the epic i#1473): its transformer (i#1521).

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
#include "locus/image/qwen_image_21_dit.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "qwen_tiny.hpp"

using locus::image::QwenImage21Dit;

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

// i#1521: the transformer cut to 2 blocks on the real weights against
// diffusers 0.43.0's QwenImage21Transformer2DModel forward without a
// cache (scripts/image/make-qwen-image-21-dit-golden.py; keep the text
// length, the grid, the seeds, the scales and t in sync): text to
// image, the target's output rows. The prefix pass and the target step
// together give what the reference's single block-causal pass gives.
// A second step from the same prefix gives the same bits.
TEST_CASE("qwen image 21 transformer matches diffusers on 2 blocks",
          "[qwen-image-21][image][e2e]") {
    const std::string path = kDir + "models/qwen-image-21-2b-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-2b-bf16.gguf absent; see "
             "scripts/image/convert-qwen-image-21.py --dit-out --blocks 2");
    }
    constexpr std::uint32_t kText = 8, kGh = 2, kGw = 4;
    constexpr float kT = 0.37f;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto dit = QwenImage21Dit::load(g);
    REQUIRE(dit.blocks() == 2);
    REQUIRE(dit.channels() == 64);
    const std::uint32_t ctx = dit.context_dim();
    const std::size_t n_img = std::size_t{kGh} * kGw;

    std::uint32_t s1 = 5, s2 = 6;
    auto text = qwen_tiny::lcg(s1, std::size_t{kText} * ctx);
    for (float& v : text) v *= 8.0f;
    auto lat = qwen_tiny::lcg(s2, n_img * 64);
    for (float& v : lat) v *= 4.0f;
    const auto ref = read_f32(kDir + "golden/qwen_image_21_dit_2b.f32");
    REQUIRE(ref.size() == n_img * 64);

    const auto& op = locus::backend::best_backend().ops;
    const auto p = dit.prefill(text, kText, op);
    REQUIRE(p.n == kText);
    REQUIRE(p.next == kText);
    std::vector<float> out(n_img * 64), again(out.size());
    dit.step(p, lat, kGh, kGw, kT, op, out);
    dit.step(p, lat, kGh, kGw, kT, op, again);
    CHECK(again == out);

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double d = double{out[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    const double rel = std::sqrt(err / norm);
    WARN("output error " << rel << " relative rms");
    CHECK(rel <= 1e-4);
    REQUIRE_THROWS_AS(dit.step(p, lat, kGh, kGw + 1, kT, op, out),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(dit.prefill(text, kText + 1, op), std::invalid_argument);
}

// i#1526: diffusers 0.43.0's QwenImage21Pipeline.__call__ end to end
// (scripts/image/make-qwen-image-21-pipeline-golden.py; keep the prompt,
// the size, the steps, the seed and the scale in sync) on small
// real-weight parts: the text encoder cut to 2 layers, the transformer to
// 2 blocks, the whole VAE; given start tokens; no guidance; the image as
// output_type "np" holds it, [H][W][4] in [0, 1].
TEST_CASE("qwen image 21 pipeline matches diffusers on small parts",
          "[qwen-image-21][image][e2e]") {
    const std::string text_p = kDir + "models/qwen-image-21-text-2l-bf16.gguf";
    const std::string dit_p = kDir + "models/qwen-image-21-2b-bf16.gguf";
    const std::string vae_p = kDir + "models/qwen-image-21-vae.gguf";
    for (const auto* p : {&text_p, &dit_p, &vae_p}) {
        if (!std::filesystem::exists(*p)) SKIP(*p + " absent");
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const auto p = locus::image::QwenImage21Pipeline::from_parts(tg, dg, vg);
    constexpr std::uint32_t kH = 64, kW = 96;
    locus::image::QwenImage21Pipeline::Request r;
    r.prompt = "A red fox in fresh snow, morning light";
    r.width = kW;
    r.height = kH;
    r.steps = 2;
    const auto ref = read_f32(kDir + "golden/qwen_image_21_pipeline.f32");
    REQUIRE(ref.size() == 2 + std::size_t{kH} * kW * 4);
    REQUIRE(ref[0] == static_cast<float>(kH));
    REQUIRE(ref[1] == static_cast<float>(kW));

    const std::size_t n = (kH / 16) * (kW / 16);
    std::uint32_t s = 21;
    auto noise = qwen_tiny::lcg(s, n * 64);
    for (float& v : noise) v *= 4.0f;
    const auto& op = locus::backend::best_backend().ops;
    const auto img = p->generate_from(noise, r, op, {});
    REQUIRE(img.size() == std::size_t{4} * kH * kW);
    const std::size_t plane = std::size_t{kH} * kW;
    double err = 0.0, norm = 0.0;
    for (std::size_t px = 0; px < plane; ++px) {
        for (std::size_t c = 0; c < 4; ++c) {
            const double got =
                std::clamp(img[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
            const double want = ref[2 + px * 4 + c];
            err += (got - want) * (got - want);
            norm += want * want;
        }
    }
    const double rel = std::sqrt(err / norm);
    WARN("image error " << rel << " relative rms");
    CHECK(rel <= 1e-4);
    CHECK(p->generate_from(noise, r, op, [] { return false; }).empty());
    r.width = 100;
    REQUIRE_THROWS_AS(p->generate_from(noise, r, op, {}),
                      std::invalid_argument);
}
