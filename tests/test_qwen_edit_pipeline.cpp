#include "locus/image/qwen_edit_pipeline.hpp"
#include "locus/image/qwen_edit_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "image_stage_legs.hpp"
#include "locus/gguf/gguf.hpp"
#include "qwen_tiny.hpp"

namespace {

using locus::image::QwenEditPipeline;

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";
const std::string kTokModel =
    kDir + "models/qwen2.5-0.5b-instruct-q8_0.gguf";

// Keep in sync with scripts/image/make-qwen-edit-pipeline-golden.py.
constexpr std::uint64_t kVocab = 151936, kArea = 96 * 96;
constexpr std::uint32_t kRefW = 80, kRefH = 56, kSteps = 2;
constexpr float kCfg = 4.0f;

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

/** The scripts' LCG image: (x + 0.25) * 510 clipped to bytes. */
locus::image::Rgb8 reference() {
    std::uint32_t state = 777;
    const auto v = qwen_tiny::lcg(state, std::size_t{kRefW} * kRefH * 3);
    locus::image::Rgb8 img{kRefW, kRefH, {}};
    img.rgb.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        // numpy's astype(uint8) truncates the clipped float.
        const float x = std::clamp((v[i] + 0.25f) * 510.0f, 0.0f, 255.0f);
        img.rgb[i] = static_cast<std::uint8_t>(x);
    }
    return img;
}

}  // namespace

// i#616: diffusers' QwenImageEditPipeline.__call__ end to end on tiny
// parts (scripts/image/make-qwen-edit-pipeline-golden.py): the tiny
// Qwen2.5-VL with the real vocabulary, the synthetic MMDiT and VAE, an
// 80 x 56 reference at a 96 x 96 pixel area, "Make the sky purple."
// against a " " negative prompt, 2 steps of true CFG (scale 4). The
// vision tower's image is resized with Pillow's BICUBIC here and with
// torchvision in the pipeline's fast processor (i#601), so the bound
// is the measured error with a margin. The tower takes the processor's
// image_mean and image_std (i#1094); with 0.5 and 0.25 the error was
// 1.8e-4 of the RMS, which the old 1e-3 bound hid.
TEST_CASE("qwen edit pipeline matches diffusers on tiny parts",
          "[qwen-edit][image]") {
    if (!std::filesystem::exists(kTokModel)) {
        SKIP("qwen2.5-0.5b-instruct-q8_0.gguf absent (its tokenizer)");
    }
    const auto tok_g = locus::gguf::GgufFile::open(kTokModel);
    const auto lm_img = qwen_tiny::lm("qwen2vl", kVocab);
    const auto lm_g = locus::gguf::GgufFile::parse(lm_img);
    // The processor's image_mean and image_std (i#1094): the golden
    // runs the real processor, as the real mmproj's constants do.
    const auto v_img =
        qwen_tiny::mmproj(qwen_tiny::kE, "qwen2.5vl_merger", true);
    const auto v_g = locus::gguf::GgufFile::parse(v_img);
    const auto dit_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_image_dit_synth.gguf");
    const auto vae_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_vae_synth.gguf");
    const auto p =
        QwenEditPipeline::from_parts(lm_g, v_g, dit_g, vae_g, tok_g);

    QwenEditPipeline::Request req;
    req.prompt = "Make the sky purple.";
    req.negative_prompt = " ";
    req.reference = reference();
    req.steps = kSteps;
    req.true_cfg_scale = kCfg;
    req.area = kArea;
    const auto [w, h] = p->output_size(req);
    const auto ref = read_f32(kDir + "golden/qwen_edit_pipeline.f32");
    REQUIRE(ref.size() >= 2);
    REQUIRE(h == static_cast<std::uint32_t>(ref[0]));
    REQUIRE(w == static_cast<std::uint32_t>(ref[1]));
    REQUIRE(ref.size() == 2 + std::size_t{w} * h * 3);

    const std::uint32_t s = p->vae_scale();
    std::uint32_t state = 31337;
    auto noise = qwen_tiny::lcg(
        state, std::size_t{h / s / 2} * (w / s / 2) * p->channels());
    for (float& x : noise) x *= 4.0f;
    const auto& op = locus::backend::best_backend().ops;
    const auto img = p->edit_from(noise, req, op, {});
    REQUIRE(img.size() + 2 == ref.size());
    double err = 0.0, norm = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < img.size(); ++i) {
        const double d = double{img[i]} - ref[i + 2];
        err += d * d;
        norm += double{ref[i + 2]} * ref[i + 2];
        worst = std::max(worst, std::abs(d));
    }
    err = std::sqrt(err / static_cast<double>(img.size()));
    norm = std::sqrt(norm / static_cast<double>(img.size()));
    WARN("error rms " << err << ", worst " << worst << ", reference rms "
                      << norm);
    // Measured on an M2 Pro: 1.3e-7 of the RMS, the worst value 6e-7.
    REQUIRE(err <= 1e-5 * norm);

    // i#1661: the MMDiT on one ops, the VAE and the vision tower on
    // another, match the one engine's bound; a GPU leg reports its error.
    for (const auto& leg : image_stage_legs::legs()) {
        CAPTURE(leg.name);
        const auto out = image_stage_legs::try_run(leg, [&] {
            return p->edit_from(noise, req, *leg.dit, {}, nullptr, leg.vae);
        });
        if (!out) {
            continue;
        }
        const auto& split = *out;
        REQUIRE(split.size() == img.size());
        double se = 0.0;
        for (std::size_t i = 0; i < split.size(); ++i) {
            const double d = double{split[i]} - ref[i + 2];
            se += d * d;
        }
        const double e = std::sqrt(se / static_cast<double>(split.size()));
        WARN(leg.name << ": error rms " << e);
        if (!leg.gpu) CHECK(e <= 1e-5 * norm);
    }

    // A cancelled edit returns nothing.
    CHECK(p->edit_from(noise, req, op, [] { return false; }).empty());
    // The byte output has the same size, and a request without a
    // reference is refused.
    std::uint32_t ow = 0, oh = 0;
    const auto rgb = p->edit(req, op, {}, ow, oh);
    CHECK(ow == w);
    CHECK(oh == h);
    CHECK(rgb.size() == std::size_t{w} * h * 3);
    req.reference = {};
    REQUIRE_THROWS_AS(p->edit(req, op, {}, ow, oh), std::invalid_argument);
}

// i#1496: the same run through diffusers' QwenImageEditPlusPipeline
// (make-qwen-edit-pipeline-golden.py --plus, diffusers 0.37.0), its
// MMDiT with zero_cond_t (qwen_image_dit_synth_plus.gguf, pipeline
// "edit-plus"): the "Picture 1: " template, the vision tower's image at
// 64 x 64 pixels from the original (CONDITION_IMAGE_SIZE's stand-in),
// the reference latents conditioned at timestep 0. Same bound.
TEST_CASE("qwen edit plus pipeline matches diffusers on tiny parts",
          "[qwen-edit][image]") {
    if (!std::filesystem::exists(kTokModel)) {
        SKIP("qwen2.5-0.5b-instruct-q8_0.gguf absent (its tokenizer)");
    }
    const auto tok_g = locus::gguf::GgufFile::open(kTokModel);
    const auto lm_img = qwen_tiny::lm("qwen2vl", kVocab);
    const auto lm_g = locus::gguf::GgufFile::parse(lm_img);
    const auto v_img =
        qwen_tiny::mmproj(qwen_tiny::kE, "qwen2.5vl_merger", true);
    const auto v_g = locus::gguf::GgufFile::parse(v_img);
    const auto dit_g = locus::gguf::GgufFile::open(
        kDir + "golden/qwen_image_dit_synth_plus.gguf");
    const auto vae_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_vae_synth.gguf");
    const auto p =
        QwenEditPipeline::from_parts(lm_g, v_g, dit_g, vae_g, tok_g);

    QwenEditPipeline::Request req;
    req.prompt = "Make the sky purple.";
    req.negative_prompt = " ";
    req.reference = reference();
    req.steps = kSteps;
    req.true_cfg_scale = kCfg;
    req.area = kArea;
    req.vision_area = 64 * 64;
    const auto [w, h] = p->output_size(req);
    const auto ref = read_f32(kDir + "golden/qwen_edit_plus_pipeline.f32");
    REQUIRE(ref.size() >= 2);
    REQUIRE(h == static_cast<std::uint32_t>(ref[0]));
    REQUIRE(w == static_cast<std::uint32_t>(ref[1]));
    REQUIRE(ref.size() == 2 + std::size_t{w} * h * 3);

    const std::uint32_t s = p->vae_scale();
    std::uint32_t state = 31337;
    auto noise = qwen_tiny::lcg(
        state, std::size_t{h / s / 2} * (w / s / 2) * p->channels());
    for (float& x : noise) x *= 4.0f;
    const auto& op = locus::backend::best_backend().ops;
    const auto img = p->edit_from(noise, req, op, {});
    REQUIRE(img.size() + 2 == ref.size());
    double err = 0.0, norm = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < img.size(); ++i) {
        const double d = double{img[i]} - ref[i + 2];
        err += d * d;
        norm += double{ref[i + 2]} * ref[i + 2];
        worst = std::max(worst, std::abs(d));
    }
    err = std::sqrt(err / static_cast<double>(img.size()));
    norm = std::sqrt(norm / static_cast<double>(img.size()));
    WARN("error rms " << err << ", worst " << worst << ", reference rms "
                      << norm);
    REQUIRE(err <= 1e-5 * norm);
}

// i#670: auto_resize false encodes the reference at the output's area
// when that is smaller than `area`. At an output whose area is `area`
// or more it is the default, bit for bit; at a smaller output the
// reference shrinks with it, so the edit changes while the output size
// does not.
TEST_CASE("qwen edit auto_resize false encodes the reference at the "
          "output's area",
          "[qwen-edit][image]") {
    if (!std::filesystem::exists(kTokModel)) {
        SKIP("qwen2.5-0.5b-instruct-q8_0.gguf absent (its tokenizer)");
    }
    const auto tok_g = locus::gguf::GgufFile::open(kTokModel);
    const auto lm_img = qwen_tiny::lm("qwen2vl", kVocab);
    const auto lm_g = locus::gguf::GgufFile::parse(lm_img);
    const auto v_img = qwen_tiny::mmproj(qwen_tiny::kE);
    const auto v_g = locus::gguf::GgufFile::parse(v_img);
    const auto dit_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_image_dit_synth.gguf");
    const auto vae_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_vae_synth.gguf");
    const auto p =
        QwenEditPipeline::from_parts(lm_g, v_g, dit_g, vae_g, tok_g);
    const auto& op = locus::backend::best_backend().ops;

    auto run = [&](std::uint32_t side, bool auto_resize) {
        QwenEditPipeline::Request req;
        req.prompt = "Make the sky purple.";
        req.reference = reference();
        req.steps = kSteps;
        req.true_cfg_scale = 1.0f;  // no CFG: one pass per step
        req.area = kArea;
        req.width = req.height = side;
        req.auto_resize = auto_resize;
        const auto [w, h] = p->output_size(req);
        REQUIRE(w == side);
        REQUIRE(h == side);
        const std::uint32_t s = p->vae_scale();
        std::uint32_t state = 31337;
        auto noise = qwen_tiny::lcg(
            state, std::size_t{h / s / 2} * (w / s / 2) * p->channels());
        return p->edit_from(noise, req, op, {});
    };
    // 96 x 96 is kArea: the same reference either way; a larger
    // output keeps the default's reference.
    CHECK(run(96, false) == run(96, true));
    CHECK(run(128, false) == run(128, true));
    // 48 x 48: a quarter of the reference pixels, a different edit.
    const auto small = run(48, false);
    CHECK(small.size() == std::size_t{48} * 48 * 3);
    CHECK(small != run(48, true));
    // 16 x 16: the reference would round to 0 x 0; it clamps to 32 x 32.
    CHECK(run(16, false).size() == std::size_t{16} * 16 * 3);
}

// A thin reference at a small area rounds its short side to 0 without
// the clamp (2000 x 100 at 64 x 64: 14.3 rows -> 0).
TEST_CASE("qwen edit reference sides are at least 32", "[qwen-edit][image]") {
    using locus::image::qwen_edit_dimensions;
    CHECK(qwen_edit_dimensions(16, 16, 16 * 16) ==
          std::pair<std::uint32_t, std::uint32_t>{32, 32});
    CHECK(qwen_edit_dimensions(2000, 100, 64 * 64) ==
          std::pair<std::uint32_t, std::uint32_t>{288, 32});
    // The pipeline's default area is unchanged.
    CHECK(qwen_edit_dimensions(384, 384, 1024 * 1024) ==
          std::pair<std::uint32_t, std::uint32_t>{1024, 1024});
    const locus::image::Rgb8 thin{2000, 100,
                                  std::vector<std::uint8_t>(2000 * 100 * 3,
                                                            128)};
    const auto r = locus::image::qwen_edit_reference(thin, 64 * 64);
    CHECK(r.vae_image.w == 288);
    CHECK(r.vae_image.h == 32);
}
