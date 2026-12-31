// Qwen-Image 2.1 (the epic i#1473): its transformer (i#1521).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <chrono>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "image_stage_legs.hpp"
#include "locus/image/qwen_image_sampler.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/qwen_image_21_dit.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "locus/pipeline/text_encoder_client.hpp"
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

// R34: the loader checked heads * head_dim against the width in 32
// bits, so a head count of 2^31 + 1 with head_dim 2 wrapped to a width
// of 2, the 2 x 2 weights matched, and the first block wrote ~2^32
// floats past q. A size past 2^20, or a product that is not the width,
// is refused before any tensor is read.
TEST_CASE("qwen image 21 transformer refuses wrapping head sizes",
          "[qwen-image-21][image]") {
    const auto header = [](std::uint32_t heads, std::uint32_t width) {
        GgufBuilder b;
        b.header(0, 13);
        b.kv_string("general.architecture", "qwen_image_21");
        b.kv_u32("qwen_image_21.block_count", 1);
        b.kv_u32("qwen_image_21.embedding_length", width);
        b.kv_u32("qwen_image_21.attention.head_count", heads);
        b.kv_u32("qwen_image_21.attention.key_length", 2);
        b.kv_u32("qwen_image_21.feed_forward_length", 4);
        b.kv_u32("qwen_image_21.in_channels", 4);
        b.kv_u32("qwen_image_21.out_channels", 4);
        b.kv_u32("qwen_image_21.context_in_dim", 4);
        b.kv_u32("qwen_image_21.timestep.channels", 2);
        b.kv_f32("qwen_image_21.norm_epsilon", 1e-6f);
        b.kv_f32("qwen_image_21.rope.theta", 10000.0f);
        const std::int32_t axes[] = {2};
        b.kv_i32_array("qwen_image_21.rope.axes", axes);
        b.pad();
        const auto span = b.bytes();
        return std::vector<std::byte>(span.begin(), span.end());
    };
    const auto wraps = header((1u << 31) + 1, 2);
    CHECK_THROWS_WITH(
        QwenImage21Dit::load(locus::gguf::GgufFile::parse(wraps)),
        Catch::Matchers::ContainsSubstring("attention.head_count"));
    // Within the cap, a product that is not the width.
    const auto off = header(3, 2);
    CHECK_THROWS_WITH(
        QwenImage21Dit::load(locus::gguf::GgufFile::parse(off)),
        Catch::Matchers::ContainsSubstring("inconsistent sizes"));
}

// i#1530: a stored schedule (Qwen-Image 2.1 Turbo's sample_sigmas, its
// scheduler without dynamic shifting or a terminal stretch) against
// diffusers 0.43.0's FlowMatchEulerDiscreteScheduler.set_timesteps on
// Turbo's config (revision fc13ba19): the float32 values as given, then
// 0, whatever steps the caller asks for. Without the key the linspace
// schedule stays.
TEST_CASE("qwen image 21 turbo's stored schedule matches diffusers",
          "[qwen-image-21][image]") {
    const std::vector<float> stored = {1.0f,      0.978453f, 0.95418f,
                                       0.926626f, 0.89508f,  0.845148f,
                                       0.704534f, 0.414568f};
    const auto build = [&](bool with_schedule) {
        GgufBuilder b;
        const std::string p = "qwen_image_21.sampler.";
        b.header(0, with_schedule ? 8 : 7)
            .kv_bool(p + "use_dynamic_shifting", false)
            .kv_f64(p + "shift", 1.0)
            .kv_f64(p + "base_shift", 0.5)
            .kv_f64(p + "max_shift", 0.9)
            .kv_f64(p + "shift_terminal", 0.0)
            .kv_u32(p + "base_image_seq_len", 256)
            .kv_u32(p + "max_image_seq_len", 8192);
        if (with_schedule) b.kv_f32_array(p + "sample_sigmas", stored);
        return std::vector<std::byte>(b.bytes().begin(), b.bytes().end());
    };
    const auto img = build(true);
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto s =
        locus::image::QwenImageSampler::load(g, "qwen_image_21.sampler.");
    REQUIRE(s.fixed_steps() == 8);
    // set_timesteps(sigmas=sample_sigmas) on Turbo's scheduler config.
    const std::vector<float> want = {
        1.0f,        0.97845298f, 0.95418000f, 0.92662603f, 0.89507997f,
        0.84514803f, 0.70453399f, 0.41456801f, 0.0f};
    CHECK(s.sigmas(40, 256) == want);
    CHECK(s.sigmas(2, 4096) == want);

    const auto plain_img = build(false);
    const auto pg = locus::gguf::GgufFile::parse(plain_img);
    const auto plain =
        locus::image::QwenImageSampler::load(pg, "qwen_image_21.sampler.");
    CHECK(plain.fixed_steps() == 0);
    CHECK(plain.sigmas(4, 256).size() == 5);

    // An increasing schedule is refused.
    GgufBuilder bad;
    const std::vector<float> up = {0.5f, 0.9f};
    bad.header(0, 8)
        .kv_bool("x.use_dynamic_shifting", false)
        .kv_f64("x.shift", 1.0)
        .kv_f64("x.base_shift", 0.5)
        .kv_f64("x.max_shift", 0.9)
        .kv_f64("x.shift_terminal", 0.0)
        .kv_u32("x.base_image_seq_len", 256)
        .kv_u32("x.max_image_seq_len", 8192)
        .kv_f32_array("x.sample_sigmas", up);
    const std::vector<std::byte> bad_img(bad.bytes().begin(),
                                         bad.bytes().end());
    const auto bg = locus::gguf::GgufFile::parse(bad_img);
    REQUIRE_THROWS_AS(locus::image::QwenImageSampler::load(bg, "x."),
                      locus::gguf::Error);
}

// i#1530: text to image with Qwen-Image-2.1-Turbo's transformer cut to 2
// blocks (its GGUF carries the stored schedule) beside the base text
// encoder and VAE test parts, against QwenImage21Pipeline.__call__ with
// Turbo's scheduler and sample_sigmas
// (scripts/image/make-qwen-image-21-pipeline-golden.py --turbo): the
// 2 steps asked for run as Turbo's stored 8.
TEST_CASE("qwen image 21 turbo pipeline matches diffusers on small parts",
          "[qwen-image-21][image][e2e]") {
    const std::string text_p = kDir + "models/qwen-image-21-text-2l-bf16.gguf";
    const std::string dit_p =
        kDir + "models/qwen-image-21-turbo-2b-bf16.gguf";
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
    const auto ref =
        read_f32(kDir + "golden/qwen_image_21_turbo_pipeline.f32");
    REQUIRE(ref.size() == 2 + std::size_t{kH} * kW * 4);
    const std::size_t n = (kH / 16) * (kW / 16);
    std::uint32_t s = 21;
    auto noise = qwen_tiny::lcg(s, n * 64);
    for (float& v : noise) v *= 4.0f;
    std::uint32_t steps_seen = 0;
    const auto img = p->generate_from(
        noise, r, locus::backend::best_backend().ops, [&] {
            ++steps_seen;
            return true;
        });
    CHECK(steps_seen == 8);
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
    WARN("turbo image error " << rel << " relative rms");
    CHECK(rel <= 1e-4);
}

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
    auto p = dit.prefill(text, kText, op);
    REQUIRE(p.n == kText);
    REQUIRE(p.next == kText);
    // The prefix keeps binary16 prefix rows only (i#1897).
    REQUIRE(p.k.size() == 2);
    CHECK(p.k[1].size() == std::size_t{kText} * ctx);
    std::vector<float> out(n_img * 64), again(out.size()), other(out.size());
    dit.step(p, lat, kGh, kGw, kT, op, out);
    // Another target between two equal ones: the step's scratch keeps
    // no earlier target's rows, and both layers read their own prefix
    // rows through it.
    auto lat2 = lat;
    for (float& v : lat2) v = -v;
    dit.step(p, lat2, kGh, kGw, kT, op, other);
    CHECK(other != out);
    dit.step(p, lat, kGh, kGw, kT, op, again);
    CHECK(again == out);
    CHECK(p.k[1].size() == std::size_t{kText} * ctx);

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double d = double{out[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    const double rel = std::sqrt(err / norm);
    WARN("output error " << rel << " relative rms");
    // The prefix keeps K and V in binary16 (i#1897), which rounds each
    // value by up to 2^-11 relative; one step's raw output shows it.
    CHECK(rel <= 1e-3);
    REQUIRE_THROWS_AS(dit.step(p, lat, kGh, kGw + 1, kT, op, out),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(dit.prefill(text, kText + 1, op), std::invalid_argument);
}

// i#1528: the transformer with a condition image (a 4 x 4 latent block in
// place of its 4 pads, text rows 3 .. 6) against the reference's forward
// without a cache (scripts/image/make-qwen-image-21-dit-edit-golden.py;
// keep the sizes, the seeds and t in sync): the block-causal prefix and
// the image block's RoPE, the target's output rows.
TEST_CASE("qwen image 21 transformer with a condition image matches "
          "diffusers",
          "[qwen-image-21][image][e2e]") {
    const std::string path = kDir + "models/qwen-image-21-2b-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-2b-bf16.gguf absent");
    }
    constexpr std::uint32_t kText = 10, kPad0 = 3, kCh = 4, kCw = 4,
                            kGh = 2, kGw = 4;
    constexpr float kT = 0.37f;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto dit = QwenImage21Dit::load(g);
    const std::uint32_t ctx = dit.context_dim();
    const std::size_t n_cond = std::size_t{kCh} * kCw,
                      n_img = std::size_t{kGh} * kGw;
    std::uint32_t s1 = 5, s2 = 7, s3 = 6;
    auto text = qwen_tiny::lcg(s1, std::size_t{kText} * ctx);
    for (float& v : text) v *= 8.0f;
    auto cond = qwen_tiny::lcg(s2, n_cond * 64);
    for (float& v : cond) v *= 4.0f;
    auto lat = qwen_tiny::lcg(s3, n_img * 64);
    for (float& v : lat) v *= 4.0f;
    const auto ref = read_f32(kDir + "golden/qwen_image_21_dit_edit_2b.f32");
    REQUIRE(ref.size() == n_img * 64);

    std::vector<std::uint32_t> pads;
    for (std::uint32_t i = 0; i < n_cond / 4; ++i) pads.push_back(kPad0 + i);
    const QwenImage21Dit::Grid grid{kCh, kCw};
    const auto& op = locus::backend::best_backend().ops;
    auto p = dit.prefill_edit(text, kText, pads, cond, std::span(&grid, 1),
                              op);
    REQUIRE(p.n == kText - n_cond / 4 + n_cond);
    std::vector<float> out(n_img * 64);
    dit.step(p, lat, kGh, kGw, kT, op, out);
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double d = double{out[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    const double rel = std::sqrt(err / norm);
    WARN("output error " << rel << " relative rms");
    // The binary16 prefix (i#1897): see the 2-block case.
    CHECK(rel <= 1e-3);
    // A split run of pads is refused.
    pads[1] = kPad0 + 5;
    REQUIRE_THROWS_AS(dit.prefill_edit(text, kText, pads, cond,
                                       std::span(&grid, 1), op),
                      std::invalid_argument);
}

// i#1528: an edit end to end, one reference then two, against
// QwenImage21Pipeline.__call__ with `image`
// (scripts/image/make-qwen-image-21-edit-golden.py; keep the prompt,
// the sizes, the references, the seed and the resolution in sync) on
// the small parts (the text encoder with its 9-block vision tower, the
// 2-block transformer, the whole VAE).
TEST_CASE("qwen image 21 edit matches diffusers on small parts",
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
    if (!p->may_edit()) SKIP("the text GGUF has no vision tower");
    constexpr std::uint32_t kH = 64, kW = 96, kRes = 256;
    locus::image::QwenImage21Pipeline::Request r;
    r.prompt = "Make the sky purple";
    r.width = kW;
    r.height = kH;
    r.steps = 2;
    const auto reference = [](std::uint32_t k, std::uint32_t side) {
        locus::image::Rgb8 im{side, side, {}};
        im.rgb.resize(std::size_t{side} * side * 3);
        for (std::uint32_t y = 0; y < side; ++y) {
            for (std::uint32_t x = 0; x < side; ++x) {
                for (std::uint32_t c = 0; c < 3; ++c) {
                    im.rgb[(std::size_t{y} * side + x) * 3 + c] =
                        static_cast<std::uint8_t>(
                            (y * 7 + x * 13 + c * 61 + k * 37) % 256);
                }
            }
        }
        return im;
    };
    const std::vector<locus::image::Rgb8> refs = {reference(1, 300),
                                                  reference(2, 270)};
    const std::size_t n = (kH / 16) * (kW / 16);
    std::uint32_t s = 31;
    auto noise = qwen_tiny::lcg(s, n * 64);
    for (float& v : noise) v *= 4.0f;
    const auto& op = locus::backend::best_backend().ops;
    for (std::size_t count = 1; count <= 2; ++count) {
        INFO(count << " references");
        const auto ref = read_f32(kDir + "golden/qwen_image_21_edit_" +
                                  std::to_string(count) + ".f32");
        REQUIRE(ref.size() == 2 + std::size_t{kH} * kW * 4);
        const auto rel_err = [&](const std::vector<float>& img) {
            REQUIRE(img.size() == std::size_t{4} * kH * kW);
            const std::size_t plane = std::size_t{kH} * kW;
            double err = 0.0, norm = 0.0;
            for (std::size_t px = 0; px < plane; ++px) {
                for (std::size_t c = 0; c < 4; ++c) {
                    const double got = std::clamp(
                        img[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
                    const double want = ref[2 + px * 4 + c];
                    err += (got - want) * (got - want);
                    norm += want * want;
                }
            }
            return std::sqrt(err / norm);
        };
        const double rel = rel_err(p->edit_from(
            noise, r, std::span(refs).first(count), kRes, op, {}));
        WARN(count << " references: image error " << rel
                   << " relative rms");
        CHECK(rel <= 1e-4);
        // i#1661, one reference: the transformer on one ops, the VAE and
        // the vision tower on another, match the one engine's bound; a
        // GPU leg reports its error.
        if (count != 1) continue;
        for (const auto& leg : image_stage_legs::legs()) {
            CAPTURE(leg.name);
            const auto out = image_stage_legs::try_run(leg, [&] {
                return p->edit_from(noise, r, std::span(refs).first(count),
                                    kRes, *leg.dit, {}, leg.vae);
            });
            if (!out) {
                continue;
            }
            const double e = rel_err(*out);
            WARN(leg.name << ": image error " << e << " relative rms");
            if (!leg.gpu) CHECK(e <= 1e-4);
        }
    }
    REQUIRE_THROWS_AS(p->edit_from(noise, r, {}, kRes, op, {}),
                      std::invalid_argument);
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
    // Each stage reports its time (i#1617), and timing changes no bits.
    locus::image::QwenImage21Pipeline::Timing took;
    const auto img = p->generate_from(noise, r, op, {}, &took);
    REQUIRE(img.size() == std::size_t{4} * kH * kW);
    CHECK(took.encode > 0.0);
    CHECK(took.denoise > 0.0);
    CHECK(took.decode > 0.0);
    CHECK(p->generate_from(noise, r, op, {}) == img);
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
    // i#1661: the transformer and the VAE on different ops match the one
    // engine's bound; a GPU leg reports its error.
    for (const auto& leg : image_stage_legs::legs()) {
        CAPTURE(leg.name);
        const auto out = image_stage_legs::try_run(leg, [&] {
            return p->generate_from(noise, r, *leg.dit, {}, nullptr,
                                    leg.vae);
        });
        if (!out) {
            continue;
        }
        const auto& split = *out;
        REQUIRE(split.size() == img.size());
        double se = 0.0;
        for (std::size_t px = 0; px < plane; ++px) {
            for (std::size_t c = 0; c < 4; ++c) {
                const double got = std::clamp(
                    split[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
                const double want = ref[2 + px * 4 + c];
                se += (got - want) * (got - want);
            }
        }
        const double e = std::sqrt(se / norm);
        WARN(leg.name << ": image error " << e << " relative rms");
        if (!leg.gpu) CHECK(e <= 1e-4);
    }
    CHECK(p->generate_from(noise, r, op, [] { return false; }).empty());
    r.width = 100;
    REQUIRE_THROWS_AS(p->generate_from(noise, r, op, {}),
                      std::invalid_argument);
}

// i#1693: one step at 1024 x 1024 (64 x 64 tokens) after a 64-token text
// prefix, on the 2-block transformer, per backend; three steps each, the
// first warms up. QWEN21_BENCH_PX sets another image side (a multiple of
// 16). The CUDA leg also prints the bytes its weight pool uploaded into
// its pages in each step (i#1869). With LOCUS_GPU_POOL_MB below the
// DiT's size, the weights that do not fit are copied to the card on
// every step; the copies of a weight that gets no page are not in that
// count.
TEST_CASE("bench: qwen image 21 step at 1024", "[.][bench][qwen-image-21]") {
    const std::string path = kDir + "models/qwen-image-21-2b-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-2b-bf16.gguf absent");
    }
    const char* px_env = std::getenv("QWEN21_BENCH_PX");
    const std::uint32_t px =
        px_env != nullptr ? static_cast<std::uint32_t>(std::atoi(px_env))
                          : 1024;
    REQUIRE(px >= 16);
    REQUIRE(px % 16 == 0);
    constexpr std::uint32_t kText = 64;
    const std::uint32_t kG = px / 16;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto dit = QwenImage21Dit::load(g);
    std::uint32_t s1 = 5, s2 = 6;
    auto text = qwen_tiny::lcg(s1, std::size_t{kText} * dit.context_dim());
    const auto lat = qwen_tiny::lcg(s2, std::size_t{kG} * kG * 64);
    std::vector<float> out(lat.size());
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::metal::Context::usable()) {
        legs.push_back({"metal", &locus::backend::metal::image_ops()});
    }
    if (locus::backend::cuda_backend_usable()) {
        legs.push_back({"cuda", &locus::backend::cuda_image_ops()});
    }
    for (const auto& [name, op] : legs) {
        const bool cuda = std::string_view(name) == "cuda";
        auto p = dit.prefill(text, kText, *op);
        for (int rep = 0; rep < 3; ++rep) {
            const std::uint64_t up0 = locus::backend::cuda_pool_uploaded();
            const auto t0 = std::chrono::steady_clock::now();
            dit.step(p, lat, kG, kG, 0.5f, *op, out);
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            const double up_mb =
                static_cast<double>(locus::backend::cuda_pool_uploaded() -
                                    up0) /
                (1 << 20);
            if (cuda) {
                WARN(name << ": step " << s << " s, uploaded " << up_mb
                          << " MiB, pool budget "
                          << (locus::backend::cuda_pool_budget() >> 20)
                          << " MiB");
            } else {
                WARN(name << ": step " << s << " s");
            }
            REQUIRE(std::isfinite(out[0]));
        }
    }
}

// i#1824: the remote text encoder of Qwen-Image 2.1, timed from the
// image server's side: QWEN21_TE=HOST:PORT names a running
// locus-text-encoder (QWEN21_TE_KEY_FILE its --key-file, if any).
// QWEN21_TE_RUNS runs each (3), the first warms up: the encode of one
// prompt, then the edit encode (the vision tower and the language model)
// of one prompt with ten reference images, at 512 x 512 and at 1024 x
// 1024. Prints the wall time of each call, the bytes it sends and the
// bytes of the rows it gets back. QWEN21_TE_TIMEOUT_S is the client's
// timeout (14400 s: one 1024 edit took 2947 s on 4 AVX2 cores).
TEST_CASE("bench: qwen image 21 remote encoder", "[.][bench][qwen-image-21]") {
    const char* te = std::getenv("QWEN21_TE");
    if (te == nullptr) {
        SKIP("QWEN21_TE (HOST:PORT of a locus-text-encoder) unset");
    }
    const std::string addr = te;
    const auto colon = addr.rfind(':');
    REQUIRE(colon != std::string::npos);
    std::string key;
    if (const char* kf = std::getenv("QWEN21_TE_KEY_FILE")) {
        std::ifstream in(kf, std::ios::binary);
        REQUIRE(in);
        key.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto env_int = [](const char* name, int fallback) {
        const char* v = std::getenv(name);
        return v != nullptr ? std::atoi(v) : fallback;
    };
    const int runs = env_int("QWEN21_TE_RUNS", 3);
    const int timeout_s = env_int("QWEN21_TE_TIMEOUT_S", 14400);
    REQUIRE(runs >= 1);
    REQUIRE(timeout_s >= 1);
    REQUIRE(timeout_s <= 2000000);  // in ms, it fits an int
    const locus::pipeline::RemoteQwenImage21Encoder enc(
        addr.substr(0, colon), std::atoi(addr.c_str() + colon + 1), key,
        timeout_s * 1000);
    const auto& ops = locus::backend::best_backend().ops;
    const std::string prompt =
        "A red fox in fresh snow at morning light, with the pine forest and "
        "the mountains of the reference pictures behind it";
    const auto timed = [](auto&& f) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    };
    for (int rep = 0; rep < runs; ++rep) {
        std::size_t floats = 0;
        const double s = timed([&] { floats = enc.encode(prompt).size(); });
        WARN("prompt: " << s << " s, " << floats / enc.n_embd() << " rows, "
                        << prompt.size() << " bytes sent, "
                        << floats * sizeof(float) << " bytes of rows back");
    }
    REQUIRE(enc.has_vision());
    for (const std::uint32_t px : {512u, 1024u}) {
        // Ten distinct pictures: a gradient with a per-image offset.
        std::vector<locus::image::Rgb8> refs(10);
        std::size_t bytes = prompt.size();
        for (std::size_t i = 0; i < refs.size(); ++i) {
            auto& r = refs[i];
            r.w = r.h = px;
            r.rgb.resize(std::size_t{px} * px * 3);
            for (std::size_t p = 0; p < r.rgb.size(); ++p) {
                r.rgb[p] = static_cast<std::uint8_t>((p / 3 + 37 * i) * 7);
            }
            bytes += r.rgb.size();
        }
        for (int rep = 0; rep < runs; ++rep) {
            locus::image::QwenImage21EditRows out;
            const double s =
                timed([&] { out = enc.encode_edit(prompt, refs, ops); });
            WARN("edit, 10 images at "
                 << px << ": " << s << " s, " << out.rows.size() / enc.n_embd()
                 << " rows, " << bytes << " bytes sent, "
                 << out.rows.size() * sizeof(float) +
                        out.pads.size() * sizeof(std::uint32_t)
                 << " bytes of rows back");
            REQUIRE(out.pads.size() > 0);
        }
    }
}
