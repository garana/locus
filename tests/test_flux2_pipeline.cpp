// FLUX.2 klein's pipeline (i#1506).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "image_stage_legs.hpp"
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

/** make-flux2-pipeline-golden.py's pattern(): byte (x, y, c) is
 *  (7 x + 13 y + 50 c + (x y) % 31) % 256. */
locus::image::Rgb8 pattern(std::uint32_t w, std::uint32_t h) {
    locus::image::Rgb8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize(std::size_t{w} * h * 3);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                img.rgb[(std::size_t{y} * w + x) * 3 + c] =
                    static_cast<std::uint8_t>(
                        (7 * x + 13 * y + 50 * c + (x * y) % 31) % 256);
            }
        }
    }
    return img;
}

/** The pipeline's postprocess of img ([3][h][w]) against want
 *  ([h][w][3] in [0, 1]): the rms error over the reference's rms. */
double rel_rms(const std::vector<float>& img, const float* want,
               std::size_t plane) {
    double err = 0.0, norm = 0.0;
    for (std::size_t px = 0; px < plane; ++px) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double got =
                std::clamp(img[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
            const double w = want[px * 3 + c];
            err += (got - w) * (got - w);
            norm += w * w;
        }
    }
    return std::sqrt(err / norm);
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
    // i#1661: the DiT and the VAE on different ops match the one
    // engine's bound; a GPU leg reports its error.
    for (const auto& leg : image_stage_legs::legs()) {
        CAPTURE(leg.name);
        const auto out = image_stage_legs::try_run(leg, [&] {
            return p->generate_from(noise, req, *leg.dit, {}, nullptr,
                                    leg.vae);
        });
        if (!out) {
            continue;
        }
        const auto& split = *out;
        REQUIRE(split.size() == img.size());
        double se = 0.0;
        for (std::size_t px = 0; px < plane; ++px) {
            for (std::size_t c = 0; c < 3; ++c) {
                const double got = std::clamp(
                    split[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
                const double want = ref[2 + px * 3 + c];
                se += (got - want) * (got - want);
            }
        }
        const double e = std::sqrt(se / static_cast<double>(plane * 3));
        WARN(leg.name << ": error rms " << e);
        if (!leg.gpu) CHECK(e <= 1e-4 * norm);
    }
    // A cancelled run returns nothing; a bad size is refused.
    CHECK(p->generate_from(noise, req, locus::backend::best_backend().ops,
                           [] { return false; })
              .empty());
    req.width = 100;
    REQUIRE_THROWS_AS(
        p->generate_from(noise, req, locus::backend::best_backend().ops, {}),
        std::invalid_argument);
}

// i#1583: diffusers 0.37.0's Flux2Pipeline.__call__ (FLUX.2 dev) end to
// end (scripts/image/make-flux2-dev-pipeline-golden.py; keep the prompt,
// size, steps, length, taps, guidance and seed in sync) on small
// real-weight Q8_0 parts: the text encoder cut to 3 layers (taps 1, 2, 2:
// the DiT reads three; the prompt padded on the left to 64), the DiT cut
// to one double and one single block (guidance 4), dev's whole VAE. The
// bound covers Q8_0's rounding of the text encoder and the DiT. The
// GGUFs are cut from FLUX.2-dev (FLUX Non-Commercial License): they stay
// on our test hosts, not in git.
TEST_CASE("flux2 dev pipeline matches diffusers on small real parts",
          "[flux2][image][e2e]") {
    const std::string text_p = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    const std::string dit_p = kDir + "models/flux2-dev-1x1-q8_0.gguf";
    const std::string vae_p = kDir + "models/flux2-dev-vae.gguf";
    for (const auto* p : {&text_p, &dit_p, &vae_p}) {
        if (!std::filesystem::exists(*p)) {
            SKIP(*p + " absent; see scripts/image/convert-flux2.py");
        }
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const auto p = Flux2Pipeline::from_parts(tg, dg, vg);
    REQUIRE(p->is_dev());
    CHECK(p->default_steps() == 50);
    // Measured on an M4 Max: 0.64% of the reference's RMS.
    constexpr double kDevPipelineBound = 0.02;

    Flux2Pipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.width = 96;
    req.height = 64;
    req.steps = 2;
    req.guidance = 4.0f;
    req.max_sequence_length = 64;
    req.text_taps = {1, 2, 2};
    const auto ref = read_f32(kDir + "golden/flux2_dev_pipeline.f32");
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
    // The pipeline's postprocess, clamp(y / 2 + 0.5, 0, 1), HWC.
    const std::size_t plane = std::size_t{64} * 96;
    const auto hwc = [&](const std::vector<float>& img) {
        std::vector<double> out(plane * 3);
        for (std::size_t px = 0; px < plane; ++px) {
            for (std::size_t c = 0; c < 3; ++c) {
                out[px * 3 + c] = std::clamp(
                    img[c * plane + px] / 2.0f + 0.5f, 0.0f, 1.0f);
            }
        }
        return out;
    };
    double norm = 0.0;
    for (std::size_t i = 0; i < plane * 3; ++i) {
        norm += double{ref[2 + i]} * ref[2 + i];
    }
    // The RMS of a - b over the reference's RMS.
    const auto rel = [&](const std::vector<double>& a, auto b) {
        double err = 0.0;
        for (std::size_t i = 0; i < plane * 3; ++i) {
            err += (a[i] - b(i)) * (a[i] - b(i));
        }
        return std::sqrt(err / norm);
    };
    const auto& ops = locus::backend::best_backend().ops;
    const auto img = p->generate_from(noise, req, ops, {});
    REQUIRE(img.size() == std::size_t{3} * 64 * 96);
    const auto got = hwc(img);
    const double err =
        rel(got, [&](std::size_t i) { return double{ref[2 + i]}; });
    WARN("error " << err << " of the reference rms");
    CHECK(err <= kDevPipelineBound);
    // The guidance scale reaches the image: at 1 instead of 4 it moves
    // by 1.3% of the reference's RMS on an M4 Max.
    req.guidance = 1.0f;
    const auto got1 = hwc(p->generate_from(noise, req, ops, {}));
    const double moved = rel(got1, [&](std::size_t i) { return got[i]; });
    WARN("guidance 1 against 4: " << moved << " of the reference rms");
    CHECK(moved > 0.005);
}

// i#1516: prepare_reference on a 1100 x 1000 pattern (over 1024 x 1024
// pixels: the LANCZOS resize to the target area, then the crop to
// multiples of 16) against Flux2KleinPipeline.__call__'s preprocessing
// (make-flux2-pipeline-golden.py --edit): the size, and every 97th byte
// exactly; then the refusals check_image_input makes.
TEST_CASE("flux2 reference preprocessing matches diffusers",
          "[flux2][image]") {
    std::ifstream f(kDir + "golden/flux2_reference_prep.u8",
                    std::ios::binary);
    REQUIRE(f.good());
    const std::vector<unsigned char> blob(
        (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    REQUIRE(blob.size() > 8);
    std::uint32_t w = 0, h = 0;
    std::memcpy(&w, blob.data(), 4);
    std::memcpy(&h, blob.data() + 4, 4);
    const auto r = Flux2Pipeline::prepare_reference(pattern(1100, 1000));
    REQUIRE(r.w == w);
    REQUIRE(r.h == h);
    REQUIRE(r.w == 1072);
    REQUIRE(r.h == 976);
    const std::size_t plane = std::size_t{r.w} * r.h;
    std::size_t bad = 0, n = 0;
    for (std::size_t i = 0; i < plane * 3; i += 97, ++n) {
        const std::size_t px = i / 3, c = i % 3;
        const float v = r.chw[c * plane + px];
        // Undo 2 x / 255 - 1 to the byte, as the script does.
        const auto b =
            static_cast<int>(std::lround((v + 1.0f) / 2.0f * 255.0f));
        if (b != blob[8 + n]) ++bad;
    }
    REQUIRE(8 + n == blob.size());
    CHECK(bad == 0);

    // Under the area: only the crop, the first pixel at (left, top).
    const auto small = pattern(100, 70);
    const auto s = Flux2Pipeline::prepare_reference(small);
    CHECK(s.w == 96);
    CHECK(s.h == 64);
    CHECK(s.chw[0] == 2.0f * (small.rgb[(3 * 100 + 2) * 3] / 255.0f) - 1.0f);

    // i#1533: the widest reference (aspect 8) keeps about 2^20 pixels,
    // so its prepared size, the edit's default, passes 2048 a side:
    // 4000 x 500 x sqrt(2^20 / 2e6) is 2896.3 x 362.0, then the crop.
    const auto wide = Flux2Pipeline::prepare_reference(pattern(4000, 500));
    CHECK(wide.w == 2896);
    CHECK(wide.h == 352);

    REQUIRE_THROWS_AS(Flux2Pipeline::prepare_reference(pattern(63, 100)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Flux2Pipeline::prepare_reference(pattern(64, 520)),
                      std::invalid_argument);
}

// i#1516: edits on the small real parts against Flux2KleinPipeline
// .__call__ with `image` set to one, then two, synthetic references
// (pattern() at 100 x 70 and 72 x 136; make-flux2-pipeline-golden.py
// --edit), the start noise and the request as the text to image test's.
TEST_CASE("flux2 edits match diffusers on small real parts",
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
    REQUIRE(p->may_edit());

    Flux2Pipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.width = 96;
    req.height = 64;
    req.steps = 2;
    req.max_sequence_length = 32;
    req.text_taps = {3, 6, 9};
    const std::size_t plane = std::size_t{64} * 96;
    const auto ref = read_f32(kDir + "golden/flux2_klein_edit.f32");
    REQUIRE(ref.size() == 2 + 2 * plane * 3);
    REQUIRE(ref[0] == 64.0f);
    REQUIRE(ref[1] == 96.0f);

    const std::uint32_t n_img = (64 / 16) * (96 / 16);
    std::vector<float> noise(std::size_t{n_img} * p->channels());
    std::uint32_t s = 4242;
    for (float& x : noise) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const std::vector<Flux2Pipeline::Reference> refs = {
        Flux2Pipeline::prepare_reference(pattern(100, 70)),
        Flux2Pipeline::prepare_reference(pattern(72, 136))};
    for (std::size_t n = 1; n <= 2; ++n) {
        const auto img = p->edit_from(
            noise, req, std::span(refs.data(), n),
            locus::backend::best_backend().ops, {});
        REQUIRE(img.size() == 3 * plane);
        const double rel = rel_rms(img, ref.data() + 2 + (n - 1) * plane * 3,
                                   plane);
        WARN(n << " reference(s): error " << rel << " relative rms");
        CHECK(rel <= 1e-4);
    }
    // The references change the image: without them the result is far
    // from the one-reference golden.
    const auto plain = p->generate_from(noise, req,
                                        locus::backend::best_backend().ops,
                                        {});
    CHECK(rel_rms(plain, ref.data() + 2, plane) > 1e-2);
}

// i#1585: dev edits on its small real parts against Flux2Pipeline
// .__call__ with `image` set to one, then two, of the references above
// (make-flux2-dev-pipeline-golden.py --edit), with the request and the
// start noise of the dev text to image test. Q8_0 parts against float32
// weights, so the bound is the dev pipeline test's. On an M4 Max: 0.64%
// of the reference's RMS with one or two references; without them the
// image is 2.5% from the one-reference golden.
TEST_CASE("flux2 dev edits match diffusers on small real parts",
          "[flux2][image][e2e]") {
    const std::string text_p = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    const std::string dit_p = kDir + "models/flux2-dev-1x1-q8_0.gguf";
    const std::string vae_p = kDir + "models/flux2-dev-vae.gguf";
    for (const auto* p : {&text_p, &dit_p, &vae_p}) {
        if (!std::filesystem::exists(*p)) {
            SKIP(*p + " absent; see scripts/image/convert-flux2.py");
        }
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const auto p = Flux2Pipeline::from_parts(tg, dg, vg);
    REQUIRE(p->is_dev());
    REQUIRE(p->may_edit());
    constexpr double kDevEditBound = 0.02;

    Flux2Pipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.width = 96;
    req.height = 64;
    req.steps = 2;
    req.guidance = 4.0f;
    req.max_sequence_length = 64;
    req.text_taps = {1, 2, 2};
    const std::size_t plane = std::size_t{64} * 96;
    const auto ref = read_f32(kDir + "golden/flux2_dev_edit.f32");
    REQUIRE(ref.size() == 2 + 2 * plane * 3);
    REQUIRE(ref[0] == 64.0f);
    REQUIRE(ref[1] == 96.0f);

    const std::uint32_t n_img = (64 / 16) * (96 / 16);
    std::vector<float> noise(std::size_t{n_img} * p->channels());
    std::uint32_t s = 4242;
    for (float& x : noise) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const std::vector<Flux2Pipeline::Reference> refs = {
        Flux2Pipeline::prepare_reference(pattern(100, 70)),
        Flux2Pipeline::prepare_reference(pattern(72, 136))};
    const auto& ops = locus::backend::best_backend().ops;
    for (std::size_t n = 1; n <= 2; ++n) {
        const auto img =
            p->edit_from(noise, req, std::span(refs.data(), n), ops, {});
        REQUIRE(img.size() == 3 * plane);
        const double rel = rel_rms(img, ref.data() + 2 + (n - 1) * plane * 3,
                                   plane);
        WARN(n << " reference(s): error " << rel << " relative rms");
        CHECK(rel <= kDevEditBound);
    }
    // The references change the image: without them the result is far
    // from the one-reference golden.
    const auto plain = p->generate_from(noise, req, ops, {});
    const double off = rel_rms(plain, ref.data() + 2, plane);
    WARN("no reference against one: " << off << " relative rms");
    CHECK(off > 1e-2);
}
