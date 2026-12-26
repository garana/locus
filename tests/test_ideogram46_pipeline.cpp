// Ideogram 4.6 dev text to image (i#1546).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "image_stage_legs.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_pipeline.hpp"
#include "locus/image/sd_vae.hpp"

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
    // The CPU, then the server's GPU paths (i#1638): the DiT on Metal
    // with the VAE on Vulkan, and both on Vulkan.
    using Ops = locus::backend::Ops;
    struct Leg {
        const char* name;
        const Ops* dit;
        const Ops* vae;
    };
    std::vector<Leg> legs = {{"cpu", &locus::backend::best_backend().ops,
                              nullptr}};
    const bool vk = locus::backend::vk::VulkanContext::available();
    if (vk) {
        legs.push_back({"vulkan", &locus::backend::vulkan_image_ops(),
                        nullptr});
    }
    if (vk && locus::backend::metal::Context::usable()) {
        legs.push_back({"metal dit, vulkan vae",
                        &locus::backend::metal::image_ops(),
                        &locus::backend::vulkan_image_ops()});
    }
    for (const auto& leg : legs) {
        DYNAMIC_SECTION(leg.name) {
            const auto img =
                p->generate_from(noise, req, *leg.dit, {}, nullptr, leg.vae);
            REQUIRE(img.size() == 3 * plane);
            double err = 0.0, norm = 0.0;
            for (std::size_t i = 0; i < img.size(); ++i) {
                const double got = std::clamp(img[i], -1.0f, 1.0f);
                const double want = ref[2 + i];
                err += (got - want) * (got - want);
                norm += want * want;
            }
            const double rel = std::sqrt(err / norm);
            WARN(leg.name << ": image error " << rel << " relative rms");
            CHECK(rel <= 1e-4);
        }
    }
    // i#1661: the server's split engines (LOCUS_IMAGE_VAE_ENGINE) match
    // the one engine's bound; a GPU leg reports its error.
    for (const auto& leg : image_stage_legs::legs()) {
        CAPTURE(leg.name);
        const auto out = image_stage_legs::try_run(leg, [&] {
            return p->generate_from(noise, req, *leg.dit, {}, nullptr,
                                    leg.vae);
        });
        if (!out) {
            continue;
        }
        const auto& img = *out;
        REQUIRE(img.size() == 3 * plane);
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < img.size(); ++i) {
            const double got = std::clamp(img[i], -1.0f, 1.0f);
            const double want = ref[2 + i];
            err += (got - want) * (got - want);
            norm += want * want;
        }
        const double rel = std::sqrt(err / norm);
        WARN(leg.name << ": image error " << rel << " relative rms");
        if (!leg.gpu) CHECK(rel <= 1e-4);
    }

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

namespace {

/** make-ideogram46-pipeline-golden.py's pattern(): byte (x, y, c) is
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

}  // namespace

// i#1547: edits on the small real parts against the reference pipeline's
// __call__ with reference images and snapback off
// (make-ideogram46-pipeline-golden.py --edit; keep REF_SIZES in sync):
// one, then two, pattern() references (256 x 288 and 256 x 256, on the
// reference grid already, so the golden does not depend on Pillow's
// BICUBIC version), the output at 256 x 256.
TEST_CASE("ideogram46 edits match the reference on small real parts",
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
    REQUIRE(p->may_edit());
    const auto& op = locus::backend::best_backend().ops;

    Ideogram46Pipeline::Request req;
    req.prompt = "A red fox reading a map, poster with the word ATLAS";
    req.width = 256;
    req.height = 256;
    req.steps = 2;
    req.text_taps = {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4};
    const auto ref = read_f32(kDir + "golden/ideogram46_edit.f32");
    const std::size_t plane = std::size_t{256} * 256;
    REQUIRE(ref.size() == 2 + 2 * 3 * plane);

    const std::uint32_t n_img = (256 / 16) * (256 / 16);
    std::vector<float> noise(std::size_t{n_img} * p->channels());
    std::uint32_t s = 4646;
    for (float& x : noise) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const std::vector<Ideogram46Pipeline::Reference> refs = {
        p->encode_reference(pattern(256, 288), op),
        p->encode_reference(pattern(256, 256), op)};
    CHECK(refs[0].gh == 9);  // 288 / 32
    CHECK(refs[0].gw == 8);  // 256 / 32
    for (std::size_t n = 1; n <= 2; ++n) {
        const auto img =
            p->edit_from(noise, req, std::span(refs.data(), n), op, {});
        REQUIRE(img.size() == 3 * plane);
        double err = 0.0, norm = 0.0;
        const float* want = ref.data() + 2 + (n - 1) * 3 * plane;
        for (std::size_t i = 0; i < img.size(); ++i) {
            const double got = std::clamp(img[i], -1.0f, 1.0f);
            err += (got - want[i]) * (got - want[i]);
            norm += double{want[i]} * want[i];
        }
        const double rel = std::sqrt(err / norm);
        WARN(n << " reference(s): error " << rel << " relative rms");
        CHECK(rel <= 1e-4);
    }
}

// _snap_reference_size: floors to multiples of 32, at least 32 a side,
// and scales an image over 4096^2 pixels down first.
TEST_CASE("ideogram46 reference sizes snap as the reference",
          "[ideogram46][image]") {
    using P = Ideogram46Pipeline;
    CHECK(P::snap_reference_size(260, 300) ==
          std::pair<std::uint32_t, std::uint32_t>{256, 288});
    CHECK(P::snap_reference_size(256, 256) ==
          std::pair<std::uint32_t, std::uint32_t>{256, 256});
    CHECK(P::snap_reference_size(20, 1000) ==
          std::pair<std::uint32_t, std::uint32_t>{32, 992});
    // 8192 x 4096: scale sqrt(1 / 2), int(5792.6) = 5792, int(2896.3).
    CHECK(P::snap_reference_size(8192, 4096) ==
          std::pair<std::uint32_t, std::uint32_t>{5792, 2880});
    CHECK_THROWS_AS(P::snap_reference_size(0, 10), std::invalid_argument);
}

// The VAE decode of one image on each GPU leg (i#1638: which engine the
// server gives the VAE). IDEOGRAM_BENCH_PX sets the side (default 1024),
// IDEOGRAM_BENCH_LEGS the legs ("vulkan,metal"; default all).
TEST_CASE("bench: ideogram46 vae decode at 1024 px", "[.bench][ideogram46]") {
    const std::string path = kDir + "models/ideogram46-vae.gguf";
    if (!std::filesystem::exists(path)) SKIP(path + " absent");
    const char* px_env = std::getenv("IDEOGRAM_BENCH_PX");
    const std::uint32_t px =
        px_env != nullptr ? static_cast<std::uint32_t>(std::atoi(px_env))
                          : 1024;
    REQUIRE(px % 16 == 0);
    const char* legs_env = std::getenv("IDEOGRAM_BENCH_LEGS");
    const std::string want = legs_env != nullptr ? legs_env : "";
    const auto g = locus::gguf::GgufFile::open(path);
    const auto vae = locus::image::SdVaeDecoder::load(g);
    const std::uint32_t hp = px / 16;
    std::vector<float> z(std::size_t{hp} * hp * 4 * vae.latent_channels());
    std::uint32_t s = 7;
    for (auto& v : z) {
        s = s * 1664525u + 1013904223u;
        v = static_cast<float>(s >> 8) / 16777216.0f * 2.0f - 1.0f;
    }
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs;
    if (locus::backend::vk::VulkanContext::available()) {
        legs.emplace_back("vulkan", &locus::backend::vulkan_image_ops());
    }
    if (locus::backend::metal::Context::usable()) {
        legs.emplace_back("metal", &locus::backend::metal::image_ops());
    }
    using Order = locus::image::SdVaeDecoder::PatchOrder;
    for (const auto& [name, op] : legs) {
        if (!want.empty() && want.find(name) == std::string::npos) continue;
        (void)vae.decode_packed(z, hp, hp, *op, Order::kPatchMajor);
        double best = 1e30;
        for (int i = 0; i < 2; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)vae.decode_packed(z, hp, hp, *op, Order::kPatchMajor);
            const std::chrono::duration<double, std::milli> dt =
                std::chrono::steady_clock::now() - t0;
            best = std::min(best, dt.count());
        }
        std::printf("ideogram46 vae decode, %u px, %s: %.0f ms\n", px, name,
                    best);
    }
}
