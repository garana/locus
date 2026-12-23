#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/sd_vae.hpp"

using locus::image::SdVaeDecoder;

namespace {

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";
const std::string kModel = kDir + "models/sd-vae-f32.gguf";

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

/** @returns max |got - ref| over the RMS of ref. */
double rel_error(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double ss = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        ss += double{ref[i]} * ref[i];
        worst = std::max(worst, std::fabs(double{got[i]} - ref[i]));
    }
    return worst / std::sqrt(ss / static_cast<double>(ref.size()));
}

}  // namespace

TEST_CASE("vae to_rgb8 follows the pipeline postprocess", "[pixart][image]") {
    // Planes R {-1, 1}, G {0, 5}, B {-5, 0.5}: -1 -> 0, 1 -> 255,
    // 0 -> 127.5 -> 128 (half to even), 0.5 -> 191.25 -> 191, and out of
    // range clamps.
    const std::vector<float> img = {-1.0f, 1.0f, 0.0f, 5.0f, -5.0f, 0.5f};
    const auto rgb = SdVaeDecoder::to_rgb8(img, 1, 2);
    REQUIRE(rgb == std::vector<std::uint8_t>{0, 128, 0, 255, 255, 191});
}

// VALUES, on every box: a tiny AutoencoderKL (block_out_channels [8, 16],
// one layer per block) converted by scripts/image/convert-sd-vae.py, against
// torch's decode of the same latent (scripts/image/make-pixart-vae-goldens.py
// synth): the scaling, post-quant conv, mid resnets and attention, the
// up blocks with a conv shortcut and an upsample, and conv_out.
TEST_CASE("vae decoder matches torch on a synthetic model",
          "[pixart][image]") {
    auto g = locus::gguf::GgufFile::open(kDir + "golden/vae_synth.gguf");
    const auto vae = SdVaeDecoder::load(g);
    REQUIRE(vae.latent_channels() == 4);
    REQUIRE(vae.upscale() == 2);
    const auto z = read_f32(kDir + "golden/vae_synth_in.f32");
    const auto ref = read_f32(kDir + "golden/vae_synth_out.f32");
    REQUIRE(z.size() == 4 * 8 * 8);
    const auto& op = locus::backend::best_backend().ops;
    const auto got = vae.decode(z, 8, 8, op);
    REQUIRE(rel_error(got, ref) <= 1e-5);
    // The GPU convolutions, linears and attention, when Vulkan is usable.
    if (locus::backend::vulkan_backend_usable()) {
        const auto gpu = vae.decode(z, 8, 8, locus::backend::vulkan_image_ops());
        REQUIRE(rel_error(gpu, ref) <= 1e-5);
    }
    // The CUDA convolutions and linears (i#1610).
    if (locus::backend::cuda_backend_usable()) {
        const auto gpu = vae.decode(z, 8, 8, locus::backend::cuda_image_ops());
        REQUIRE(rel_error(gpu, ref) <= 1e-5);
    }
    REQUIRE_THROWS_AS(vae.decode(z, 4, 8, op), std::invalid_argument);
    // latent_fits: at most 256 a side and 128^2 positions.
    const std::vector<float> wide(std::size_t{4} * 257 * 1);
    REQUIRE_THROWS_AS(vae.decode(wide, 257, 1, op), std::invalid_argument);
    const std::vector<float> big(std::size_t{4} * 129 * 129);
    REQUIRE_THROWS_AS(vae.decode(big, 129, 129, op), std::invalid_argument);
}

// The PixArt VAE on the golden final latent, against the pipeline's
// image (0..255 floats before rounding) at every 4th row and column.
TEST_CASE("pixart vae decode matches the reference image",
          "[pixart][image][e2e]") {
    if (!std::filesystem::exists(kModel)) {
        SKIP("sd-vae-f32.gguf absent; see scripts/image/convert-sd-vae.py");
    }
    auto g = locus::gguf::GgufFile::open(kModel);
    const auto vae = SdVaeDecoder::load(g);
    REQUIRE(vae.upscale() == 8);
    const auto z = read_f32(kDir + "golden/pixart/latent_final.f32");
    const auto ref = read_f32(kDir + "golden/pixart/vae_image_s4.f32");
    REQUIRE(ref.size() == std::size_t{128} * 128 * 3);
    // The CPU backend, and the GPU when a Vulkan device is usable, and
    // the Metal image ops' convs (i#1050) where Metal is.
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vulkan_backend_usable()) {
        legs.push_back({"vulkan", &locus::backend::vulkan_image_ops()});
    }
    if (locus::backend::cuda_backend_usable()) {  // i#1610
        legs.push_back({"cuda", &locus::backend::cuda_image_ops()});
    }
    if (locus::backend::metal::Context::usable()) {
        legs.push_back({"metal", &locus::backend::metal::image_ops()});
    }
    for (const auto& [name, op] : legs) {
        INFO(name);
        const auto t0 = std::chrono::steady_clock::now();
        const auto img = vae.decode(z, 64, 64, *op);
        const double secs = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        REQUIRE(img.size() == std::size_t{3} * 512 * 512);
        // clamp(y / 2 + 0.5, 0, 1) * 255, HWC, at the sampled pixels.
        std::vector<float> got(ref.size());
        const std::size_t plane = std::size_t{512} * 512;
        double worst = 0.0;
        for (std::uint32_t r = 0; r < 128; ++r) {
            for (std::uint32_t c = 0; c < 128; ++c) {
                for (std::uint32_t ch = 0; ch < 3; ++ch) {
                    const float y = img[ch * plane +
                                        std::size_t{4 * r} * 512 + 4 * c];
                    const float px =
                        std::clamp(y / 2.0f + 0.5f, 0.0f, 1.0f) * 255.0f;
                    const std::size_t i =
                        (std::size_t{r} * 128 + c) * 3 + ch;
                    got[i] = px;
                    worst = std::max(worst, double{std::fabs(px - ref[i])});
                }
            }
        }
        // Measured on macOS arm64 (CPU): 0.0015 of 255 (1.2e-5 of the
        // RMS).
        WARN("pixart vae " << name << ": max |diff| " << worst
                           << " of 255, max diff / rms "
                           << rel_error(got, ref) << ", " << secs << " s");
        CHECK(worst <= 0.1);
    }
}

// i#1499: FLUX.2 klein's VAE (scripts/image/convert-flux2.py --vae-out)
// decoding packed tokens as Flux2KleinPipeline ends: an 8 x 6 token grid
// of LCG values x 4, denormalized with the latent batch norm,
// unpatchified to 32 x 16 x 12, decoded to 3 x 128 x 96, against
// diffusers 0.37.0 in float32 (scripts/image/make-flux2-vae-golden.py;
// keep the grid, seed and scale in sync), on the CPU and the GPUs.
TEST_CASE("flux2 vae decode_packed matches diffusers",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-klein-vae.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-klein-vae.gguf absent; see scripts/image/"
             "convert-flux2.py");
    }
    constexpr std::uint32_t kHp = 8, kWp = 6;
    auto g = locus::gguf::GgufFile::open(path);
    const auto vae = SdVaeDecoder::load(g);
    REQUIRE(vae.latent_channels() == 32);
    REQUIRE(vae.has_latent_bn());
    const std::size_t n = std::size_t{kHp} * kWp * 4 * 32;
    std::vector<float> tokens(n);
    std::uint32_t s = 2024;
    for (float& x : tokens) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const auto ref = read_f32(kDir + "golden/flux2_klein_vae_decode.f32");
    REQUIRE(ref.size() == std::size_t{3} * 128 * 96);
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vulkan_backend_usable()) {
        legs.push_back({"vulkan", &locus::backend::vulkan_image_ops()});
    }
    if (locus::backend::cuda_backend_usable()) {  // i#1610
        legs.push_back({"cuda", &locus::backend::cuda_image_ops()});
    }
    if (locus::backend::metal::Context::usable()) {
        legs.push_back({"metal", &locus::backend::metal::image_ops()});
    }
    for (const auto& [name, op] : legs) {
        INFO(name);
        const auto img = vae.decode_packed(tokens, kHp, kWp, *op);
        REQUIRE(img.size() == ref.size());
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            err += (double{img[i]} - ref[i]) * (double{img[i]} - ref[i]);
            norm += double{ref[i]} * ref[i];
        }
        err = std::sqrt(err / static_cast<double>(ref.size()));
        norm = std::sqrt(norm / static_cast<double>(ref.size()));
        WARN("flux2 vae " << name << ": error rms " << err
                          << ", reference rms " << norm << ", max diff / rms "
                          << rel_error(img, ref));
        CHECK(err <= 1e-4 * norm);
    }
    // A token count that does not fit the grid is refused.
    REQUIRE_THROWS_AS(vae.decode_packed(tokens, kHp, kWp + 1,
                                        locus::backend::best_backend().ops),
                      std::invalid_argument);
}

// i#1499: the encode side, as Flux2KleinPipeline._encode_vae_image (the
// mode, patchified, normalized) then _pack_latents: a 128 x 96 LCG image
// (x 4, in [-1, 1)) to 8 x 6 tokens of 128, against diffusers 0.37.0
// (make-flux2-vae-golden.py; keep the seed and size in sync), on the
// CPU and the GPUs.
TEST_CASE("flux2 vae encode_packed matches diffusers",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-klein-vae.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-klein-vae.gguf absent; see scripts/image/"
             "convert-flux2.py");
    }
    constexpr std::uint32_t kH = 128, kW = 96;
    auto g = locus::gguf::GgufFile::open(path);
    const auto vae = SdVaeDecoder::load(g);
    REQUIRE(vae.has_encoder());
    std::vector<float> image(std::size_t{3} * kH * kW);
    std::uint32_t s = 2025;
    for (float& x : image) {
        s = s * 1664525u + 1013904223u;
        x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 0.5f * 4.0f;
    }
    const auto ref = read_f32(kDir + "golden/flux2_klein_vae_encode.f32");
    REQUIRE(ref.size() == std::size_t{8} * 6 * 128);
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vulkan_backend_usable()) {
        legs.push_back({"vulkan", &locus::backend::vulkan_image_ops()});
    }
    if (locus::backend::cuda_backend_usable()) {  // i#1610
        legs.push_back({"cuda", &locus::backend::cuda_image_ops()});
    }
    if (locus::backend::metal::Context::usable()) {
        legs.push_back({"metal", &locus::backend::metal::image_ops()});
    }
    for (const auto& [name, op] : legs) {
        INFO(name);
        const auto tok = vae.encode_packed(image, kH, kW, *op);
        REQUIRE(tok.size() == ref.size());
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            err += (double{tok[i]} - ref[i]) * (double{tok[i]} - ref[i]);
            norm += double{ref[i]} * ref[i];
        }
        err = std::sqrt(err / static_cast<double>(ref.size()));
        norm = std::sqrt(norm / static_cast<double>(ref.size()));
        WARN("flux2 vae encode " << name << ": error rms " << err
                                 << ", reference rms " << norm);
        CHECK(err <= 1e-4 * norm);
    }
    REQUIRE_THROWS_AS(
        vae.encode_packed(image, kH, kW - 16,
                          locus::backend::best_backend().ops),
        std::invalid_argument);
}
