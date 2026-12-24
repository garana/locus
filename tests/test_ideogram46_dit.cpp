// Ideogram 4.6 dev's DiT (i#1544).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_dit.hpp"

using locus::image::Ideogram46Dit;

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

/** The tests' LCG (qwen_tiny::lcg) times scale. */
std::vector<float> lcg(std::uint32_t state, std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v) {
        state = state * 1664525u + 1013904223u;
        x = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.5f *
            scale;
    }
    return v;
}

/** The error's RMS over the reference's RMS. */
double rel_rms(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        err += (double{got[i]} - ref[i]) * (double{got[i]} - ref[i]);
        norm += double{ref[i]} * ref[i];
    }
    return std::sqrt(err / norm);
}

}  // namespace

// i#1544: the DiT cut to 2 blocks (convert-ideogram46.py --dit-out
// --blocks 2, BF16) against the reference's Ideogram4_6Transformer on
// the same weights in float32 (scripts/image/make-ideogram46-dit-golden.py;
// keep the sizes, seeds, scale and t in sync): one sample of 5 text
// tokens, a 2 x 3 reference grid and a 4 x 6 image grid, laid out and
// positioned as the reference pipeline's _build_inputs; the rows after
// block 0, then the noise tokens' velocity.
TEST_CASE("ideogram46 dit matches the reference on 2 real blocks",
          "[ideogram46][image][e2e]") {
    const std::string path = kDir + "models/ideogram46-2b-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("ideogram46-2b-bf16.gguf absent; see scripts/image/"
             "convert-ideogram46.py --blocks 2");
    }
    constexpr std::uint32_t kTxt = 5, kRh = 2, kRw = 3, kGh = 4, kGw = 6;
    constexpr std::uint32_t n_ref = kRh * kRw, n_img = kGh * kGw;
    constexpr std::uint32_t n = kTxt + n_ref + n_img;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto d = Ideogram46Dit::load(g);
    REQUIRE(d.blocks() == 2);
    REQUIRE(d.width() == 4608);
    REQUIRE(d.channels() == 128);
    REQUIRE(d.ref_channels() == 512);
    REQUIRE(d.context_width() == 53248);

    const auto text = lcg(11, std::size_t{kTxt} * d.context_width(), 2.0f);
    const auto ref = lcg(22, std::size_t{n_ref} * d.ref_channels(), 2.0f);
    const auto x = lcg(33, std::size_t{n_img} * d.channels(), 2.0f);
    std::vector<std::int32_t> pos;
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(kTxt); ++l) {
        pos.insert(pos.end(), {l, l, l});
    }
    // _reference_position_ids: (0, h, w) + 1, shifted so the minimum
    // (0 + 1) lands on kTxt: (kTxt, kTxt + h, kTxt + w).
    for (std::int32_t r = 0; r < static_cast<std::int32_t>(kRh); ++r) {
        for (std::int32_t c = 0; c < static_cast<std::int32_t>(kRw); ++c) {
            const std::int32_t s = static_cast<std::int32_t>(kTxt);
            pos.insert(pos.end(), {s, s + r, s + c});
        }
    }
    for (std::int32_t r = 0; r < static_cast<std::int32_t>(kGh); ++r) {
        for (std::int32_t c = 0; c < static_cast<std::int32_t>(kGw); ++c) {
            pos.insert(pos.end(), {65536, 65536 + r, 65536 + c});
        }
    }
    const auto gold = read_f32(kDir + "golden/ideogram46_dit_2b.f32");
    const std::size_t nb = std::size_t{n} * d.width();
    REQUIRE(gold.size() == nb + std::size_t{n_img} * d.channels());

    // The CPU, then each GPU API's whole-step forward (i#1556).
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vk::VulkanContext::available()) {
        legs.emplace_back("vulkan", &locus::backend::vulkan_image_ops());
    }
    if (locus::backend::metal::Context::usable()) {
        legs.emplace_back("metal", &locus::backend::metal::image_ops());
    }
    if (locus::backend::cuda_backend_usable()) {  // CudaSeq, i#1615
        legs.emplace_back("cuda", &locus::backend::cuda_image_ops());
    }
    for (const auto& [name, op] : legs) {
        DYNAMIC_SECTION(name) {
            Ideogram46Dit::Trace trace;
            const auto v = d.forward(text, kTxt, ref, n_ref, x, n_img, pos,
                                     0.6f, *op, &trace);
            const double e0 = rel_rms(trace.block0, std::span(gold).first(nb));
            const double ev = rel_rms(v, std::span(gold).subspan(nb));
            WARN(name << ": block0 " << e0 << ", velocity " << ev
                      << " relative rms");
            CHECK(e0 <= 1e-4);
            CHECK(ev <= 1e-4);
        }
    }

    // Wrong sizes are refused.
    REQUIRE_THROWS_AS(d.forward(text, kTxt, ref, n_ref, x, n_img - 1, pos,
                                0.6f, locus::backend::best_backend().ops),
                      std::invalid_argument);
}

// i#1556: one DiT call of the 2-block test model at Ideogram's 1024 x
// 1024 sequence (100 text and 4096 image tokens), on the CPU and each
// GPU API, best of 2 after a warm-up; a block is the full model's 1 / 34
// of a step, less the input and output layers.
// IDEOGRAM_BENCH_DIT names another DiT GGUF (the full model),
// IDEOGRAM_BENCH_PX the image side (default 1024), and
// IDEOGRAM_BENCH_LEGS the legs to run ("vulkan,metal"; default all).
TEST_CASE("bench: ideogram46 dit step at 1024 px", "[.bench][ideogram46]") {
    const char* dit = std::getenv("IDEOGRAM_BENCH_DIT");
    const std::string path =
        dit != nullptr ? dit : kDir + "models/ideogram46-2b-bf16.gguf";
    if (!std::filesystem::exists(path)) SKIP(path + " absent");
    const char* px_env = std::getenv("IDEOGRAM_BENCH_PX");
    const std::uint32_t px =
        px_env != nullptr ? static_cast<std::uint32_t>(std::atoi(px_env))
                          : 1024;
    REQUIRE(px % 16 == 0);
    const char* legs_env = std::getenv("IDEOGRAM_BENCH_LEGS");
    const std::string want = legs_env != nullptr ? legs_env : "";
    const auto wanted = [&](const char* name) {
        return want.empty() || want.find(name) != std::string::npos;
    };
    const auto g = locus::gguf::GgufFile::open(path);
    const auto d = Ideogram46Dit::load(g);
    constexpr std::uint32_t kTxt = 100;
    const std::uint32_t kG = px / 16, n_img = kG * kG;
    const auto text = lcg(11, std::size_t{kTxt} * d.context_width(), 2.0f);
    const auto x = lcg(33, std::size_t{n_img} * d.channels(), 2.0f);
    std::vector<std::int32_t> pos;
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(kTxt); ++l) {
        pos.insert(pos.end(), {l, l, l});
    }
    for (std::int32_t r = 0; r < static_cast<std::int32_t>(kG); ++r) {
        for (std::int32_t c = 0; c < static_cast<std::int32_t>(kG); ++c) {
            pos.insert(pos.end(), {65536, 65536 + r, 65536 + c});
        }
    }
    std::vector<std::pair<const char*, const locus::backend::Ops*>> legs = {
        {"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vk::VulkanContext::available()) {
        legs.emplace_back("vulkan", &locus::backend::vulkan_image_ops());
    }
    if (locus::backend::metal::Context::usable()) {
        legs.emplace_back("metal", &locus::backend::metal::image_ops());
    }
    if (locus::backend::cuda_backend_usable()) {  // CudaSeq, i#1615
        legs.emplace_back("cuda", &locus::backend::cuda_image_ops());
    }
    for (const auto& [name, op] : legs) {
        if (!wanted(name)) continue;
        (void)d.forward(text, kTxt, {}, 0, x, n_img, pos, 0.5f, *op);
        double best = 1e30;
        for (int i = 0; i < 2; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)d.forward(text, kTxt, {}, 0, x, n_img, pos, 0.5f, *op);
            const std::chrono::duration<double, std::milli> dt =
                std::chrono::steady_clock::now() - t0;
            best = std::min(best, dt.count());
        }
        std::printf("ideogram46 step, %u px, %s: %.0f ms (%s)\n", px, name,
                    best, path.c_str());
    }
}
