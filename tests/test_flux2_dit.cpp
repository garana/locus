// FLUX.2's DiT (i#1501).

#include <cmath>
#include <cstdint>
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
#include "locus/backend/vulkan/context.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_dit.hpp"

using locus::image::Flux2Dit;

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

/** Checks got against ref: the error's RMS within bound x ref's RMS. */
void check_close(const char* what, std::span<const float> got,
                 std::span<const float> ref, double bound) {
    REQUIRE(got.size() == ref.size());
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        err += (double{got[i]} - ref[i]) * (double{got[i]} - ref[i]);
        norm += double{ref[i]} * ref[i];
    }
    err = std::sqrt(err / static_cast<double>(ref.size()));
    norm = std::sqrt(norm / static_cast<double>(ref.size()));
    WARN(what << ": error rms " << err << ", reference rms " << norm);
    CHECK(err <= bound * norm);
}

struct Leg {
    const char* name;
    const locus::backend::Ops* op;
};

/** The CPU, plus the whole-step GPU forward (i#1517) on each GPU API
 *  there is a device for. */
std::vector<Leg> legs() {
    std::vector<Leg> v = {{"cpu", &locus::backend::best_backend().ops}};
    if (locus::backend::vk::VulkanContext::available()) {
        v.push_back({"vulkan", &locus::backend::vulkan_image_ops()});
    }
    if (locus::backend::metal::Context::usable()) {
        v.push_back({"metal", &locus::backend::metal::image_ops()});
    }
    // The whole-step CUDA forward (CudaSeq, i#1612).
    if (locus::backend::cuda_backend_usable()) {
        v.push_back({"cuda", &locus::backend::cuda_image_ops()});
    }
    return v;
}

}  // namespace

// i#1501: FLUX.2 klein's DiT cut to its first double and single block
// (convert-flux2.py --dit-out --blocks 1,1, BF16) against diffusers
// 0.37.0 on the same weights in float32
// (scripts/image/make-flux2-dit-golden.py; keep the grid, text length,
// seeds and sigma in sync): the rows after each block, then the
// velocity, on the CPU and on each GPU API's whole-step forward
// (i#1517).
TEST_CASE("flux2 dit matches diffusers on a real double and single block",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-klein-1x1-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-klein-1x1-bf16.gguf absent; see scripts/image/"
             "convert-flux2.py --blocks 1,1");
    }
    constexpr std::uint32_t kGh = 4, kGw = 6, kTxt = 5;
    constexpr std::uint32_t n_img = kGh * kGw;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto d = Flux2Dit::load(g);
    REQUIRE(d.double_blocks() == 1);
    REQUIRE(d.single_blocks() == 1);
    REQUIRE(d.width() == 3072);
    REQUIRE(d.channels() == 128);
    REQUIRE(d.text_width() == 7680);
    REQUIRE_FALSE(d.guidance_embeds());
    const auto x = lcg(777, std::size_t{n_img} * d.channels(), 4.0f);
    const auto text = lcg(999, std::size_t{kTxt} * d.text_width(), 4.0f);
    // push_back, not insert of an initializer list: GCC 13 warns
    // (-Wstringop-overflow, a false positive) on the latter.
    std::vector<float> img_ids, txt_ids;
    for (std::uint32_t r = 0; r < kGh; ++r) {
        for (std::uint32_t c = 0; c < kGw; ++c) {
            for (const float v : {0.0f, float(r), float(c), 0.0f}) {
                img_ids.push_back(v);
            }
        }
    }
    for (std::uint32_t l = 0; l < kTxt; ++l) {
        for (const float v : {0.0f, 0.0f, 0.0f, float(l)}) {
            txt_ids.push_back(v);
        }
    }
    const std::uint32_t w = d.width();
    const std::size_t ni = std::size_t{n_img} * w, nt = std::size_t{kTxt} * w;
    const std::size_t nj = ni + nt, nv = std::size_t{n_img} * d.channels();
    const auto ref = read_f32(kDir + "golden/flux2_klein_dit_1x1.f32");
    REQUIRE(ref.size() == ni + nt + nj + nv);
    const std::span<const float> r(ref);

    for (const Leg& leg : legs()) {
        DYNAMIC_SECTION(leg.name) {
            Flux2Dit::Trace trace;
            const auto v = d.forward(x, img_ids, n_img, text, txt_ids, kTxt,
                                     0.5f, 0.0f, *leg.op, &trace);
            check_close("double0 img", trace.double0_img, r.first(ni), 1e-4);
            check_close("double0 txt", trace.double0_txt, r.subspan(ni, nt),
                        1e-4);
            check_close("single0", trace.single0, r.subspan(ni + nt, nj),
                        1e-4);
            check_close("velocity", v, r.subspan(ni + nt + nj), 1e-4);
        }
    }

    // Wrong sizes are refused.
    REQUIRE_THROWS_AS(d.forward(x, img_ids, n_img - 1, text, txt_ids, kTxt,
                                0.5f, 0.0f,
                                locus::backend::best_backend().ops),
                      std::invalid_argument);
}

// i#1584: the same block pair with its weights as Q5_0 and Q4_0
// (convert-flux2.py --dit-type q5_0 / q4_0 --blocks 1,1), which FLUX.2
// dev's 32B DiT needs on a 36 GB host, against the same float32
// reference: the velocity within a bound per type, on each leg.
TEST_CASE("flux2 dit runs Q5_0 and Q4_0 weights", "[flux2][image][e2e]") {
    struct Q {
        const char* file;
        double bound;
    };
    // Measured on an M4 Max, the same on the CPU, Vulkan and Metal:
    // 3.7% (Q5_0) and 7.5% (Q4_0) relative RMS.
    int ran = 0;
    for (const Q q : {Q{"flux2-klein-1x1-q5_0.gguf", 0.05},
                      Q{"flux2-klein-1x1-q4_0.gguf", 0.10}}) {
        const std::string path = kDir + "models/" + q.file;
        if (!std::filesystem::exists(path)) {
            WARN(q.file << " absent; see scripts/image/convert-flux2.py "
                           "--dit-type --blocks 1,1");
            continue;
        }
        constexpr std::uint32_t kGh = 4, kGw = 6, kTxt = 5;
        constexpr std::uint32_t n_img = kGh * kGw;
        const auto g = locus::gguf::GgufFile::open(path);
        const auto d = Flux2Dit::load(g);
        const auto x = lcg(777, std::size_t{n_img} * d.channels(), 4.0f);
        const auto text =
            lcg(999, std::size_t{kTxt} * d.text_width(), 4.0f);
        // push_back, not insert of an initializer list: GCC 13 warns
        // (-Wstringop-overflow, a false positive) on the latter.
        std::vector<float> img_ids, txt_ids;
        for (std::uint32_t r = 0; r < kGh; ++r) {
            for (std::uint32_t c = 0; c < kGw; ++c) {
                for (const float v : {0.0f, float(r), float(c), 0.0f}) {
                    img_ids.push_back(v);
                }
            }
        }
        for (std::uint32_t l = 0; l < kTxt; ++l) {
            for (const float v : {0.0f, 0.0f, 0.0f, float(l)}) {
                txt_ids.push_back(v);
            }
        }
        const std::size_t w = d.width();
        const std::size_t ni = n_img * w, nt = kTxt * w, nj = ni + nt;
        const auto ref = read_f32(kDir + "golden/flux2_klein_dit_1x1.f32");
        const std::span<const float> r(ref);
        for (const Leg& leg : legs()) {
            INFO(q.file << " on " << leg.name);
            const auto v = d.forward(x, img_ids, n_img, text, txt_ids, kTxt,
                                     0.5f, 0.0f, *leg.op);
            check_close("velocity", v, r.subspan(ni + nt + nj), q.bound);
        }
        ++ran;
    }
    // With neither file the case covered nothing: say so, as the other
    // klein cases do, rather than pass with no assertion.
    if (ran == 0) {
        SKIP("no flux2-klein-1x1-q5_0 / q4_0 GGUF; see "
             "scripts/image/convert-flux2.py --dit-type --blocks 1,1");
    }
}

// i#1584: FLUX.2 dev's DiT, the same cut (convert-flux2.py --dit-out
// --blocks 1,1 --dit-type q8_0) against diffusers on the BF16 weights in
// float32 (make-flux2-dit-golden.py --guidance 4 --out
// flux2_dev_dit_1x1.f32): dev's width 6144, 15360-value text rows and its
// guidance embedding at the pipeline's default scale, 4. The bound
// covers Q8_0's rounding. The GGUF is cut from FLUX.2-dev (FLUX
// Non-Commercial License): it stays on our test hosts, not in git.
TEST_CASE("flux2 dit matches diffusers on dev's first blocks",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-dev-1x1-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-dev-1x1-q8_0.gguf absent; see scripts/image/"
             "convert-flux2.py --blocks 1,1 --dit-type q8_0");
    }
    constexpr std::uint32_t kGh = 4, kGw = 6, kTxt = 5;
    constexpr std::uint32_t n_img = kGh * kGw;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto d = Flux2Dit::load(g);
    REQUIRE(d.double_blocks() == 1);
    REQUIRE(d.single_blocks() == 1);
    REQUIRE(d.width() == 6144);
    REQUIRE(d.channels() == 128);
    REQUIRE(d.text_width() == 15360);
    REQUIRE(d.guidance_embeds());
    const auto x = lcg(777, std::size_t{n_img} * d.channels(), 4.0f);
    const auto text = lcg(999, std::size_t{kTxt} * d.text_width(), 4.0f);
    // push_back, not insert of an initializer list: GCC 13 warns
    // (-Wstringop-overflow, a false positive) on the latter.
    std::vector<float> img_ids, txt_ids;
    for (std::uint32_t r = 0; r < kGh; ++r) {
        for (std::uint32_t c = 0; c < kGw; ++c) {
            for (const float v : {0.0f, float(r), float(c), 0.0f}) {
                img_ids.push_back(v);
            }
        }
    }
    for (std::uint32_t l = 0; l < kTxt; ++l) {
        for (const float v : {0.0f, 0.0f, 0.0f, float(l)}) {
            txt_ids.push_back(v);
        }
    }
    const std::uint32_t w = d.width();
    const std::size_t ni = std::size_t{n_img} * w, nt = std::size_t{kTxt} * w;
    const std::size_t nj = ni + nt, nv = std::size_t{n_img} * d.channels();
    const auto ref = read_f32(kDir + "golden/flux2_dev_dit_1x1.f32");
    REQUIRE(ref.size() == ni + nt + nj + nv);
    const std::span<const float> r(ref);

    for (const Leg& leg : legs()) {
        DYNAMIC_SECTION(leg.name) {
            Flux2Dit::Trace trace;
            const auto v = d.forward(x, img_ids, n_img, text, txt_ids, kTxt,
                                     0.5f, 4.0f, *leg.op, &trace);
            check_close("double0 img", trace.double0_img, r.first(ni), 0.02);
            check_close("double0 txt", trace.double0_txt, r.subspan(ni, nt),
                        0.02);
            check_close("single0", trace.single0, r.subspan(ni + nt, nj),
                        0.02);
            check_close("velocity", v, r.subspan(ni + nt + nj), 0.02);
        }
    }

    // The guidance scale reaches the result: at 1 instead of 4 the
    // velocity misses the reference by 1.8% of its RMS on an M4 Max,
    // against 0.31% at 4 (Q8_0's rounding).
    SECTION("guidance") {
        const auto v1 =
            d.forward(x, img_ids, n_img, text, txt_ids, kTxt, 0.5f, 1.0f,
                      locus::backend::best_backend().ops);
        const auto rv = r.subspan(ni + nt + nj);
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < rv.size(); ++i) {
            err += (double{v1[i]} - rv[i]) * (double{v1[i]} - rv[i]);
            norm += double{rv[i]} * rv[i];
        }
        WARN("velocity at guidance 1: error " << std::sqrt(err / norm)
                                              << " of the rms");
        CHECK(std::sqrt(err / norm) > 0.01);
    }
}
