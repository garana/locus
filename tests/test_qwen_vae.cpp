#include "locus/image/qwen_vae.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/gguf/gguf.hpp"

namespace {

using locus::image::QwenVae;

const std::string kGolden = std::string(LOCUS_SOURCE_DIR) + "/tests/golden/";

// Keep in sync with scripts/image/make-qwen-vae-goldens.py.
constexpr std::uint32_t kZ = 4, kSize = 32, kLat = 8;

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

/** The script's LCG: n values, advancing state. */
std::vector<float> lcg(std::uint32_t state, std::size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) {
        state = state * 1664525u + 1013904223u;
        x = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.5f;
    }
    return v;
}

/** REQUIREs the RMS of got - ref within rel of ref's RMS. */
void check_close(std::span<const float> got, std::span<const float> ref,
                 double rel) {
    REQUIRE(got.size() == ref.size());
    double err = 0.0, norm = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = double{got[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
        worst = std::max(worst, std::abs(d));
    }
    err = std::sqrt(err / static_cast<double>(ref.size()));
    norm = std::sqrt(norm / static_cast<double>(ref.size()));
    WARN("error rms " << err << ", worst " << worst << ", reference rms "
                      << norm);
    REQUIRE(err <= rel * norm);
}

struct Leg {
    const char* name;
    const locus::backend::Ops* op;
    double bound;
};

/** The CPU, plus the Vulkan image ops when there is a device (i#587:
 *  the convs on the GPU, the attention block's matmuls too, so a looser
 *  bound for their other summation order), and the Metal image ops
 *  where Metal is (i#1050: the convs on the GPU). */
std::vector<Leg> legs() {
    std::vector<Leg> v = {{"cpu", &locus::backend::best_backend().ops, 1e-5}};
    if (locus::backend::vk::VulkanContext::available()) {
        v.push_back({"vulkan", &locus::backend::vulkan_image_ops(), 1e-4});
    }
    if (locus::backend::metal::Context::usable()) {
        v.push_back({"metal", &locus::backend::metal::image_ops(), 1e-4});
    }
    // The CUDA image ops' convs (i#1610), in conv2d's sum order.
    if (locus::backend::cuda_backend_usable()) {
        v.push_back({"cuda", &locus::backend::cuda_image_ops(), 1e-4});
    }
    return v;
}

}  // namespace

// i#533 VALUES, on every box: a tiny AutoencoderKLQwenImage from
// diffusers (scripts/image/make-qwen-vae-goldens.py, its GGUF in
// tests/golden) on one frame: the encoder's mean and the decoder's
// output against diffusers' own encode and decode, with the first-frame
// path of the 3D resamplers.
TEST_CASE("qwen vae matches diffusers on a synthetic model",
          "[qwen-vae][image]") {
    const auto g = locus::gguf::GgufFile::open(kGolden + "qwen_vae_synth.gguf");
    const auto v = QwenVae::load(g);
    REQUIRE(v.z_dim() == kZ);
    REQUIRE(v.scale() == kSize / kLat);
    REQUIRE(v.has_encoder());
    const auto ref = read_f32(kGolden + "qwen_vae_synth.f32");
    const std::size_t nz = std::size_t{kZ} * kLat * kLat;
    REQUIRE(ref.size() == nz + std::size_t{3} * kSize * kSize);

    auto img = lcg(777, std::size_t{3} * kSize * kSize);
    for (float& x : img) x *= 4.0f;
    auto z = lcg(999, nz);
    for (float& x : z) x *= 4.0f;
    for (const Leg& leg : legs()) {
        DYNAMIC_SECTION(leg.name) {
            const auto mean = v.encode(img, kSize, kSize, *leg.op);
            check_close(mean, std::span<const float>(ref).first(nz),
                        leg.bound);
            const auto out = v.decode(z, kLat, kLat, *leg.op);
            check_close(out, std::span<const float>(ref).subspan(nz),
                        leg.bound);
        }
    }
}

// i#1844: the conv weights are heap vectors that QwenVae registers with
// the CUDA weight pool, so a decode uploads them once, a second decode
// uploads nothing, none is refused (copied per call), and the VAE's end
// drops their pages. Under a budget too small for them the decode still
// works (the pool streams them or the per-forward scratch takes them).
TEST_CASE("qwen vae keeps its conv weights in the CUDA pool",
          "[qwen-vae][image][cuda]") {
    namespace be = locus::backend;
    if (!be::cuda_backend_usable()) {
        SKIP("no CUDA device");
    }
    const auto g = locus::gguf::GgufFile::open(kGolden + "qwen_vae_synth.gguf");
    const auto ref = read_f32(kGolden + "qwen_vae_synth.f32");
    const std::size_t nz = std::size_t{kZ} * kLat * kLat;
    REQUIRE(ref.size() == nz + std::size_t{3} * kSize * kSize);
    const auto want = std::span<const float>(ref).subspan(nz);
    auto z = lcg(999, nz);
    for (float& x : z) x *= 4.0f;
    const auto& op = be::cuda_image_ops();
    be::cuda_pool_set_budget(0);
    const auto pages0 = be::cuda_pool_resident().first;
    {
        const auto v = QwenVae::load(g);
        const auto refused = be::cuda_pool_unpooled();
        const auto up0 = be::cuda_pool_uploaded();
        check_close(v.decode(z, kLat, kLat, op), want, 1e-4);
        const auto up1 = be::cuda_pool_uploaded();
        CHECK(up1 > up0);  // the conv weights and biases, once each
        CHECK(be::cuda_pool_unpooled() == refused);
        const auto pages1 = be::cuda_pool_resident().first;
        CHECK(pages1 > pages0);
        check_close(v.decode(z, kLat, kLat, op), want, 1e-4);
        CHECK(be::cuda_pool_uploaded() == up1);  // all hits
        CHECK(be::cuda_pool_unpooled() == refused);
        CHECK(be::cuda_pool_resident().first == pages1);
    }
    CHECK(be::cuda_pool_resident().first == pages0);  // the claims ended
    {
        // A budget far under the weights: they are evicted, not pinned
        // past the forward, and the decode stays right.
        constexpr std::size_t kTight = 4096;
        be::cuda_pool_set_budget(kTight);
        const auto v = QwenVae::load(g);
        const auto refused = be::cuda_pool_unpooled();
        check_close(v.decode(z, kLat, kLat, op), want, 1e-4);
        check_close(v.decode(z, kLat, kLat, op), want, 1e-4);
        CHECK(be::cuda_pool_unpooled() == refused);
        WARN("resident under a " << kTight << " B budget: "
                                 << be::cuda_pool_resident().second
                                 << " B");
    }
    be::cuda_pool_set_budget(0);
}

TEST_CASE("qwen vae latents normalize and back", "[qwen-vae][image]") {
    const auto g = locus::gguf::GgufFile::open(kGolden + "qwen_vae_synth.gguf");
    const auto v = QwenVae::load(g);
    // The script's latents_mean and latents_std.
    std::vector<float> z(kZ * 2, 1.0f);
    v.normalize(z);
    REQUIRE(z[0] == Catch::Approx((1.0f - 0.1f) / 1.5f));
    REQUIRE(z[2] == Catch::Approx((1.0f + 0.2f) / 0.5f));
    v.denormalize(z);
    for (float x : z) REQUIRE(x == Catch::Approx(1.0f));
}

TEST_CASE("qwen vae rejects bad sizes", "[qwen-vae][image]") {
    const auto g = locus::gguf::GgufFile::open(kGolden + "qwen_vae_synth.gguf");
    const auto v = QwenVae::load(g);
    std::vector<float> img(std::size_t{3} * 30 * 32);
    REQUIRE_THROWS_AS(v.encode(img, 30, 32), std::invalid_argument);
    std::vector<float> z(3);
    REQUIRE_THROWS_AS(v.decode(z, 1, 1), std::invalid_argument);
}

// R55: a channel width (base_dim * a dim_mult entry) past 2^16, or one
// that wrapped to 0 in 32 bits, divided by zero in the convs; a size
// past 2^16 is refused, before any tensor is read.
TEST_CASE("qwen vae refuses widths past 2^16", "[qwen-vae][image]") {
    const auto header = [](std::uint32_t base, std::int32_t m) {
        GgufBuilder b;
        b.header(0, 7);
        b.kv_string("general.architecture", "qwen_image_vae");
        b.kv_u32("qwen_image_vae.base_dim", base);
        b.kv_u32("qwen_image_vae.z_dim", 1);
        b.kv_u32("qwen_image_vae.num_res_blocks", 1);
        const std::int32_t mult[] = {1, m};
        b.kv_i32_array("qwen_image_vae.dim_mult", mult);
        const float zero[] = {0.0f};
        b.kv_f32_array("qwen_image_vae.latents_mean", zero);
        const float one[] = {1.0f};
        b.kv_f32_array("qwen_image_vae.latents_std", one);
        b.pad();
        const auto span = b.bytes();
        return std::vector<std::byte>(span.begin(), span.end());
    };
    // 96 * 700 = 67200 channels; 65536 * 65537 wraps 32 bits to 65536.
    for (const auto& [base, m] :
         {std::pair<std::uint32_t, std::int32_t>{96, 700},
          {65536, 65537}}) {
        const auto bytes = header(base, m);
        CHECK_THROWS_WITH(
            QwenVae::load(locus::gguf::GgufFile::parse(bytes)),
            Catch::Matchers::ContainsSubstring("bad dim_mult"));
    }
    const auto big = header((1u << 16) + 1, 1);
    CHECK_THROWS_WITH(QwenVae::load(locus::gguf::GgufFile::parse(big)),
                      Catch::Matchers::ContainsSubstring("base_dim"));
}

// i#531 VALUES, with the real VAE: Qwen/Qwen-Image-Edit at ac7f931's
// vae/, converted by scripts/image/convert-qwen-image.py --vae-out to
// tests/models/qwen-image-vae.gguf, against diffusers' own encode and
// decode of the same weights in float32
// (scripts/image/make-qwen-image-vae-golden.py): the converter's layout and
// values, and QwenVae at the real widths.
TEST_CASE("qwen vae matches diffusers on the real Qwen-Image VAE",
          "[qwen-vae][image][e2e]") {
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/qwen-image-vae.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-vae.gguf absent; make it with "
             "scripts/image/convert-qwen-image.py --vae-out");
    }
    constexpr std::uint32_t z = 16, lat = 4;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto v = QwenVae::load(g);
    REQUIRE(v.z_dim() == z);
    REQUIRE(v.scale() == kSize / lat);
    REQUIRE(v.has_encoder());
    const auto ref = read_f32(kGolden + "qwen_image_vae.f32");
    const std::size_t nz = std::size_t{z} * lat * lat;
    REQUIRE(ref.size() == nz + std::size_t{3} * kSize * kSize);

    auto img = lcg(777, std::size_t{3} * kSize * kSize);
    for (float& x : img) x *= 4.0f;
    auto zv = lcg(999, nz);
    for (float& x : zv) x *= 4.0f;
    for (const Leg& leg : legs()) {
        DYNAMIC_SECTION(leg.name) {
            const auto mean = v.encode(img, kSize, kSize, *leg.op);
            check_close(mean, std::span<const float>(ref).first(nz),
                        leg.bound);
            const auto out = v.decode(zv, lat, lat, *leg.op);
            check_close(out, std::span<const float>(ref).subspan(nz),
                        leg.bound);
        }
    }
}

// i#1519: Qwen-Image 2.1's VAE (residual up and down blocks with their
// channel-shuffled shortcuts, 4 image channels, decoder base 144)
// against diffusers 0.43.0's AutoencoderKLQwenImage21 on the real
// weights, float32 (scripts/image/make-qwen-image-21-vae-golden.py;
// keep the latent's size, seed and scale and the image in sync): the
// decode of a 4 x 6 latent and the encoder's mode on a 64 x 96 image.
TEST_CASE("qwen vae matches diffusers on the real Qwen-Image 2.1 VAE",
          "[qwen-vae][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/qwen-image-21-vae.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-vae.gguf absent; see "
             "scripts/image/convert-qwen-image-21.py --vae-out");
    }
    constexpr std::uint32_t kLh = 4, kLw = 6, kH = kLh * 16, kW = kLw * 16;
    const auto g = locus::gguf::GgufFile::open(path);
    const auto vae = QwenVae::load(g);
    REQUIRE(vae.z_dim() == 64);
    REQUIRE(vae.scale() == 16);
    REQUIRE(vae.in_channels() == 4);
    REQUIRE(vae.out_channels() == 4);
    REQUIRE(vae.has_encoder());
    const auto ref = read_f32(kGolden + "qwen_image_21_vae.f32");
    const std::size_t n_dec = std::size_t{4} * kH * kW,
                      n_enc = std::size_t{64} * kLh * kLw;
    REQUIRE(ref.size() == n_dec + n_enc);

    auto z = lcg(77, n_enc);
    for (float& x : z) x *= 4.0f;
    const auto dec = vae.decode(z, kLh, kLw);
    check_close(dec, std::span<const float>(ref).first(n_dec), 1e-4);

    std::vector<float> img(n_dec);
    for (std::uint32_t c = 0; c < 4; ++c) {
        for (std::uint32_t y = 0; y < kH; ++y) {
            for (std::uint32_t x = 0; x < kW; ++x) {
                img[(std::size_t{c} * kH + y) * kW + x] =
                    static_cast<float>((y * 7 + x * 13 + c * 61) % 256) /
                        127.5f -
                    1.0f;
            }
        }
    }
    const auto enc = vae.encode(img, kH, kW);
    check_close(enc, std::span<const float>(ref).subspan(n_dec), 1e-4);
}
