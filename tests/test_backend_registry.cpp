#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/mmap_file.hpp"

using namespace locus::backend;

TEST_CASE("registry lists and resolves backends", "[backend]") {
    REQUIRE(!backends().empty());
    REQUIRE(find_backend("scalar") != nullptr);
    REQUIRE(find_backend("vulkan") != nullptr);
    REQUIRE(find_backend("nope") == nullptr);

    const Backend& best = best_backend();
    REQUIRE(best.available);
    REQUIRE(best.selectable);
    // Always a CPU backend (i#1226): tests take it as the best CPU one.
    REQUIRE(best.ops.cpu);
    REQUIRE(best.name != "vulkan");
    REQUIRE(best.name != "cuda");
    REQUIRE(best.name != "metal");
#if defined(__aarch64__)
    REQUIRE(best.name == "neon");
#endif

    REQUIRE(&resolve_backend("") == &best);
    REQUIRE(&resolve_backend("scalar") ==
            find_backend("scalar"));
    REQUIRE_THROWS_AS(resolve_backend("nope"),
                      std::invalid_argument);
    // Selectable exactly when a usable device + kernels exist.
    if (vulkan_backend_usable()) {
        REQUIRE(&resolve_backend("vulkan") ==
                find_backend("vulkan"));
    } else {
        REQUIRE_THROWS_AS(resolve_backend("vulkan"),
                          std::invalid_argument);
    }
    // Same for CUDA (i#24 inc 4): --backend cuda on a CUDA-less host
    // must fail loud, never silently fall back to the CPU. The entry is
    // absent entirely on a non-CUDA build, so gate on its presence.
    if (find_backend("cuda") != nullptr) {
        if (cuda_backend_usable()) {
            REQUIRE(&resolve_backend("cuda") == find_backend("cuda"));
        } else {
            REQUIRE_THROWS_AS(resolve_backend("cuda"),
                              std::invalid_argument);
        }
    }
}

// i#782: Ops::cpu says where matvec runs, so CPU-only paths (Accelerate's
// sgemm) never take a GPU backend's matmuls: true for the CPU entries
// and metal's (its CPU kernels run what its forward does not take),
// false for vulkan, cuda and the image ops.
TEST_CASE("Ops::cpu is true only where the matmuls run on the CPU",
          "[backend]") {
    for (const Backend& b : backends()) {
        INFO(b.name);
        const bool gpu = b.name == "vulkan" || b.name == "cuda";
        CHECK(b.ops.cpu == !gpu);
    }
    CHECK_FALSE(vulkan_image_ops().cpu);
}

TEST_CASE("gpu_idle_warning flags a default CPU pick with a GPU usable",
          "[backend]") {
    const Backend cpu{"neon", "", true, true, {}};
    const Backend vk{"vulkan", "", true, true, {}};
    const Backend vk_off{"vulkan", "", false, false, {}};
    const Backend cuda{"cuda", "", true, true, {}};

    SECTION("default CPU pick with a usable GPU warns") {
        const Backend list[] = {cpu, vk};
        REQUIRE(gpu_idle_warning(true, cpu, list, true) ==
                "warning: the text model runs on the CPU (neon) by "
                "default; a GPU is usable: pass --backend vulkan (or set "
                "LOCUS_BACKEND=vulkan)");
    }
    SECTION("a usable CUDA device is the default's own call") {
        // i#1253: the default takes cuda when cuda_forward takes the
        // model, so a CPU pick beside it was chosen: no warning.
        const Backend list_cuda[] = {cpu, cuda};
        REQUIRE(gpu_idle_warning(true, cpu, list_cuda, false).empty());
        REQUIRE(gpu_idle_warning(true, cuda, list_cuda, false).empty());
    }
    SECTION("an explicit choice does not warn") {
        const Backend list[] = {cpu, vk};
        REQUIRE(gpu_idle_warning(false, cpu, list, true).empty());
    }
    SECTION("a GPU pick does not warn") {
        const Backend list[] = {cpu, vk};
        REQUIRE(gpu_idle_warning(true, vk, list, true).empty());
        // The Apple default's Metal pick (i#867), Vulkan usable too.
        const Backend mt{"metal", "", true, true, {}};
        const Backend list_mt[] = {cpu, vk, mt};
        REQUIRE(gpu_idle_warning(true, mt, list_mt, true).empty());
    }
    SECTION("no usable GPU does not warn") {
        const Backend list[] = {cpu, vk_off};
        REQUIRE(gpu_idle_warning(true, cpu, list, true).empty());
    }
    SECTION("a Vulkan device slower than the CPU does not warn") {
        const Backend list[] = {cpu, vk};
        REQUIRE(gpu_idle_warning(true, cpu, list, false).empty());
        const Backend list_both[] = {cpu, vk, cuda};
        REQUIRE(gpu_idle_warning(true, cpu, list_both, false).empty());
    }
}

TEST_CASE("vulkan_beats_cpu: discrete and Apple GPUs only",
          "[backend]") {
    REQUIRE(vulkan_beats_cpu("discrete", "NVIDIA GeForce RTX 3060"));
    REQUIRE(vulkan_beats_cpu("integrated", "Apple M2 Pro"));
    REQUIRE_FALSE(vulkan_beats_cpu("integrated", "V3D 7.1.10.2"));
    REQUIRE_FALSE(
        vulkan_beats_cpu("cpu", "llvmpipe (LLVM 15.0.6, 128 bits)"));
    REQUIRE_FALSE(vulkan_beats_cpu("virtual", "virtio-gpu"));
    REQUIRE_FALSE(vulkan_beats_cpu("other", ""));
}

TEST_CASE("vulkan_device_beats_cpu follows the device in use",
          "[backend]") {
    const auto devs = vulkan_devices();
    if (devs.empty()) {
        REQUIRE_FALSE(vulkan_device_beats_cpu());
        return;
    }
    const auto i = static_cast<std::size_t>(vulkan_thread_device());
    REQUIRE(i < devs.size());
    REQUIRE(vulkan_device_beats_cpu() ==
            vulkan_beats_cpu(devs[i].type, devs[i].name));
}

TEST_CASE("backend_defaulted needs no choice and no LOCUS_BACKEND",
          "[backend]") {
    const char* old = std::getenv("LOCUS_BACKEND");
    const std::string saved = old != nullptr ? old : "";
    ::unsetenv("LOCUS_BACKEND");
    CHECK(backend_defaulted(""));
    CHECK_FALSE(backend_defaulted("neon"));
    ::setenv("LOCUS_BACKEND", "scalar", 1);
    CHECK_FALSE(backend_defaulted(""));
    ::setenv("LOCUS_BACKEND", "", 1);
    CHECK(backend_defaulted(""));
    if (old != nullptr) {
        ::setenv("LOCUS_BACKEND", saved.c_str(), 1);
    } else {
        ::unsetenv("LOCUS_BACKEND");
    }
}

#if defined(__aarch64__)
TEST_CASE("neon matvec matches scalar", "[backend]") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    SECTION("bf16, with a non-multiple-of-8 tail") {
        const std::uint32_t rows = 5, cols = 67;  // 8 steps + 3 tail
        std::vector<std::uint16_t> w(static_cast<std::size_t>(rows) *
                                     cols);
        std::vector<float> x(cols);
        for (auto& v : w) {
            const float f = dist(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, sizeof u);
            v = static_cast<std::uint16_t>(u >> 16);  // truncate to bf16
        }
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kBF16,
              reinterpret_cast<const std::byte*>(w.data()), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        matvec_neon(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }

    SECTION("f16, with a non-multiple-of-8 tail") {
        const std::uint32_t rows = 5, cols = 67;  // 8 steps + 3 tail
        std::vector<std::uint16_t> w(static_cast<std::size_t>(rows) *
                                     cols);
        std::vector<float> x(cols);
        for (auto& v : w) {
            v = f32_to_f16(dist(rng));
        }
        // Edge halves: the smallest subnormal, a negative zero, and
        // the largest finite (row 2), in the 8-wide steps and the tail.
        w[3] = 0x0001;
        w[66] = 0x0001;
        w[70] = 0x8000;
        w[140] = 0x7bff;
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kF16,
              reinterpret_cast<const std::byte*>(w.data()), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        matvec_neon(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).epsilon(1e-5).margin(1e-4));
        }
    }

    SECTION("f32, with a non-multiple-of-4 tail") {
        const std::uint32_t rows = 5, cols = 67;
        std::vector<float> w(static_cast<std::size_t>(rows) *
                             cols);
        std::vector<float> x(cols);
        for (auto& v : w) {
            v = dist(rng);
        }
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kF32,
              reinterpret_cast<const std::byte*>(w.data()), rows,
              cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        matvec_neon(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }

    SECTION("q8_0 blocks") {
        const std::uint32_t rows = 3, cols = 64;  // 2 blocks/row
        std::vector<std::byte> w(rows * (cols / 32) * 34);
        std::uniform_int_distribution<int> qd(-127, 127);
        for (std::size_t b = 0; b < rows * (cols / 32); ++b) {
            std::byte* blk = w.data() + b * 34;
            const std::uint16_t d = f32_to_f16(0.02f);
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<std::byte>(
                    static_cast<std::int8_t>(qd(rng)));
            }
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows,
              cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        matvec_neon(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }
}

// R16 on NEON: the int8 Q4_K / Q6_K dots sum each block's integers
// exactly and take one float step per block (batch-invariant, see
// matvec_batch_neon_q8k), so they match scalar matvec_q8k within f32
// rounding; Q5_K delegates to it exactly.
TEST_CASE("neon q8k matvec matches scalar q8k", "[backend]") {
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    const std::uint32_t rows = 5, cols = 768;  // 3 blocks/row
    std::mt19937 rng(43);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    // Q5_K, Q3_K, IQ2_XXS and IQ2_S (i#733): NEON integer sums, the
    // scalar float steps, so the same bits.
    for (const Q& q : {Q{TT::kQ4_K, 144, 0, 2}, Q{TT::kQ6_K, 210, 208, -1},
                       Q{TT::kQ5_K, 176, 0, 2}, Q{TT::kQ3_K, 110, 108, -1},
                       Q{TT::kIQ2_XXS, 66, 0, -1},
                       Q{TT::kIQ2_S, 82, 0, -1}}) {
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 256) * q.bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.bytes;
            // Per-block scales, so the float steps see varied values.
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            const std::uint16_t dmin = f32_to_f16(scale_d(rng));
            std::memcpy(blk + q.d_off, &d, 2);
            if (q.dmin_off >= 0) {
                std::memcpy(blk + q.dmin_off, &dmin, 2);
            }
        }
        Mat m{q.type, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec_q8k(m, x, a);
        matvec_neon_q8k(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(q.type) << " row " << r);
            if (q.type != TT::kQ4_K && q.type != TT::kQ6_K) {
                REQUIRE(b[r] == a[r]);
            } else {
                REQUIRE(b[r] ==
                        Catch::Approx(a[r]).epsilon(1e-5).margin(1e-4));
            }
        }
    }
}
TEST_CASE("neon q8k block-32 dots match scalar q8k", "[backend]") {
    // Q8_0 / Q4_0 / Q5_0 / IQ4_NL / MXFP4 weights x a Q8_0 activation;
    // 25 blocks per row, so the odd-block scalar tail runs too.
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 5, cols = 800;
    std::mt19937 rng(47);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> e_d(118, 130);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (const auto& [type, bytes] :
         {std::pair{TT::kQ8_0, std::size_t{34}},
          std::pair{TT::kQ4_0, std::size_t{18}},
          std::pair{TT::kQ5_0, std::size_t{22}},
          std::pair{TT::kIQ4_NL, std::size_t{18}},
          std::pair{TT::kMXFP4, std::size_t{17}}}) {
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 32) * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            if (type == TT::kMXFP4) {  // the E8M0 byte: 2^-10 .. 2^2
                w[bl * bytes] = static_cast<std::byte>(e_d(rng));
                continue;
            }
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        Mat m{type, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec_q8k(m, x, a);
        matvec_neon_q8k(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(type) << " row " << r);
            REQUIRE(b[r] == a[r]);
        }
    }
}

TEST_CASE("neon q8k IQ TQ and Q2_K dots are the scalar bits", "[backend]") {
    // IQ3_XXS, IQ3_S, IQ1_M, IQ4_XS, Q2_K (i#744), IQ2_XS, IQ1_S, TQ1_0
    // and TQ2_0: exact integer sums and the scalar float steps, so equal
    // bits per token, batched (a group of 4 and a tail of 1), and in the
    // dotprod build. (No commas in the name: Catch2 splits filters on
    // them.)
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        std::size_t bytes;
        int d_off;     // f16 scale, or -1
        int dmin_off;  // second f16 scale, or -1
    };
    const std::uint32_t rows = 7, cols = 768, n = 5;  // 3 blocks / row
    std::mt19937 rng(744);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::vector<float> xb(std::size_t{n} * cols);
    for (auto& v : xb) {
        v = dist(rng);
    }
    for (const Q& q : {Q{TT::kIQ3_XXS, 98, 0, -1}, Q{TT::kIQ3_S, 110, 0, -1},
                       Q{TT::kIQ1_M, 56, -1, -1}, Q{TT::kIQ4_XS, 136, 0, -1},
                       Q{TT::kQ2_K, 84, 80, 82}, Q{TT::kIQ2_XS, 74, 0, -1},
                       Q{TT::kIQ1_S, 50, 0, -1}, Q{TT::kTQ1_0, 54, 52, -1},
                       Q{TT::kTQ2_0, 66, 64, -1}}) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / 256) * q.bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.bytes;
            for (const int off : {q.d_off, q.dmin_off}) {
                if (off >= 0) {
                    const std::uint16_t d = f32_to_f16(scale_d(rng));
                    std::memcpy(blk + off, &d, 2);
                }
            }
            if (q.type == TT::kIQ1_M) {
                // The f16 scale is the top nibble of each of the four
                // u16 scale words at 48: keep it finite.
                const std::uint16_t d = f32_to_f16(scale_d(rng));
                for (int k = 0; k < 4; ++k) {
                    std::uint16_t s;
                    std::memcpy(&s, blk + 48 + 2 * k, 2);
                    s = static_cast<std::uint16_t>(
                        (s & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
                    std::memcpy(blk + 48 + 2 * k, &s, 2);
                }
            }
        }
        const Mat m{q.type, w.data(), rows, cols};
        std::vector<float> batched(std::size_t{rows} * n);
        matvec_batch_neon_q8k(m, xb, batched, n);
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
        std::vector<float> batched_dp(std::size_t{rows} * n);
        neon_dotprod::matvec_batch_neon_q8k(m, xb, batched_dp, n);
#endif
        for (std::uint32_t t = 0; t < n; ++t) {
            const std::span<const float> x(xb.data() + std::size_t{t} * cols,
                                           cols);
            std::vector<float> a(rows), b(rows);
            matvec_q8k(m, x, a);
            matvec_neon_q8k(m, x, b);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(q.type) << " token " << t
                             << " row " << r);
                REQUIRE(std::isfinite(a[r]));
                REQUIRE(b[r] == a[r]);
                REQUIRE(batched[std::size_t{r} * n + t] == a[r]);
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
                REQUIRE(batched_dp[std::size_t{r} * n + t] == a[r]);
#endif
            }
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
            std::vector<float> c(rows);
            neon_dotprod::matvec_neon_q8k(m, x, c);
            REQUIRE(c == a);
#endif
        }
    }
}

#endif

namespace {

/** Drives one matvec variant vs the scalar reference over an f32
 *  tail case and a multi-block q8_0 case. `variant` is only invoked
 *  after the caller has confirmed the device/CPU supports it. */
void check_matvec_variant_matches_scalar(
    void (*variant)(const Mat&, std::span<const float>,
                    std::span<float>)) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    SECTION("f32, with a non-multiple-of-4 tail") {
        const std::uint32_t rows = 5, cols = 67;
        std::vector<float> w(static_cast<std::size_t>(rows) *
                             cols);
        std::vector<float> x(cols);
        for (auto& v : w) {
            v = dist(rng);
        }
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kF32,
              reinterpret_cast<const std::byte*>(w.data()), rows,
              cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }

    // i#982: x86 has a SIMD BF16 dot (8 weights a step), so 2051
    // columns run both the chains and the 3-column tail.
    SECTION("bf16, with a tail past the 8-wide steps") {
        const std::uint32_t rows = 4, cols = 2051;
        std::vector<std::uint16_t> w(static_cast<std::size_t>(rows) * cols);
        for (auto& v : w) {
            const float f = dist(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, sizeof u);
            v = static_cast<std::uint16_t>(u >> 16);
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kBF16,
              reinterpret_cast<const std::byte*>(w.data()), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-3));
        }
    }

    SECTION("q8_0 blocks") {
        const std::uint32_t rows = 3, cols = 64;  // 2 blocks/row
        std::vector<std::byte> w(rows * (cols / 32) * 34);
        std::uniform_int_distribution<int> qd(-127, 127);
        for (std::size_t b = 0; b < rows * (cols / 32); ++b) {
            std::byte* blk = w.data() + b * 34;
            const std::uint16_t d = f32_to_f16(0.02f);
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<std::byte>(
                    static_cast<std::int8_t>(qd(rng)));
            }
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows,
              cols};
        std::vector<float> a(rows), b(rows);
        // CUDA's Q8_0 matvec runs Q8_0 activations (i#1254): the
        // scalar Q8_0-activation dot is its reference.
        if (variant == &matvec_cuda && cuda_q8_int8_on()) {
            matvec_q8k(m, x, a);
        } else {
            matvec(m, x, a);
        }
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }

    SECTION("q4_k super-block") {
        const std::uint32_t rows = 3, cols = 256;  // 1 sblk/row
        const std::uint32_t nsb = cols / 256;
        std::vector<std::byte> w(
            static_cast<std::size_t>(rows) * nsb * 144);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& by : w) {
            by = static_cast<std::byte>(bd(rng));
        }
        // Sane f16 d/dmin per super-block (random qs/scales).
        for (std::uint32_t s = 0; s < rows * nsb; ++s) {
            std::byte* blk =
                w.data() + static_cast<std::size_t>(s) * 144;
            const std::uint16_t d = f32_to_f16(0.01f);
            const std::uint16_t dmin = f32_to_f16(0.005f);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kQ4_K, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-3));
        }
    }

    SECTION("q5_k super-block") {
        const std::uint32_t rows = 3, cols = 256;  // 1 sblk/row
        const std::uint32_t nsb = cols / 256;
        std::vector<std::byte> w(
            static_cast<std::size_t>(rows) * nsb * 176);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& by : w) {
            by = static_cast<std::byte>(bd(rng));
        }
        // Sane f16 d/dmin at the block head (random qh/ql/scales).
        for (std::uint32_t s = 0; s < rows * nsb; ++s) {
            std::byte* blk =
                w.data() + static_cast<std::size_t>(s) * 176;
            const std::uint16_t d = f32_to_f16(0.01f);
            const std::uint16_t dmin = f32_to_f16(0.005f);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kQ5_K, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-3));
        }
    }

    SECTION("q6_k super-block") {
        const std::uint32_t rows = 3, cols = 256;  // 1 sblk/row
        const std::uint32_t nsb = cols / 256;
        std::vector<std::byte> w(
            static_cast<std::size_t>(rows) * nsb * 210);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& by : w) {
            by = static_cast<std::byte>(bd(rng));
        }
        // Q6_K's f16 d lives at the block tail (blk+208); sc[16] and
        // ql/qh stay random.
        for (std::uint32_t s = 0; s < rows * nsb; ++s) {
            std::byte* blk =
                w.data() + static_cast<std::size_t>(s) * 210;
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(blk + 208, &d, 2);
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kQ6_K, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-2));
        }
    }

    SECTION("iq1_s super-block") {
        const std::uint32_t rows = 3, cols = 256;  // 1 sblk/row
        const std::uint32_t nsb = cols / 256;
        std::vector<std::byte> w(
            static_cast<std::size_t>(rows) * nsb * 50);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& by : w) {
            by = static_cast<std::byte>(bd(rng));
        }
        // Sane f16 d per super-block; random qs/qh index the grid
        // (max index 255|(7<<8)=2047 < 2048, always in range).
        for (std::uint32_t s = 0; s < rows * nsb; ++s) {
            std::byte* blk =
                w.data() + static_cast<std::size_t>(s) * 50;
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(blk, &d, 2);
        }
        std::vector<float> x(cols);
        for (auto& v : x) {
            v = dist(rng);
        }
        Mat m{locus::gguf::TensorType::kIQ1_S, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec(m, x, a);
        variant(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-2));
        }
    }
}

}  // namespace

namespace {

using BatchFn = void (*)(const Mat&, std::span<const float>,
                         std::span<float>, std::uint32_t);

/**
 * i#1684: a variant's f32-activation batch of the types with no SIMD dot
 * (Q4_0, Q5_0, Q5_K, Q3_K, Q2_K, IQ2_XXS, IQ2_S; on x86 also Q8_0 and
 * F16) dequantizes
 * blocks of rows to f32 and runs the F32 tiles. It must track the
 * scalar matvec per token (f32 sums in another order: a tolerance, not
 * equal bits). 300 rows of 2048 columns take several row blocks, the
 * last one ragged; n = 1 is the per-token path.
 * @param fn The variant's matvec_batch.
 */
void check_batch_dequant_types(BatchFn fn) {
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        std::size_t block_bytes;  // per block_vals values
        std::uint32_t block_vals;
        int d_off, dmin_off;  // f16 scales kept finite; -1 if none
    };
    const Q types[] = {{TT::kQ4_0, 18, 32, 0, -1},
                       {TT::kQ5_0, 22, 32, 0, -1},
                       {TT::kQ8_0, 34, 32, 0, -1},
                       {TT::kQ5_K, 176, 256, 0, 2},
                       {TT::kQ3_K, 110, 256, 108, -1},
                       {TT::kQ2_K, 84, 256, 80, 82},
                       {TT::kIQ2_XXS, 66, 256, 0, -1},
                       {TT::kIQ2_S, 82, 256, 0, -1}};
    const std::uint32_t rows = 300, cols = 2048;
    std::mt19937 rng(1684);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.002f, 0.02f);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (const Q& q : types) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / q.block_vals) *
                                 q.block_bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.block_bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.block_bytes;
            for (const int off : {q.d_off, q.dmin_off}) {
                if (off >= 0) {
                    const std::uint16_t d = f32_to_f16(scale_d(rng));
                    std::memcpy(blk + off, &d, 2);
                }
            }
        }
        const Mat m{q.type, w.data(), rows, cols};
        for (const std::uint32_t n : {1u, 3u, 6u}) {
            std::vector<float> xb(std::size_t{n} * cols);
            for (auto& v : xb) {
                v = xd(rng);
            }
            std::vector<float> got(std::size_t{rows} * n);
            fn(m, xb, got, n);
            for (std::uint32_t t = 0; t < n; ++t) {
                const std::span<const float> x(
                    xb.data() + std::size_t{t} * cols, cols);
                std::vector<float> ref(rows), wr(cols);
                matvec(m, x, ref);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    INFO("type " << static_cast<int>(q.type) << " n " << n
                                 << " token " << t << " row " << r);
                    REQUIRE(std::isfinite(ref[r]));
                    // Another sum order moves a result by up to a few
                    // f32 steps of the row's sum of |w * x| (2048
                    // terms); a wrong dequant moves it by about the
                    // value itself. So the bound scales with that sum.
                    dequant_row(m, r, wr);
                    double mag = 0.0;
                    for (std::uint32_t c = 0; c < cols; ++c) {
                        mag += std::fabs(double{wr[c]} * x[c]);
                    }
                    REQUIRE(std::fabs(got[std::size_t{r} * n + t] -
                                      ref[r]) <= 1e-5 * mag + 1e-6);
                }
            }
        }
    }
}

}  // namespace

#if defined(__aarch64__)
TEST_CASE("neon batch of types with no neon dot tracks scalar",
          "[backend]") {
    check_batch_dequant_types(&matvec_batch_neon);
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
    check_batch_dequant_types(&neon_dotprod::matvec_batch_neon);
#endif
}
#endif

#if defined(__x86_64__)
namespace {
/** @returns Whether this CPU runs the avx2 kernels: the registry's
 *  check (AVX2, FMA and F16C, which matvec_avx2.cpp is built for). */
bool avx2_usable() {
    const Backend* b = find_backend("avx2");
    return b != nullptr && b->available;
}
}  // namespace

TEST_CASE("sse4 and avx2 batches of types with no simd dot track scalar",
          "[backend]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    check_batch_dequant_types(&matvec_batch_sse4);
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
    if (locus::sys::detect().avx) {
        check_batch_dequant_types(&sse4_avx::matvec_batch_sse4);
    }
#endif
    if (avx2_usable()) {
        check_batch_dequant_types(&matvec_batch_avx2);
    }
}

TEST_CASE("sse4 matvec matches scalar", "[backend]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    check_matvec_variant_matches_scalar(&matvec_sse4);
}

TEST_CASE("avx2 matvec matches scalar", "[backend]") {
    if (!avx2_usable()) {
        SKIP("CPU lacks AVX2 / FMA / F16C (running matvec_avx2 would fault)");
    }
    check_matvec_variant_matches_scalar(&matvec_avx2);
}

TEST_CASE("avx2 q8k block-32 dots match scalar q8k and a batch the "
          "one-token bits",
          "[backend]") {
    if (!avx2_usable()) {
        SKIP("CPU lacks AVX2 / FMA / F16C (the avx2 kernels would fault)");
    }
    // Q8_0 / Q4_0 / Q5_0 / IQ4_NL / MXFP4 weights x Q8_0 activations.
    // 19 rows are two eight-row groups and a short one; 7 tokens, two a
    // pass and the last alone.
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 19, cols = 800, n = 7;
    std::mt19937 rng(53);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> e_d(118, 130);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::vector<float> xb(std::size_t{cols} * n);
    for (auto& v : xb) {
        v = dist(rng);
    }
    for (const auto& [type, bytes] :
         {std::pair{TT::kQ8_0, std::size_t{34}},
          std::pair{TT::kQ4_0, std::size_t{18}},
          std::pair{TT::kQ5_0, std::size_t{22}},
          std::pair{TT::kIQ4_NL, std::size_t{18}},
          std::pair{TT::kMXFP4, std::size_t{17}}}) {
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 32) * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            if (type == TT::kMXFP4) {  // the E8M0 byte: 2^-10 .. 2^2
                w[bl * bytes] = static_cast<std::byte>(e_d(rng));
                continue;
            }
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        Mat m{type, w.data(), rows, cols};
        // One token at a time: within float reorder of scalar.
        std::vector<std::vector<float>> one(n, std::vector<float>(rows));
        for (std::uint32_t t = 0; t < n; ++t) {
            const auto x = std::span<const float>(xb).subspan(
                std::size_t{t} * cols, cols);
            std::vector<float> ref(rows);
            matvec_q8k(m, x, ref);
            matvec_avx2_q8k(m, x, one[t]);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(type) << " token " << t
                             << " row " << r);
                REQUIRE(one[t][r] ==
                        Catch::Approx(ref[r]).epsilon(1e-5).margin(1e-5));
            }
        }
        // The batch, from its own quantize and from the sse4 layout
        // the model fills: each (row, token) the one-token bits.
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_avx2_q8k(m, xb, got, n);
        if (type == TT::kMXFP4) {
            // No sse4 kernel (its batch layout refuses MXFP4): the batch
            // from the avx2 quantize only.
            QuantBatch none;
            REQUIRE_FALSE(q8k_batch_size_sse4(m, n, none));
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t t = 0; t < n; ++t) {
                    INFO("mxfp4 token " << t << " row " << r);
                    REQUIRE(got[std::size_t{r} * n + t] == one[t][r]);
                }
            }
            continue;
        }
        QuantBatch qb;
        REQUIRE(q8k_batch_size_sse4(m, n, qb));
        q8k_batch_quantize_sse4(m, xb, 0, n, qb);
        std::vector<float> pre(std::size_t{rows} * n);
        matvec_q8k_batch_pre_avx2(m, qb, pre, n);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                INFO("type " << static_cast<int>(type) << " token " << t
                             << " row " << r);
                REQUIRE(got[std::size_t{r} * n + t] == one[t][r]);
                REQUIRE(pre[std::size_t{r} * n + t] == one[t][r]);
            }
        }
        // A thread's row slice starts on a multiple of 4 (slice_row), so
        // its groups are not the whole matrix's: rows 4 .. 18 alone give
        // the same bits.
        const std::uint32_t r0 = 4;
        Mat sl{type, w.data() + std::size_t{r0} * (cols / 32) * bytes,
               rows - r0, cols};
        std::vector<float> part(std::size_t{rows - r0} * n);
        matvec_q8k_batch_pre_avx2(sl, qb, part, n);
        for (std::uint32_t r = r0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                INFO("slice: type " << static_cast<int>(type) << " token "
                                    << t << " row " << r);
                REQUIRE(part[std::size_t{r - r0} * n + t] == one[t][r]);
            }
        }
    }
}

TEST_CASE("avx2 F32 / BF16 / F16 matvec matches scalar and its batch the "
          "one-token bits",
          "[backend]") {
    if (!avx2_usable()) {
        SKIP("CPU lacks AVX2 / FMA / F16C (the avx2 kernels would fault)");
    }
    // 7 rows, 6 tokens (a four-token group and a tail of 2), and 203
    // columns, so each row also runs the scalar tail after 25 x 8.
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 7, cols = 203, n = 6;
    std::mt19937 rng(61);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{cols} * n);
    for (auto& v : xb) {
        v = dist(rng);
    }
    std::vector<float> wf(std::size_t{rows} * cols);
    for (auto& v : wf) {
        v = dist(rng);
    }
    std::vector<std::uint16_t> wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        std::uint32_t u;
        std::memcpy(&u, &wf[i], sizeof u);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
    }
    // F16 weights (i#1277), with a subnormal and a large value in the
    // mix so the tail and the F16C widening both meet them.
    std::vector<std::uint16_t> wh(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        wh[i] = f32_to_f16(wf[i]);
    }
    wh[3] = 0x0001;           // the smallest subnormal
    wh[wh.size() - 1] = 0x0002;  // a subnormal in a row's scalar tail
    wh[10] = 0x7bff;          // 65504, the largest finite f16
    for (const auto& m :
         {Mat{TT::kF32, reinterpret_cast<const std::byte*>(wf.data()), rows,
              cols},
          Mat{TT::kBF16, reinterpret_cast<const std::byte*>(wb.data()), rows,
              cols},
          Mat{TT::kF16, reinterpret_cast<const std::byte*>(wh.data()), rows,
              cols}}) {
        std::vector<std::vector<float>> one(n, std::vector<float>(rows));
        for (std::uint32_t t = 0; t < n; ++t) {
            const auto x = std::span<const float>(xb).subspan(
                std::size_t{t} * cols, cols);
            std::vector<float> ref(rows);
            matvec(m, x, ref);
            matvec_avx2(m, x, one[t]);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(m.type) << " token " << t
                             << " row " << r);
                REQUIRE(one[t][r] ==
                        Catch::Approx(ref[r]).epsilon(1e-5).margin(1e-5));
            }
        }
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_avx2(m, xb, got, n);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                INFO("type " << static_cast<int>(m.type) << " token " << t
                             << " row " << r);
                REQUIRE(got[std::size_t{r} * n + t] == one[t][r]);
            }
        }
    }
}

TEST_CASE("avx2 q8k K-quant dots match scalar q8k and a batch the "
          "one-token bits",
          "[backend]") {
    if (!avx2_usable()) {
        SKIP("CPU lacks AVX2 / FMA / F16C (the avx2 kernels would fault)");
    }
    // 19 rows of 3 blocks (Q4_K: two eight-row groups and a short
    // one); 6 tokens run one four-token group and a tail of two (Q4_K:
    // three passes of two).
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 19, cols = 768, n = 6;
    std::mt19937 rng(59);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{cols} * n);
    for (auto& v : xb) {
        v = dist(rng);
    }
    struct Q {
        TT type;
        std::size_t bytes, d_off;
        int dmin_off;
    };
    for (const Q& q : {Q{TT::kQ2_K, 84, 80, 82}, Q{TT::kQ3_K, 110, 108, -1},
                       Q{TT::kQ4_K, 144, 0, 2}, Q{TT::kQ5_K, 176, 0, 2},
                       Q{TT::kQ6_K, 210, 208, -1},
                       Q{TT::kIQ4_XS, 136, 0, -1}, Q{TT::kTQ1_0, 54, 52, -1},
                       Q{TT::kTQ2_0, 66, 64, -1}, Q{TT::kIQ2_XXS, 66, 0, -1},
                       Q{TT::kIQ2_XS, 74, 0, -1}, Q{TT::kIQ2_S, 82, 0, -1},
                       Q{TT::kIQ3_XXS, 98, 0, -1},
                       Q{TT::kIQ3_S, 110, 0, -1}, Q{TT::kIQ1_S, 50, 0, -1},
                       Q{TT::kIQ1_M, 56, 0, -1}}) {
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 256) * q.bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.bytes;
            const std::uint16_t d = f32_to_f16(0.01f);
            const std::uint16_t dmin = f32_to_f16(0.005f);
            if (q.type == TT::kIQ1_M) {
                // IQ1_M's f16 scale is the top nibbles of the four 16-bit
                // words at 48 (random ones could be inf / NaN).
                std::uint16_t sc[4];
                std::memcpy(sc, blk + 48, 8);
                for (int k = 0; k < 4; ++k) {
                    sc[k] = static_cast<std::uint16_t>(
                        (sc[k] & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
                }
                std::memcpy(blk + 48, sc, 8);
                continue;
            }
            std::memcpy(blk + q.d_off, &d, 2);
            if (q.dmin_off >= 0) {
                std::memcpy(blk + q.dmin_off, &dmin, 2);
            }
        }
        Mat m{q.type, w.data(), rows, cols};
        std::vector<std::vector<float>> one(n, std::vector<float>(rows));
        for (std::uint32_t t = 0; t < n; ++t) {
            const auto x = std::span<const float>(xb).subspan(
                std::size_t{t} * cols, cols);
            std::vector<float> ref(rows);
            matvec_q8k(m, x, ref);
            matvec_avx2_q8k(m, x, one[t]);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(q.type) << " token " << t
                             << " row " << r);
                REQUIRE(one[t][r] ==
                        Catch::Approx(ref[r]).epsilon(1e-5).margin(1e-4));
            }
        }
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_avx2_q8k(m, xb, got, n);
        QuantBatch qb;
        REQUIRE(q8k_batch_size_avx2(m, n, qb));
        q8k_batch_quantize_avx2(m, xb, 0, n, qb);
        std::vector<float> pre(std::size_t{rows} * n);
        matvec_q8k_batch_pre_avx2(m, qb, pre, n);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                INFO("type " << static_cast<int>(q.type) << " token " << t
                             << " row " << r);
                REQUIRE(got[std::size_t{r} * n + t] == one[t][r]);
                REQUIRE(pre[std::size_t{r} * n + t] == one[t][r]);
            }
        }
        // A thread's row slice starts on a multiple of 4 (slice_row):
        // rows 4 .. 18 alone give the same bits.
        const std::uint32_t r0 = 4;
        Mat sl{q.type, w.data() + std::size_t{r0} * (cols / 256) * q.bytes,
               rows - r0, cols};
        std::vector<float> part(std::size_t{rows - r0} * n);
        matvec_q8k_batch_pre_avx2(sl, qb, part, n);
        for (std::uint32_t r = r0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                INFO("slice: type " << static_cast<int>(q.type) << " token "
                                    << t << " row " << r);
                REQUIRE(part[std::size_t{r - r0} * n + t] == one[t][r]);
            }
        }
    }
}

// R16 ggml-parity: SSE4 Q8_K-activation dot must equal scalar
// matvec_q8k bit-for-bit (same host quant, same per-lane f32 order),
// so an x86 greedy run picks the same tokens as the scalar one; Q4_K
// and Q6_K within rounding (4 lanes, i#1244).
TEST_CASE("sse4 q8k matvec matches scalar q8k (all k-quants)",
          "[backend]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    const std::uint32_t rows = 4, cols = 512;  // 2 blocks/row
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    // The IQ and ternary types too (any bytes are valid codes and signs).
    for (const Q& q :
         {Q{TT::kQ2_K, 84, 80, 82}, Q{TT::kQ3_K, 110, 108, -1},
          Q{TT::kQ4_K, 144, 0, 2}, Q{TT::kQ5_K, 176, 0, 2},
          Q{TT::kQ6_K, 210, 208, -1}, Q{TT::kIQ2_XXS, 66, 0, -1},
          Q{TT::kIQ2_S, 82, 0, -1}, Q{TT::kIQ4_XS, 136, 0, -1},
          Q{TT::kIQ3_XXS, 98, 0, -1}, Q{TT::kIQ3_S, 110, 0, -1},
          Q{TT::kIQ1_S, 50, 0, -1}, Q{TT::kIQ1_M, 56, 0, -1},
          Q{TT::kIQ2_XS, 74, 0, -1}, Q{TT::kTQ1_0, 54, 52, -1},
          Q{TT::kTQ2_0, 66, 64, -1}}) {
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 256) * q.bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.bytes;
            const std::uint16_t d = f32_to_f16(0.01f);
            const std::uint16_t dmin = f32_to_f16(0.005f);
            std::memcpy(blk + q.d_off, &d, 2);
            if (q.dmin_off >= 0) {
                std::memcpy(blk + q.dmin_off, &dmin, 2);
            }
            if (q.type == TT::kIQ1_M) {
                // IQ1_M's f16 scale is the top nibbles of the four
                // 16-bit words at 48 (random ones could be inf / NaN).
                std::uint16_t sc[4];
                std::memcpy(sc, blk + 48, 8);
                for (int k = 0; k < 4; ++k) {
                    sc[k] = static_cast<std::uint16_t>(
                        (sc[k] & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
                }
                std::memcpy(blk + 48, sc, 8);
            }
        }
        Mat m{q.type, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec_q8k(m, x, a);
        matvec_sse4_q8k(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(q.type) << " row " << r);
            // Q4_K and Q6_K fold their integer sums into 4 lanes (i#1244):
            // the same total in another f32 grouping, so within rounding.
            if (q.type == TT::kQ4_K || q.type == TT::kQ6_K) {
                REQUIRE(b[r] ==
                        Catch::Approx(a[r]).epsilon(1e-5).margin(1e-4));
            } else {
                REQUIRE(b[r] == a[r]);
            }
        }
    }
}
#endif

// The ggml-parity flip routes QK_K matvecs through ops.matvec_q8k;
// every backend that exposes it must agree with scalar matvec_q8k.
TEST_CASE("every backend ops.matvec_q8k matches scalar q8k (Q4_K)",
          "[backend]") {
    const std::uint32_t rows = 4, cols = 512;
    std::mt19937 rng(37);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                             (cols / 256) * 144);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 144; ++bl) {
        std::byte* blk = w.data() + bl * 144;
        const std::uint16_t d = f32_to_f16(0.01f);
        const std::uint16_t dmin = f32_to_f16(0.005f);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
    }
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    Mat m{locus::gguf::TensorType::kQ4_K, w.data(), rows, cols};
    std::vector<float> ref(rows);
    matvec_q8k(m, x, ref);
    for (const Backend& be : backends()) {
        if (!be.available || !be.selectable ||
            be.ops.matvec_q8k == nullptr) {
            continue;
        }
        cuda_pool_reset();  // avoid a stale pooled page aliasing
        std::vector<float> got(rows);
        be.ops.matvec_q8k(m, x, got);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("backend " << be.name << " row " << r);
            REQUIRE(got[r] == Catch::Approx(ref[r]).margin(1e-4));
        }
    }
}

TEST_CASE("cuda matvec matches scalar", "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();  // drop any stale pages from prior test cases
    check_matvec_variant_matches_scalar(&matvec_cuda);
}

// The Q4_K / Q5_K / Q6_K kernels run 4 rows (a warp each) per block:
// cover one partial block, exact blocks, and a partial last block,
// with several super-blocks per row.
TEST_CASE("cuda q4_k / q5_k / q6_k matvec matches scalar across row "
          "blocks",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.02f);
    struct Q {
        TT type;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    for (const Q& q : {Q{TT::kQ4_K, 144, 0, 2}, Q{TT::kQ5_K, 176, 0, 2},
                       Q{TT::kQ6_K, 210, 208, -1}}) {
        for (std::uint32_t rows : {1u, 127u, 128u, 129u, 300u}) {
            for (std::uint32_t cols : {256u, 1280u}) {
                const std::size_t nblk =
                    static_cast<std::size_t>(rows) * (cols / 256);
                std::vector<std::byte> w(nblk * q.bytes);
                for (auto& by : w) {
                    by = static_cast<std::byte>(byte_d(rng));
                }
                for (std::size_t bl = 0; bl < nblk; ++bl) {
                    std::byte* blk = w.data() + bl * q.bytes;
                    const std::uint16_t d = f32_to_f16(scale_d(rng));
                    const std::uint16_t dmin = f32_to_f16(scale_d(rng));
                    std::memcpy(blk + q.d_off, &d, 2);
                    if (q.dmin_off >= 0) {
                        std::memcpy(blk + q.dmin_off, &dmin, 2);
                    }
                }
                std::vector<float> x(cols);
                for (auto& v : x) {
                    v = dist(rng);
                }
                Mat m{q.type, w.data(), rows, cols};
                std::vector<float> a(rows), b(rows);
                matvec(m, x, a);
                cuda_pool_reset();
                matvec_cuda(m, x, b);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    INFO("type " << static_cast<int>(q.type) << " rows "
                                 << rows << " cols " << cols << " row "
                                 << r);
                    REQUIRE(b[r] ==
                            Catch::Approx(a[r]).epsilon(1e-4).margin(1e-3));
                }
            }
        }
    }
}

// The Q8_0 kernel runs 4 rows (a warp each) per block, lane L taking
// blocks L, L + 32, ...: cover partial and full row blocks, rows with
// fewer blocks than lanes, and rows where lanes wrap to a second block.
TEST_CASE("cuda q8_0 matvec matches scalar across row blocks",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    std::mt19937 rng(4343);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.02f);
    for (std::uint32_t rows : {1u, 5u, 9u, 130u}) {
        for (std::uint32_t cols : {64u, 1024u, 1312u, 2048u}) {
            const std::size_t nblk =
                static_cast<std::size_t>(rows) * (cols / 32);
            std::vector<std::byte> w(nblk * 34);
            for (std::size_t b = 0; b < nblk; ++b) {
                std::byte* blk = w.data() + b * 34;
                const std::uint16_t d = f32_to_f16(scale_d(rng));
                std::memcpy(blk, &d, 2);
                for (int i = 0; i < 32; ++i) {
                    blk[2 + i] = static_cast<std::byte>(
                        static_cast<std::int8_t>(qd(rng)));
                }
            }
            std::vector<float> x(cols);
            for (auto& v : x) {
                v = dist(rng);
            }
            Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
            std::vector<float> a(rows), b(rows);
            // Q8_0 activations on CUDA (i#1254): the scalar q8k dot.
            if (cuda_q8_int8_on()) {
                matvec_q8k(m, x, a);
            } else {
                matvec(m, x, a);
            }
            cuda_pool_reset();
            matvec_cuda(m, x, b);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("rows " << rows << " cols " << cols << " row " << r);
                REQUIRE(b[r] ==
                        Catch::Approx(a[r]).epsilon(1e-4).margin(1e-3));
            }
        }
    }
}

// The IQ, Q4_0 and Q5_0 warp kernels run 4 rows (a warp each) per
// block; IQ4_NL, Q4_0 and Q5_0 lanes take blocks L, L + 32, ...: cover
// partial and full row blocks, rows with fewer blocks than lanes, and
// lanes wrapping. Random bytes are valid for every type: any grid
// index, sign index, high bit and scale.
TEST_CASE("cuda iq / q4_0 / q5_0 matvec matches scalar across row blocks",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(4545);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.02f);
    struct C {
        TT type;
        std::uint32_t block;  // weights per block
        std::size_t bytes;    // bytes per block
        std::uint32_t cols[2];
    };
    for (const C& c : {C{TT::kIQ4_XS, 256, 136, {256, 1280}},
                       C{TT::kIQ4_NL, 32, 18, {64, 1312}},
                       C{TT::kQ4_0, 32, 18, {64, 1312}},
                       C{TT::kQ5_0, 32, 22, {64, 1312}},
                       C{TT::kIQ3_XXS, 256, 98, {256, 1280}},
                       C{TT::kIQ3_S, 256, 110, {256, 1280}},
                       C{TT::kIQ2_XXS, 256, 66, {256, 1280}},
                       C{TT::kIQ2_XS, 256, 74, {256, 1280}},
                       C{TT::kIQ2_S, 256, 82, {256, 1280}},
                       C{TT::kIQ1_S, 256, 50, {256, 1280}},
                       C{TT::kIQ1_M, 256, 56, {256, 1280}}}) {
        for (std::uint32_t rows : {1u, 5u, 9u, 130u}) {
            for (std::uint32_t cols : c.cols) {
                const std::size_t nblk =
                    static_cast<std::size_t>(rows) * (cols / c.block);
                std::vector<std::byte> w(nblk * c.bytes);
                for (auto& by : w) {
                    by = static_cast<std::byte>(byte_d(rng));
                }
                for (std::size_t bl = 0; bl < nblk; ++bl) {
                    const std::uint16_t d = f32_to_f16(scale_d(rng));
                    std::byte* blk = w.data() + bl * c.bytes;
                    if (c.type != TT::kIQ1_M) {
                        std::memcpy(blk, &d, 2);
                        continue;
                    }
                    // IQ1_M has no d field: its f16 scale is the top
                    // nibbles of the four scale words at byte 48.
                    for (int k = 0; k < 4; ++k) {
                        std::uint16_t s;
                        std::memcpy(&s, blk + 48 + 2 * k, 2);
                        s = static_cast<std::uint16_t>(
                            (s & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
                        std::memcpy(blk + 48 + 2 * k, &s, 2);
                    }
                }
                std::vector<float> x(cols);
                for (auto& v : x) {
                    v = dist(rng);
                }
                Mat m{c.type, w.data(), rows, cols};
                std::vector<float> a(rows), b(rows);
                matvec(m, x, a);
                cuda_pool_reset();
                matvec_cuda(m, x, b);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    INFO("type " << static_cast<int>(c.type) << " rows "
                                 << rows << " cols " << cols << " row "
                                 << r);
                    REQUIRE(b[r] ==
                            Catch::Approx(a[r]).epsilon(1e-4).margin(1e-3));
                }
            }
        }
    }
}

// i#1619: BF16 and F16 weights on CUDA, one warp per row over 32-bit
// pairs: partial and full 4-row blocks, rows shorter than one warp's
// pass (64 columns) and longer (1312), and an odd width (67), which the
// GPU leaves to the host. Weights come from random floats, since many
// random 16-bit patterns are NaN or infinity.
TEST_CASE("cuda bf16 / f16 matvec matches scalar across row blocks",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(1619);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto to_bf16 = [](float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        return static_cast<std::uint16_t>(u >> 16);
    };
    for (const TT type : {TT::kBF16, TT::kF16}) {
        for (std::uint32_t rows : {1u, 5u, 9u, 130u}) {
            for (std::uint32_t cols : {64u, 67u, 1312u}) {
                std::vector<std::uint16_t> w(static_cast<std::size_t>(rows) *
                                             cols);
                for (auto& v : w) {
                    const float f = dist(rng);
                    v = type == TT::kBF16 ? to_bf16(f) : f32_to_f16(f);
                }
                std::vector<float> x(cols);
                for (auto& v : x) {
                    v = dist(rng);
                }
                Mat m{type, reinterpret_cast<const std::byte*>(w.data()),
                      rows, cols};
                std::vector<float> a(rows), b(rows);
                matvec(m, x, a);
                cuda_pool_reset();
                matvec_cuda(m, x, b);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    INFO("type " << static_cast<int>(type) << " rows " << rows
                                 << " cols " << cols << " row " << r);
                    REQUIRE(b[r] ==
                            Catch::Approx(a[r]).epsilon(1e-4).margin(1e-4));
                }
            }
        }
    }
}

// An odd-width BF16 / F16 weight stays on the host (the kernels read
// whole 32-bit pairs): a batch of it falls back per token to the
// scalar matvec, and the device forward's batch refuses it (returns
// false) instead of running the batch kernel on no weight.
TEST_CASE("cuda bf16 / f16 batches of an odd width stay on the host",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(16191);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    constexpr std::uint32_t rows = 9, cols = 67, n = 5;
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (const TT type : {TT::kBF16, TT::kF16}) {
        std::vector<std::uint16_t> w(std::size_t{rows} * cols);
        for (auto& v : w) {
            const float f = dist(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, 4);
            v = type == TT::kBF16 ? static_cast<std::uint16_t>(u >> 16)
                                  : f32_to_f16(f);
        }
        const Mat m{type, reinterpret_cast<const std::byte*>(w.data()), rows,
                    cols};
        cuda_pool_reset();
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_cuda(m, x, got, n);
        std::vector<float> want(rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            matvec(m, {x.data() + std::size_t{t} * cols, cols}, want);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(type) << " tok " << t
                             << " row " << r);
                REQUIRE(got[std::size_t{r} * n + t] == want[r]);
            }
        }
        float* dx = cuda_dev_alloc(x.size());
        float* dout = cuda_dev_alloc(std::size_t{rows} * n);
        float* scratch = cuda_dev_alloc(std::size_t{rows} * n);
        REQUIRE(dx != nullptr);
        REQUIRE(dout != nullptr);
        REQUIRE(scratch != nullptr);
        REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
        CHECK_FALSE(cuda_dev_matvec_batch(m, dx, dout, n, scratch));
        CHECK_FALSE(cuda_dev_matvec(m, dx, dout));
        cuda_dev_finish();
        cuda_dev_free(dx);
        cuda_dev_free(dout);
        cuda_dev_free(scratch);
    }
}

// A cudaMalloc that fails and is handled (the weight pool falls back when
// the card is full) sets the thread's last error; the next launch check
// (cuda_ok(cudaGetLastError())) must not report it as its own failure,
// or the device forward drops to the host for no reason.
TEST_CASE("a handled CUDA allocation failure does not fail the next launch",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    constexpr std::uint32_t rows = 4, cols = 8, n = 2;
    std::vector<float> w(std::size_t{rows} * cols), x(std::size_t{n} * cols);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = 0.01f * static_cast<float>(i);
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1.0f - 0.1f * static_cast<float>(i);
    }
    const Mat m{locus::gguf::TensorType::kF32,
                reinterpret_cast<const std::byte*>(w.data()), rows, cols};
    cuda_pool_reset();
    float* dx = cuda_dev_alloc(x.size());
    float* dout = cuda_dev_alloc(std::size_t{rows} * n);
    float* scratch = cuda_dev_alloc(std::size_t{rows} * n);
    REQUIRE(dx != nullptr);
    REQUIRE(dout != nullptr);
    REQUIRE(scratch != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    // 1 TiB: no card holds it, so cudaMalloc fails and the call returns
    // nullptr, as a full pool's allocation does.
    REQUIRE(cuda_dev_alloc(std::size_t{1} << 38) == nullptr);
    CHECK(cuda_dev_matvec(m, dx, dout));
    REQUIRE(cuda_dev_alloc(std::size_t{1} << 38) == nullptr);
    CHECK(cuda_dev_matvec_batch(m, dx, dout, n, scratch));
    std::vector<float> got(std::size_t{rows} * n), want(rows);
    REQUIRE(cuda_dev_download(got.data(), dout, got.size()));
    for (std::uint32_t t = 0; t < n; ++t) {
        matvec(m, {x.data() + std::size_t{t} * cols, cols}, want);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[std::size_t{t} * rows + r] ==
                    Catch::Approx(want[r]).epsilon(1e-5).margin(1e-6));
        }
    }
    CHECK(cuda_dev_finish());
    cuda_dev_free(dx);
    cuda_dev_free(dout);
    cuda_dev_free(scratch);
}

// i#1610: cuda_linear_tokens writes token-major rows: the batch kernels
// (BF16), the prefill GEMM (Q8_0 from 32 tokens), the per-token kernel
// (F32), and the host path for a weight the device cannot take (an odd
// BF16 width), each against the scalar matvec per token.
TEST_CASE("cuda_linear_tokens matches the scalar matvec per token",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(1610);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct Case {
        TT type;
        std::uint32_t rows, cols;
    };
    for (const Case c : {Case{TT::kBF16, 70, 256}, Case{TT::kQ8_0, 40, 256},
                         Case{TT::kF32, 33, 100}, Case{TT::kBF16, 9, 67}}) {
        for (const std::uint32_t n : {1u, 5u, 40u}) {
            INFO("type " << static_cast<int>(c.type) << " rows " << c.rows
                         << " cols " << c.cols << " n " << n);
            std::vector<std::byte> w;
            if (c.type == TT::kQ8_0) {
                std::uniform_int_distribution<int> q(-127, 127);
                for (std::uint32_t b = 0; b < c.rows * (c.cols / 32); ++b) {
                    const std::uint16_t d = f32_to_f16(0.01f);
                    const auto* dp = reinterpret_cast<const std::byte*>(&d);
                    w.insert(w.end(), dp, dp + 2);
                    for (int i = 0; i < 32; ++i) {
                        w.push_back(static_cast<std::byte>(
                            static_cast<std::int8_t>(q(rng))));
                    }
                }
            } else {
                const std::size_t count = std::size_t{c.rows} * c.cols;
                for (std::size_t i = 0; i < count; ++i) {
                    const float f = dist(rng);
                    std::uint32_t u;
                    std::memcpy(&u, &f, 4);
                    if (c.type == TT::kF32) {
                        const auto* p = reinterpret_cast<const std::byte*>(&f);
                        w.insert(w.end(), p, p + 4);
                    } else {
                        const auto h = static_cast<std::uint16_t>(u >> 16);
                        const auto* p = reinterpret_cast<const std::byte*>(&h);
                        w.insert(w.end(), p, p + 2);
                    }
                }
            }
            std::vector<float> x(std::size_t{n} * c.cols);
            for (auto& v : x) {
                v = dist(rng);
            }
            const Mat m{c.type, w.data(), c.rows, c.cols};
            cuda_pool_reset();  // w's address may be the last case's
            std::vector<float> got(std::size_t{n} * c.rows, -9.0f);
            cuda_linear_tokens(m, x, n, got);
            // The image path runs Q8_0 on f32 activations (i#1608), not
            // the LLMs' 8-bit rule: below 32 tokens the tile matches the
            // CPU matvec as the other types do; from 32 the prefill GEMM
            // runs, in its own sum order, within 1e-3.
            const bool gemm = c.type == TT::kQ8_0 && n >= 32;
            const double tol = gemm ? 1e-3 : 1e-4;
            std::vector<float> want(c.rows);
            for (std::uint32_t t = 0; t < n; ++t) {
                const std::span<const float> xt(
                    x.data() + std::size_t{t} * c.cols, c.cols);
                matvec(m, xt, want);
                for (std::uint32_t r = 0; r < c.rows; ++r) {
                    REQUIRE(got[std::size_t{t} * c.rows + r] ==
                            Catch::Approx(want[r]).epsilon(tol).margin(2 * tol));
                }
            }
        }
    }
}

// R16 ggml-parity: the CUDA Q8_K-activation dot must match the scalar
// matvec_q8k bit-for-bit (same host quant, same accumulation order).
TEST_CASE("cuda q8k matvec matches scalar q8k (all QK_K types)",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();
    using TT = locus::gguf::TensorType;
    // {type, super-block bytes, d offset, dmin offset (-1: none)}.
    struct Q {
        TT type;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    const std::uint32_t rows = 4, cols = 512;  // 2 blocks/row
    std::mt19937 rng(29);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (const Q& q :
         {Q{TT::kQ2_K, 84, 80, 82}, Q{TT::kQ3_K, 110, 108, -1},
          Q{TT::kQ4_K, 144, 0, 2}, Q{TT::kQ5_K, 176, 0, 2},
          Q{TT::kQ6_K, 210, 208, -1},
          Q{TT::kIQ2_XXS, 66, 0, -1}, Q{TT::kIQ2_XS, 74, 0, -1},
          Q{TT::kIQ2_S, 82, 0, -1}, Q{TT::kTQ1_0, 54, 52, -1},
          Q{TT::kTQ2_0, 66, 64, -1}, Q{TT::kIQ4_XS, 136, 0, -1},
          Q{TT::kIQ3_XXS, 98, 0, -1}, Q{TT::kIQ3_S, 110, 0, -1},
          Q{TT::kIQ1_S, 50, 0, -1}, Q{TT::kIQ1_M, 56, 0, -1}}) {
        // Drop cached pages: successive w vectors can recycle a host
        // address, and different types cache different-sized pages
        // under it -- reset so no launch reads a stale/short page.
        cuda_pool_reset();
        std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                                 (cols / 256) * q.bytes);
        for (auto& b : w) {
            b = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            std::byte* blk = w.data() + bl * q.bytes;
            const std::uint16_t d = f32_to_f16(0.01f);
            const std::uint16_t dmin = f32_to_f16(0.005f);
            std::memcpy(blk + q.d_off, &d, 2);
            if (q.dmin_off >= 0) {
                std::memcpy(blk + q.dmin_off, &dmin, 2);
            }
        }
        Mat m{q.type, w.data(), rows, cols};
        std::vector<float> a(rows), b(rows);
        matvec_q8k(m, x, a);
        matvec_cuda_q8k(m, x, b);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(q.type) << " row " << r);
            REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
        }
    }
}

// i#1902: Q3_K runs on the device on both paths (it had no device size,
// so every Q3_K matvec ran on the host). A registered weight that the
// device takes gets a pool page, so a resident page shows the device
// ran it. 37 rows: a last block of the warp kernel with one live row.
TEST_CASE("cuda Q3_K matvec runs on the device and matches the CPU",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 37, cols = 512;
    std::mt19937 rng(1902);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * (cols / 256) * 110);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    const std::uint16_t d = f32_to_f16(0.01f);
    for (std::size_t at = 0; at < w.size(); at += 110) {
        std::memcpy(w.data() + at + 108, &d, 2);
    }
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    const Mat m{locus::gguf::TensorType::kQ3_K, w.data(), rows, cols};
    const PoolClaim claim(w.data(), w.size());
    std::vector<float> want(rows), got(rows);
    SECTION("f32 activations: the warp kernel, within rounding") {
        cuda_pool_reset();
        matvec(m, x, want);
        matvec_cuda(m, x, got);
        CHECK(cuda_pool_resident().first == 1);
        double ss = 0.0;
        for (const float v : want) {
            ss += double(v) * v;
        }
        const double tol = 1e-4 * std::sqrt(ss / rows) + 1e-6;
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("row " << r);
            REQUIRE(std::abs(double(got[r]) - want[r]) <= tol);
        }
    }
    SECTION("Q8_K activations: the integer dot, as the scalar one") {
        cuda_pool_reset();
        matvec_q8k(m, x, want);
        matvec_cuda_q8k(m, x, got);
        CHECK(cuda_pool_resident().first == 1);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("row " << r);
            REQUIRE(got[r] == Catch::Approx(want[r]).margin(1e-4));
        }
    }
    cuda_pool_reset();
}

// i#1902: every device path launches the kernel kind_for picks from the
// weight type, so a type with a device size but no kernel of its own
// would read its bytes with another type's kernel. For each type, the
// CUDA matvec must match the CPU, whether the device took it (a pool
// page) or the host did. Every byte is 0x11: each f16 or bf16 scale is
// small and finite, and any type's layout reads it.
TEST_CASE("cuda matvec matches the CPU for every weight type",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 8, cols = 256;
    std::vector<std::byte> w(std::size_t{rows} * cols * sizeof(float),
                             std::byte{0x11});
    std::mt19937 rng(19021);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    // Every type the CPU matvec takes (it has no Q4_1, Q5_1, Q8_1 or
    // Q8_K weights).
    int on_device = 0;
    for (const TT t :
         {TT::kF32, TT::kF16, TT::kQ4_0, TT::kQ5_0, TT::kQ8_0, TT::kQ2_K,
          TT::kQ3_K, TT::kQ4_K, TT::kQ5_K, TT::kQ6_K, TT::kIQ2_XXS,
          TT::kIQ2_XS, TT::kIQ3_XXS, TT::kIQ1_S, TT::kIQ4_NL, TT::kIQ3_S,
          TT::kIQ2_S, TT::kIQ4_XS, TT::kIQ1_M, TT::kBF16, TT::kTQ1_0,
          TT::kTQ2_0}) {
        INFO("type " << static_cast<int>(t));
        const Mat m{t, w.data(), rows, cols};
        std::vector<float> want(rows), got(rows);
        matvec(m, x, want);
        cuda_pool_reset();
        const PoolClaim claim(w.data(), w.size());
        matvec_cuda(m, x, got);
        on_device += cuda_pool_resident().first > 0 ? 1 : 0;
        float big = 0.0f;
        for (const float v : want) {
            big = std::max(big, std::abs(v));
        }
        // Q8_0 may quantize the activations to int8 (about 1 %); a
        // wrong kernel is off by orders of magnitude.
        const float tol = 2e-2f * big + 1e-30f;
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(std::abs(got[r] - want[r]) <= tol);
        }
    }
    CHECK(on_device == 22);  // each of them has a device kernel
    cuda_pool_reset();
}

// Phase 3: prefetch uploads the weight async on a second stream;
// the following matvec must wait on that copy and stay token-exact.
TEST_CASE("cuda prefetch then matvec is token-exact", "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();  // drop any stale pages from prior test cases
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::uint32_t rows = 4, cols = 64;  // 2 q8_0 blocks/row
    std::vector<std::byte> w(rows * (cols / 32) * 34);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (std::size_t bl = 0; bl < rows * (cols / 32); ++bl) {
        std::byte* blk = w.data() + bl * 34;
        const std::uint16_t d = f32_to_f16(0.02f);
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] = static_cast<std::byte>(
                static_cast<std::int8_t>(qd(rng)));
        }
    }
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const PoolClaim claim(w.data(), w.size());  // a heap weight: i#1837
    std::vector<float> a(rows), b(rows);
    // Q8_0 activations on CUDA (i#1254): the scalar q8k dot.
    if (cuda_q8_int8_on()) {
        matvec_q8k(m, x, a);
    } else {
        matvec(m, x, a);
    }
    cuda_prefetch(m);       // async upload into the pool
    matvec_cuda(m, x, b);   // must consume the in-flight page
    for (std::uint32_t r = 0; r < rows; ++r) {
        REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-4));
    }
}

// i#1291: a weight the pool cannot hold stays on the device forward,
// through a copy for that call alone, with the pooled kernel's bits;
// before, cuda_dev_matvec failed and the whole token went per op.
TEST_CASE("cuda device matvec of a weight the pool cannot hold keeps "
          "the pooled bits",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::uint32_t rows = 256, cols = 2048, n = 3;
    const std::size_t bytes = std::size_t{rows} * (cols / 32) * 34;
    std::vector<std::byte> w(bytes);
    for (std::size_t bl = 0; bl < bytes / 34; ++bl) {
        std::byte* blk = w.data() + bl * 34;
        const std::uint16_t d = f32_to_f16(0.02f);
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] =
                static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    std::vector<float> x(std::size_t{cols} * n);
    for (auto& v : x) {
        v = dist(rng);
    }
    const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const PoolClaim claim(w.data(), w.size());  // pooled when it fits
    float* dx = cuda_dev_alloc(x.size());
    float* dout = cuda_dev_alloc(std::size_t{rows} * n);
    float* scratch = cuda_dev_alloc(std::size_t{rows} * n);
    REQUIRE(dx != nullptr);
    REQUIRE(dout != nullptr);
    REQUIRE(scratch != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    // Restores the free-VRAM budget and frees the buffers however the
    // case ends, so a failure here does not leave a small budget for
    // the CUDA cases after it.
    struct Restore {
        float* p[3];
        ~Restore() {
            cuda_pool_set_budget(0);
            cuda_pool_reset();
            for (float* q : p) {
                cuda_dev_free(q);
            }
        }
    } restore{{dx, dout, scratch}};
    // One token, and a batch of n, each pooled and then with a budget
    // half the weight.
    const auto run = [&](bool batch) {
        std::vector<float> out(std::size_t{rows} * (batch ? n : 1));
        const bool ok =
            batch ? cuda_dev_matvec_batch(m, dx, dout, n, scratch)
                  : cuda_dev_matvec(m, dx, dout);
        REQUIRE(ok);
        REQUIRE(cuda_dev_finish());
        REQUIRE(cuda_dev_download(out.data(), dout, out.size()));
        return out;
    };
    for (const bool batch : {false, true}) {
        INFO("batch " << batch);
        cuda_pool_reset();
        cuda_pool_set_budget(0);
        const auto pooled = run(batch);
        cuda_pool_reset();
        cuda_pool_set_budget(bytes / 2);
        const auto streamed = run(batch);
        CHECK(cuda_pool_resident().first == 0);
        REQUIRE(streamed == pooled);
    }
}

// i#1742: a row view of a weight (the same host pointer, fewer bytes,
// as Janus's one-logit-row forward over the chat head) must not free
// the full weight's page while a pin holds it: the view takes the
// demand copy, and the full page stays, uploaded once.
TEST_CASE("cuda pool keeps a pinned page when a row view of it comes",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    std::mt19937 rng(1742);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::uint32_t rows = 256, cols = 2048;
    const std::size_t bytes = std::size_t{rows} * (cols / 32) * 34;
    std::vector<std::byte> w(bytes);
    for (std::size_t bl = 0; bl < bytes / 34; ++bl) {
        std::byte* blk = w.data() + bl * 34;
        const std::uint16_t d = f32_to_f16(0.02f);
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] =
                static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    const Mat full{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const Mat view{locus::gguf::TensorType::kQ8_0, w.data(), 1, cols};
    const PoolClaim claim(w.data(), w.size());  // a heap weight: i#1837
    float* dx = cuda_dev_alloc(x.size());
    float* dfull = cuda_dev_alloc(rows);
    float* dview = cuda_dev_alloc(1);
    REQUIRE(dx != nullptr);
    REQUIRE(dfull != nullptr);
    REQUIRE(dview != nullptr);
    struct Restore {
        float* p[3];
        ~Restore() {
            cuda_pool_reset();
            for (float* q : p) {
                cuda_dev_free(q);
            }
        }
    } restore{{dx, dfull, dview}};
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    // The full weight alone: the reference output.
    std::vector<float> want(rows), got(rows), one(1);
    REQUIRE(cuda_dev_matvec(full, dx, dfull));
    REQUIRE(cuda_dev_finish());
    REQUIRE(cuda_dev_download(want.data(), dfull, rows));
    const std::uint64_t uploaded = cuda_pool_uploaded();
    // The full weight pinned (no finish yet), then its row-0 view.
    REQUIRE(cuda_dev_matvec(full, dx, dfull));
    REQUIRE(cuda_dev_matvec(view, dx, dview));
    REQUIRE(cuda_dev_finish());
    REQUIRE(cuda_dev_download(got.data(), dfull, rows));
    REQUIRE(cuda_dev_download(one.data(), dview, 1));
    CHECK(got == want);
    CHECK(one[0] == want[0]);  // row 0 of the same weight, same kernel
    // The full page stayed, and nothing was uploaded into the pool.
    const auto [pages, resident] = cuda_pool_resident();
    CHECK(pages == 1);
    CHECK(resident == bytes);
    CHECK(cuda_pool_uploaded() == uploaded);
}

namespace {

/** A Q8_0 weight of rows x cols with random quants (i#1751 tests). */
std::vector<std::byte> random_q8(std::uint32_t rows, std::uint32_t cols,
                                 unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    const std::size_t bytes = std::size_t{rows} * (cols / 32) * 34;
    std::vector<std::byte> w(bytes);
    for (std::size_t bl = 0; bl < bytes / 34; ++bl) {
        std::byte* blk = w.data() + bl * 34;
        const std::uint16_t d = f32_to_f16(0.02f);
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] =
                static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    return w;
}

/** One device matvec of `w` on `dx` into `dy`, finished and read back;
 *  empty on a failure. */
std::vector<float> dev_matvec_once(const Mat& w, const float* dx,
                                   float* dy) {
    std::vector<float> y(w.rows);
    if (!cuda_dev_matvec(w, dx, dy) || !cuda_dev_finish() ||
        !cuda_dev_download(y.data(), dy, w.rows)) {
        return {};
    }
    return y;
}

/** Device buffers freed, and the pool and its hook reset, at scope end. */
struct PoolCase {
    std::vector<float*> bufs;
    float* make(std::size_t n) {
        bufs.push_back(cuda_dev_alloc(n));
        return bufs.back();
    }
    ~PoolCase() {
        cuda_pool_set_upload_hook(nullptr);
        cuda_pool_reset();
        for (float* p : bufs) {
            cuda_dev_free(p);
        }
    }
};

/** The slow-upload hook's state: the host pointer it holds back, and
 *  whether the resident weight's matvec ended while it was held. */
struct SlowUpload {
    std::mutex mu;
    std::condition_variable cv;
    const void* host = nullptr;
    bool entered = false;
    bool other_done = false;
};
SlowUpload g_slow;

bool slow_upload_hook(const void* host) {
    std::unique_lock<std::mutex> lk(g_slow.mu);
    if (host != g_slow.host) {
        return true;
    }
    g_slow.entered = true;
    g_slow.cv.notify_all();
    // Held until the other thread's matvec ends; with the pool's lock
    // held over the upload (main before i#1751) that never happens and
    // the wait times out.
    g_slow.cv.wait_for(lk, std::chrono::seconds(20),
                       [] { return g_slow.other_done; });
    return true;
}

bool failing_upload_hook(const void*) { return false; }

}  // namespace

// i#1751: an upload runs with the pool's lock released, so a matvec of
// a resident weight on another thread does not wait behind it.
TEST_CASE("cuda pool serves a resident weight during another's upload",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 256, cols = 2048;
    const auto w1 = random_q8(rows, cols, 17511);
    const auto w2 = random_q8(rows, cols, 17512);
    std::vector<float> x(cols);
    std::mt19937 rng(1751);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) {
        v = dist(rng);
    }
    const Mat m1{locus::gguf::TensorType::kQ8_0, w1.data(), rows, cols};
    const Mat m2{locus::gguf::TensorType::kQ8_0, w2.data(), rows, cols};
    const PoolClaim c1(w1.data(), w1.size());  // heap weights: i#1837
    const PoolClaim c2(w2.data(), w2.size());
    PoolCase pc;
    float* dx = pc.make(cols);
    float* d1 = pc.make(rows);
    float* d2 = pc.make(rows);
    REQUIRE(dx != nullptr);
    REQUIRE(d1 != nullptr);
    REQUIRE(d2 != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    // References, then only w1 resident.
    const auto want1 = dev_matvec_once(m1, dx, d1);
    const auto want2 = dev_matvec_once(m2, dx, d2);
    REQUIRE(!want1.empty());
    REQUIRE(!want2.empty());
    cuda_evict(m2);
    REQUIRE(cuda_pool_resident().first == 1);
    {
        const std::lock_guard<std::mutex> lk(g_slow.mu);
        g_slow.host = m2.data;
        g_slow.entered = false;
        g_slow.other_done = false;
    }
    cuda_pool_set_upload_hook(&slow_upload_hook);
    std::vector<float> got2;
    std::thread t([&] {
        cuda_set_device(0);
        got2 = dev_matvec_once(m2, dx, d2);
    });
    {
        std::unique_lock<std::mutex> lk(g_slow.mu);
        REQUIRE(g_slow.cv.wait_for(lk, std::chrono::seconds(20),
                                   [] { return g_slow.entered; }));
    }
    // w2's upload is held in the hook; w1 is a pool hit.
    const auto t0 = std::chrono::steady_clock::now();
    const auto got1 = dev_matvec_once(m1, dx, d1);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    bool done_in_time = false;
    {
        const std::lock_guard<std::mutex> lk(g_slow.mu);
        done_in_time = !g_slow.other_done;  // the hook still waits
        g_slow.other_done = true;
    }
    g_slow.cv.notify_all();
    t.join();
    INFO("resident matvec took " << s << " s during the held upload");
    CHECK(done_in_time);
    CHECK(s < 10.0);
    CHECK(got1 == want1);
    CHECK(got2 == want2);
    CHECK(cuda_pool_resident().first == 2);
}

// i#1751: a page whose upload fails leaves the pool (no page without its
// bytes); the call takes the demand copy, and the next call uploads.
TEST_CASE("cuda pool drops a page whose upload fails", "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 256, cols = 2048;
    const auto w = random_q8(rows, cols, 17513);
    const std::vector<float> x(cols, 0.5f);
    const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const PoolClaim claim(w.data(), w.size());  // a heap weight: i#1837
    PoolCase pc;
    float* dx = pc.make(cols);
    float* dy = pc.make(rows);
    REQUIRE(dx != nullptr);
    REQUIRE(dy != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    const auto want = dev_matvec_once(m, dx, dy);
    REQUIRE(!want.empty());
    cuda_pool_reset();
    cuda_pool_set_upload_hook(&failing_upload_hook);
    CHECK(dev_matvec_once(m, dx, dy) == want);  // the demand copy
    CHECK(cuda_pool_resident() == std::pair<std::size_t, std::size_t>{0, 0});
    cuda_pool_set_upload_hook(nullptr);
    CHECK(dev_matvec_once(m, dx, dy) == want);
    CHECK(cuda_pool_resident().first == 1);
}

// i#1751: threads that first use one weight at once share its upload
// (the later ones wait for the loading page, or take the demand copy
// when they lost the race to reserve it); all get the same output.
TEST_CASE("cuda pool shares one upload among first users",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 512, cols = 4096;
    const auto w = random_q8(rows, cols, 17514);
    const std::vector<float> x(cols, 0.25f);
    const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const PoolClaim claim(w.data(), w.size());  // a heap weight: i#1837
    PoolCase pc;
    float* dx = pc.make(cols);
    REQUIRE(dx != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    constexpr int kThreads = 4;
    std::vector<float*> dy(kThreads);
    for (auto& p : dy) {
        p = pc.make(rows);
        REQUIRE(p != nullptr);
    }
    cuda_pool_reset();
    const auto want = dev_matvec_once(m, dx, dy[0]);
    REQUIRE(!want.empty());
    for (int round = 0; round < 3; ++round) {
        cuda_pool_reset();
        const std::uint64_t before = cuda_pool_uploaded();
        std::vector<std::vector<float>> got(kThreads);
        std::vector<std::thread> ts;
        for (int i = 0; i < kThreads; ++i) {
            ts.emplace_back([&, i] {
                cuda_set_device(0);
                got[i] = dev_matvec_once(m, dx, dy[i]);
            });
        }
        for (auto& t : ts) {
            t.join();
        }
        for (int i = 0; i < kThreads; ++i) {
            CHECK(got[i] == want);
        }
        CHECK(cuda_pool_resident().first == 1);
        CHECK(cuda_pool_uploaded() - before == w.size());
    }
}

// i#1769: pages are keyed by (pointer, bytes). A row view (the same
// pointer, fewer bytes) is served by a pinned bigger page of that
// pointer with no upload (Janus's one-row forward while the chat head
// is in use). An unpinned page of another size may be a freed heap
// buffer's whose address now holds a smaller tensor, so a miss drops
// it and uploads the new bytes. cuda_evict frees every size.
TEST_CASE("cuda pool serves a row view from the whole weight's page",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 256, cols = 2048;
    auto w = random_q8(rows, cols, 17690);
    const std::size_t row_bytes = std::size_t{cols / 32} * 34;
    const std::vector<float> x(cols, 0.5f);
    const Mat full{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    const Mat view{locus::gguf::TensorType::kQ8_0, w.data(), 1, cols};
    const PoolClaim claim(w.data(), w.size());  // a heap weight: i#1837
    PoolCase pc;
    float* dx = pc.make(cols);
    float* dfull = pc.make(rows);
    float* dview = pc.make(1);
    REQUIRE(dx != nullptr);
    REQUIRE(dfull != nullptr);
    REQUIRE(dview != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    const auto want = dev_matvec_once(full, dx, dfull);
    REQUIRE(want.size() == rows);
    SECTION("the whole weight pinned: the view takes its page") {
        const std::uint64_t up = cuda_pool_uploaded();
        std::vector<float> got(rows), one(1);
        for (int round = 0; round < 3; ++round) {
            // No finish between the two: the whole page stays pinned.
            REQUIRE(cuda_dev_matvec(full, dx, dfull));
            REQUIRE(cuda_dev_matvec(view, dx, dview));
            REQUIRE(cuda_dev_finish());
            REQUIRE(cuda_dev_download(got.data(), dfull, rows));
            REQUIRE(cuda_dev_download(one.data(), dview, 1));
            CHECK(got == want);
            CHECK(one[0] == want[0]);
        }
        CHECK(cuda_pool_resident().first == 1);  // one page serves both
        CHECK(cuda_pool_uploaded() == up);       // the view uploaded none
    }
    SECTION("unpinned: a smaller tensor at the address gets its bytes") {
        // The whole weight's page is resident and unpinned. A freed
        // buffer's address reused for a one-row tensor of other bytes:
        // the view must read the new row, not the old page's.
        const auto fresh = random_q8(1, cols, 17693);
        std::memcpy(w.data(), fresh.data(), row_bytes);
        const Mat elsewhere{locus::gguf::TensorType::kQ8_0, fresh.data(), 1,
                            cols};
        const auto ref = dev_matvec_once(elsewhere, dx, dview);
        REQUIRE(ref.size() == 1);
        REQUIRE(ref[0] != want[0]);  // the old row would show
        cuda_evict(elsewhere);
        const std::uint64_t up = cuda_pool_uploaded();
        const auto one = dev_matvec_once(view, dx, dview);
        REQUIRE(one.size() == 1);
        CHECK(one[0] == ref[0]);
        CHECK(cuda_pool_uploaded() - up == row_bytes);
        CHECK(cuda_pool_resident().first == 1);  // the old page dropped
    }
    SECTION("cuda_evict frees the pages of every size") {
        cuda_pool_reset();
        // The view pinned while the whole weight misses: two pages.
        REQUIRE(cuda_dev_matvec(view, dx, dview));
        REQUIRE(cuda_dev_matvec(full, dx, dfull));
        REQUIRE(cuda_dev_finish());
        CHECK(cuda_pool_resident().first == 2);
        cuda_evict(full);
        CHECK(cuda_pool_resident() ==
              std::pair<std::size_t, std::size_t>{0, 0});
    }
}

// i#1769: a model file going away (its unmap hook, release_range) frees
// every page of every pointer in its range, the view pages included,
// and no page outside it.
TEST_CASE("cuda pool frees a file's pages of every size when it unmaps",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 128, cols = 1024;
    const auto bytes = random_q8(rows, cols, 17691);
    const std::string path =
        (std::filesystem::temp_directory_path() / "locus_i1769_pool.bin")
            .string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    const auto other = random_q8(rows, cols, 17692);  // heap, not mapped
    const PoolClaim claim(other.data(), other.size());  // pooled: i#1837
    const std::vector<float> x(cols, 0.25f);
    PoolCase pc;
    float* dx = pc.make(cols);
    float* dy = pc.make(rows);
    REQUIRE(dx != nullptr);
    REQUIRE(dy != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    const Mat kept{locus::gguf::TensorType::kQ8_0, other.data(), rows, cols};
    REQUIRE(!dev_matvec_once(kept, dx, dy).empty());
    {
        locus::sys::MappedFile mf(path);
        const std::byte* base = mf.bytes().data();
        const Mat view{locus::gguf::TensorType::kQ8_0, base, 1, cols};
        const Mat full{locus::gguf::TensorType::kQ8_0, base, rows, cols};
        // The view pinned while the whole misses: a page of each size.
        REQUIRE(cuda_dev_matvec(view, dx, dy));
        REQUIRE(cuda_dev_matvec(full, dx, dy));
        REQUIRE(cuda_dev_finish());
        CHECK(cuda_pool_resident().first == 3);
    }  // unmapped here: the hook frees the file's two pages
    CHECK(cuda_pool_resident().first == 1);  // the heap weight's page
    CHECK(cuda_pool_resident().second == other.size());
    std::filesystem::remove(path);
}

// i#1830: cuda_dev_const keeps a pool page only for a vector inside a
// live file mapping. A heap vector is copied for its forward, so a
// buffer freed and reused at the same address and size (here: its bytes
// rewritten in place) gives the new bytes, and no page is kept. A
// pointer handed out stays valid when a later call grows the scratch,
// and the scratch does not grow over repeated forwards.
TEST_CASE("cuda_dev_const copies heap vectors and pools mapped ones",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();
    const auto read = [](const float* d, std::size_t n) {
        std::vector<float> h(n);
        REQUIRE(cuda_dev_download(h.data(), d, n));
        return h;
    };
    SECTION("a heap vector rewritten in place reads its new bytes") {
        std::vector<float> v(1024, 1.5f);
        const float* d1 = cuda_dev_const(v.data(), v.size());
        REQUIRE(d1 != nullptr);
        CHECK(read(d1, v.size()) == v);
        REQUIRE(cuda_dev_finish());
        std::fill(v.begin(), v.end(), -2.25f);  // the "reused" buffer
        const float* d2 = cuda_dev_const(v.data(), v.size());
        REQUIRE(d2 != nullptr);
        CHECK(read(d2, v.size()) == v);
        REQUIRE(cuda_dev_finish());
        CHECK(cuda_pool_resident().first == 0);  // no page for it
    }
    SECTION("a grow keeps the blocks handed out before it") {
        std::vector<float> small(256), big(std::size_t{3} << 20);
        for (std::size_t i = 0; i < small.size(); ++i) {
            small[i] = static_cast<float>(i);
        }
        std::fill(big.begin(), big.end(), 4.0f);
        const float* ds = cuda_dev_const(small.data(), small.size());
        REQUIRE(ds != nullptr);
        // 12 MB: past the first 1 MB chunk, so a second chunk.
        const float* db = cuda_dev_const(big.data(), big.size());
        REQUIRE(db != nullptr);
        CHECK(read(ds, small.size()) == small);
        CHECK(read(db, 4) == std::vector<float>(4, 4.0f));
        REQUIRE(cuda_dev_finish());
        // The next forwards take one chunk of the total, and keep it.
        const std::size_t after = cuda_dev_const_arena_bytes();
        for (int f = 0; f < 10; ++f) {
            REQUIRE(cuda_dev_const(small.data(), small.size()) != nullptr);
            REQUIRE(cuda_dev_const(big.data(), big.size()) != nullptr);
            REQUIRE(cuda_dev_finish());
        }
        CHECK(cuda_dev_const_arena_bytes() <= std::max<std::size_t>(
                                                  after, 13u << 20));
    }
    SECTION("a thread that ends gives its scratch back") {
        auto& gm = locus::backend::gpu_metrics(locus::backend::GpuApi::kCuda);
        const std::int64_t before =
            gm.held(locus::backend::MemKind::kScratch);
        // Catch2 asserts are not thread-safe: the thread records, the
        // test checks after the join.
        bool got = false, finished = false;
        std::size_t held = 0;
        std::thread t([&] {
            std::vector<float> v(4096, 3.0f);
            got = cuda_dev_const(v.data(), v.size()) != nullptr;
            finished = cuda_dev_finish();
            held = cuda_dev_const_arena_bytes();
        });
        t.join();
        REQUIRE(got);
        REQUIRE(finished);
        CHECK(held > 0);
        CHECK(gm.held(locus::backend::MemKind::kScratch) == before);
    }
    SECTION("a vector in a mapped file is one pool page, kept") {
        std::vector<float> v(2048, 0.75f);
        const std::string path =
            (std::filesystem::temp_directory_path() / "locus_i1830.bin")
                .string();
        {
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()),
                    static_cast<std::streamsize>(v.size() * sizeof(float)));
        }
        {
            locus::sys::MappedFile mf(path);
            const auto* h = reinterpret_cast<const float*>(mf.bytes().data());
            const std::uint64_t up = cuda_pool_uploaded();
            for (int f = 0; f < 3; ++f) {
                const float* d = cuda_dev_const(h, v.size());
                REQUIRE(d != nullptr);
                CHECK(read(d, v.size()) == v);
                REQUIRE(cuda_dev_finish());
            }
            CHECK(cuda_pool_resident().first == 1);
            CHECK(cuda_pool_uploaded() - up == v.size() * sizeof(float));
        }  // unmapped: the hook frees its page
        CHECK(cuda_pool_resident().first == 0);
        std::filesystem::remove(path);
    }
    SECTION("a vector in a mapped file with no room for a page is copied") {
        // i#1903: the pool's acquire gives null (here a 1-byte budget;
        // also when another thread's first use put a page in while this
        // one waited); the forward copies the vector for itself instead
        // of failing, which sent the whole token to the host.
        std::vector<float> v(2048, -0.5f);
        const std::string path =
            (std::filesystem::temp_directory_path() / "locus_i1903.bin")
                .string();
        {
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()),
                    static_cast<std::streamsize>(v.size() * sizeof(float)));
        }
        struct Budget {
            Budget() { cuda_pool_set_budget(1); }
            ~Budget() { cuda_pool_set_budget(0); }
        } budget;
        {
            locus::sys::MappedFile mf(path);
            const auto* h = reinterpret_cast<const float*>(mf.bytes().data());
            const float* d = cuda_dev_const(h, v.size());
            REQUIRE(d != nullptr);
            CHECK(read(d, v.size()) == v);
            REQUIRE(cuda_dev_finish());
            CHECK(cuda_pool_resident().first == 0);
        }
        std::filesystem::remove(path);
    }
}

// i#1837: a heap weight nobody registered gets no page, as its buffer
// may be freed and its address reused: each call copies it (the same
// kernel, so the same bits) and cuda_pool_unpooled counts the refusals.
// Registered (a PoolClaim), it is pooled, and the claim's end frees the
// page.
TEST_CASE("cuda pool copies an unregistered heap weight for each call",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 256, cols = 2048;
    const auto w = random_q8(rows, cols, 18371);
    const std::vector<float> x(cols, 0.5f);
    const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    PoolCase pc;
    float* dx = pc.make(cols);
    float* dy = pc.make(rows);
    REQUIRE(dx != nullptr);
    REQUIRE(dy != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    // The host path (a per-call upload): right, and no page.
    std::vector<float> want(rows), got(rows);
    if (cuda_q8_int8_on()) {
        matvec_q8k(m, x, want);
    } else {
        matvec(m, x, want);
    }
    const std::uint64_t before = cuda_pool_unpooled();
    matvec_cuda(m, x, got);
    for (std::uint32_t r = 0; r < rows; ++r) {
        REQUIRE(got[r] == Catch::Approx(want[r]).margin(1e-3));
    }
    CHECK(cuda_pool_resident().first == 0);
    CHECK(cuda_pool_unpooled() > before);
    // The device path (the demand buffer): no page, one refusal.
    const std::uint64_t mid = cuda_pool_unpooled();
    const auto copied = dev_matvec_once(m, dx, dy);
    REQUIRE(copied.size() == rows);
    CHECK(cuda_pool_resident().first == 0);
    CHECK(cuda_pool_unpooled() == mid + 1);
    {
        const PoolClaim claim(w.data(), w.size());
        REQUIRE(claim.active());
        const auto pooled = dev_matvec_once(m, dx, dy);
        CHECK(pooled == copied);
        CHECK(cuda_pool_resident() ==
              std::pair<std::size_t, std::size_t>{1, w.size()});
        CHECK(cuda_pool_unpooled() == mid + 1);
    }
    // The claim ended: its page is gone.
    CHECK(cuda_pool_resident() == std::pair<std::size_t, std::size_t>{0, 0});
}

// i#1837: a weight in a mapped file needs no registration: it is pooled
// as before, and its unmap frees the page.
TEST_CASE("cuda pool keeps a page of a weight in a mapped file",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::uint32_t rows = 128, cols = 1024;
    const auto bytes = random_q8(rows, cols, 18372);
    const std::string path =
        (std::filesystem::temp_directory_path() / "locus_i1837_pool.bin")
            .string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    const std::vector<float> x(cols, 0.25f);
    PoolCase pc;
    float* dx = pc.make(cols);
    float* dy = pc.make(rows);
    REQUIRE(dx != nullptr);
    REQUIRE(dy != nullptr);
    REQUIRE(cuda_dev_upload(dx, x.data(), x.size()));
    cuda_pool_reset();
    const std::uint64_t before = cuda_pool_unpooled();
    {
        locus::sys::MappedFile mf(path);
        const Mat m{locus::gguf::TensorType::kQ8_0, mf.bytes().data(), rows,
                    cols};
        const PoolClaim claim(mf.bytes().data(), mf.bytes().size());
        CHECK_FALSE(claim.active());  // a mapping needs none
        REQUIRE(dev_matvec_once(m, dx, dy).size() == rows);
        CHECK(cuda_pool_resident() ==
              std::pair<std::size_t, std::size_t>{1, bytes.size()});
    }  // unmapped here: the hook frees the page
    CHECK(cuda_pool_resident() == std::pair<std::size_t, std::size_t>{0, 0});
    CHECK(cuda_pool_unpooled() == before);
    std::filesystem::remove(path);
}

// i#1407: a model a little over the 80% budget, on a card that holds it
// and the scratch floor, gets a budget that covers it; one the card
// cannot hold keeps the 80% budget. A fit too tight for the prefill GEMM
// turns it off. i#1436: a smaller second model's forwards move nothing,
// and the GEMM comes back once the tight model goes.
TEST_CASE("cuda pool budget rises to the expected weights that fit",
          "[backend][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    struct Restore {
        ~Restore() {
            cuda_pool_set_budget(0);
            cuda_pool_reset();
        }
    } restore;
    cuda_pool_reset();
    cuda_pool_set_budget(0);  // about 80% of the free VRAM
    const std::size_t b80 = cuda_pool_budget();
    const std::size_t floor = std::size_t{128} << 20;
    const std::size_t more = b80 + b80 / 20;  // 5% over the budget
    // The card holds `more` and the floor when a quarter of the budget
    // (its 20% of free, about) is at least the 5% plus the floor.
    if (b80 / 4 < b80 / 20 + floor) {
        SKIP("too little free VRAM for the case");
    }
    int a = 0, b = 0;  // two models' claims
    cuda_pool_expect(&a, b80 / 2);  // under the budget: no change
    REQUIRE(cuda_pool_budget() == b80);
    cuda_pool_expect(&a, more);  // over it, and the card holds it
    REQUIRE(cuda_pool_budget() == more);
    cuda_pool_set_budget(0);
    const std::size_t b80b = cuda_pool_budget();
    cuda_pool_expect(&a, b80b * 4);  // far more than the card: unchanged
    REQUIRE(cuda_pool_budget() == b80b);
    REQUIRE_FALSE(cuda_gemm_tight());
    // Free VRAM is about b80b * 5 / 4 (the budget is 80% of it): weights
    // that leave the floor and 64 MB beside them fit too tightly for the
    // GEMM, which wants the floor and 128 MB.
    const std::size_t tight = b80b / 4 * 5 - floor - (std::size_t{64} << 20);
    if (tight > b80b) {
        cuda_pool_expect(&a, tight);
        CHECK(cuda_pool_budget() == tight);
        CHECK(cuda_gemm_tight());
        // A smaller model's forwards between the tight one's.
        const std::uint64_t changes = cuda_gemm_changes();
        cuda_pool_expect(&b, b80b / 2);
        cuda_pool_expect(&a, tight);
        cuda_pool_expect(&b, b80b / 2);
        CHECK(cuda_gemm_tight());
        CHECK(cuda_gemm_changes() == changes);
        CHECK(cuda_pool_budget() == tight);
        cuda_pool_forget(&a);  // the tight model goes: the GEMM is back
        CHECK_FALSE(cuda_gemm_tight());
        cuda_pool_forget(&b);
    }
}

// i#1290: a model read in the same order every step, one page larger
// than the pool. LRU would evict the next page needed and miss on every
// page; the pool keeps its resident set and streams the one that does
// not fit, so after the first pass it uploads nothing into its pages.
TEST_CASE("cuda pool one page short of a cyclic pass keeps its pages",
          "[backend]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();
    // Puts back the free-VRAM budget however the case ends, so a failure
    // here does not leave a small budget for the CUDA cases after it.
    struct Restore {
        ~Restore() {
            cuda_pool_set_budget(0);
            cuda_pool_reset();
        }
    } restore;
    std::mt19937 rng(29);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::uint32_t rows = 256, cols = 2048, n_w = 8;
    const std::size_t bytes = std::size_t{rows} * (cols / 32) * 34;
    std::vector<std::vector<std::byte>> ws(n_w, std::vector<std::byte>(bytes));
    for (auto& w : ws) {
        for (std::size_t bl = 0; bl < bytes / 34; ++bl) {
            std::byte* blk = w.data() + bl * 34;
            const std::uint16_t d = f32_to_f16(0.02f);
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<std::byte>(
                    static_cast<std::int8_t>(qd(rng)));
            }
        }
    }
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    std::vector<PoolClaim> claims;  // heap weights: i#1837
    for (const auto& w : ws) {
        claims.emplace_back(w.data(), w.size());
    }
    cuda_pool_set_budget(bytes * (n_w - 1) + bytes / 2);
    std::vector<float> a(rows), b(rows);
    std::uint64_t after_first = 0;
    for (int pass = 0; pass < 4; ++pass) {
        for (std::uint32_t k = 0; k < n_w; ++k) {
            Mat m{locus::gguf::TensorType::kQ8_0, ws[k].data(), rows, cols};
            if (cuda_q8_int8_on()) {
                matvec_q8k(m, x, a);
            } else {
                matvec(m, x, a);
            }
            matvec_cuda(m, x, b);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(b[r] == Catch::Approx(a[r]).margin(1e-3));
            }
        }
        if (pass == 0) {
            after_first = cuda_pool_uploaded();
        }
    }
    CAPTURE(after_first, cuda_pool_uploaded());
    CHECK(cuda_pool_uploaded() == after_first);
    CHECK(cuda_pool_resident().first == n_w - 1);
}
