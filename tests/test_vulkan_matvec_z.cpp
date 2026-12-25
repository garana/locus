// i#1770: a matvec whose row groups pass the device's x group limit
// runs as z slices (VulkanContext::matvec_grid). With the x limit
// lowered to 7 and the slice size to 4, a 577-row head needs 145, 73 or
// 10 groups (4, 8 or 64 rows a group), so every matvec shader takes
// the z path, and its result must match the CPU's.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"

using locus::backend::vk::Kernel;
using locus::backend::vk::VulkanContext;
using T = locus::gguf::TensorType;

namespace {

/**
 * Random weights of type `t` for rows x cols: random quant bytes, with
 * each block's f16 scales pinned to a small finite value, so every
 * dequantized weight is finite and the dot products stay near 1.
 */
std::vector<std::byte> random_weights(T t, std::uint32_t rows,
                                      std::uint32_t cols, std::mt19937& rng) {
    std::uniform_real_distribution<float> fd(-0.1f, 0.1f);
    const std::size_t n = std::size_t{rows} * cols;
    if (t == T::kF32 || t == T::kF16 || t == T::kBF16) {
        const std::size_t es = t == T::kF32 ? 4 : 2;
        std::vector<std::byte> w(n * es);
        for (std::size_t i = 0; i < n; ++i) {
            const float v = fd(rng);
            if (t == T::kF32) {
                std::memcpy(&w[i * 4], &v, 4);
            } else {
                const std::uint16_t h =
                    t == T::kF16 ? locus::backend::f32_to_f16(v)
                                 : static_cast<std::uint16_t>(
                                       std::bit_cast<std::uint32_t>(v) >> 16);
                std::memcpy(&w[i * 2], &h, 2);
            }
        }
        return w;
    }
    const locus::backend::Mat probe{t, nullptr, rows, cols};
    std::vector<std::byte> w(std::size_t{rows} *
                             locus::backend::mat_row_bytes(probe));
    std::uniform_int_distribution<int> bd(0, 255);
    for (auto& b : w) {
        b = static_cast<std::byte>(bd(rng));
    }
    // Block bytes, the offset of the f16 d, and whether an f16 dmin
    // follows it.
    struct Layout {
        std::size_t block, d_off;
        bool dmin;
    };
    const Layout l = t == T::kQ8_0      ? Layout{34, 0, false}
                     : t == T::kQ4_0    ? Layout{18, 0, false}
                     : t == T::kQ5_0    ? Layout{22, 0, false}
                     : t == T::kQ2_K    ? Layout{84, 80, true}
                     : t == T::kQ4_K    ? Layout{144, 0, true}
                     : t == T::kQ5_K    ? Layout{176, 0, true}
                     : t == T::kQ6_K    ? Layout{210, 208, false}
                     : t == T::kIQ2_XXS ? Layout{66, 0, false}
                     : t == T::kIQ2_S   ? Layout{82, 0, false}
                     : t == T::kIQ3_XXS ? Layout{98, 0, false}
                                        : Layout{136, 0, false};  // IQ4_XS
    for (std::size_t at = l.d_off; at < w.size(); at += l.block) {
        const std::uint16_t d = locus::backend::f32_to_f16(0.002f);
        std::memcpy(&w[at], &d, 2);
        if (l.dmin) {
            const std::uint16_t m = locus::backend::f32_to_f16(0.001f);
            std::memcpy(&w[at + 2], &m, 2);
        }
    }
    return w;
}

const char* type_name(T t) {
    switch (t) {
        case T::kF32: return "F32";
        case T::kF16: return "F16";
        case T::kBF16: return "BF16";
        case T::kQ8_0: return "Q8_0";
        case T::kQ4_0: return "Q4_0";
        case T::kQ5_0: return "Q5_0";
        case T::kQ2_K: return "Q2_K";
        case T::kQ4_K: return "Q4_K";
        case T::kQ5_K: return "Q5_K";
        case T::kQ6_K: return "Q6_K";
        case T::kIQ2_XXS: return "IQ2_XXS";
        case T::kIQ2_S: return "IQ2_S";
        case T::kIQ3_XXS: return "IQ3_XXS";
        case T::kIQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}

/** Drops the test's state and limits again, on any exit. */
struct RestoreState {
    ~RestoreState() {
        try {
            locus::backend::vulkan_rebuild_state_for_test(0);
        } catch (...) {
        }
    }
};

}  // namespace

TEST_CASE("vulkan matvec heads past the x group limit run as z slices",
          "[vulkan][matvec-z]") {
    if (!VulkanContext::available() ||
        !locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    // A fresh state whose matvec pipelines take 4 groups a z slice, and
    // an x limit of 7, so the 577-row heads below take z slices.
    locus::backend::vulkan_rebuild_state_for_test(4);
    RestoreState restore;
    locus::backend::vulkan_set_max_groups_for_test(7, 0, 0);
    {
        VulkanContext probe;  // built after the override: 4 too
        REQUIRE(probe.row_groups_z() == 4);
        probe.set_max_groups_for_test({7, 0, 0});
        const auto g = probe.matvec_grid(Kernel::kMatvecQ8_0, 577);
        CHECK(g[0] == 4);
        CHECK(g[1] == 37);  // 145 groups of 4 rows
        const auto g64 = probe.matvec_grid(Kernel::kMatvecQ4_0, 577);
        CHECK(g64[0] == 4);
        CHECK(g64[1] == 3);  // 10 groups of 64 rows
    }

    constexpr std::uint32_t rows = 577, cols = 256, n_tok = 3;
    std::mt19937 rng(1770);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(std::size_t{cols} * n_tok);
    for (auto& v : x) {
        v = xd(rng);
    }
    // The matvec shaders each type runs: matvec (F32, BF16), matvec_f16,
    // q8_0 (and q8_0_n batched), q4_0, q5_0, q2_k, q4_k / k_n, q5_k,
    // q6_k, iq2_xxs, iq2_s, iq3_xxs and iq4_xs; the 64-rows-a-group ones
    // (q4_0, q2_k, q5_k, iq3_xxs, iq4_xs) index rows by invocation.
    // The backend caches uploaded weights by host pointer: every weight
    // stays alive to the end, so no later one reuses a freed address.
    std::vector<std::vector<std::byte>> keep;
    for (const T t : {T::kF32, T::kF16, T::kBF16, T::kQ8_0, T::kQ4_0,
                      T::kQ5_0, T::kQ2_K, T::kQ4_K, T::kQ5_K, T::kQ6_K,
                      T::kIQ2_XXS, T::kIQ2_S, T::kIQ3_XXS, T::kIQ4_XS}) {
        INFO(type_name(t));
        const std::vector<std::byte>& w =
            keep.emplace_back(random_weights(t, rows, cols, rng));
        const locus::backend::Mat m{t, w.data(), rows, cols};
        std::vector<float> cpu(rows), gpu(rows, 0.0f);
        locus::backend::matvec(m, std::span(x).first(cols), cpu);
        locus::backend::matvec_vulkan(m, std::span(x).first(cols), gpu);
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("row " << r);
            REQUIRE(std::isfinite(cpu[r]));
            REQUIRE(gpu[r] == Catch::Approx(cpu[r]).margin(2e-3).epsilon(
                                  2e-3));
        }
        // A few tokens at once: the small-batch kernels (the y axis is
        // the token there, so z and y both vary).
        std::vector<float> cpu_b(std::size_t{rows} * n_tok),
            gpu_b(cpu_b.size(), 0.0f);
        for (std::uint32_t tk = 0; tk < n_tok; ++tk) {
            locus::backend::matvec(m, std::span(x).subspan(tk * cols, cols),
                                   std::span(cpu).first(rows));
            for (std::uint32_t r = 0; r < rows; ++r) {
                cpu_b[std::size_t{r} * n_tok + tk] = cpu[r];
            }
        }
        locus::backend::matvec_batch_vulkan(m, x, gpu_b, n_tok);
        for (std::size_t i = 0; i < cpu_b.size(); ++i) {
            INFO("batch element " << i);
            REQUIRE(gpu_b[i] == Catch::Approx(cpu_b[i]).margin(2e-3).epsilon(
                                    2e-3));
        }
    }
}
