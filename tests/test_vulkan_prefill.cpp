#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "iq_grids.h"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/backend/vulkan/q8_layout.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"

using locus::backend::vk::Kernel;
using locus::backend::vk::VulkanContext;

namespace {

std::uint32_t fbits(float v) { return std::bit_cast<std::uint32_t>(v); }

template <typename T>
VulkanContext::Buffer upload(VulkanContext& ctx, const std::vector<T>& v) {
    auto b = ctx.create_buffer(
        std::max<std::size_t>((v.size() * sizeof(T) + 3) & ~std::size_t{3},
                              4));
    ctx.write_buffer(b, std::as_bytes(std::span<const T>(v)));
    return b;
}

template <typename T>
std::vector<T> download(VulkanContext& ctx, VulkanContext::Buffer b,
                        std::size_t n) {
    std::vector<T> out(n);
    ctx.read_buffer(b, std::as_writable_bytes(std::span<T>(out)));
    return out;
}

/** GGUF Q8_0 rows in the split GPU layout the shaders read. */
std::vector<std::byte> gpu_q8(const std::vector<std::byte>& w,
                              std::uint32_t cols) {
    std::vector<std::byte> out(w.size());
    locus::backend::vk::q8_0_split_rows(w.data(), out.data(),
                                        w.size() / ((cols / 32) * 34), cols);
    return out;
}

/** Random Q8_0 bytes for rows x cols (34-byte blocks). */
std::vector<std::byte> random_q8(std::uint32_t rows, std::uint32_t cols,
                                 std::mt19937& rng) {
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.001f, 0.02f);
    std::vector<std::byte> w(static_cast<std::size_t>(rows) * (cols / 32) *
                             34);
    for (std::size_t b = 0; b < w.size(); b += 34) {
        const std::uint16_t h = locus::backend::f32_to_f16(sd(rng));
        std::memcpy(&w[b], &h, 2);
        for (int i = 0; i < 32; ++i) {
            w[b + 2 + i] =
                static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    return w;
}

/**
 * Random K-quant bytes for rows x cols: random quants and scales,
 * the f16 d (at d_off in each block, dmin after it for Q4_K) pinned
 * to a sane magnitude.
 */
std::vector<std::byte> random_kq(locus::gguf::TensorType type,
                                 std::uint32_t rows, std::uint32_t cols,
                                 std::mt19937& rng) {
    // K / IQ super-blocks of 256 (Q6_K's d last, Q3_K's at 108), or
    // Q5_0 / Q4_0 blocks of 32 (d first); Q4_K and Q5_K's dmin after d.
    using T = locus::gguf::TensorType;
    const bool q4 = type == T::kQ4_K || type == T::kQ5_K;
    const bool q5 = type == T::kQ5_0 || type == T::kQ4_0;
    const std::size_t block = type == T::kQ5_0    ? 22
                              : type == T::kQ4_0  ? 18
                              : type == T::kQ4_K  ? 144
                              : type == T::kQ5_K  ? 176
                              : type == T::kQ3_K  ? 110
                              : type == T::kIQ2_S ? 82
                              : type == T::kIQ2_XXS ? 66
                                                    : 210;
    const std::size_t d_off = type == T::kQ6_K   ? 208
                              : type == T::kQ3_K ? 108
                                                 : 0;
    const std::uint32_t per = q5 ? 32 : 256;
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<std::byte> w(std::size_t{rows} * (cols / per) * block);
    for (auto& b : w) {
        b = static_cast<std::byte>(bd(rng));
    }
    for (std::size_t at = d_off; at < w.size(); at += block) {
        const std::uint16_t d = locus::backend::f32_to_f16(0.01f);
        std::memcpy(&w[at], &d, 2);
        if (q4) {
            const std::uint16_t dmin = locus::backend::f32_to_f16(0.005f);
            std::memcpy(&w[at + 2], &dmin, 2);
        }
    }
    return w;
}

/**
 * The grid table an IQ matmul binds (matvec_vulkan's grid_for layout:
 * the grid, then ksigns_iq2xs), or one zero word for other types.
 */
std::vector<std::uint32_t> grid_table(locus::gguf::TensorType type) {
    std::vector<std::byte> b;
    auto put = [&](const void* p, std::size_t n) {
        const auto* c = static_cast<const std::byte*>(p);
        b.insert(b.end(), c, c + n);
    };
    if (type == locus::gguf::TensorType::kIQ2_S) {
        put(iq2s_grid, sizeof(iq2s_grid));
    } else if (type == locus::gguf::TensorType::kIQ2_XXS) {
        put(iq2xxs_grid, sizeof(iq2xxs_grid));
    } else {
        return {0u};
    }
    put(ksigns_iq2xs, sizeof(ksigns_iq2xs));
    std::vector<std::uint32_t> w((b.size() + 3) / 4);
    std::memcpy(w.data(), b.data(), b.size());
    return w;
}

std::vector<float> random_f32(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = d(rng);
    }
    return v;
}

/** dot(row r of w, x[0 .. cols)) on the CPU. */
float cpu_dot(const locus::backend::Mat& w, std::uint32_t r,
              const float* x) {
    std::vector<float> row(w.cols);
    locus::backend::dequant_row(w, r, row);
    double acc = 0.0;
    for (std::uint32_t c = 0; c < w.cols; ++c) {
        acc += static_cast<double>(row[c]) * x[c];
    }
    return static_cast<float>(acc);
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::size_t argmax(const std::vector<float>& v) {
    return static_cast<std::size_t>(
        std::max_element(v.begin(), v.end()) - v.begin());
}

/**
 * n token ids in [lo, hi], drawn from mt19937(seed) alone. The standard
 * fixes mt19937's output but not std::uniform_int_distribution's, so
 * libc++ and libstdc++ would draw different prompts from one seed;
 * this way every host tests the same tokens.
 * @param n the prompt length.
 * @param seed the mt19937 seed.
 * @param lo the smallest id.
 * @param hi the largest id.
 * @returns the prompt.
 */
std::vector<locus::tok::TokenId> random_prompt(std::size_t n,
                                               std::uint32_t seed,
                                               std::uint32_t lo,
                                               std::uint32_t hi) {
    std::mt19937 rng(seed);
    std::vector<locus::tok::TokenId> p(n);
    for (auto& t : p) {
        t = static_cast<locus::tok::TokenId>(
            lo + static_cast<std::uint32_t>(rng()) % (hi - lo + 1));
    }
    return p;
}

/**
 * Keeps the GPU busy for about ms milliseconds (an f32 matvec over a
 * 64 MB matrix, repeated) before a bench times anything: a GPU idle
 * before the bench runs its first case still clocking up, which made
 * that case read several times slower than it is (i#688: q4_k
 * 768 x 2048 17 us cold, 5 us warm on an M4 Max).
 */
void gpu_warm(VulkanContext& ctx, double ms = 500.0) {
    constexpr std::uint32_t rows = 8192, cols = 2048;
    std::mt19937 rng(1);
    const auto w = random_f32(std::size_t{rows} * cols, rng);
    const auto x = random_f32(cols, rng);
    auto wb = upload(ctx, w);
    auto xb = upload(ctx, x);
    auto ob = ctx.create_buffer(std::size_t{rows} * 4);
    const std::uint32_t push[] = {rows, cols, 0, 0, 0, 0, fbits(1.0f)};
    const VulkanContext::Buffer bufs[] = {wb, xb, ob};
    const std::uint32_t groups =
        VulkanContext::matvec_groups(Kernel::kMatvecF32, rows);
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() < ms) {
        ctx.begin_batch();
        for (int i = 0; i < 20; ++i) {
            ctx.dispatch(Kernel::kMatvecF32, bufs, push, groups);
        }
        ctx.end_batch();
    }
    for (auto b : {wb, xb, ob}) {
        ctx.destroy_buffer(b);
    }
}

}  // namespace

TEST_CASE("vulkan matmul matches the CPU reference", "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(41);

    // Ragged on purpose: rows and tokens are not tile multiples, the
    // F32 cols are not a K-step multiple, and 3 batches shift every
    // operand by its batch stride.
    struct Case {
        const char* name;
        locus::gguf::TensorType type;
        Kernel kernel;
        std::uint32_t cols;
        float margin;  // f16 staging rounds both operands
    };
    const Case cases[] = {
        {"q8_0", locus::gguf::TensorType::kQ8_0, Kernel::kMatmulQ8_0, 96,
         1e-4f},
        {"f32", locus::gguf::TensorType::kF32, Kernel::kMatmulF32, 80,
         1e-4f},
        {"q8_0 f16 staging", locus::gguf::TensorType::kQ8_0,
         Kernel::kMatmulQ8_0H, 96, 2e-2f},
        {"f32 f16 staging", locus::gguf::TensorType::kF32,
         Kernel::kMatmulF32H, 80, 2e-2f},
        {"q4_k", locus::gguf::TensorType::kQ4_K, Kernel::kMatmulQ4_K, 512,
         1e-3f},
        {"q6_k", locus::gguf::TensorType::kQ6_K, Kernel::kMatmulQ6_K, 512,
         1e-3f},
        // i#729: Kolibri-1's types (110-, 176-, 82- and 66-byte blocks,
        // off word alignment; the IQ ones bind a grid table).
        {"q3_k", locus::gguf::TensorType::kQ3_K, Kernel::kMatmulQ3_K, 512,
         1e-3f},
        {"q5_k", locus::gguf::TensorType::kQ5_K, Kernel::kMatmulQ5_K, 512,
         1e-3f},
        {"iq2_s", locus::gguf::TensorType::kIQ2_S, Kernel::kMatmulIQ2_S, 512,
         1e-3f},
        {"iq2_xxs", locus::gguf::TensorType::kIQ2_XXS,
         Kernel::kMatmulIQ2_XXS, 512, 1e-3f},
        // 22-byte blocks: rows and halves start off word alignment.
        {"q5_0", locus::gguf::TensorType::kQ5_0, Kernel::kMatmulQ5_0, 96,
         1e-3f},
        // 18-byte blocks: rows start off word alignment (i#1595).
        {"q4_0", locus::gguf::TensorType::kQ4_0, Kernel::kMatmulQ4_0, 96,
         1e-3f},
        // Odd cols: rows start on either half of a 32-bit word.
        {"f16", locus::gguf::TensorType::kF16, Kernel::kMatmulF16, 81,
         1e-4f},
        {"bf16", locus::gguf::TensorType::kBF16, Kernel::kMatmulBF16, 81,
         1e-4f},
    };
    const std::uint32_t rows = 100, n_tok = 70, n_batch = 3;
    const std::uint32_t x_stride = 300, out_stride = 333;
    const std::uint32_t x_bstride = 7, out_bstride = 101;
    const float scale = 0.75f;
    for (const Case& c : cases) {
        if (VulkanContext::kernel_needs_f16(c.kernel) && !ctx.has_f16()) {
            continue;  // f16 kernels exist only with shaderFloat16
        }
        DYNAMIC_SECTION(c.name) {
            const bool q8 = c.type == locus::gguf::TensorType::kQ8_0;
            const bool kq = c.type != locus::gguf::TensorType::kQ8_0 &&
                            c.type != locus::gguf::TensorType::kF32 &&
                            c.type != locus::gguf::TensorType::kF16 &&
                            c.type != locus::gguf::TensorType::kBF16;
            const bool half = c.type == locus::gguf::TensorType::kF16 ||
                              c.type == locus::gguf::TensorType::kBF16;
            std::vector<std::byte> w;
            if (half) {
                auto f = random_f32(std::size_t{rows} * c.cols * n_batch,
                                    rng);
                w.resize(f.size() * 2);
                for (std::size_t i = 0; i < f.size(); ++i) {
                    const std::uint16_t h =
                        c.type == locus::gguf::TensorType::kF16
                            ? locus::backend::f32_to_f16(f[i])
                            : static_cast<std::uint16_t>(
                                  std::bit_cast<std::uint32_t>(f[i]) >> 16);
                    std::memcpy(&w[i * 2], &h, 2);
                }
            } else if (q8) {
                w = random_q8(rows * n_batch, c.cols, rng);
            } else if (kq) {
                w = random_kq(c.type, rows * n_batch, c.cols, rng);
            } else {
                auto f = random_f32(std::size_t{rows} * c.cols * n_batch,
                                    rng);
                w.resize(f.size() * 4);
                std::memcpy(w.data(), f.data(), w.size());
            }
            // Q6_K's odd 210-byte super-blocks start off word
            // alignment, exercising the shader's funnel reads.
            const std::size_t mat_bytes = w.size() / n_batch;
            // Rows overlap when cols > x_stride (the K-quants); the
            // last one still ends inside x.
            const auto x = random_f32(
                std::size_t{n_tok} * x_stride + n_batch * x_bstride +
                    c.cols,
                rng);
            const auto init = random_f32(
                std::size_t{n_tok} * out_stride + n_batch * out_bstride,
                rng);

            auto wb = upload(ctx, q8 ? gpu_q8(w, c.cols) : w);
            auto xb = upload(ctx, x);
            const bool iq = c.type == locus::gguf::TensorType::kIQ2_S ||
                            c.type == locus::gguf::TensorType::kIQ2_XXS;
            const auto gridb = upload(ctx, grid_table(c.type));
            for (const bool acc : {false, true}) {
                auto ob = upload(ctx, init);
                const std::uint32_t tiles = (n_tok + 63) / 64;
                const std::uint32_t w_bstride = static_cast<std::uint32_t>(
                    q8 || kq ? mat_bytes
                             : mat_bytes / (half ? 2 : 4));
                ctx.begin_batch();
                const VulkanContext::Buffer bufs_all[] = {wb, xb, ob, gridb};
                const std::span<const VulkanContext::Buffer> bufs(
                    bufs_all, iq ? 4u : 3u);
                const std::uint32_t push[] = {
                    rows,  c.cols, n_tok, acc ? 1u : 0u, 0,
                    0,     x_stride, 0,   out_stride,    fbits(scale),
                    w_bstride, x_bstride, out_bstride, tiles, 1, 0,
                    1,     0,      0,     0,         1,           0,
                    0,     0};
                ctx.dispatch(c.kernel, bufs, push, (rows + 63) / 64,
                             tiles * n_batch);
                ctx.end_batch();
                const auto got = download<float>(ctx, ob, init.size());
                ctx.destroy_buffer(ob);
                for (std::uint32_t b = 0; b < n_batch; ++b) {
                    locus::backend::Mat m{c.type, w.data() + b * mat_bytes,
                                          rows, c.cols};
                    for (std::uint32_t t = 0; t < n_tok; ++t) {
                        const float* xt =
                            x.data() + b * x_bstride + t * x_stride;
                        for (std::uint32_t r = 0; r < rows; ++r) {
                            const std::size_t at =
                                b * out_bstride + t * out_stride + r;
                            const float want =
                                (acc ? init[at] : 0.0f) +
                                scale * cpu_dot(m, r, xt);
                            INFO("acc " << acc << " batch " << b
                                        << " token " << t << " row "
                                        << r);
                            REQUIRE(got[at] == Catch::Approx(want)
                                                   .margin(c.margin));
                        }
                    }
                }
                // Rows between token outputs are left untouched.
                REQUIRE(got[rows] == init[rows]);
            }
            ctx.destroy_buffer(wb);
            ctx.destroy_buffer(xb);
            ctx.destroy_buffer(gridb);
        }
    }
}

TEST_CASE("vulkan matmul prefetch and plain staging give the same bits",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    // LOCUS_VK_MATMUL_PREFETCH picks the quantized matmuls' staging when
    // a context is made; restore whatever the run had.
    const char* had = std::getenv("LOCUS_VK_MATMUL_PREFETCH");
    const std::string saved = had != nullptr ? had : "";
    struct Case {
        locus::gguf::TensorType type;
        Kernel kernel;
        std::uint32_t cols;
    };
    const Case cases[] = {
        {locus::gguf::TensorType::kQ8_0, Kernel::kMatmulQ8_0, 96},
        {locus::gguf::TensorType::kQ4_K, Kernel::kMatmulQ4_K, 512},
        {locus::gguf::TensorType::kQ6_K, Kernel::kMatmulQ6_K, 512},
        {locus::gguf::TensorType::kQ5_0, Kernel::kMatmulQ5_0, 96},
        {locus::gguf::TensorType::kQ4_0, Kernel::kMatmulQ4_0, 96},
    };
    // Ragged: rows and tokens are not tile multiples.
    const std::uint32_t rows = 100, n_tok = 70;
    for (const Case& c : cases) {
        std::mt19937 rng(61);
        const bool q8 = c.type == locus::gguf::TensorType::kQ8_0;
        const auto w = q8 ? random_q8(rows, c.cols, rng)
                          : random_kq(c.type, rows, c.cols, rng);
        const auto x = random_f32(std::size_t{n_tok} * c.cols, rng);
        std::vector<float> outs[2];
        for (const bool on : {false, true}) {
            ::setenv("LOCUS_VK_MATMUL_PREFETCH", on ? "1" : "0", 1);
            VulkanContext ctx;
            REQUIRE(ctx.matmul_prefetch() == on);
            auto wb = upload(ctx, q8 ? gpu_q8(w, c.cols) : w);
            auto xb = upload(ctx, x);
            auto ob = ctx.create_buffer(std::size_t{n_tok} * rows * 4);
            const std::uint32_t TR = VulkanContext::kMatmulTileRows;
            const std::uint32_t TT = VulkanContext::kMatmulTileToks;
            const std::uint32_t tiles = (n_tok + TT - 1) / TT;
            const std::uint32_t push[] = {
                rows, c.cols, n_tok, 0, 0, 0, c.cols, 0, rows, fbits(1.0f),
                0,    0,      0,     tiles, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0};
            const VulkanContext::Buffer bufs[] = {wb, xb, ob};
            ctx.begin_batch();
            ctx.dispatch(c.kernel, bufs, push, (rows + TR - 1) / TR, tiles);
            ctx.end_batch();
            outs[on ? 1 : 0] =
                download<float>(ctx, ob, std::size_t{n_tok} * rows);
            for (auto b : {wb, xb, ob}) {
                ctx.destroy_buffer(b);
            }
        }
        INFO("kernel " << static_cast<int>(c.kernel));
        REQUIRE(std::memcmp(outs[0].data(), outs[1].data(),
                            outs[0].size() * sizeof(float)) == 0);
    }
    if (had != nullptr) {
        ::setenv("LOCUS_VK_MATMUL_PREFETCH", saved.c_str(), 1);
    } else {
        ::unsetenv("LOCUS_VK_MATMUL_PREFETCH");
    }
}

// i#729: the expert-id matmuls over Kolibri-1's expert types, against
// the CPU: moe_group lists 70 tokens' top-3 of 8 experts, and every
// (token, slot) pair's output row is that expert's matvec.
TEST_CASE("vulkan expert-id matmuls over q3_k q5_k iq2_s and iq2_xxs",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    using T = locus::gguf::TensorType;
    struct Case {
        const char* name;
        T type;
        Kernel kernel;
    };
    const Case cases[] = {
        {"q3_k", T::kQ3_K, Kernel::kMatmulQ3_KId},
        {"q5_k", T::kQ5_K, Kernel::kMatmulQ5_KId},
        {"iq2_s", T::kIQ2_S, Kernel::kMatmulIQ2_SId},
        {"iq2_xxs", T::kIQ2_XXS, Kernel::kMatmulIQ2_XXSId},
    };
    const std::uint32_t n_tok = 70, k = 3, n_exp = 8, rows = 37, cols = 512;
    const std::uint32_t TT = VulkanContext::kMatmulTileToks;
    const std::uint32_t TR = VulkanContext::kMatmulTileRows;
    for (const Case& c : cases) {
        DYNAMIC_SECTION(c.name) {
            std::mt19937 rng(97);
            const auto w = random_kq(c.type, rows * n_exp, cols, rng);
            const std::size_t e_bytes = w.size() / n_exp;
            const auto x = random_f32(std::size_t{n_tok} * cols, rng);
            std::vector<std::uint32_t> route(std::size_t{n_tok} * 2 * k);
            for (std::uint32_t t = 0; t < n_tok; ++t) {
                std::vector<std::uint32_t> ids(n_exp);
                std::iota(ids.begin(), ids.end(), 0u);
                std::shuffle(ids.begin(), ids.end(), rng);
                for (std::uint32_t j = 0; j < k; ++j) {
                    route[t * 2 * k + j] = ids[j];
                    route[t * 2 * k + k + j] = fbits(1.0f);
                }
            }
            const std::uint32_t max_tiles = (n_tok * k + TT - 1) / TT + n_exp;
            const std::size_t lb = n_exp + std::size_t{n_exp} * n_tok;
            auto wb = upload(ctx, w);
            auto xb = upload(ctx, x);
            auto rb = upload(ctx, route);
            auto gridb = upload(ctx, grid_table(c.type));
            auto idb = ctx.create_buffer((lb + 1 + max_tiles) * 4);
            auto ob = ctx.create_buffer(std::size_t{n_tok} * k * rows * 4);
            const bool iq = c.type == T::kIQ2_S || c.type == T::kIQ2_XXS;
            ctx.begin_batch();
            {
                const VulkanContext::Buffer bufs[] = {rb, idb};
                const std::uint32_t push[] = {n_tok, k, n_exp, n_tok, TT};
                ctx.dispatch(Kernel::kMoeGroup, bufs, push, 1);
            }
            {
                const VulkanContext::Buffer bufs_all[] = {wb, xb, ob, idb,
                                                          gridb};
                const std::span<const VulkanContext::Buffer> bufs(
                    bufs_all, iq ? 5u : 4u);
                const std::uint32_t push[] = {
                    rows, cols, n_tok, 0, 0, 0, cols, 0, rows, fbits(1.0f),
                    static_cast<std::uint32_t>(e_bytes), 0, 0, n_exp, k,
                    n_tok, 1, 0, 0, 0, 1, 0, 0, 0};
                ctx.dispatch(c.kernel, bufs, push, (rows + TR - 1) / TR,
                             max_tiles);
            }
            ctx.end_batch();
            const auto got =
                download<float>(ctx, ob, std::size_t{n_tok} * k * rows);
            for (std::uint32_t t = 0; t < n_tok; ++t) {
                for (std::uint32_t j = 0; j < k; ++j) {
                    const std::uint32_t e = route[t * 2 * k + j];
                    locus::backend::Mat m{c.type, w.data() + e * e_bytes,
                                          rows, cols};
                    const std::size_t p = std::size_t{t} * k + j;
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        INFO("token " << t << " slot " << j << " row " << r);
                        REQUIRE(got[p * rows + r] ==
                                Catch::Approx(cpu_dot(m, r, x.data() +
                                                                t * cols))
                                    .margin(1e-3));
                    }
                }
            }
            for (auto b : {wb, xb, rb, gridb, idb, ob}) {
                ctx.destroy_buffer(b);
            }
        }
    }
}

TEST_CASE("vulkan prefill MoE: route / group / expert matmul / combine",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(43);

    // 150 tokens, top-3 of 8 experts; a gate-like projection (E -> ff,
    // X row = token) then a down-like one (ff -> E, X row = pair),
    // combined with the route weights into a residual. Every token's
    // first slot is expert 0, so its 150 pairs span 3 token tiles of
    // the work list and the others get partial tiles.
    const std::uint32_t n_tok = 150, k = 3, n_exp = 8;
    const std::uint32_t E = 64, ff = 96;
    const auto wg = random_q8(ff * n_exp, E, rng);
    const auto wd = random_q8(E * n_exp, ff, rng);
    const std::size_t g_bytes = std::size_t{ff} * (E / 32) * 34;
    const std::size_t d_bytes = std::size_t{E} * (ff / 32) * 34;
    const auto x = random_f32(std::size_t{n_tok} * E, rng);
    const auto resid = random_f32(std::size_t{n_tok} * E, rng);

    // Per token: k distinct ids, then k weights (moe_route's layout).
    std::vector<std::uint32_t> route(std::size_t{n_tok} * 2 * k);
    std::vector<float> wts(std::size_t{n_tok} * k);
    for (std::uint32_t t = 0; t < n_tok; ++t) {
        std::vector<std::uint32_t> ids(n_exp);
        for (std::uint32_t e = 0; e < n_exp; ++e) {
            ids[e] = e;
        }
        std::shuffle(ids.begin() + 1, ids.end(), rng);
        for (std::uint32_t j = 0; j < k; ++j) {
            const float wj =
                std::uniform_real_distribution<float>(0.1f, 1.0f)(rng);
            route[t * 2 * k + j] = ids[j];
            route[t * 2 * k + k + j] = fbits(wj);
            wts[t * k + j] = wj;
        }
    }

    auto wgb = upload(ctx, gpu_q8(wg, E));
    auto wdb = upload(ctx, gpu_q8(wd, ff));
    auto xb = upload(ctx, x);
    auto rb = upload(ctx, route);
    // Counts, per-expert lists, then the tile list (count + entries).
    const std::uint32_t TT = VulkanContext::kMatmulTileToks;
    const std::uint32_t TR = VulkanContext::kMatmulTileRows;
    const std::uint32_t max_tiles = (n_tok * k + TT - 1) / TT + n_exp;
    const std::size_t lb = n_exp + std::size_t{n_exp} * n_tok;
    auto idb = ctx.create_buffer((lb + 1 + max_tiles) * 4);
    auto gb = ctx.create_buffer(std::size_t{n_tok} * k * ff * 4);
    auto db = ctx.create_buffer(std::size_t{n_tok} * k * E * 4);
    auto residb = upload(ctx, resid);

    ctx.begin_batch();
    {
        const VulkanContext::Buffer bufs[] = {rb, idb};
        const std::uint32_t push[] = {n_tok, k, n_exp, n_tok, TT};
        ctx.dispatch(Kernel::kMoeGroup, bufs, push, 1);
    }
    {
        const VulkanContext::Buffer bufs[] = {wgb, xb, gb, idb};
        const std::uint32_t push[] = {
            ff, E, n_tok, 0, 0, 0, E, 0, ff, fbits(1.0f),
            static_cast<std::uint32_t>(g_bytes), 0, 0, n_exp, k, n_tok,
            1, 0, 0, 0, 1, 0, 0, 0};
        ctx.dispatch(Kernel::kMatmulQ8_0Id, bufs, push, (ff + TR - 1) / TR,
                     max_tiles);
    }
    {
        const VulkanContext::Buffer bufs[] = {wdb, gb, db, idb};
        const std::uint32_t push[] = {
            E, ff, n_tok, 0, 0, 0, ff, 0, E, fbits(1.0f),
            static_cast<std::uint32_t>(d_bytes), 0, 0, n_exp, 1, n_tok,
            1, 0, 0, 0, 1, 0, 0, 0};
        ctx.dispatch(Kernel::kMatmulQ8_0Id, bufs, push, (E + TR - 1) / TR,
                     max_tiles);
    }
    {
        const VulkanContext::Buffer bufs[] = {db, rb, residb};
        const std::uint32_t push[] = {E, k};
        ctx.dispatch(Kernel::kMoeCombine, bufs, push, (E + 255) / 256,
                     n_tok);
    }
    ctx.end_batch();

    const auto ids = download<std::uint32_t>(ctx, idb, lb + 1 + max_tiles);
    std::uint32_t total = 0, want_tiles = 0;
    for (std::uint32_t e = 0; e < n_exp; ++e) {
        total += ids[e];
        want_tiles += (ids[e] + TT - 1) / TT;
    }
    REQUIRE(total == n_tok * k);
    REQUIRE(ids[0] == n_tok);
    // The tile list: each expert's tiles 0 .. ceil(count / TT) - 1,
    // once each, in expert order.
    REQUIRE(ids[lb] == want_tiles);
    std::size_t at = lb + 1;
    for (std::uint32_t e = 0; e < n_exp; ++e) {
        for (std::uint32_t i = 0; i < (ids[e] + TT - 1) / TT; ++i) {
            REQUIRE(ids[at++] == ((e << 16) | i));
        }
    }

    const auto g = download<float>(ctx, gb, std::size_t{n_tok} * k * ff);
    const auto got = download<float>(ctx, residb, resid.size());
    for (std::uint32_t t = 0; t < n_tok; ++t) {
        std::vector<double> want(resid.begin() + t * E,
                                 resid.begin() + (t + 1) * E);
        for (std::uint32_t j = 0; j < k; ++j) {
            const std::uint32_t e = route[t * 2 * k + j];
            locus::backend::Mat mg{locus::gguf::TensorType::kQ8_0,
                                   wg.data() + e * g_bytes, ff, E};
            locus::backend::Mat md{locus::gguf::TensorType::kQ8_0,
                                   wd.data() + e * d_bytes, E, ff};
            const std::size_t p = std::size_t{t} * k + j;
            std::vector<float> gp(ff);
            for (std::uint32_t r = 0; r < ff; ++r) {
                gp[r] = cpu_dot(mg, r, x.data() + t * E);
                INFO("token " << t << " slot " << j << " row " << r);
                REQUIRE(g[p * ff + r] == Catch::Approx(gp[r]).margin(1e-4));
            }
            // The down projection reads the GPU's gate rows, so the
            // check isolates the down matmul and the combine.
            for (std::uint32_t r = 0; r < E; ++r) {
                want[r] += wts[p] * cpu_dot(md, r, g.data() + p * ff);
            }
        }
        for (std::uint32_t r = 0; r < E; ++r) {
            REQUIRE(got[t * E + r] == Catch::Approx(want[r]).margin(1e-4));
        }
    }
    for (auto b : {wgb, wdb, xb, rb, idb, gb, db, residb}) {
        ctx.destroy_buffer(b);
    }
}

namespace {

std::string test_model(const char* name) {
    return std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
}

/**
 * Prefills `prompt` on the Vulkan backend either in chunks of
 * `chunk` tokens through forward_batch, or one forward() per token
 * (chunk 0), then greedily decodes `n_gen` tokens, with a `kv_type`
 * cache. Returns the last prompt position's logits followed by the
 * generated ids.
 */
std::pair<std::vector<float>, std::vector<locus::tok::TokenId>> prefill_run(
    const locus::model::TransformerModel& model,
    const std::vector<locus::tok::TokenId>& prompt, std::uint32_t chunk,
    std::uint32_t n_gen,
    locus::kv::KvType kv_type = locus::kv::KvType::kF32) {
    auto cache = model.make_cache(0, kv_type);
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    std::size_t at = 0;
    while (at < prompt.size()) {
        const std::size_t nb =
            chunk == 0 ? 1 : std::min<std::size_t>(chunk, prompt.size() - at);
        REQUIRE(cache.ensure_capacity(seq, static_cast<std::uint32_t>(nb)));
        if (chunk == 0) {
            model.forward(prompt[at], cache, seq, ws, logits);
        } else {
            model.forward_batch({prompt.data() + at, nb}, cache, seq, ws,
                                logits);
        }
        at += nb;
    }
    const std::vector<float> last = logits;
    std::vector<locus::tok::TokenId> gen;
    for (std::uint32_t i = 0; i < n_gen; ++i) {
        const auto next = static_cast<locus::tok::TokenId>(argmax(logits));
        gen.push_back(next);
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    cache.release(seq);
    return {last, gen};
}

}  // namespace

TEST_CASE("vulkan batched prefill tracks per-token prefill",
          "[e2e][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    // llama-1b exercises the dense GPU path; DeepSeek-Coder-V2-Lite
    // Q8_0 (optional, 16GB) the MLA + GPU-routed MoE path;
    // Qwen1.5-MoE Q4_K_M (optional, 9GB) q / k / v biases, the gated
    // shared expert and the Q4_K expert matmuls.
    const char* const models[] = {"llama-3.2-1b-q8_0.gguf",
                                  "deepseek-coder-v2-lite-q8_0.gguf",
                                  "Qwen1.5-MoE-A2.7B.Q4_K_M.gguf"};
    std::size_t ran = 0;
    for (const char* name : models) {
        const std::string path = test_model(name);
        if (!std::filesystem::exists(path)) {
            continue;
        }
        DYNAMIC_SECTION(name) {
            ++ran;
            auto g = locus::gguf::GgufFile::open(path);
            auto model = locus::model::TransformerModel::load(g);
            model.use_backend(*locus::backend::find_backend("vulkan"));
            REQUIRE(model.supports_batch_prefill());
            // MoE models prefill in bigger chunks (fuller expert tiles).
            REQUIRE(model.prefill_chunk() ==
                    (model.hparams().n_expert > 0 ? 2048u : 512u));

            // 150 pseudo-random ids: three chunks of 64 (the last
            // one ragged), so later chunks attend over earlier ones.
            const auto prompt = random_prompt(
                150, 47, 100, model.hparams().n_vocab - 100);
            {
                // A short prompt on freshly reset GPU state: one
                // tiny chunk splits its matmuls' K (partials in a
                // scratch buffer that grows mid-batch -- the old
                // buffer must outlive the dispatches recorded on it).
                locus::backend::vulkan_reset_state();
                const std::vector<locus::tok::TokenId> short_p(
                    prompt.begin(), prompt.begin() + 8);
                const auto [one_l, one_gen] =
                    prefill_run(model, short_p, 0, 8);
                locus::backend::vulkan_reset_state();
                const auto [batch_l, batch_gen] =
                    prefill_run(model, short_p, 8, 8);
                REQUIRE(cosine(batch_l, one_l) > 0.9999);
                REQUIRE(batch_gen == one_gen);
            }
            const auto [want_logits, want_gen] =
                prefill_run(model, prompt, 0, 8);
            const auto [got_logits, got_gen] =
                prefill_run(model, prompt, 64, 8);
            REQUIRE(cosine(got_logits, want_logits) > 0.9999);
            REQUIRE(argmax(got_logits) == argmax(want_logits));
            REQUIRE(got_gen == want_gen);

            // Attention in query sub-blocks (i#313): a scratch cap of
            // 16 tokens' rows at 32 heads x 150 positions splits each
            // chunk's queries into several blocks.
            struct CapReset {
                ~CapReset() {
                    locus::backend::vulkan_set_attn_scratch_floats(0);
                }
            } cap_reset;
            locus::backend::vulkan_set_attn_scratch_floats(
                std::size_t{32} * 150 * 16);
            const auto [sub_logits, sub_gen] =
                prefill_run(model, prompt, 64, 8);
            locus::backend::vulkan_set_attn_scratch_floats(0);
            REQUIRE(cosine(sub_logits, want_logits) > 0.9999);
            REQUIRE(argmax(sub_logits) == argmax(want_logits));
            REQUIRE(sub_gen == want_gen);

            // all_logits (speculative verify): one row per position.
            // 20 rows take the matmul path, 5 the short-batch
            // matvecs (<= 8 rows; MoE pair matvecs).
            for (const std::uint32_t n : {20u, 5u}) {
                auto cache = model.make_cache();
                auto ws = model.make_workspace();
                locus::kv::PagedKvCache::Seq seq;
                const std::uint32_t V = model.hparams().n_vocab;
                std::vector<float> rows(std::size_t{n} * V);
                REQUIRE(cache.ensure_capacity(seq, n));
                model.forward_batch({prompt.data(), n}, cache, seq, ws, rows,
                                    true);
                REQUIRE(seq.n_tokens == n);
                auto ref_cache = model.make_cache();
                locus::kv::PagedKvCache::Seq ref_seq;
                std::vector<float> one(V);
                for (std::uint32_t t = 0; t < n; ++t) {
                    REQUIRE(ref_cache.ensure_capacity(ref_seq, 1));
                    model.forward(prompt[t], ref_cache, ref_seq, ws, one);
                    const std::vector<float> row(
                        rows.begin() + t * V, rows.begin() + (t + 1) * V);
                    INFO("batch " << n << " position " << t);
                    REQUIRE(cosine(row, one) > 0.9999);
                    REQUIRE(argmax(row) == argmax(one));
                }
                cache.release(seq);
                ref_cache.release(ref_seq);
            }
        }
    }
    if (ran == 0) {
        SKIP("no prefill test model present (llama-3.2-1b-q8_0.gguf)");
    }
}

namespace {

/** Sum of the Vulkan batched-prefill declines (batch_declined). */
std::uint64_t vulkan_per_token_declines() {
    std::uint64_t n = 0;
    locus::backend::for_each_fallback(
        [&](const locus::backend::Fallback& f) {
            if (f.from == "vulkan" && f.to == "per_token") {
                n += f.n.load();
            }
        });
    return n;
}

}  // namespace

// i#1827: a Q8 / Q4 KV cache takes the batched prefill (kv_store_q_b
// stores the chunk's rows, attn_paged_q attends per query token), and
// its logits track the per-token prefill on the same cache type.
// qwen2.5-0.5b's rows (kv_dim 128: 136 B in Q8, 72 B in Q4) are a
// multiple of 4 B, so the batched path runs (no decline counted);
// stories260K's (kv_dim 32: one 34 B Q8 block) are not, so it declines
// to the per-token path, which the case checks too.
TEST_CASE("vulkan batched prefill reads and writes a quantized KV cache",
          "[e2e][vulkan][kv]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    using locus::kv::KvType;
    const auto run = [](const locus::model::TransformerModel& model,
                        KvType kv, const std::vector<locus::tok::TokenId>& p,
                        bool batched) {
        // 8 blocks (128 tokens at 16 a block) hold the 40-token prompt;
        // the default (the model's whole context) would hold six large
        // pools in turn, too much for a 4 GB host.
        const std::size_t pools = locus::backend::vulkan_kv_pool_count();
        auto cache = model.make_cache(8, kv);
        // The pool is on the device (not refused to host memory, where
        // attention would run on the CPU and both paths would match).
        REQUIRE(locus::backend::vulkan_kv_pool_count() == pools + 1);
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        const std::uint32_t V = model.hparams().n_vocab;
        std::vector<float> logits(V);
        if (batched) {
            // Two chunks: the second attends over the first one's
            // blocks too.
            const std::uint32_t half =
                static_cast<std::uint32_t>(p.size() / 2);
            for (const auto& [at, len] :
                 {std::pair{0u, half},
                  std::pair{half,
                            static_cast<std::uint32_t>(p.size()) - half}}) {
                REQUIRE(cache.ensure_capacity(seq, len));
                model.forward_batch({p.data() + at, len}, cache, seq, ws,
                                    logits);
            }
        } else {
            for (const auto t : p) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(t, cache, seq, ws, logits);
            }
        }
        cache.release(seq);
        return logits;
    };
    // The checks depend on the model (its `fit` in the table below), not
    // on the score it gets. Give a new model kStrict until someone
    // measures it.
    // kStrict: the per-token run on the quantized cache stays close to
    // F32 (llama-3.2-1b: q8 0.9995 to 0.9999, q4 0.972 on the CPU to
    // 0.98 on Vulkan; stories260K: q8 0.99995, q4 0.998), and the
    // batched run lands no more than 0.01 below the per-token run.
    constexpr double kQ8TokFloor = 0.99;
    constexpr double kQ4TokFloor = 0.95;
    constexpr double kBatchSlack = 0.01;
    // kLossy: the Q8 / Q4 format itself loses much on qwen2.5 (over 14
    // random 40-token prompts the CPU forward gives q8 0.78 to 0.98,
    // q4 0.36 to 0.86 against F32). Its scores against F32 depend on
    // the prompt, so for q8 only check that batched tracks per-token.
    // Measured batched vs per-token, q8: 0.998 on llvmpipe with this
    // prompt; 0.995 (llvmpipe), 0.9999 (MoltenVK) and 0.996 (GT 1030)
    // with older prompts. So a score near 0.985 after a shader change
    // is a warning sign, though it passes.
    // q4 has no score floor on purpose; do not add one. Its per-token
    // score against F32 is about 0.5, so both q4 runs are far from the
    // truth, and how closely they agree depends on the prompt (0.84
    // with this prompt, 0.93 and 0.98 with older ones): a floor would
    // test the prompt. llama's q4 floor (0.95) and stories test the
    // same q4 shaders. The rerun and finite checks still apply.
    constexpr double kLossyQ8BatVsTok = 0.98;
    enum class KvFit { kStrict, kLossy };
    struct Case {
        const char* name;
        bool batched_path;
        KvFit fit;
    };
    std::size_t ran = 0;
    for (const auto& [name, batched_path, fit] :
         {Case{"llama-3.2-1b-q8_0.gguf", true, KvFit::kStrict},
          Case{"qwen2.5-0.5b-instruct-q8_0.gguf", true, KvFit::kLossy},
          Case{"stories260K.gguf", false, KvFit::kStrict}}) {
        const std::string path = test_model(name);
        if (!std::filesystem::exists(path)) {
            continue;
        }
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        model.use_backend(*locus::backend::find_backend("vulkan"));
        // A model the GPU forward declines on this device (llama's and
        // qwen's heads are past llvmpipe's 128 MiB binding limit) runs
        // per op in both paths, which match by construction: no check.
        if (!locus::backend::vulkan_forward_supported(model)) {
            WARN(name << ": the GPU forward declines it on this device");
            continue;
        }
        ++ran;
        // 40 tokens cross a 16-token block twice in each chunk.
        const auto prompt =
            random_prompt(40, 1827, 3, model.hparams().n_vocab - 3);
        // The F32 cache's logits: the quantized runs are judged by how
        // close each comes to them. Batched and per-token rows differ in
        // the last bits, and a Q4 / Q8 store can round such rows to
        // different codes, so the two quantized runs need not agree to
        // 0.999; a bug in the batched store or attention would put it
        // clearly further from F32 than the per-token run.
        const auto ref = run(model, KvType::kF32, prompt, false);
        // The F32 cache through the batched path: the rows it stores
        // (biases, rope) match the per-token ones, so the quantized
        // runs below start from the same K / V values.
        const auto ref_b = run(model, KvType::kF32, prompt, true);
        WARN(name << " f32: batched vs per-token " << cosine(ref_b, ref));
        CHECK(cosine(ref_b, ref) > 0.9999);
        for (const KvType kv : {KvType::kQ8, KvType::kQ4}) {
            const char* kname = kv == KvType::kQ8 ? " q8" : " q4";
            INFO(name << kname);
            const auto want = run(model, kv, prompt, false);
            const std::uint64_t before = vulkan_per_token_declines();
            const auto got = run(model, kv, prompt, true);
            const std::uint64_t declined =
                vulkan_per_token_declines() - before;
            if (batched_path) {
                CHECK(declined == 0);  // the batched path ran
            } else {
                CHECK(declined > 0);  // a 34 B row declines, as designed
            }
            // The batched path is deterministic (no race between its
            // workgroups): a second run gives the same logits.
            const auto again = run(model, kv, prompt, true);
            const double tok_ref = cosine(want, ref);
            const double bat_ref = cosine(got, ref);
            WARN(name << kname << ": per-token vs f32 " << tok_ref
                      << ", batched vs f32 " << bat_ref
                      << ", batched vs per-token " << cosine(got, want)
                      << ", batched rerun " << cosine(again, got));
            CHECK(again == got);
            CHECK(std::isfinite(tok_ref));
            CHECK(std::isfinite(bat_ref));
            if (fit == KvFit::kLossy) {
                if (kv == KvType::kQ8) {
                    CHECK(cosine(got, want) >= kLossyQ8BatVsTok);
                }
            } else {
                CHECK(tok_ref >=
                      (kv == KvType::kQ8 ? kQ8TokFloor : kQ4TokFloor));
                CHECK(bat_ref > tok_ref - kBatchSlack);
            }
        }
    }
    if (ran == 0) {
        SKIP("no quantized-KV prefill model present, or none the GPU "
             "forward takes on this device");
    }
}

TEST_CASE("vulkan prefill attention sub-blocks fit the scratch cap",
          "[vulkan]") {
    using locus::backend::vulkan_attn_block;
    const std::size_t cap = std::size_t{1} << 28;  // 1 GiB of floats
    // Up to the cap the whole chunk is one block.
    REQUIRE(vulkan_attn_block(2048, 32, 4096) == 2048);
    REQUIRE(vulkan_attn_block(5, 8, 100) == 5);
    struct Shape {
        std::uint32_t n, heads, n_pos;
    };
    // Qwen3-Coder at a 40k context; 64 heads past the uint32 wrap
    // (~32k); 128 heads at 128k; one row longer than the cap.
    for (const Shape c : {Shape{2048, 32, 40960}, Shape{2048, 64, 32768},
                          Shape{2048, 128, 131072},
                          Shape{1, 64, 1u << 23}}) {
        const std::uint32_t m = vulkan_attn_block(c.n, c.heads, c.n_pos);
        const std::size_t row = std::size_t{c.heads} * c.n_pos;
        INFO("n " << c.n << " heads " << c.heads << " n_pos " << c.n_pos);
        REQUIRE(m >= 1);
        REQUIRE(m <= c.n);
        if (row <= cap) {
            REQUIRE(m * row <= cap);
        }
        if (m < c.n && m > 1) {
            REQUIRE((m + 1) * row > cap);  // the largest block that fits
        }
    }
}

// i#1818: the score scratch also fits one storage binding of the
// device's maxStorageBufferRange (llvmpipe 128 MiB, under the 1 GiB
// cap): each sub-block's bound range (its floats plus the buffer
// slack) stays within the limit.
TEST_CASE("vulkan prefill attention sub-blocks fit the storage limit",
          "[vulkan]") {
    using locus::backend::vulkan_attn_block;
    using locus::backend::vk::VulkanContext;
    struct Shape {
        std::uint32_t n, heads, n_pos;
        std::uint64_t limit;
    };
    for (const Shape c :
         {Shape{2048, 32, 4096, std::uint64_t{128} << 20},
          Shape{512, 14, 32768, std::uint64_t{128} << 20},
          Shape{64, 8, 4096, std::uint64_t{1} << 20},
          Shape{1, 64, 1u << 20, std::uint64_t{128} << 20}}) {
        const std::uint32_t m =
            vulkan_attn_block(c.n, c.heads, c.n_pos, c.limit);
        const std::uint64_t row = std::uint64_t{c.heads} * c.n_pos * 4;
        INFO("n " << c.n << " heads " << c.heads << " n_pos " << c.n_pos
                  << " limit " << c.limit);
        REQUIRE(m >= 1);
        REQUIRE(m <= c.n);
        if (VulkanContext::bound_bytes(row) <= c.limit) {
            REQUIRE(VulkanContext::bound_bytes(m * row) <= c.limit);
        }
        if (m < c.n && m > 1) {
            // The largest block that fits.
            REQUIRE(VulkanContext::bound_bytes((m + 1) * row) > c.limit);
        }
        // Without a limit, the 1 GiB cap alone decides, as before.
        CHECK(vulkan_attn_block(c.n, c.heads, c.n_pos) >= m);
    }
}

TEST_CASE("vulkan f16 prefill staging tracks the f32 prefill",
          "[e2e][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    if (!VulkanContext().has_f16()) {
        SKIP("device has no shaderFloat16: --prefill-f16 is a no-op");
    }
    // Opt-in (--prefill-f16): batched prefill with f16-staged matmul
    // operands stays close to the exact f32 path (not bit-exact).
    struct Restore {
        ~Restore() { locus::backend::vulkan_set_prefill_f16(false); }
    } restore;
    const char* const models[] = {"llama-3.2-1b-q8_0.gguf",
                                  "deepseek-coder-v2-lite-q8_0.gguf"};
    std::size_t ran = 0;
    for (const char* name : models) {
        const std::string path = test_model(name);
        if (!std::filesystem::exists(path)) {
            continue;
        }
        DYNAMIC_SECTION(name) {
            auto g = locus::gguf::GgufFile::open(path);
            auto model = locus::model::TransformerModel::load(g);
            model.use_backend(*locus::backend::find_backend("vulkan"));
            // i#1855: on a device whose storage-buffer limit the model
            // passes (llama-3.2-1b's head and KV pool on llvmpipe's
            // 128 MiB), the GPU forward declines, neither run stages
            // f16, and the two logits match: nothing to check there.
            if (!locus::backend::vulkan_forward_supported(model)) {
                WARN(name << ": the GPU forward declines it on this "
                             "device; the f16 staging cannot run");
                continue;
            }
            const auto prompt = random_prompt(
                150, 67, 100, model.hparams().n_vocab - 100);
            locus::backend::vulkan_set_prefill_f16(false);
            const auto [f32_l, f32_gen] = prefill_run(model, prompt, 64, 0);
            locus::backend::vulkan_set_prefill_f16(true);
            const std::uint64_t before = vulkan_per_token_declines();
            const auto [f16_l, f16_gen] = prefill_run(model, prompt, 64, 0);
            locus::backend::vulkan_set_prefill_f16(false);
            if (vulkan_per_token_declines() != before) {
                // The batched prefill declined (a KV pool refused to
                // host memory, for one): no staging ran. Next model.
                WARN(name << ": the batched prefill declined on this "
                             "device; the f16 staging did not run");
                continue;
            }
            ++ran;
            REQUIRE(cosine(f16_l, f32_l) > 0.999);
            REQUIRE(f16_l != f32_l);  // the staging really ran
        }
    }
    if (ran == 0) {
        SKIP("no prefill test model present (llama-3.2-1b-q8_0.gguf), "
             "or none staged f16 on this device");
    }
}

TEST_CASE("vulkan f16 KV cache tracks the f32 cache", "[e2e][vulkan][kv]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    // GQA (llama-1b) and MLA (DeepSeek-Coder-V2-Lite, optional) both
    // keep an F16 pool on the GPU: decode stores and reads halves,
    // batched prefill scatters and reads them.
    const char* const models[] = {"llama-3.2-1b-q8_0.gguf",
                                  "deepseek-coder-v2-lite-q8_0.gguf"};
    std::size_t ran = 0;
    for (const char* name : models) {
        const std::string path = test_model(name);
        if (!std::filesystem::exists(path)) {
            continue;
        }
        DYNAMIC_SECTION(name) {
            ++ran;
            auto g = locus::gguf::GgufFile::open(path);
            auto model = locus::model::TransformerModel::load(g);
            model.use_backend(*locus::backend::find_backend("vulkan"));
            using locus::kv::KvType;
            {
                // The F16 pool really is half the F32 one.
                const auto c32 = model.make_cache(0, KvType::kF32);
                const auto c16 = model.make_cache(0, KvType::kF16);
                REQUIRE(c16.q_row_bytes() * 2 ==
                        c32.geometry().kv_dim * sizeof(float));
            }
            const auto prompt = random_prompt(
                150, 59, 100, model.hparams().n_vocab - 100);
            // Per-token decode: F16 against F32 (precision only).
            const auto [f32_l, f32_gen] =
                prefill_run(model, prompt, 0, 4, KvType::kF32);
            const auto [f16_l, f16_gen] =
                prefill_run(model, prompt, 0, 4, KvType::kF16);
            REQUIRE(cosine(f16_l, f32_l) > 0.999);
            // Batched prefill into an F16 pool against per-token F16.
            const auto [b16_l, b16_gen] =
                prefill_run(model, prompt, 64, 4, KvType::kF16);
            REQUIRE(cosine(b16_l, f16_l) > 0.9999);
            REQUIRE(argmax(b16_l) == argmax(f16_l));
            REQUIRE(b16_gen == f16_gen);
        }
    }
    if (ran == 0) {
        SKIP("no prefill test model present (llama-3.2-1b-q8_0.gguf)");
    }
}

// Hidden micro-benchmark for matmul.comp tuning; run explicitly:
//   ./build/tests/locus_tests "bench: vulkan matmul"
TEST_CASE("bench: vulkan matmul throughput", "[.][bench][vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    gpu_warm(ctx);
    std::mt19937 rng(53);
    const std::uint32_t n_tok = 512, reps = 20;
    struct Shape {
        std::uint32_t rows, cols;
    };
    struct Type {
        const char* name;
        locus::gguf::TensorType type;
        Kernel kernel;
    };
    // Llama-3.2-1B's projections: q / o, k / v, gate / up, down.
    for (const Type ty :
         {Type{"q8_0", locus::gguf::TensorType::kQ8_0, Kernel::kMatmulQ8_0},
          Type{"q8_0h", locus::gguf::TensorType::kQ8_0, Kernel::kMatmulQ8_0H},
          Type{"q4_k", locus::gguf::TensorType::kQ4_K, Kernel::kMatmulQ4_K},
          Type{"q6_k", locus::gguf::TensorType::kQ6_K,
               Kernel::kMatmulQ6_K}}) {
        // A device without shaderFloat16 builds no f16 kernel (q8_0h).
        if (VulkanContext::kernel_needs_f16(ty.kernel) && !ctx.has_f16()) {
            continue;
        }
        for (const Shape sh : {Shape{2048, 2048}, Shape{512, 2048},
                               Shape{8192, 2048}, Shape{2048, 8192}}) {
            const bool q8 = ty.type == locus::gguf::TensorType::kQ8_0;
            const auto w = q8 ? random_q8(sh.rows, sh.cols, rng)
                              : random_kq(ty.type, sh.rows, sh.cols, rng);
            const auto x = random_f32(std::size_t{n_tok} * sh.cols, rng);
            auto wb = upload(ctx, q8 ? gpu_q8(w, sh.cols) : w);
            auto xb = upload(ctx, x);
            auto ob = ctx.create_buffer(std::size_t{n_tok} * sh.rows * 4);
            const std::uint32_t TR = VulkanContext::kMatmulTileRows;
            const std::uint32_t TT = VulkanContext::kMatmulTileToks;
            const std::uint32_t tiles = (n_tok + TT - 1) / TT;
            const std::uint32_t push[] = {
                sh.rows, sh.cols, n_tok, 0, 0, 0, sh.cols, 0, sh.rows,
                fbits(1.0f), 0, 0, 0, tiles, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0};
            const VulkanContext::Buffer bufs[] = {wb, xb, ob};
            auto run = [&](std::uint32_t n) {
                ctx.begin_batch();
                for (std::uint32_t i = 0; i < n; ++i) {
                    ctx.dispatch(ty.kernel, bufs, push,
                                 (sh.rows + TR - 1) / TR, tiles);
                }
                ctx.end_batch();
            };
            run(reps);  // warm-up, the GPU clocks up
            const auto t0 = std::chrono::steady_clock::now();
            run(reps);
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            const double flop =
                2.0 * sh.rows * sh.cols * n_tok * static_cast<double>(reps);
            WARN(ty.name << " " << sh.rows << "x" << sh.cols << " x "
                         << n_tok << " tok: " << s / reps * 1e3 << " ms, "
                         << flop / s / 1e12 << " TFLOPS");
            for (auto b : {wb, xb, ob}) {
                ctx.destroy_buffer(b);
            }
        }
    }
}

// Hidden micro-benchmark: decode matvec bandwidth at real shapes.
//   ./build/tests/locus_tests "bench: vulkan matvec"
TEST_CASE("bench: vulkan matvec bandwidth", "[.][bench][vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    gpu_warm(ctx);
    std::mt19937 rng(59);
    const std::uint32_t reps = 2000;
    struct Shape {
        std::uint32_t rows, cols;
    };
    for (const Shape sh : {Shape{8, 32}, Shape{512, 2048},
                           Shape{576, 2048}, Shape{2048, 2048},
                           Shape{3072, 2048}, Shape{2816, 2048},
                           Shape{2048, 2816}, Shape{10944, 2048},
                           Shape{2048, 8192}, Shape{8192, 2048},
                           Shape{128256, 2048}}) {
        const auto w = random_q8(sh.rows, sh.cols, rng);
        const auto x = random_f32(sh.cols, rng);
        auto wb = upload(ctx, gpu_q8(w, sh.cols));
        auto xb = upload(ctx, x);
        auto ob = ctx.create_buffer(std::size_t{sh.rows} * 4);
        const std::uint32_t push[] = {sh.rows, sh.cols, 0, 0, 0, 0,
                                      fbits(1.0f)};
        const VulkanContext::Buffer bufs[] = {wb, xb, ob};
        const std::uint32_t groups =
            VulkanContext::matvec_groups(Kernel::kMatvecQ8_0, sh.rows);
        auto run = [&](std::uint32_t n) {
            ctx.begin_batch();
            for (std::uint32_t i = 0; i < n; ++i) {
                ctx.dispatch(Kernel::kMatvecQ8_0, bufs, push, groups);
            }
            ctx.end_batch();
        };
        run(4);
        const auto t0 = std::chrono::steady_clock::now();
        run(reps);
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        WARN("q8_0 matvec " << sh.rows << "x" << sh.cols << ": "
                            << s / reps * 1e6 << " us, "
                            << w.size() * double(reps) / s / 1e9 << " GB/s");
        for (auto b : {wb, xb, ob}) {
            ctx.destroy_buffer(b);
        }
    }
}

TEST_CASE("bench: vulkan k-quant matvec bandwidth", "[.][bench][vulkan]") {
    // Qwen3-Coder-30B-A3B's decode shapes: an expert's gate / up and
    // down, q, o, and the Q6_K output head.
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    gpu_warm(ctx);
    std::mt19937 rng(61);
    const std::uint32_t reps = 1000;
    struct Case {
        locus::gguf::TensorType type;
        Kernel kernel;
        const char* name;
        std::uint32_t rows, cols;
    };
    const auto q4 = locus::gguf::TensorType::kQ4_K;
    const auto q6 = locus::gguf::TensorType::kQ6_K;
    for (const Case c :
         {Case{q4, Kernel::kMatvecQ4_K, "q4_k", 768, 2048},
          Case{q6, Kernel::kMatvecQ6_K, "q6_k", 2048, 768},
          Case{q4, Kernel::kMatvecQ4_K, "q4_k", 4096, 2048},
          Case{q4, Kernel::kMatvecQ4_K, "q4_k", 2048, 4096},
          Case{q4, Kernel::kMatvecQ4_K, "q4_k", 16384, 4096},
          Case{q6, Kernel::kMatvecQ6_K, "q6_k", 151936, 2048}}) {
        const auto w = random_kq(c.type, c.rows, c.cols, rng);
        const auto x = random_f32(c.cols, rng);
        auto wb = upload(ctx, w);
        auto xb = upload(ctx, x);
        auto ob = ctx.create_buffer(std::size_t{c.rows} * 4);
        const std::uint32_t push[] = {c.rows, c.cols, 0, 0, 0, 0,
                                      fbits(1.0f)};
        const VulkanContext::Buffer bufs[] = {wb, xb, ob};
        const std::uint32_t groups =
            VulkanContext::matvec_groups(c.kernel, c.rows);
        auto run = [&](std::uint32_t n) {
            ctx.begin_batch();
            for (std::uint32_t i = 0; i < n; ++i) {
                ctx.dispatch(c.kernel, bufs, push, groups);
            }
            ctx.end_batch();
        };
        run(4);
        const auto t0 = std::chrono::steady_clock::now();
        run(reps);
        const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        WARN(c.name << " matvec " << c.rows << "x" << c.cols << ": "
                                   << sec / reps * 1e6 << " us, "
                                   << w.size() * double(reps) / sec / 1e9
                                   << " GB/s");
        for (auto b : {wb, xb, ob}) {
            ctx.destroy_buffer(b);
        }
    }
}

TEST_CASE("bench: vulkan f32 matvec bandwidth", "[.][bench][vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    gpu_warm(ctx);
    std::mt19937 rng(61);
    const std::uint32_t reps = 500;
    for (const auto& [rows, cols] :
         {std::pair{2048u, 2048u}, std::pair{8192u, 2048u},
          std::pair{32768u, 2048u}}) {
        const auto w = random_f32(std::size_t{rows} * cols, rng);
        const auto x = random_f32(cols, rng);
        auto wb = upload(ctx, w);
        auto xb = upload(ctx, x);
        auto ob = ctx.create_buffer(std::size_t{rows} * 4);
        const std::uint32_t push[] = {rows, cols, 0, 0, 0, 0, fbits(1.0f)};
        const VulkanContext::Buffer bufs[] = {wb, xb, ob};
        const std::uint32_t groups =
            VulkanContext::matvec_groups(Kernel::kMatvecF32, rows);
        auto run = [&](std::uint32_t n) {
            ctx.begin_batch();
            for (std::uint32_t i = 0; i < n; ++i) {
                ctx.dispatch(Kernel::kMatvecF32, bufs, push, groups);
            }
            ctx.end_batch();
        };
        run(4);
        const auto t0 = std::chrono::steady_clock::now();
        run(reps);
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        WARN("f32 matvec " << rows << "x" << cols << ": "
                           << s / reps * 1e6 << " us, "
                           << w.size() * 4.0 * reps / s / 1e9 << " GB/s");
        for (auto b : {wb, xb, ob}) {
            ctx.destroy_buffer(b);
        }
    }
}

TEST_CASE("only the f16-staging matmuls need shaderFloat16", "[vulkan]") {
    // Devices without shaderFloat16 skip exactly these pipelines, so
    // the rest of the backend still comes up.
    for (int k = 0; k < static_cast<int>(Kernel::kCount_); ++k) {
        const auto kk = static_cast<Kernel>(k);
        const bool h = kk == Kernel::kMatmulQ8_0H ||
                       kk == Kernel::kMatmulF32H ||
                       kk == Kernel::kMatmulQ8_0IdH ||
                       kk == Kernel::kMatmulPagedF32H ||
                       kk == Kernel::kMatmulPagedTF32H;
        INFO("kernel " << k);
        REQUIRE(VulkanContext::kernel_needs_f16(kk) == h);
    }
}

TEST_CASE("vulkan comes up without shaderFloat16 (f16 kernels skipped)",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    // LOCUS_VK_NO_F16 forces the path a device without shaderFloat16
    // takes: the context still builds, only the f16 kernels are absent.
    setenv("LOCUS_VK_NO_F16", "1", 1);
    struct Unset {
        ~Unset() { unsetenv("LOCUS_VK_NO_F16"); }
    } unset;
    VulkanContext ctx;
    REQUIRE_FALSE(ctx.has_f16());
    // A non-f16 kernel still runs: 4 rows of an f32 matvec.
    const std::vector<float> w = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<float> x = {1, -1};
    auto wb = upload(ctx, w);
    auto xb = upload(ctx, x);
    auto ob = ctx.create_buffer(4 * 4);
    ctx.begin_batch();
    const VulkanContext::Buffer bufs[] = {wb, xb, ob};
    const std::uint32_t push[] = {4, 2, 0, 0, 0, 0, fbits(1.0f)};
    ctx.dispatch(Kernel::kMatvecF32, bufs, push,
                 VulkanContext::matvec_groups(Kernel::kMatvecF32, 4));
    ctx.end_batch();
    const auto got = download<float>(ctx, ob, 4);
    REQUIRE(got == std::vector<float>{-1, -1, -1, -1});
    for (auto b : {wb, xb, ob}) {
        ctx.destroy_buffer(b);
    }
}

// i#976: a scratch buffer that fails to grow (the device out of memory)
// must leave the old one in place. Before the fix, grow retired the old
// buffer before allocating, so the abandoned batch freed it while the
// scratch slot kept it, and the next grow retired it again: a double
// free that killed locus-server on the request after a failed one.
TEST_CASE("vulkan survives a scratch buffer that fails to grow",
          "[e2e][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    const std::string path = test_model("stories260K.gguf");
    if (!std::filesystem::exists(path)) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    const std::uint32_t nv = model.hparams().n_vocab;
    const auto prompt = [](std::size_t n) {
        std::vector<locus::tok::TokenId> p(n);
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = static_cast<locus::tok::TokenId>(1 + i % 200);
        }
        return p;
    };
    const auto run = [&](const std::vector<locus::tok::TokenId>& p) {
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq,
                                      static_cast<std::uint32_t>(p.size())));
        std::vector<float> logits(nv);
        model.forward_batch(p, cache, seq, ws, logits, false);
        cache.release(seq);
        return logits;
    };
    const auto shortp = prompt(8), longp = prompt(200);
    // Twice: the weights, the KV pool and every short-size scratch
    // buffer exist, so the long prompt's first allocation is a grow.
    const auto want = run(shortp);
    REQUIRE(run(shortp) == want);
    locus::backend::vulkan_fail_allocations_for_test(1);
    try {
        run(longp);  // fails on the GPU (or falls back): either is fine
    } catch (const std::exception&) {
    }
    locus::backend::vulkan_fail_allocations_for_test(0);
    // The next grow, then the short prompt: the same logits as before.
    CHECK(run(longp).size() == nv);
    CHECK(run(shortp) == want);
}

// i#1164: a failed host-visible allocation names its size, memory
// type and heap, and that heap's state, so a full suite's failure says
// which memory ran out.
TEST_CASE("a failed vulkan allocation names its heap", "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    // Past the host heaps of a test host but within a driver's largest
    // buffer, so the allocation (not the buffer) is what fails; the
    // first size the driver lets through to memory is used.
    std::string msg;
    for (const int shift : {36, 35, 34}) {  // 64, 32, 16 GB
        try {
            auto b = ctx.create_buffer(std::size_t{1} << shift);
            ctx.destroy_buffer(b);
        } catch (const std::exception& e) {
            msg = e.what();
            if (msg.find("allocate memory") != std::string::npos) break;
        }
    }
    if (msg.find("allocate memory") == std::string::npos) {
        // The driver refused every buffer itself, or fit them all.
        SKIP("no allocation failure to read: " << msg);
    }
    INFO(msg);
    CHECK(msg.find("host-visible") != std::string::npos);
    CHECK(msg.find("type ") != std::string::npos);
    CHECK(msg.find("heap ") != std::string::npos);
    CHECK(msg.find("this context has") != std::string::npos);
}
