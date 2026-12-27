// Micro-benchmarks for the matvec paths. Hidden ([.]) so they never
// run in the normal suite; invoke explicitly:
//   ./build/tests/locus_tests "[bench]"
// Reports ns per matvec so the Q8_K opt-in path (DESIGN.md R16) can be
// compared to the f32-dequant default -- Q8_K exists for integer-dot
// throughput, and this is where that win is verified.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/repack.hpp"
#include "locus/backend/variants.hpp"
#include "locus/embed/embedding_model.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/http/metrics.hpp"
#include "locus/image/dense.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/codec.hpp"
#include "locus/model/gqa_attend.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"
#include "locus/sys/features.hpp"

using namespace locus::backend;

namespace {

// A rows x cols k-quant weight with plausible per-block scales.
std::vector<std::byte> make_kquant(std::uint32_t rows,
                                   std::uint32_t cols, std::size_t bytes,
                                   std::size_t d_off, int dmin_off,
                                   std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                             (cols / 256) * bytes);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
        std::byte* blk = w.data() + bl * bytes;
        const std::uint16_t d = f32_to_f16(0.01f);
        const std::uint16_t dmin = f32_to_f16(0.005f);
        std::memcpy(blk + d_off, &d, 2);
        if (dmin_off >= 0) {
            std::memcpy(blk + dmin_off, &dmin, 2);
        }
    }
    return w;
}

double time_matvec(void (*mv)(const Mat&, std::span<const float>,
                              std::span<float>),
                   const Mat& m, std::span<const float> x,
                   std::span<float> out, int iters) {
    for (int i = 0; i < 3; ++i) {
        mv(m, x, out);  // warm up
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        mv(m, x, out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / iters;
}

}  // namespace

TEST_CASE("bench: k-quant matvec f32 vs Q8_K", "[.][bench]") {
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        const char* name;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    const std::uint32_t rows = 4096, cols = 4096;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols), out(rows);
    for (auto& v : x) {
        v = dist(rng);
    }
    const int iters = 200;
    for (const Q& q : {Q{TT::kQ4_K, "Q4_K", 144, 0, 2},
                       Q{TT::kQ5_K, "Q5_K", 176, 0, 2},
                       Q{TT::kQ6_K, "Q6_K", 210, 208, -1}}) {
        auto w = make_kquant(rows, cols, q.bytes, q.d_off, q.dmin_off,
                             7);
        Mat m{q.type, w.data(), rows, cols};
        const double s_f32 = time_matvec(&matvec, m, x, out, iters);
        const double s_q8k = time_matvec(&matvec_q8k, m, x, out, iters);
        WARN("scalar " << q.name << ": f32=" << s_f32 << "ns q8k="
                       << s_q8k << "ns speedup=" << s_f32 / s_q8k
                       << "x");
#if defined(__x86_64__)
        if (locus::sys::detect().sse4) {
            const double x_f32 =
                time_matvec(&matvec_sse4, m, x, out, iters);
            const double x_q8k =
                time_matvec(&matvec_sse4_q8k, m, x, out, iters);
            WARN("sse4   " << q.name << ": f32=" << x_f32 << "ns q8k="
                           << x_q8k << "ns speedup=" << x_f32 / x_q8k
                           << "x");
        }
#endif
    }
    SUCCEED();
}

#if defined(__x86_64__)
// i#1276: the avx2 entry's 8-bit activation dot (matvec_q8k) and its
// batch against the sse4 entry's, for the K-quants, 4096 x 4096.
TEST_CASE("bench: avx2 vs sse4 K-quant q8k matvec and batch",
          "[.][bench]") {
    if (const Backend* b = find_backend("avx2");
        b == nullptr || !b->available) {
        SKIP("CPU lacks AVX2 / FMA / F16C");
    }
    using TT = locus::gguf::TensorType;
    const Backend* a2 = find_backend("avx2");
    const Backend* s4 = find_backend("sse4");
    REQUIRE(a2 != nullptr);
    REQUIRE(s4 != nullptr);
    const std::uint32_t rows = 4096, cols = 4096, n = 64;
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{cols} * n), out(rows),
        outb(std::size_t{rows} * n);
    for (auto& v : xb) {
        v = dist(rng);
    }
    const std::span<const float> x(xb.data(), cols);
    struct Q {
        TT type;
        const char* name;
        std::size_t bytes, d_off;
        int dmin_off;
    };
    for (const Q& q : {Q{TT::kQ2_K, "Q2_K", 84, 80, 82},
                       Q{TT::kQ3_K, "Q3_K", 110, 108, -1},
                       Q{TT::kQ4_K, "Q4_K", 144, 0, 2},
                       Q{TT::kQ5_K, "Q5_K", 176, 0, 2},
                       Q{TT::kQ6_K, "Q6_K", 210, 208, -1},
                       Q{TT::kIQ4_XS, "IQ4_XS", 136, 0, -1},
                       Q{TT::kTQ1_0, "TQ1_0", 54, 52, -1},
                       Q{TT::kTQ2_0, "TQ2_0", 66, 64, -1},
                       Q{TT::kIQ2_XXS, "IQ2_XXS", 66, 0, -1},
                       Q{TT::kIQ2_XS, "IQ2_XS", 74, 0, -1},
                       Q{TT::kIQ2_S, "IQ2_S", 82, 0, -1},
                       Q{TT::kIQ3_XXS, "IQ3_XXS", 98, 0, -1},
                       Q{TT::kIQ3_S, "IQ3_S", 110, 0, -1},
                       Q{TT::kIQ1_S, "IQ1_S", 50, 0, -1}}) {
        auto w = make_kquant(rows, cols, q.bytes, q.d_off, q.dmin_off, 9);
        const Mat m{q.type, w.data(), rows, cols};
        const auto batch_ns = [&](const Backend& b) {
            b.ops.matvec_q8k_batch(m, xb, outb, n);  // warm up
            const int iters = 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                b.ops.matvec_q8k_batch(m, xb, outb, n);
            }
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::nano>(t1 - t0)
                       .count() /
                   iters;
        };
        const double o_s4 = time_matvec(s4->ops.matvec_q8k, m, x, out, 50);
        const double o_a2 = time_matvec(a2->ops.matvec_q8k, m, x, out, 50);
        const double b_s4 = batch_ns(*s4);
        const double b_a2 = batch_ns(*a2);
        WARN(q.name << " q8k: sse4=" << o_s4 << "ns avx2=" << o_a2 << "ns ("
                    << o_s4 / o_a2 << "x); batch of " << n << ": sse4="
                    << b_s4 << "ns avx2=" << b_a2 << "ns (" << b_s4 / b_a2
                    << "x)");
    }
    SUCCEED();
}

// i#1276, i#1277: the avx2 entry's F32 / BF16 / F16 matvec and batch
// against the sse4 entry's (its AVX build on an AVX CPU; F16 runs the
// scalar kernel there), one token and a batch of 64, on a 2048 x 2048
// weight.
TEST_CASE("bench: avx2 vs sse4 F32 / BF16 / F16 matvec and batch",
          "[.][bench]") {
    if (const Backend* b = find_backend("avx2");
        b == nullptr || !b->available) {
        SKIP("CPU lacks AVX2 / FMA / F16C");
    }
    using TT = locus::gguf::TensorType;
    const Backend* a2 = find_backend("avx2");
    const Backend* s4 = find_backend("sse4");
    REQUIRE(a2 != nullptr);
    REQUIRE(s4 != nullptr);
    const std::uint32_t rows = 2048, cols = 2048, n = 64;
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> wf(std::size_t{rows} * cols), xb(std::size_t{cols} * n);
    for (auto& v : wf) {
        v = dist(rng);
    }
    for (auto& v : xb) {
        v = dist(rng);
    }
    std::vector<std::uint16_t> wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        std::uint32_t u;
        std::memcpy(&u, &wf[i], sizeof u);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
    }
    std::vector<std::uint16_t> wh(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        wh[i] = f32_to_f16(wf[i]);
    }
    std::vector<float> out(rows), outb(std::size_t{rows} * n);
    const auto batch_ns = [&](const Backend& b, const Mat& m) {
        b.ops.matvec_batch(m, xb, outb, n);  // warm up
        const int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            b.ops.matvec_batch(m, xb, outb, n);
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               iters;
    };
    const std::span<const float> x(xb.data(), cols);
    for (const auto& [m, name] :
         {std::pair{Mat{TT::kF32, reinterpret_cast<const std::byte*>(
                                      wf.data()), rows, cols},
                    "F32"},
          std::pair{Mat{TT::kBF16, reinterpret_cast<const std::byte*>(
                                       wb.data()), rows, cols},
                    "BF16"},
          std::pair{Mat{TT::kF16, reinterpret_cast<const std::byte*>(
                                      wh.data()), rows, cols},
                    "F16"}}) {
        const double one_s4 = time_matvec(s4->ops.matvec, m, x, out, 100);
        const double one_a2 = time_matvec(a2->ops.matvec, m, x, out, 100);
        const double b_s4 = batch_ns(*s4, m);
        const double b_a2 = batch_ns(*a2, m);
        WARN(name << " matvec: sse4=" << one_s4 << "ns avx2=" << one_a2
                  << "ns (" << one_s4 / one_a2 << "x); batch of " << n
                  << ": sse4=" << b_s4 << "ns avx2=" << b_a2 << "ns ("
                  << b_s4 / b_a2 << "x)");
    }
    SUCCEED();
}
#endif

#if defined(__aarch64__)
// The NEON Q8_K dots of the IQ, TQ and Q2_K types against the scalar
// ones they match bit for bit. (IQ1_M's f16 scale is assembled from
// nibbles; random bytes may make it inf or NaN, which does not change
// the timing.)
TEST_CASE("bench: neon q8k IQ TQ and Q2_K", "[.][bench]") {
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        const char* name;
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;
    };
    const std::uint32_t rows = 2048, cols = 4096;
    std::mt19937 rng(744);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols), out(rows);
    for (auto& v : x) {
        v = dist(rng);
    }
    const int iters = 20;
    for (const Q& q : {Q{TT::kIQ3_XXS, "IQ3_XXS", 98, 0, -1},
                       Q{TT::kIQ3_S, "IQ3_S", 110, 0, -1},
                       Q{TT::kIQ1_M, "IQ1_M", 56, 0, -1},
                       Q{TT::kIQ4_XS, "IQ4_XS", 136, 0, -1},
                       Q{TT::kQ2_K, "Q2_K", 84, 80, 82},
                       Q{TT::kIQ2_XS, "IQ2_XS", 74, 0, -1},
                       Q{TT::kIQ1_S, "IQ1_S", 50, 0, -1},
                       Q{TT::kTQ1_0, "TQ1_0", 54, 52, -1},
                       Q{TT::kTQ2_0, "TQ2_0", 66, 64, -1}}) {
        auto w = make_kquant(rows, cols, q.bytes, q.d_off, q.dmin_off, 7);
        Mat m{q.type, w.data(), rows, cols};
        const double s = time_matvec(&matvec_q8k, m, x, out, iters);
        const double v = time_matvec(&matvec_neon_q8k, m, x, out, iters);
        // 16 tokens batched (each block decoded once per 4 tokens)
        // against 16 one-token calls, ns per token.
        constexpr std::uint32_t kN = 16;
        std::vector<float> xb(std::size_t{kN} * cols);
        std::vector<float> ob(std::size_t{kN} * rows);
        for (std::uint32_t t = 0; t < kN; ++t) {
            std::copy(x.begin(), x.end(), xb.begin() + std::size_t{t} * cols);
        }
        matvec_batch_neon_q8k(m, xb, ob, kN);  // warm
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters / 4; ++i) {
            matvec_batch_neon_q8k(m, xb, ob, kN);
        }
        const double b = std::chrono::duration<double, std::nano>(
                             std::chrono::steady_clock::now() - t0)
                             .count() /
                         (iters / 4) / kN;
        WARN(q.name << ": scalar q8k=" << s << "ns neon q8k=" << v
                    << "ns speedup=" << s / v << "x; batched 16: " << b
                    << "ns/token (" << v / b << "x one-token)");
    }
    SUCCEED();
}

// i#1684: the f32-activation batch (image models' mat_batch) for types
// with no NEON dot: one matvec_neon call per token (the scalar dots,
// the old batch path) against matvec_batch_neon (rows dequantized to
// f32 once per block, then the F32 tiles). One thread; FLUX.2 DiT-like
// 3072 x 3072 weight, 64 tokens; ms per batch.
TEST_CASE("bench: neon f32 batch of types with no neon dot", "[.][bench]") {
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        const char* name;
        std::size_t bytes;
        std::uint32_t vals;
        int d_off, dmin_off;
    };
    const std::uint32_t rows = 3072, cols = 3072, kN = 64;
    std::mt19937 rng(1684);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{kN} * cols), ob(std::size_t{kN} * rows);
    std::vector<float> col(rows);
    for (auto& v : xb) {
        v = dist(rng);
    }
    for (const Q& q : {Q{TT::kQ4_0, "Q4_0", 18, 32, 0, -1},
                       Q{TT::kQ5_0, "Q5_0", 22, 32, 0, -1},
                       Q{TT::kQ5_K, "Q5_K", 176, 256, 0, 2},
                       Q{TT::kQ3_K, "Q3_K", 110, 256, 108, -1},
                       Q{TT::kQ2_K, "Q2_K", 84, 256, 80, 82}}) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / q.vals) *
                                 q.bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            for (const int off : {q.d_off, q.dmin_off}) {
                if (off >= 0) {
                    const std::uint16_t d = f32_to_f16(0.01f);
                    std::memcpy(w.data() + bl * q.bytes + off, &d, 2);
                }
            }
        }
        const Mat m{q.type, w.data(), rows, cols};
        const auto ms = [](auto&& fn) {
            fn();  // warm
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
        };
        const double per_token = ms([&] {
            for (std::uint32_t t = 0; t < kN; ++t) {
                matvec_neon(m, {xb.data() + std::size_t{t} * cols, cols},
                            col);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    ob[std::size_t{r} * kN + t] = col[r];
                }
            }
        });
        const double batched = ms([&] { matvec_batch_neon(m, xb, ob, kN); });
        WARN(q.name << ": per-token " << per_token << " ms, batched "
                    << batched << " ms (" << per_token / batched << "x)");
    }
    SUCCEED();
}

TEST_CASE("bench: neon q8k block-32 prefill batch", "[.][bench]") {
    // i#1076: Qwen2.5 0.5B's FFN up projection (4864 x 896) against a
    // 64-token batch, one thread, ns per token; against 64 one-token
    // calls. The best backend's ops (the dotprod kernels where the CPU
    // has them; under LOCUS_CPU_FAST its fast path), then the dotprod
    // fast path itself where it is built.
    using TT = locus::gguf::TensorType;
    struct Path {
        const char* name;
        void (*one)(const Mat&, std::span<const float>, std::span<float>);
        void (*batch)(const Mat&, std::span<const float>, std::span<float>,
                      std::uint32_t);
    };
    const auto& best = locus::backend::best_backend().ops;
    REQUIRE(best.matvec_q8k_batch != nullptr);
    std::vector<Path> paths{{"best", best.matvec_q8k, best.matvec_q8k_batch}};
#if defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)
    if (locus::sys::detect().dotprod) {
        paths.push_back({"dotprod_fast",
                         &locus::backend::neon_dotprod_fast::matvec_neon_q8k,
                         &locus::backend::neon_dotprod_fast::
                             matvec_batch_neon_q8k});
    }
#endif
    const std::uint32_t rows = 4864, cols = 896;
    constexpr std::uint32_t kN = 64;
    std::mt19937 rng(1076);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{kN} * cols), ob(std::size_t{kN} * rows);
    for (auto& v : xb) {
        v = dist(rng);
    }
    const int iters = 10;
    for (const auto& [type, name, bytes] :
         {std::tuple{TT::kQ8_0, "Q8_0", std::size_t{34}},
          std::tuple{TT::kQ4_0, "Q4_0", std::size_t{18}}}) {
        // make_kquant sizes 256-element blocks: 8x the columns gives
        // cols / 32 blocks of `bytes` per row, each with its f16 scale.
        auto w = make_kquant(rows, cols * 8, bytes, 0, -1, 9);
        Mat m{type, w.data(), rows, cols};
        std::vector<float> out(rows);
        for (const Path& p : paths) {
            const double one = time_matvec(
                p.one, m, std::span<const float>(xb.data(), cols), out,
                iters);
            p.batch(m, xb, ob, kN);  // warm
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                p.batch(m, xb, ob, kN);
            }
            const double b = std::chrono::duration<double, std::nano>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count() /
                             iters / kN;
            WARN(name << " " << p.name << " " << rows << "x" << cols
                      << ": one-token " << one << "ns; batched " << kN
                      << ": " << b << "ns/token (" << one / b << "x)");
        }
    }
    SUCCEED();
}

#if defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)
TEST_CASE("bench: neon dotprod fast load-time copy", "[.][bench]") {
    // i#1243: Llama 3.2 1B's ffn_down (2048 x 8192) in each type, one
    // thread, ns per token for one token and a 64-token batch, the rows
    // as stored against the load-time copy (for the types that take
    // one).
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    using TT = locus::gguf::TensorType;
    namespace fast = locus::backend::neon_dotprod_fast;
    const std::uint32_t rows = 2048, cols = 8192;
    constexpr std::uint32_t kN = 64;
    std::mt19937 rng(1243);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{kN} * cols), ob(std::size_t{kN} * rows);
    for (auto& v : xb) {
        v = dist(rng);
    }
    const int iters = 5;
    // A block-32 type takes make_kquant's columns times 8: cols / 32
    // blocks of `bytes` a row, each with its f16 scale.
    for (const auto& [type, name, bytes, d_off, dmin_off] :
         {std::tuple{TT::kQ8_0, "Q8_0", std::size_t{34}, std::size_t{0}, -1},
          std::tuple{TT::kQ4_0, "Q4_0", std::size_t{18}, std::size_t{0}, -1},
          std::tuple{TT::kIQ4_NL, "IQ4_NL", std::size_t{18}, std::size_t{0},
                     -1},
          std::tuple{TT::kQ5_0, "Q5_0", std::size_t{22}, std::size_t{0}, -1},
          std::tuple{TT::kQ4_K, "Q4_K", std::size_t{144}, std::size_t{0}, 2},
          std::tuple{TT::kQ6_K, "Q6_K", std::size_t{210}, std::size_t{208},
                     -1}}) {
        const bool b32 = bytes < 144;
        auto w = make_kquant(rows, b32 ? cols * 8 : cols, bytes, d_off,
                             dmin_off, 12);
        const Mat m{type, w.data(), rows, cols};
        std::vector<float> out(rows);
        const auto run = [&](const char* how) {
            const double one = time_matvec(
                &fast::matvec_neon_q8k, m,
                std::span<const float>(xb.data(), cols), out, iters);
            fast::matvec_batch_neon_q8k(m, xb, ob, kN);  // warm
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                fast::matvec_batch_neon_q8k(m, xb, ob, kN);
            }
            const double b = std::chrono::duration<double, std::nano>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count() /
                             iters / kN;
            WARN(name << " " << how << ": one-token " << one
                      << "ns; batched " << kN << ": " << b << "ns/token");
        };
        run("rows");
        if (!locus::backend::packs_block32(m)) {
            continue;
        }
        locus::backend::PackedBlock32 pk(m);
        locus::backend::PackedBlock32* const set[] = {&pk};
        locus::backend::register_packed(set);
        run("copy");
    }
    SUCCEED();
}

TEST_CASE("bench: neon dotprod fast Q4_0 asm gemm", "[.][bench]") {
    // i#1334: Llama 3.2 1B's ffn_down (2048 x 8192) as Q4_0 with its
    // load-time copy, one thread, a 64-token batch quantized once, the
    // token-major split batch (prefill's path), ns per token: the
    // intrinsics kernel against llama.cpp's asm gemm, the best of 5.
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    namespace fast = locus::backend::neon_dotprod_fast;
    const std::uint32_t rows = 2048, cols = 8192;
    constexpr std::uint32_t kN = 64;
    std::mt19937 rng(1334);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> xb(std::size_t{kN} * cols), ob(std::size_t{kN} * rows);
    for (auto& v : xb) {
        v = dist(rng);
    }
    auto w = make_kquant(rows, cols * 8, 18, 0, -1, 12);
    const Mat m{locus::gguf::TensorType::kQ4_0, w.data(), rows, cols};
    locus::backend::PackedBlock32 pk(m);
    locus::backend::PackedBlock32* const set[] = {&pk};
    locus::backend::register_packed(set);
    locus::backend::QuantBatch qb;
    REQUIRE(fast::q8k_batch_size_neon(m, kN, qb));
    fast::q8k_batch_quantize_neon(m, xb, 0, kN, qb);
    for (const bool on : {false, true}) {
        const bool was = fast::set_q4_0_asm(on);
        double best = 1e30;
        for (int r = 0; r < 5; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(fast::matvec_q8k_batch_pre_tm_neon(m, qb, ob.data(), rows,
                                                       kN));
            best = std::min(best, std::chrono::duration<double, std::nano>(
                                      std::chrono::steady_clock::now() - t0)
                                          .count() /
                                      kN);
        }
        fast::set_q4_0_asm(was);
        WARN("Q4_0 " << (on ? "asm" : "intrinsics") << ": batched " << kN
                     << ": " << best << "ns/token");
    }
    SUCCEED();
}
#endif
#endif

// i#52 measure-first: the last stage projects out_w_ (the LM head, the
// biggest tensor) once PER token via matvec. Amortizing it into one
// matvec_batch reads the weight once for the whole batch; this measures
// whether that actually wins on THIS GPU at the batch widths we run,
// before committing a bigger activation buffer + a transpose to it.
// Synthetic Q6_K LM head (the usual output.weight type) at vocab x embd.
TEST_CASE("bench: out_w_ n x matvec_cuda vs matvec_batch_cuda",
          "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    const std::uint32_t rows = 32000;  // vocab
    const std::uint32_t cols = 2048;   // embd
    // Q6_K, Q5_K, and Q8_0 (a tied head): 256 columns are 8 Q8_0
    // blocks, 272 bytes; scales past the first are random f16, which
    // does not change the time.
    struct Head {
        TT type;
        std::size_t bytes, d_off;
        const char* name;
    };
    for (const Head h : {Head{TT::kQ6_K, 210, 208, "Q6_K"},
                         Head{TT::kQ5_K, 176, 0, "Q5_K"},
                         Head{TT::kQ8_0, 272, 0, "Q8_0"}}) {
        auto w = make_kquant(rows, cols, h.bytes, h.d_off,
                             /*dmin_off=*/-1, 7);
        Mat m{h.type, w.data(), rows, cols};
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const int iters = 50;
        for (std::uint32_t n : {1u, 4u, 8u, 16u}) {
            std::vector<float> xb(static_cast<std::size_t>(n) * cols);
            for (auto& v : xb) {
                v = dist(rng);
            }
            std::vector<float> col(rows);
            std::vector<float> outb(static_cast<std::size_t>(rows) * n);
            cuda_pool_reset();
            auto per_token = [&] {
                for (std::uint32_t t = 0; t < n; ++t) {
                    matvec_cuda(m,
                                {xb.data() +
                                     static_cast<std::size_t>(t) * cols,
                                 cols},
                                col);
                }
            };
            auto batched = [&] { matvec_batch_cuda(m, xb, outb, n); };
            for (int i = 0; i < 3; ++i) {  // warm (upload + JIT)
                per_token();
                batched();
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                per_token();
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                batched();
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double per_ns =
                std::chrono::duration<double, std::nano>(t1 - t0)
                    .count() /
                iters;
            const double bat_ns =
                std::chrono::duration<double, std::nano>(t2 - t1)
                    .count() /
                iters;
            WARN("cuda out_w_ "
                 << h.name << " n=" << n
                 << ": per-token=" << per_ns << "ns batched=" << bat_ns
                 << "ns speedup=" << per_ns / bat_ns << "x");
        }
    }
    SUCCEED();
}

namespace {

/**
 * One embedding pass on the CPU against `gpu` for each encoder model
 * present, at the sizes EmbeddingModel's GPU thresholds (kGpuMinTokens,
 * kGpuMacs) were set from on Apple. Each input is the same sentence
 * repeated; the best of three runs after a warm-up.
 *
 * @param name The GPU's name in the report.
 * @param reset Frees the GPU's weight pool before each model.
 */
void bench_encoders(const char* name, const Ops& gpu,
                    void (*reset)()) {
    const auto& cpu = best_backend().ops;
    const std::string sentence =
        "Beijing is the capital of the People's Republic of China. ";
    const auto best_ms = [](const auto& fn) {
        fn();  // warm (weight upload, first touch)
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const auto t1 = std::chrono::steady_clock::now();
            best = std::min(
                best,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return best;
    };
    for (const char* file :
         {"bge-small-en-v1.5-q8_0.gguf", "bge-m3-q8_0.gguf",
          "nomic-embed-text-v1.5.Q8_0.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + file;
        if (!std::filesystem::exists(path)) continue;
        const auto m = locus::embed::EmbeddingModel::load(path);
        reset();
        // About 15, 60, 120 and 470 tokens in one pass: up to eight
        // inputs of one sentence, or one long input under the 512-token
        // limit (13 tokens a sentence on bge-small).
        for (const auto& [inputs, reps] :
             {std::pair{1, 1}, std::pair{4, 1}, std::pair{8, 1},
              std::pair{1, 36}}) {
            std::string text;
            for (int r = 0; r < reps; ++r) text += sentence;
            const std::vector<std::string> in(
                static_cast<std::size_t>(inputs), text);
            std::size_t tokens = 0;
            m->embed(in, cpu, &tokens);
            const double c = best_ms([&] { m->embed(in, cpu); });
            const double g = best_ms([&] { m->embed(in, gpu); });
            WARN(file << " " << tokens << " tokens: cpu " << c << " ms, "
                      << name << " " << g << " ms (" << c / g << "x)");
        }
    }
}

}  // namespace

// i#519: the encoder passes on the CUDA ops.
TEST_CASE("bench: encoder pass cpu vs cuda", "[.][bench][cuda]") {
    const auto* cuda = find_backend("cuda");
    if (cuda == nullptr || !cuda->available) {
        SKIP("no usable CUDA device");
    }
    bench_encoders("cuda", cuda->ops, &cuda_pool_reset);
    SUCCEED();
}

// i#680: the encoder passes on the Vulkan image ops, which copy the
// weights into the device pool where the GPU does not import host
// memory. The server uses them only where Vulkan is measured faster
// than the CPU (vulkan_device_beats_cpu); this times any device.
TEST_CASE("bench: encoder pass cpu vs vulkan", "[.][bench][vulkan]") {
    if (!vulkan_backend_usable()) {
        SKIP("no Vulkan device");
    }
    bench_encoders("vulkan", vulkan_image_ops(), &vulkan_reset_state);
    SUCCEED();
}

namespace {

/**
 * Orpheus speech decode on `backend`: ms per token with the speech
 * head rows and with the full head, over fixed inputs.
 * @param backend The backend name ("cuda", "vulkan").
 * @param steps Decode steps timed per run.
 */
void bench_orpheus_decode(const char* backend, std::uint32_t steps) {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/orpheus-3b-0.1-ft-Q4_K_M.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP(path + " absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*find_backend(backend));
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    // The server's speech rows: <custom_token_0> through the 7 bands.
    const auto base =
        static_cast<std::uint32_t>(locus::model::orpheus_band_base(*tok));
    const std::uint32_t nv = model.hparams().n_vocab;
    const locus::model::LogitRows speech{base - 10,
                                         std::min(nv, base + 7u * 4096u)};
    const auto prompt = tok->encode("tara: Hello there, how are you?", true);
    auto ws = model.make_workspace();
    std::vector<float> logits(nv);
    const auto ms_per_token = [&](locus::model::LogitRows rows) {
        auto cache = model.make_cache();
        locus::kv::PagedKvCache::Seq seq;
        for (const auto id : prompt) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits, rows);
        }
        // Fixed inputs (the band base) so both runs do the same work.
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < steps; ++i) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(static_cast<locus::tok::TokenId>(base), cache, seq,
                          ws, logits, rows);
        }
        const auto t1 = std::chrono::steady_clock::now();
        cache.release(seq);
        return std::chrono::duration<double, std::milli>(t1 - t0).count() /
               steps;
    };
    ms_per_token({});  // warm: weight pool, first touch
    const double rows_ms = ms_per_token(speech);
    const double full_ms = ms_per_token({});
    WARN("orpheus on " << backend << ", " << steps << " steps: speech rows ["
                       << speech.begin << ", " << speech.end << ") "
                       << rows_ms << " ms/token, full head " << full_ms
                       << " ms/token");
}

}  // namespace

// Orpheus speech decode on CUDA (i#689): ms per token with the speech
// head rows and with the full head. Run it once as is, and once with
// LOCUS_CUDA_FORWARD=0 for the per-op path (read once per process).
TEST_CASE("bench: orpheus decode step on cuda with speech rows",
          "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    bench_orpheus_decode("cuda", 48);
    SUCCEED();
}

// The same on Vulkan (i#784), for the comparison with llama.cpp's
// Metal decode (llama-bench computes the full head). LOCUS_VK_PROFILE=2
// splits it per kernel.
TEST_CASE("bench: orpheus decode step on vulkan with speech rows",
          "[.][bench][vulkan]") {
    if (!vulkan_backend_usable()) {
        SKIP("no Vulkan device");
    }
    bench_orpheus_decode("vulkan", 128);
    SUCCEED();
}

// The same on a model that fits a 2 GB card whole (Orpheus 3B pages
// through the weight pool there, which hides the path): Llama 3.2 1B
// with a range as wide as Orpheus's speech rows (28,682).
TEST_CASE("bench: llama 1b decode step on cuda with a head row range",
          "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/llama-3.2-1b-q4_k_m.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP(path + " absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*find_backend("cuda"));
    const std::uint32_t nv = model.hparams().n_vocab;
    const locus::model::LogitRows part{nv - 28682, nv};
    constexpr std::uint32_t kSteps = 128;
    auto ws = model.make_workspace();
    std::vector<float> logits(nv);
    const auto ms_per_token = [&](locus::model::LogitRows rows) {
        auto cache = model.make_cache();
        locus::kv::PagedKvCache::Seq seq;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < kSteps; ++i) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(static_cast<locus::tok::TokenId>(1000 + i), cache,
                          seq, ws, logits, rows);
        }
        const auto t1 = std::chrono::steady_clock::now();
        cache.release(seq);
        return std::chrono::duration<double, std::milli>(t1 - t0).count() /
               kSteps;
    };
    ms_per_token({});  // warm: weight pool, first touch
    const double rows_ms = ms_per_token(part);
    const double full_ms = ms_per_token({});
    WARN("llama 1b on cuda, " << kSteps << " steps: rows [" << part.begin
                              << ", " << part.end << ") " << rows_ms
                              << " ms/token, full head " << full_ms
                              << " ms/token");
    SUCCEED();
}

#if defined(__x86_64__)
// i#719: the batched SSE4 K-quant rows (prefill's matvec) on a
// feed-forward-sized weight (2048 x 8192) for a 64-token chunk, one
// thread. Random bytes with a small f16 scale: only the time counts.
// i#721: the per-token (decode) SSE4 q8k matvec on the same 2048 x 8192
// weights, one thread, with the weight bytes read per second. Random
// bytes with a small f16 scale: only the time counts.
TEST_CASE("bench: sse4 q8k decode rows", "[.][bench]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    constexpr std::uint32_t rows = 2048, cols = 8192, reps = 50;
    std::mt19937 rng(12);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    struct Q {
        const char* name;
        locus::gguf::TensorType type;
        std::size_t bytes, d_off;
    };
    for (const Q& q : {Q{"q4_k", locus::gguf::TensorType::kQ4_K, 144, 0},
                       Q{"q6_k", locus::gguf::TensorType::kQ6_K, 210, 208}}) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / 256) * q.bytes);
        for (auto& b : w) {
            b = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(w.data() + bl * q.bytes + q.d_off, &d, 2);
        }
        const Mat m{q.type, w.data(), rows, cols};
        std::vector<float> out(rows);
        matvec_sse4_q8k(m, x, out);  // warm
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t r = 0; r < reps; ++r) {
            matvec_sse4_q8k(m, x, out);
        }
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count() /
                         reps;
        WARN(q.name << " " << rows << " x " << cols << ", 1 token: "
                    << s * 1e3 << " ms per call, "
                    << static_cast<double>(w.size()) / s / 1e9
                    << " GB/s of weights");
    }
    SUCCEED();
}

TEST_CASE("bench: sse4 q8k batch rows", "[.][bench]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    constexpr std::uint32_t rows = 2048, cols = 8192, n = 64, reps = 5;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    // bytes and d_off are per scale block (32 columns for Q8_0, 256 for
    // the K-quants).
    struct Q {
        const char* name;
        locus::gguf::TensorType type;
        std::size_t block, bytes, d_off;
    };
    using Fn = void (*)(const Mat&, std::span<const float>, std::span<float>,
                        std::uint32_t);
    std::vector<std::pair<const char*, Fn>> builds = {
        {"sse4", &matvec_batch_sse4_q8k}};
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
    if (locus::sys::detect().avx) {
        builds.push_back({"sse4_avx", &sse4_avx::matvec_batch_sse4_q8k});
    }
#endif
    for (const Q& q :
         {Q{"q8_0", locus::gguf::TensorType::kQ8_0, 32, 34, 0},
          Q{"q4_k", locus::gguf::TensorType::kQ4_K, 256, 144, 0},
          Q{"q6_k", locus::gguf::TensorType::kQ6_K, 256, 210, 208}}) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / q.block) *
                                 q.bytes);
        for (auto& b : w) {
            b = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / q.bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(w.data() + bl * q.bytes + q.d_off, &d, 2);
        }
        const Mat m{q.type, w.data(), rows, cols};
        std::vector<float> out(std::size_t{rows} * n);
        for (const auto& [build, fn] : builds) {
            fn(m, x, out, n);  // warm
            const auto t0 = std::chrono::steady_clock::now();
            for (std::uint32_t r = 0; r < reps; ++r) {
                fn(m, x, out, n);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              reps;
            WARN(build << " " << q.name << " " << rows << " x " << cols
                       << ", " << n << " tokens: " << ms << " ms per call");
        }
    }
    SUCCEED();
}
#endif

// The Orpheus 3B Q4_K_M decode matvecs on the Metal backend's kernels
// (i#866), one shape at a time, repeated in one batch, with their
// effective bandwidth: the numbers to set against the Vulkan bench's
// (i#784) on the same machine. Random weights.
TEST_CASE("bench: metal decode matvecs at the orpheus shapes",
          "[.][bench][metal]") {
    namespace mb = locus::backend::metal;
    if (!mb::Context::usable()) {
        SKIP("no Metal device");
    }
    using TT = locus::gguf::TensorType;
    struct Shape {
        const char* name;
        TT type;
        std::uint32_t rows, cols;
        std::size_t block_bytes, d_off;
        int dmin_off;
    };
    const Shape shapes[] = {
        {"q4_k attn_q/o   ", TT::kQ4_K, 3072, 3072, 144, 0, 2},
        {"q4_k attn_k/v   ", TT::kQ4_K, 1024, 3072, 144, 0, 2},
        {"q4_k ffn_gate/up", TT::kQ4_K, 8192, 3072, 144, 0, 2},
        {"q4_k ffn_down   ", TT::kQ4_K, 3072, 8192, 144, 0, 2},
        {"q6_k attn_v     ", TT::kQ6_K, 1024, 3072, 210, 208, -1},
        {"q6_k ffn_down   ", TT::kQ6_K, 3072, 8192, 210, 208, -1},
        {"q6_k head speech", TT::kQ6_K, 28682, 3072, 210, 208, -1},
        {"q6_k head full  ", TT::kQ6_K, 156940, 3072, 210, 208, -1},
    };
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const Shape& sh : shapes) {
        auto w = make_kquant(sh.rows, sh.cols, sh.block_bytes, sh.d_off,
                             sh.dmin_off, 9);
        const Mat m{sh.type, w.data(), sh.rows, sh.cols};
        std::vector<float> x(sh.cols), out(sh.rows);
        for (auto& v : x) {
            v = dist(rng);
        }
        // About 2 GB of weight reads a batch, at least 16 copies.
        const auto reps = static_cast<std::uint32_t>(std::max<std::size_t>(
            16, (std::size_t{2} << 30) / w.size()));
        mb::matvec_repeat(m, x, out, reps);  // upload, warm
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            best = std::min(best, mb::matvec_repeat(m, x, out, reps));
        }
        WARN(sh.name << " " << sh.rows << " x " << sh.cols << ": "
                     << best * 1e3 << " us, "
                     << static_cast<double>(w.size()) / (best * 1e6)
                     << " GB/s (" << reps << " copies)");
    }
    mb::drop_weights();
    SUCCEED();
}

// i#1643: dense::attention on the CPU backend against the CUDA image
// ops (cuda_attention: slots made, written, read back and freed each
// call), best of 5, at encoder and per-op DiT shapes: CLIP's 77 tokens
// x 12 heads of 64, PixArt's 120 caption rows x 16 of 72, FLUX.1's T5
// 512 x 64 of 64, a 1024-token DiT x 24 of 128.
TEST_CASE("bench: dense attention cpu vs cuda", "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    std::mt19937 rng(1643);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto& cpu = best_backend().ops;
    const auto& gpu = cuda_image_ops();
    for (const auto& [n, heads, hd] :
         {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{77, 12,
                                                                  64},
          {120, 16, 72}, {512, 64, 64}, {1024, 24, 128}}) {
        const std::size_t sz = std::size_t{n} * heads * hd;
        std::vector<float> q(sz), k(sz), v(sz), out(sz);
        for (auto* p : {&q, &k, &v}) {
            for (auto& e : *p) e = dist(rng);
        }
        double best[2] = {1e300, 1e300};
        for (int leg = 0; leg < 2; ++leg) {
            const Ops& op = leg == 0 ? cpu : gpu;
            locus::image::dense::attention(op, q, n, k, v, n, heads, hd,
                                           out);  // warm up
            for (int it = 0; it < 5; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                locus::image::dense::attention(op, q, n, k, v, n, heads, hd,
                                               out);
                const std::chrono::duration<double, std::milli> dt =
                    std::chrono::steady_clock::now() - t0;
                best[leg] = std::min(best[leg], dt.count());
            }
        }
        WARN("dense attention " << n << " tokens x " << heads << " x " << hd
                                << ": cpu " << best[0] << " ms, cuda "
                                << best[1] << " ms");
    }
    SUCCEED();
}

// Per-type CUDA matvec time for the IQ quants on a 4096 x 4096 weight
// (fully resident). The wall time includes the per-call copies and
// sync; run it under nsys for kernel-only times. Random bytes with a
// small f16 at offset 0: values are meaningless, only the time counts.
TEST_CASE("bench: cuda iq matvec", "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    struct Q {
        TT type;
        const char* name;
        std::uint32_t block;  // weights per block
        std::size_t bytes;    // bytes per block
    };
    const std::uint32_t rows = 4096, cols = 4096;
    std::mt19937 rng(13);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols), out(rows);
    for (auto& v : x) {
        v = dist(rng);
    }
    const int iters = 50;
    for (const Q& q : {Q{TT::kQ8_0, "Q8_0", 32, 34},
                       Q{TT::kQ4_K, "Q4_K", 256, 144},
                       Q{TT::kIQ4_XS, "IQ4_XS", 256, 136},
                       Q{TT::kIQ4_NL, "IQ4_NL", 32, 18},
                       Q{TT::kIQ3_XXS, "IQ3_XXS", 256, 98},
                       Q{TT::kIQ3_S, "IQ3_S", 256, 110},
                       Q{TT::kIQ2_XXS, "IQ2_XXS", 256, 66},
                       Q{TT::kIQ2_XS, "IQ2_XS", 256, 74},
                       Q{TT::kIQ2_S, "IQ2_S", 256, 82},
                       Q{TT::kIQ1_S, "IQ1_S", 256, 50},
                       Q{TT::kIQ1_M, "IQ1_M", 256, 56}}) {
        const std::size_t nblk =
            static_cast<std::size_t>(rows) * (cols / q.block);
        std::vector<std::byte> w(nblk * q.bytes);
        for (auto& b : w) {
            b = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < nblk; ++bl) {
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(w.data() + bl * q.bytes, &d, 2);
        }
        Mat m{q.type, w.data(), rows, cols};
        cuda_pool_reset();
        const double ns = time_matvec(&matvec_cuda, m, x, out, iters);
        WARN("cuda " << q.name << " 4096x4096: " << ns / 1000.0
                     << " us per matvec, "
                     << static_cast<double>(w.size()) / ns << " GB/s");
    }
    SUCCEED();
}

// i#1642: BF16 and F16 image-DiT linears (FLUX.2's width 3072) at DiT
// token counts through cuda_linear_tokens, best of 5. Run once as is
// (the GEMM from 32 tokens) and once with LOCUS_CUDA_GEMM=0 (the batch
// kernel, the path before i#1642): the switch is read once a process.
TEST_CASE("bench: cuda bf16 / f16 linear tokens at DiT shapes",
          "[.][bench][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    using TT = locus::gguf::TensorType;
    std::mt19937 rng(1642);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    WARN("LOCUS_CUDA_GEMM " << (cuda_prefill_gemm_on() ? "on" : "off"));
    for (const auto& [rows, cols] :
         {std::pair<std::uint32_t, std::uint32_t>{3072, 3072},
          {9216, 3072}, {3072, 9216}}) {
        for (const TT t : {TT::kBF16, TT::kF16}) {
            std::vector<std::byte> w(std::size_t{rows} * cols * 2);
            for (std::size_t i = 0; i < w.size(); i += 2) {
                const float f = 0.05f * dist(rng);
                std::uint16_t h;
                if (t == TT::kF16) {
                    h = f32_to_f16(f);
                } else {
                    std::uint32_t u;
                    std::memcpy(&u, &f, 4);
                    h = static_cast<std::uint16_t>(u >> 16);
                }
                std::memcpy(w.data() + i, &h, 2);
            }
            const Mat m{t, w.data(), rows, cols};
            cuda_pool_reset();
            for (const std::uint32_t n : {256u, 1024u, 4096u}) {
                std::vector<float> x(std::size_t{n} * cols),
                    out(std::size_t{n} * rows);
                for (auto& v : x) v = dist(rng);
                cuda_linear_tokens(m, x, n, out);  // upload, warm up
                double best = 1e300;
                for (int it = 0; it < 5; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    cuda_linear_tokens(m, x, n, out);
                    const std::chrono::duration<double, std::milli> dt =
                        std::chrono::steady_clock::now() - t0;
                    best = std::min(best, dt.count());
                }
                WARN((t == TT::kBF16 ? "BF16 " : "F16 ")
                     << rows << "x" << cols << " n " << n << ": " << best
                     << " ms");
            }
        }
    }
    cuda_pool_reset();
    SUCCEED();
}

// i#1198: the CPU prefill attention proper for one layer of Qwen2.5
// (14 query heads, 2 KV heads, head size 64) over 512 tokens, in the
// CPU prefill's 64-token chunks and in one 512-token call; best of 5.
TEST_CASE("bench: qwen2.5 prefill attention (512 tokens)",
          "[.][bench]") {
    constexpr std::uint32_t heads = 14, kv_heads = 2, hd = 64, n_pos = 512,
                            group = heads / kv_heads;
    constexpr std::size_t kv_dim = std::size_t{kv_heads} * hd;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> k(std::size_t{n_pos} * kv_dim),
        v(std::size_t{n_pos} * kv_dim), q(std::size_t{n_pos} * heads * hd),
        out(std::size_t{n_pos} * heads * hd);
    for (auto* buf : {&k, &v, &q}) {
        for (auto& x : *buf) {
            x = d(rng);
        }
    }
    for (const std::uint32_t chunk : {64u, 512u}) {
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (std::uint32_t base = 0; base < n_pos; base += chunk) {
                const std::uint32_t n = std::min(chunk, n_pos - base);
                const std::size_t off = std::size_t{base} * heads * hd;
                locus::model::gqa_attend_batch(
                    q.data() + off, out.data() + off,
                    std::size_t{heads} * hd, n, base, heads, hd, group,
                    0.125f,
                    [&](std::uint32_t p) { return k.data() + p * kv_dim; },
                    [&](std::uint32_t p) { return v.data() + p * kv_dim; });
            }
            best = std::min(best, std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count());
        }
        WARN("qwen2.5 attention, one layer, 512 tokens, chunk " << chunk
             << ": " << best * 1e3 << " ms");
    }
    SUCCEED();
}

// i#1349: the FMA build's batched attention (NEON, or AVX2 + FMA) for
// one layer of Llama 3.2 1B over a 2048-token prompt in the CPU
// prefill's 64-token chunks. Best of 3.
TEST_CASE("bench: cpu prefill attention fma", "[.][bench]") {
    if (!locus::model::attend_fma_cpu()) {
        SKIP("no FMA build here");
    }
    constexpr std::uint32_t heads = 32, kv_heads = 8, hd = 64,
                            group = heads / kv_heads, chunk = 64,
                            n_pos = 2048;
    constexpr std::size_t kv_dim = std::size_t{kv_heads} * hd;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> k(std::size_t{n_pos} * kv_dim),
        v(std::size_t{n_pos} * kv_dim), q(std::size_t{chunk} * heads * hd),
        out(std::size_t{chunk} * heads * hd);
    for (auto* buf : {&k, &v, &q}) {
        for (auto& x : *buf) {
            x = d(rng);
        }
    }
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t base = 0; base < n_pos; base += chunk) {
            locus::model::gqa_attend_batch(
                q.data(), out.data(), std::size_t{heads} * hd, chunk, base,
                heads, hd, group, 0.125f,
                [&](std::uint32_t p) { return k.data() + p * kv_dim; },
                [&](std::uint32_t p) { return v.data() + p * kv_dim; },
                locus::model::AttendIsa::kFma);
        }
        best = std::min(best, std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count());
    }
    WARN("fma prefill attention, one layer, 2048 positions: "
         << best * 1e3 << " ms");
    SUCCEED();
}

// i#701: the CPU prefill attention proper (scores, softmax, value sums;
// no projections) for one layer of Llama 3.2 1B (32 query heads, 8 KV
// heads, head size 64) over a whole prompt, in the 64-token chunks the
// CPU prefill feeds gqa_attend_batch. Multiply by the layer count for a
// model's share.
TEST_CASE("bench: cpu prefill attention per layer", "[.][bench]") {
    constexpr std::uint32_t heads = 32, kv_heads = 8, hd = 64,
                            group = heads / kv_heads, chunk = 64;
    constexpr std::size_t kv_dim = std::size_t{kv_heads} * hd;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (const std::uint32_t n_pos : {2177u, 8702u}) {
        std::vector<float> k(std::size_t{n_pos} * kv_dim),
            v(std::size_t{n_pos} * kv_dim),
            q(std::size_t{chunk} * heads * hd),
            out(std::size_t{chunk} * heads * hd);
        for (auto* buf : {&k, &v, &q}) {
            for (auto& x : *buf) {
                x = d(rng);
            }
        }
        // The 4-wide build, then (on an AVX CPU) the 8-wide one.
        for (const bool off : {true, false}) {
            locus::model::attend_avx_off() = off;
            if (!off && !locus::model::attend_avx()) {
                break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (std::uint32_t base = 0; base < n_pos; base += chunk) {
                const std::uint32_t n = std::min(chunk, n_pos - base);
                locus::model::gqa_attend_batch(
                    q.data(), out.data(), std::size_t{heads} * hd, n, base,
                    heads, hd, group, 0.125f,
                    [&](std::uint32_t p) { return k.data() + p * kv_dim; },
                    [&](std::uint32_t p) { return v.data() + p * kv_dim; });
            }
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            WARN((off ? "4-wide" : "avx") << " prefill attention, one layer, "
                                          << n_pos << " positions: " << s
                                          << " s");
        }
        locus::model::attend_avx_off() = false;
    }
    // The softmax's share: one row per (query head, position) as the
    // prefill runs it, timed on 1/64 of the 8,702-position rows on one
    // thread and scaled to the layer and the pool; the std::exp loop
    // first, then softmax_inplace, the polynomial one (i#705, i#1244).
    const auto exp_softmax = [](std::span<float> x) {
        float mx = x[0];
        for (float v : x) mx = std::max(mx, v);
        float sum = 0.0f;
        for (float& v : x) {
            v = std::exp(v - mx);
            sum += v;
        }
        for (float& v : x) v /= sum;
    };
    for (const bool fast : {false, true}) {
        constexpr std::uint32_t n_pos = 8702, sample = 64;
        std::vector<float> row(n_pos);
        double total = 0.0;
        for (std::uint32_t p = 0; p < n_pos; p += sample) {
            for (std::uint32_t i = 0; i <= p; ++i) {
                row[i] = d(rng);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (std::uint32_t h = 0; h < heads; ++h) {
                if (fast) {
                    locus::backend::softmax_inplace({row.data(), p + 1});
                } else {
                    exp_softmax({row.data(), p + 1});
                }
            }
            total += std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
        }
        const double threads =
            static_cast<double>(locus::model::mt_fanout());
        WARN((fast ? "fast " : "") << "softmax share, one layer, 8702 "
             << "positions: about " << total * sample / threads << " s on "
             << threads << " threads");
    }
    SUCCEED();
}

// i#285: what the HTTP metrics add to each answered request: the route
// lookup (the server's 11 routes, the path last in the list) and one
// record() (a code count, three histogram observations).
TEST_CASE("bench: http metrics per request", "[.][bench]") {
    locus::http::HttpMetrics m({"/metrics", "/health", "/v1/models",
                                "/v1/models/", "/v1/completions",
                                "/v1/chat/completions", "/v1/messages",
                                "/v1/responses", "/v1/embeddings",
                                "/v1/audio/speech",
                                "/v1/images/generations"});
    constexpr int kN = 1'000'000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kN; ++i) {
        m.record(m.route("/v1/images/generations"), 200, 1234,
                 static_cast<std::uint64_t>(i), 5'000'000);
    }
    const double ns = std::chrono::duration<double, std::nano>(
                          std::chrono::steady_clock::now() - t0)
                          .count() /
                      kN;
    WARN("http metrics: " << ns << " ns per request (route + record)");
    REQUIRE(m.at(m.route("/v1/images/generations")).seconds.snapshot()
                .count == static_cast<std::uint64_t>(kN));
}

// The decode matvecs of Orpheus 3B Q4_K_M (Llama 3.2 3B) one kernel at
// a time on Vulkan (i#784): each shape repeated in one batch, as a
// decode step chains them, with its effective bandwidth. Random
// weights; the time depends only on the type and shape.
TEST_CASE("bench: vulkan decode matvecs at the orpheus shapes",
          "[.][bench][vulkan]") {
    if (!vulkan_backend_usable()) {
        SKIP("no Vulkan device");
    }
    using TT = locus::gguf::TensorType;
    struct Shape {
        const char* name;
        TT type;
        std::uint32_t rows, cols;
        std::size_t block_bytes, d_off;
        int dmin_off;
    };
    const Shape shapes[] = {
        {"q4_k attn_q/o   ", TT::kQ4_K, 3072, 3072, 144, 0, 2},
        {"q4_k attn_k/v   ", TT::kQ4_K, 1024, 3072, 144, 0, 2},
        {"q4_k ffn_gate/up", TT::kQ4_K, 8192, 3072, 144, 0, 2},
        {"q4_k ffn_down   ", TT::kQ4_K, 3072, 8192, 144, 0, 2},
        {"q6_k attn_v     ", TT::kQ6_K, 1024, 3072, 210, 208, -1},
        {"q6_k ffn_down   ", TT::kQ6_K, 3072, 8192, 210, 208, -1},
        {"q6_k head speech", TT::kQ6_K, 28682, 3072, 210, 208, -1},
        {"q6_k head full  ", TT::kQ6_K, 156940, 3072, 210, 208, -1},
    };
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const Shape& sh : shapes) {
        auto w = make_kquant(sh.rows, sh.cols, sh.block_bytes, sh.d_off,
                             sh.dmin_off, 9);
        const Mat m{sh.type, w.data(), sh.rows, sh.cols};
        std::vector<float> x(sh.cols), out(sh.rows), ref(sh.rows);
        for (auto& v : x) {
            v = dist(rng);
        }
        matvec_vulkan(m, x, ref);  // uploads the weight
        // About 2 GB of weight reads a batch, at least 16 copies.
        const auto reps = static_cast<std::uint32_t>(std::max<std::size_t>(
            16, (std::size_t{2} << 30) / w.size()));
        vulkan_matvec_repeat(m, x, out, reps);  // warm
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            best = std::min(best, vulkan_matvec_repeat(m, x, out, reps));
        }
        REQUIRE(out == ref);
        WARN(sh.name << " " << sh.rows << " x " << sh.cols << ": " << best * 1e3
                     << " us, "
                     << static_cast<double>(w.size()) / (best * 1e6)
                     << " GB/s (" << reps << " copies)");
        // The pool is keyed by pointer, and the next shape's weights may
        // take this vector's freed address (i#1039).
        vulkan_release_weights(w.data(), w.size());
    }
    SUCCEED();
}

// i#982: one LTX-Video 2B DiT step on the CPU, stage by stage, from its
// shapes alone (random BF16 weights, as the converter keeps them): 28
// blocks of width 2048 (32 heads of 64), FFN 8192, 128 text tokens.
// LOCUS_BENCH_TOKENS sets the latent tokens (default 1440: 512 x 320,
// 65 frames). Each stage's best of two runs, times its count a step.
// The norms, RoPE and GELU passes are not timed (elementwise).
TEST_CASE("bench: ltxv dit step stages on the cpu", "[.][bench][ltxv]") {
    namespace dense = locus::image::dense;
    using TT = locus::gguf::TensorType;
    const auto& be = best_backend();
    const auto& op = be.ops;
    const char* env = std::getenv("LOCUS_BENCH_TOKENS");
    const std::uint32_t n = env != nullptr ? std::stoul(env) : 1440;
    constexpr std::uint32_t w = 2048, ffn = 8192, n_text = 128, heads = 32,
                            hd = 64, blocks = 28;
    std::mt19937 rng(982);
    std::uniform_real_distribution<float> d(-0.05f, 0.05f);
    const auto bf16 = [&](std::size_t count) {
        std::vector<std::uint16_t> v(count);
        for (auto& h : v) {
            const float f = d(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, sizeof u);
            h = static_cast<std::uint16_t>(u >> 16);
        }
        return v;
    };
    const auto f32 = [&](std::size_t count) {
        std::vector<float> v(count);
        for (auto& f : v) {
            f = d(rng);
        }
        return v;
    };
    const auto w_sq = bf16(std::size_t{w} * w);
    const auto w_up = bf16(std::size_t{ffn} * w);
    const auto w_dn = bf16(std::size_t{w} * ffn);
    const auto x = f32(std::size_t{n} * ffn);
    std::vector<float> out(std::size_t{n} * ffn);
    const auto best_of_2 = [](const auto& fn) {
        double best = 1e300;
        for (int rep = 0; rep < 2; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            best = std::min(
                best, std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count());
        }
        return best;
    };
    const auto lin = [&](const std::vector<std::uint16_t>& wv,
                         std::uint32_t rows, std::uint32_t cols,
                         std::uint32_t tokens) {
        const Mat m{TT::kBF16, reinterpret_cast<const std::byte*>(wv.data()),
                    rows, cols};
        return best_of_2([&] {
            dense::linear(op, m, {}, {x.data(), std::size_t{tokens} * cols},
                          tokens, {out.data(), std::size_t{tokens} * rows});
        });
    };
    const auto att = [&](std::uint32_t nk) {
        return best_of_2([&] {
            dense::attention(op, {x.data(), std::size_t{n} * w}, n,
                             {x.data(), std::size_t{nk} * w},
                             {x.data(), std::size_t{nk} * w}, nk, heads, hd,
                             {out.data(), std::size_t{n} * w});
        });
    };
    struct Stage {
        const char* name;
        double s;
        int per_block;
    };
    const Stage stages[] = {
        {"linear 2048x2048, latent (q k v o, cross q o)", lin(w_sq, w, w, n), 6},
        {"linear 2048x2048, text (cross k v)", lin(w_sq, w, w, n_text), 2},
        {"linear ffn up 8192x2048", lin(w_up, ffn, w, n), 1},
        {"linear ffn down 2048x8192", lin(w_dn, w, ffn, n), 1},
        {"self attention", att(n), 1},
        {"cross attention", att(n_text), 1},
    };
    double step = 0;
    for (const Stage& s : stages) {
        const double total = s.s * s.per_block * blocks;
        step += total;
        WARN(be.name << ": " << s.name << ": " << s.s << " s once, "
                     << total << " s a step");
    }
    WARN(be.name << ": " << n << " latent tokens: about " << step
                 << " s a step (the timed stages)");
    SUCCEED();
}

// i#782: one Qwen2.5-0.5B layer's seven prefill matmuls (Q8_0, random
// weights) through model::matvec_batch, as prefill runs them. Run it
// with and without LOCUS_CPU_FAST=1 to compare the CPU kernels with
// Accelerate's sgemm; LOCUS_BENCH_TOKENS sets the batch (default 512).
TEST_CASE("bench: qwen2.5-0.5b layer matmuls on the cpu",
          "[.][bench][accelerate]") {
    const auto& be = best_backend();
    const char* env = std::getenv("LOCUS_BENCH_TOKENS");
    const std::uint32_t n = env != nullptr ? std::stoul(env) : 512;
    std::mt19937 rng(782);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const auto q8 = [&](std::uint32_t rows, std::uint32_t cols) {
        std::vector<std::byte> w(std::size_t{rows} * (cols / 32) * 34);
        for (std::size_t b = 0; b < w.size() / 34; ++b) {
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(w.data() + b * 34, &d, 2);
            for (int i = 0; i < 32; ++i) {
                w[b * 34 + 2 + i] =
                    static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
            }
        }
        return w;
    };
    struct Shape {
        const char* name;
        std::uint32_t rows, cols;
    };
    const Shape shapes[] = {{"q", 896, 896},     {"k", 128, 896},
                            {"v", 128, 896},     {"o", 896, 896},
                            {"gate", 4864, 896}, {"up", 4864, 896},
                            {"down", 896, 4864}};
    std::vector<float> x(std::size_t{n} * 4864), out(std::size_t{n} * 4864);
    for (auto& v : x) {
        v = xd(rng);
    }
    double layer = 0;
    for (const Shape& s : shapes) {
        const auto w = q8(s.rows, s.cols);
        const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), s.rows, s.cols};
        double best = 1e300;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            locus::model::matvec_batch(be.ops, m,
                                       {x.data(), std::size_t{n} * s.cols},
                                       {out.data(), std::size_t{n} * s.rows},
                                       n);
            best = std::min(best, std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count());
        }
        layer += best;
        WARN(be.name << " " << s.name << " " << s.rows << "x" << s.cols
                     << ", " << n << " tokens: " << best * 1e3 << " ms");
    }
    WARN(be.name << (cpu_fast() ? " (LOCUS_CPU_FAST)" : "") << ": a layer's "
                 << "matmuls " << layer * 1e3 << " ms, 24 layers "
                 << layer * 24e3 << " ms, " << n / (layer * 24)
                 << " tok/s");
    SUCCEED();
}
