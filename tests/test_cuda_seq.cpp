// CudaSeq (i#1608): each op against a CPU reference, on rows with an
// offset and a stride past their width, as the metal::Seq test does.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/image/dense.hpp"

namespace {

using locus::backend::CudaSeq;
using locus::backend::Mat;
using locus::gguf::TensorType;

/** rows x cols weights of type t (F32, BF16, F16, Q8_0 or Q5_K): random
 *  values, or random bytes with small block scales. */
std::vector<std::byte> seq_weights(TensorType t, std::uint32_t rows,
                                   std::uint32_t cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    const std::size_t count = std::size_t{rows} * cols;
    if (t == TensorType::kF32) {
        std::vector<std::byte> b(count * 4);
        for (std::size_t i = 0; i < count; ++i) {
            const float f = d(rng);
            std::memcpy(b.data() + i * 4, &f, 4);
        }
        return b;
    }
    if (t == TensorType::kBF16 || t == TensorType::kF16) {
        std::vector<std::byte> b(count * 2);
        for (std::size_t i = 0; i < count; ++i) {
            const float f = d(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, 4);
            const std::uint16_t h = t == TensorType::kBF16
                                        ? static_cast<std::uint16_t>(u >> 16)
                                        : locus::backend::f32_to_f16(f);
            std::memcpy(b.data() + i * 2, &h, 2);
        }
        return b;
    }
    // Q8_0: 32 per 34-byte block, scale at 0; Q5_K: 256 per 176 bytes,
    // d at 0 and dmin at 2.
    const bool q8 = t == TensorType::kQ8_0;
    const std::uint32_t elems = q8 ? 32 : 256, bytes = q8 ? 34 : 176;
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<std::byte> w(std::size_t{rows} * (cols / elems) * bytes);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte(rng));
    }
    const std::uint16_t dd = locus::backend::f32_to_f16(0.01f);
    const std::uint16_t dmin = locus::backend::f32_to_f16(0.005f);
    for (std::size_t at = 0; at < w.size(); at += bytes) {
        std::memcpy(w.data() + at, &dd, 2);
        if (!q8) {
            std::memcpy(w.data() + at + 2, &dmin, 2);
        }
    }
    return w;
}

}  // namespace

TEST_CASE("CudaSeq ops match CPU references", "[cuda]") {
    if (!CudaSeq::available()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    locus::backend::cuda_pool_reset();
    std::mt19937 rng(1608);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto rnd = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(rng);
        }
        return v;
    };
    const auto near = [](float a, double b) {
        return a == Catch::Approx(b).margin(1e-4).epsilon(1e-4);
    };
    // Rows with an offset and a stride past their width; 45 rows run
    // the prefill GEMM where a type has one (32 or more).
    const std::uint32_t n = 45, d = 256, off = 8, st = d + 12;
    const std::size_t slot_n = off + std::size_t{n} * st;
    const std::vector<float> x = rnd(slot_n), y = rnd(slot_n);
    CudaSeq q;
    for (CudaSeq::Slot s = 0; s < 6; ++s) {
        q.reserve(s, slot_n);
    }
    const CudaSeq::Rows xr{0, off, st}, yr{1, off, st}, orr{2, off, st};
    const auto at = [&](std::uint32_t t, std::uint32_t i) {
        return off + std::size_t{t} * st + i;
    };
    std::vector<float> got(slot_n);

    SECTION("linear with a bias, packed and strided outputs") {
        // Q8_0 and Q5_K: the GEMM (its own sum order); BF16: the batch
        // kernel; F32: the per-token kernel.
        for (const TensorType ty : {TensorType::kQ8_0, TensorType::kQ5_K,
                                    TensorType::kBF16, TensorType::kF32}) {
            for (const std::uint32_t pad : {0u, 4u}) {
                CAPTURE(static_cast<int>(ty), pad);
                const std::uint32_t rows = 200;
                const auto wv = seq_weights(ty, rows, d, 5);
                const Mat w{ty, wv.data(), rows, d};
                locus::backend::cuda_pool_reset();  // as below
                const auto b = rnd(rows);
                q.write(0, 0, x);
                q.linear(w, b, xr, CudaSeq::Rows{2, pad, rows + pad}, n);
                q.read(2, 0, got);
                std::vector<float> want(rows);
                for (std::uint32_t t = 0; t < n; ++t) {
                    locus::backend::matvec(w, {x.data() + at(t, 0), d}, want);
                    double ss = 0.0;
                    for (const float v : want) {
                        ss += double(v) * v;
                    }
                    // Within 1e-4 of the token's output RMS: a sum order
                    // moves a result by far less, a wrong row by about 1.
                    const double tol = 1e-4 * std::sqrt(ss / rows) + 1e-5;
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        const float g =
                            got[pad + std::size_t{t} * (rows + pad) + r];
                        REQUIRE(std::abs(double(g) - (want[r] + b[r])) <=
                                tol);
                    }
                }
            }
        }
    }
    SECTION("linear_add scales onto the output") {
        const std::uint32_t rows = 64;
        const auto wv = seq_weights(TensorType::kBF16, rows, d, 6);
        const Mat w{TensorType::kBF16, wv.data(), rows, d};
        locus::backend::cuda_pool_reset();
        q.write(0, 0, x);
        q.write(2, 0, y);
        q.linear_add(w, xr, orr, n, 0.5f);
        q.read(2, 0, got);
        std::vector<float> want(rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            locus::backend::matvec(w, {x.data() + at(t, 0), d}, want);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(near(got[at(t, r)], y[at(t, r)] + 0.5 * want[r]));
            }
        }
    }
    SECTION("linear_add on a LoRA rank below 32") {
        // B is (rows x rank), from packed rank-wide rows; an odd rank of
        // a 16-bit type has no device kernel, so it takes the CPU path.
        const std::uint32_t rows = 72;
        for (const TensorType ty :
             {TensorType::kF32, TensorType::kF16, TensorType::kBF16}) {
            for (const std::uint32_t rank : {2u, 3u, 16u}) {
                CAPTURE(static_cast<int>(ty), rank);
                const auto wv = seq_weights(ty, rows, rank, rank + 7);
                const Mat w{ty, wv.data(), rows, rank};
                // The pool keys a weight by its host address, which the
                // next vector may reuse (F16 and BF16 at one rank are
                // the same size): drop the last weight's page.
                locus::backend::cuda_pool_reset();
                q.write(0, 0, x);
                q.write(2, 0, y);
                q.linear_add(w, {0, off, rank}, orr, n, 0.75f);
                q.read(2, 0, got);
                std::vector<float> want(rows);
                for (std::uint32_t t = 0; t < n; ++t) {
                    locus::backend::matvec(
                        w, {x.data() + off + std::size_t{t} * rank, rank},
                        want);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        REQUIRE(near(got[at(t, r)],
                                     y[at(t, r)] + 0.75 * want[r]));
                    }
                }
            }
        }
    }
    SECTION("ln_mod and layer_norm and rms_norm") {
        const auto mod = rnd(2 * d);
        const auto w = rnd(d), b = rnd(d);
        q.write(0, 0, x);
        q.write(3, 0, mod);
        for (const bool affine : {false, true}) {
            CAPTURE(affine);
            if (affine) {
                q.layer_norm(xr, orr, n, d, w, b, 1e-6f);
            } else {
                q.ln_mod(xr, orr, n, d, 3, 0, d, 1e-6f);
            }
            q.read(2, 0, got);
            for (std::uint32_t t = 0; t < n; ++t) {
                double mean = 0, var = 0;
                for (std::uint32_t i = 0; i < d; ++i) {
                    mean += x[at(t, i)];
                }
                mean /= d;
                for (std::uint32_t i = 0; i < d; ++i) {
                    var += (x[at(t, i)] - mean) * (x[at(t, i)] - mean);
                }
                const double inv = 1.0 / std::sqrt(var / d + 1e-6);
                for (std::uint32_t i = 0; i < d; ++i) {
                    const double ln = (x[at(t, i)] - mean) * inv;
                    const double want = affine ? ln * w[i] + b[i]
                                               : ln * (1 + mod[d + i]) + mod[i];
                    REQUIRE(near(got[at(t, i)], want));
                }
            }
        }
        q.rms_norm(xr, orr, n, d, 3, 0, d, 1e-6f);
        q.read(2, 0, got);
        for (std::uint32_t t = 0; t < n; ++t) {
            double ss = 0;
            for (std::uint32_t i = 0; i < d; ++i) {
                ss += x[at(t, i)] * x[at(t, i)];
            }
            const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
            for (std::uint32_t i = 0; i < d; ++i) {
                REQUIRE(near(got[at(t, i)],
                             x[at(t, i)] * inv * mod[d + i] + mod[i]));
            }
        }
        // In place (x == out), as the forwards call it.
        q.write(0, 0, x);
        q.rms_norm(xr, xr, n, d, 3, 0, d, 1e-6f);
        q.read(0, 0, got);
        for (std::uint32_t i = 0; i < d; ++i) {
            double ss = 0;
            for (std::uint32_t k = 0; k < d; ++k) {
                ss += x[at(0, k)] * x[at(0, k)];
            }
            const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
            REQUIRE(near(got[at(0, i)],
                         x[at(0, i)] * inv * mod[d + i] + mod[i]));
        }
    }
    SECTION("head_norm_rope in both pairings") {
        const std::uint32_t row0 = 3;
        // Interleaved pairs on 4 heads of 64; rotate-half on 2 of 128.
        for (const auto& [heads, hd, half] :
             {std::tuple<std::uint32_t, std::uint32_t, bool>{4, 64, false},
              {2, 128, true}}) {
            CAPTURE(heads, hd, half);
            const auto norm = rnd(hd);
            const auto cs = rnd(std::size_t{row0 + n} * hd);
            const auto sn = rnd(cs.size());
            q.reserve(4, cs.size());
            q.reserve(5, cs.size());
            q.write(0, 0, x);
            q.write(4, 0, cs);
            q.write(5, 0, sn);
            q.head_norm_rope(xr, n, heads, hd, norm, 4, 5, row0, 1e-6f, half);
            q.read(0, 0, got);
            for (std::uint32_t t = 0; t < n; ++t) {
                for (std::uint32_t h = 0; h < heads; ++h) {
                    const std::size_t a0 = at(t, h * hd);
                    double ss = 0;
                    for (std::uint32_t i = 0; i < hd; ++i) {
                        ss += x[a0 + i] * x[a0 + i];
                    }
                    const double inv = 1.0 / std::sqrt(ss / hd + 1e-6);
                    const std::size_t tab = std::size_t{row0 + t} * hd;
                    for (std::uint32_t p = 0; p < hd / 2; ++p) {
                        const std::uint32_t i0 = half ? p : 2 * p;
                        const std::uint32_t i1 = half ? p + hd / 2 : 2 * p + 1;
                        const double x0 = x[a0 + i0] * inv * norm[i0];
                        const double x1 = x[a0 + i1] * inv * norm[i1];
                        REQUIRE(near(got[a0 + i0],
                                     x0 * cs[tab + i0] - x1 * sn[tab + i0]));
                        REQUIRE(near(got[a0 + i1],
                                     x1 * cs[tab + i1] + x0 * sn[tab + i1]));
                    }
                }
            }
        }
    }
    SECTION("gelu, add, gated_add and swiglu") {
        const auto gate = rnd(d + 5);
        q.reserve(3, gate.size());
        q.write(3, 0, gate);
        for (int op = 0; op < 5; ++op) {
            CAPTURE(op);
            q.write(0, 0, x);
            q.write(1, 0, y);
            if (op == 0) {
                q.gelu_tanh(xr, n, d);
            } else if (op == 1) {
                q.gelu_erf(xr, n, d);
            } else if (op == 2) {
                q.add(xr, yr, n, d);
            } else if (op == 3) {
                q.gated_add(xr, yr, n, d, 3, 5);
            } else {
                q.swiglu(xr, yr, n, d);
            }
            q.read(0, 0, got);
            for (std::uint32_t t = 0; t < n; ++t) {
                for (std::uint32_t i = 0; i < d; ++i) {
                    const double v = x[at(t, i)], w = y[at(t, i)];
                    const double u = 0.7978845608028654 *
                                     (v + 0.044715 * v * v * v);
                    const double want =
                        op == 0   ? 0.5 * v * (1 + std::tanh(u))
                        : op == 1 ? 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)))
                        : op == 2 ? v + w
                        : op == 3 ? v + gate[5 + i] * w
                                  : v / (1 + std::exp(-v)) * w;
                    REQUIRE(near(got[at(t, i)], want));
                }
            }
            // The stride's padding is untouched.
            REQUIRE(got[at(0, d)] == x[at(0, d)]);
        }
    }
    SECTION("bad operands throw") {
        CHECK_THROWS_AS(q.reserve(CudaSeq::kSlots, 4), std::invalid_argument);
        CHECK_THROWS_AS(q.gelu_tanh(CudaSeq::Rows{7, 0, d}, 1, d),
                        std::invalid_argument);  // slot 7 not reserved
        CHECK_THROWS_AS(q.add(CudaSeq::Rows{0, off, st}, yr, n + 1, d),
                        std::invalid_argument);  // past the slot
        const auto wv = seq_weights(TensorType::kF32, 4, d, 9);
        const Mat w{TensorType::kF32, wv.data(), 4, d};
        const std::vector<float> bad_bias(3);
        CHECK_THROWS_AS(q.linear(w, bad_bias, xr, orr, n),
                        std::invalid_argument);
    }
}

// The image paths run Q8_0 on f32 activations (i#1608): the 8-bit
// activation rule of the LLMs (i#1254) cost the FLUX.1 Kontext Q8_0 DiT
// its golden (e0 0.136 against a 0.09 bound; 0.058 on the M4). Below the
// GEMM size a CudaSeq Q8_0 linear matches the f32 CPU matvec as tightly
// as the other types, and the scope puts the rule back when it ends.
TEST_CASE("CudaSeq runs Q8_0 on f32 activations", "[cuda]") {
    if (!CudaSeq::available()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const bool before = locus::backend::cuda_q8_int8_on();
    {
        const locus::backend::CudaF32Activations scope;
        CHECK_FALSE(locus::backend::cuda_q8_int8_on());
        {
            const locus::backend::CudaF32Activations inner;
            CHECK_FALSE(locus::backend::cuda_q8_int8_on());
        }
        CHECK_FALSE(locus::backend::cuda_q8_int8_on());
    }
    CHECK(locus::backend::cuda_q8_int8_on() == before);

    std::mt19937 rng(16081);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // 5 rows: under the GEMM's 32, so the Q8_0 tile runs, which takes
    // 8-bit activations outside a scope. One large outlier per row, as
    // the DiTs' activations have.
    const std::uint32_t n = 5, d = 256, rows = 96;
    std::vector<float> x(std::size_t{n} * d);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        x[std::size_t{t} * d + 7 * t] = 400.0f;
    }
    const auto wv = seq_weights(TensorType::kQ8_0, rows, d, 11);
    const Mat w{TensorType::kQ8_0, wv.data(), rows, d};
    locus::backend::cuda_pool_reset();
    std::vector<float> got(std::size_t{n} * rows);
    {
        CudaSeq q;
        q.reserve(0, x.size());
        q.reserve(1, got.size());
        q.write(0, 0, x);
        q.linear(w, {}, CudaSeq::Rows{0, 0, d}, CudaSeq::Rows{1, 0, rows}, n);
        q.read(1, 0, got);
    }
    std::vector<float> want(rows);
    for (std::uint32_t t = 0; t < n; ++t) {
        locus::backend::matvec(w, {x.data() + std::size_t{t} * d, d}, want);
        double ss = 0.0;
        for (const float v : want) {
            ss += double(v) * v;
        }
        const double tol = 1e-4 * std::sqrt(ss / rows) + 1e-5;
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(std::abs(double(got[std::size_t{t} * rows + r]) -
                             want[r]) <= tol);
        }
    }
}

// i#1662: on a card the weight pool fills, a CudaSeq buffer that grows
// evicts cold pool pages (cuda_dev_alloc tries again after making
// room), and a linear still runs and matches the CPU.
TEST_CASE("CudaSeq makes room on a card the weight pool fills", "[cuda]") {
    if (!CudaSeq::available()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // Ballast: device buffers that fill the card past the pool, freed
    // at the end.
    struct Guard {
        std::vector<float*> ballast;
        ~Guard() {
            for (float* p : ballast) locus::backend::cuda_dev_free(p);
            locus::backend::cuda_pool_reset();
            locus::backend::cuda_pool_set_budget(0);
        }
    } guard;
    locus::backend::cuda_pool_reset();
    locus::backend::cuda_pool_set_budget(std::size_t{1} << 40);
    // 8 unpinned pool pages of 64 MB (F32 weights), then ballast in
    // 16 MB buffers until less than 160 MB is free: each buffer fits,
    // so nothing is evicted yet, and the pool's own budget cannot stop
    // the fill short of the card.
    const std::uint32_t wr = 2048, wc = 8192;
    std::vector<std::vector<float>> fill;
    // Heap weights get pages only when registered (i#1837).
    std::vector<locus::backend::PoolClaim> claims;
    std::vector<float> fx(wc, 0.5f), fo(wr);
    for (int i = 0; i < 8; ++i) {
        fill.emplace_back(std::size_t{wr} * wc, 0.001f);
        claims.emplace_back(fill.back().data(),
                            fill.back().size() * sizeof(float));
        const Mat fw{TensorType::kF32,
                     reinterpret_cast<const std::byte*>(fill.back().data()),
                     wr, wc};
        locus::backend::matvec_cuda(fw, fx, fo);
    }
    constexpr std::size_t kMB = std::size_t{1} << 20;
    while (locus::backend::cuda_free_bytes() > 160 * kMB) {
        // A plain cudaMalloc while it fits; no eviction on this path.
        float* p = locus::backend::cuda_dev_alloc(4 * kMB);  // 16 MB
        if (p == nullptr) break;
        guard.ballast.push_back(p);
    }
    REQUIRE(locus::backend::cuda_free_bytes() <= 160 * kMB);
    // Resident bytes, not pages: the Q8_0 weight joins the pool as a
    // small page while make_room evicts 64 MB ones.
    const std::size_t bytes = locus::backend::cuda_pool_resident().second;
    REQUIRE(locus::backend::cuda_pool_resident().first >= 4);

    std::mt19937 rng(1662);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::uint32_t n = 5, d = 256, rows = 96;
    std::vector<float> x(std::size_t{n} * d);
    for (auto& v : x) {
        v = dist(rng);
    }
    // Q8_0 runs on the device. Q3_K has no CUDA kernel, so it takes the
    // host fallback (the CPU engine's batched kernel on the thread
    // pool); both must match the scalar CPU matvec.
    const auto wv = seq_weights(TensorType::kQ8_0, rows, d, 12);
    const Mat w{TensorType::kQ8_0, wv.data(), rows, d};
    const locus::backend::PoolClaim w_claim(wv.data(), wv.size());
    // Q3_K: 256 per 110-byte block, the f16 scale d at byte 108.
    std::vector<std::byte> w3(std::size_t{rows} * (d / 256) * 110);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : w3) {
        b = static_cast<std::byte>(byte(rng));
    }
    const std::uint16_t d3 = locus::backend::f32_to_f16(0.01f);
    for (std::size_t at = 0; at < w3.size(); at += 110) {
        std::memcpy(w3.data() + at + 108, &d3, 2);
    }
    const Mat wq3{TensorType::kQ3_K, w3.data(), rows, d};
    std::vector<float> got(std::size_t{n} * rows);
    std::vector<float> got3(got.size());
    {
        CudaSeq q;
        // 256 MB: more than the 160 MB left free, so cuda_dev_alloc's
        // cudaMalloc fails and it makes room.
        REQUIRE_NOTHROW(q.reserve(2, std::size_t{64} << 20));
        q.reserve(0, x.size());
        q.reserve(1, got.size());
        q.write(0, 0, x);
        q.linear(w, {}, CudaSeq::Rows{0, 0, d}, CudaSeq::Rows{1, 0, rows}, n);
        q.read(1, 0, got);
        q.linear(wq3, {}, CudaSeq::Rows{0, 0, d}, CudaSeq::Rows{1, 0, rows},
                 n);
        q.read(1, 0, got3);
    }
    CHECK(locus::backend::cuda_pool_resident().second < bytes);
    // References: the scalar matvec for the device's Q8_0 (f32
    // activations); for the Q3_K fallback, the CPU engine's per-token
    // matvec, which its batched kernel equals bit for bit (a SIMD Q3_K
    // kernel may quantize the activations to Q8_K, so the scalar float
    // matvec differs by more than the tolerance).
    std::vector<float> want(got.size()), want3(got.size());
    const auto cpu_matvec = locus::backend::best_backend().ops.matvec;
    for (std::uint32_t t = 0; t < n; ++t) {
        locus::backend::matvec(w, {x.data() + std::size_t{t} * d, d},
                               {want.data() + std::size_t{t} * rows, rows});
        cpu_matvec(wq3, {x.data() + std::size_t{t} * d, d},
                   {want3.data() + std::size_t{t} * rows, rows});
    }
    for (const auto& [ref, out] :
         {std::pair{&want, &got}, std::pair{&want3, &got3}}) {
        INFO((ref == &want ? "Q8_0 on the device" : "Q3_K on the host"));
        for (std::uint32_t t = 0; t < n; ++t) {
            const float* wt = ref->data() + std::size_t{t} * rows;
            double ss = 0.0;
            for (std::uint32_t r = 0; r < rows; ++r) {
                ss += double(wt[r]) * wt[r];
            }
            const double tol = 1e-4 * std::sqrt(ss / rows) + 1e-5;
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(std::abs(double((*out)[std::size_t{t} * rows + r]) -
                                 wt[r]) <= tol);
            }
        }
    }
}

namespace {

/** Sets an environment variable for its scope, then puts the old value
 *  (or its absence) back. */
struct ScopedEnv {
    std::string name, old;
    bool had = false;
    ScopedEnv(const char* n, const char* value) : name(n) {
        if (const char* e = std::getenv(n)) {
            old = e;
            had = true;
        }
        if (value != nullptr) {
            ::setenv(n, value, 1);
        } else {
            ::unsetenv(n);
        }
    }
    ~ScopedEnv() {
        if (had) {
            ::setenv(name.c_str(), old.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

}  // namespace

// i#1609: attention and cross attention on the GEMM path (one block of
// queries, and blocks split by a small score budget) and on the warp
// kernel, against a double-precision reference.
TEST_CASE("CudaSeq attention matches a CPU reference", "[cuda]") {
    if (!CudaSeq::available()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // 0: GEMM, one block; 1: GEMM, blocks of a few queries; 2: warp.
    const int mode = GENERATE(0, 1, 2);
    CAPTURE(mode);
    const ScopedEnv gemm("LOCUS_CUDA_ATTN_GEMM", mode == 2 ? "0" : nullptr);
    const ScopedEnv split("LOCUS_CUDA_ATTN_SCORE_FLOATS",
                          mode == 1 ? "1000" : nullptr);
    std::mt19937 rng(1609);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto rnd = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(rng);
        }
        return v;
    };
    const std::uint32_t n = 45, d = 256, off = 8, st = d + 12;
    const std::size_t slot_n = off + std::size_t{n} * st;
    const auto at = [&](std::uint32_t t, std::uint32_t i) {
        return off + std::size_t{t} * st + i;
    };
    CudaSeq q;
    for (CudaSeq::Slot s = 0; s < 4; ++s) {
        q.reserve(s, slot_n);
    }
    const CudaSeq::Rows qr{0, off, st}, kr{1, off, st}, vr{3, off, st},
        orr{2, off, st};
    std::vector<float> got(slot_n);
    // Heads of 64, of 72 (PixArt's), 128 and 256 (Ideogram 4.6's);
    // token counts on and off a 32-row tile, queries and keys apart.
    for (const auto& [heads, hd, n_q, n_kv] :
         {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t,
                     std::uint32_t>{4, 64, n, n},
          {3, 72, 37, n}, {2, 128, n, 40}, {1, 256, n, n}, {1, 256, 37, 40},
          {2, 128, 32, 32}}) {
        CAPTURE(heads, hd, n_q, n_kv);
        const auto x = rnd(slot_n), y = rnd(slot_n), kv = rnd(slot_n);
        q.write(0, 0, x);
        q.write(1, 0, y);
        q.write(3, 0, kv);
        q.write(2, 0, std::vector<float>(slot_n, 7.0f));
        if (n_q == n_kv) {
            q.attention(qr, kr, vr, orr, n_q, heads, hd, 4, 5, 6);
        } else {
            q.cross_attention(qr, n_q, kr, vr, n_kv, orr, heads, hd, 4, 5,
                              6);
        }
        q.read(2, 0, got);
        const double sc = 1.0 / std::sqrt(double(hd));
        std::vector<double> s(n_kv);
        for (std::uint32_t t = 0; t < n_q; ++t) {
            for (std::uint32_t h = 0; h < heads; ++h) {
                double mx = -1e300;
                for (std::uint32_t j = 0; j < n_kv; ++j) {
                    double dd = 0;
                    for (std::uint32_t i = 0; i < hd; ++i) {
                        dd += x[at(t, h * hd + i)] * y[at(j, h * hd + i)];
                    }
                    s[j] = dd * sc;
                    mx = std::max(mx, s[j]);
                }
                double sum = 0;
                for (auto& e : s) {
                    e = std::exp(e - mx);
                    sum += e;
                }
                for (std::uint32_t i = 0; i < hd; ++i) {
                    double o = 0;
                    for (std::uint32_t j = 0; j < n_kv; ++j) {
                        o += s[j] * kv[at(j, h * hd + i)];
                    }
                    REQUIRE(got[at(t, h * hd + i)] ==
                            Catch::Approx(o / sum).margin(1e-4).epsilon(1e-4));
                }
            }
        }
        // Rows past n_q and the stride's padding are untouched.
        REQUIRE(got[at(0, heads * hd)] == 7.0f);
        if (n_q < n) {
            REQUIRE(got[at(n_q, 0)] == 7.0f);
        }
    }
    CHECK_THROWS_AS(q.attention(qr, kr, vr, orr, n, 1, 0, 4, 5, 6),
                    std::invalid_argument);
    CHECK_THROWS_AS(q.attention(qr, kr, vr, orr, n, 1, 264, 4, 5, 6),
                    std::invalid_argument);
}

// i#1643: the dense image encoders' attention (T5, CLIP) on the CUDA
// image ops runs on the GPU from scratch slots: cuda_attention against
// the CPU path of dense::attention, for heads of 64 and 128 and token
// counts on and off a 32-row tile (and a block of queries split by a
// small score budget). Its temporary buffers never reach the weight
// pool.
TEST_CASE("cuda_attention matches the dense CPU attention", "[cuda]") {
    if (!CudaSeq::available()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const bool split = GENERATE(false, true);
    CAPTURE(split);
    const ScopedEnv budget("LOCUS_CUDA_ATTN_SCORE_FLOATS",
                           split ? "1000" : nullptr);
    std::mt19937 rng(1643);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto rnd = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(rng);
        }
        return v;
    };
    const auto& cpu = locus::backend::best_backend().ops;
    const auto& gpu = locus::backend::cuda_image_ops();
    locus::backend::cuda_pool_reset();
    const auto pool = locus::backend::cuda_pool_resident();
    for (const auto& [heads, hd, n_q, n_kv] :
         {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t,
                     std::uint32_t>{4, 64, 64, 64},
          {3, 64, 37, 45}, {2, 128, 32, 32}, {2, 128, 120, 77}}) {
        CAPTURE(heads, hd, n_q, n_kv);
        const std::size_t w = std::size_t{heads} * hd;
        const auto q = rnd(n_q * w), k = rnd(n_kv * w), v = rnd(n_kv * w);
        std::vector<float> want(n_q * w), got(n_q * w, 7.0f),
            routed(n_q * w, 7.0f);
        locus::image::dense::attention(cpu, q, n_q, k, v, n_kv, heads, hd,
                                       want);
        REQUIRE(locus::backend::cuda_attention(q, n_q, k, v, n_kv, heads, hd,
                                               got));
        // dense::attention on the CUDA image ops takes the same path.
        locus::image::dense::attention(gpu, q, n_q, k, v, n_kv, heads, hd,
                                       routed);
        for (std::size_t i = 0; i < want.size(); ++i) {
            REQUIRE(got[i] ==
                    Catch::Approx(want[i]).margin(1e-4).epsilon(1e-4));
            REQUIRE(routed[i] == got[i]);
        }
    }
    CHECK(locus::backend::cuda_pool_resident() == pool);
    // A head width the kernels do not take: false, the caller's CPU path.
    std::vector<float> q(264), out(264);
    CHECK_FALSE(locus::backend::cuda_attention(q, 1, q, q, 1, 1, 264, out));
    CHECK_THROWS_AS(
        locus::backend::cuda_attention(q, 2, q, q, 1, 1, 264, out),
        std::invalid_argument);
}

TEST_CASE("CudaSeq without CUDA throws on construction", "[cuda]") {
    if (CudaSeq::available()) {
        SKIP("CUDA is usable here");
    }
    CHECK_THROWS_AS(CudaSeq(), std::runtime_error);
}
