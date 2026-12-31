#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/accelerate.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/mxfp4.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/repack.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/features.hpp"

using namespace locus::backend;
using locus::gguf::TensorType;
using Catch::Approx;

TEST_CASE("f16 conversion round-trips", "[ops]") {
    for (float v : {0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 1e-4f}) {
        REQUIRE(f16_to_f32(f32_to_f16(v)) ==
                Approx(v).margin(v == 0 ? 0 : std::abs(v) * 1e-3));
    }
    // Subnormal range: absolute precision is one f16 ulp (~6e-8).
    REQUIRE(f16_to_f32(f32_to_f16(1e-6f)) ==
            Approx(1e-6f).margin(6e-8));
    REQUIRE(f16_to_f32(0x3800) == Approx(0.5f));
    REQUIRE(std::isinf(f16_to_f32(0x7c00)));
}

TEST_CASE("f16 inline conversion gives the full one's bits", "[ops]") {
    // Every pattern: the inline normal path and f16_to_f32_rare agree
    // bit for bit, and each non-NaN value converts back to itself.
    int differ = 0, no_round_trip = 0;
    for (std::uint32_t h = 0; h <= 0xffff; ++h) {
        const auto p = static_cast<std::uint16_t>(h);
        const float f = f16_to_f32(p);
        if (std::bit_cast<std::uint32_t>(f) !=
            std::bit_cast<std::uint32_t>(f16_to_f32_rare(p))) {
            ++differ;
        }
        if (!std::isnan(f) && f32_to_f16(f) != p) {
            ++no_round_trip;
        }
    }
    CHECK(differ == 0);
    CHECK(no_round_trip == 0);
}

TEST_CASE("f16 conversion rounds ties to even including subnormals",
          "[ops]") {
    // An exact tie must land on the neighbour with an even pattern,
    // which is what the GPU's packHalf2x16 does. Asserting "even"
    // rather than a reference value keeps this independent of any
    // second implementation.
    const float kSubUlp = std::ldexp(1.0f, -24);  // f16 subnormal ulp
    for (std::uint32_t k = 0; k < 1024; ++k) {
        const float tie = (static_cast<float>(k) + 0.5f) * kSubUlp;
        const std::uint16_t got = f32_to_f16(tie);
        INFO("subnormal tie k=" << k);
        REQUIRE((got == k || got == k + 1));  // a neighbour
        REQUIRE((got & 1u) == 0u);            // the even one
    }
    // The smallest disagreeing case before the fix: 1.5 ulp rounded
    // toward zero (0x0001) instead of to even (0x0002).
    REQUIRE(f32_to_f16(1.5f * kSubUlp) == 0x0002);

    // Away from a tie, subnormals still round to the nearer value.
    for (std::uint32_t k = 1; k < 64; ++k) {
        INFO("subnormal non-tie k=" << k);
        REQUIRE(f32_to_f16((static_cast<float>(k) + 0.25f) * kSubUlp) ==
                k);
        REQUIRE(f32_to_f16((static_cast<float>(k) + 0.75f) * kSubUlp) ==
                k + 1);
    }

    // Normal range, unchanged by the fix but worth pinning: halves
    // near 1.0 step by 2^-10, so these two are exact ties.
    REQUIRE(f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00);
    REQUIRE(f32_to_f16(1.0f + 1.5f * std::ldexp(1.0f, -10)) == 0x3c02);

    // Signs are symmetric.
    REQUIRE(f32_to_f16(-1.5f * kSubUlp) == (0x8000 | 0x0002));
}

TEST_CASE("f16 conversion overflows and NaNs as IEEE round to nearest",
          "[ops]") {
    // The CUDA scatter rounds an F16 cache's mirror with
    // __float2half_rn and the host pool with f32_to_f16 (i#1420); both
    // must give the IEEE result here too. 65504 is the largest half,
    // 65520 the tie to the next (2^16), which rounds to infinity.
    const float kTie = 65520.0f;
    REQUIRE(f32_to_f16(65504.0f) == 0x7bff);
    REQUIRE(f32_to_f16(std::nextafter(kTie, 0.0f)) == 0x7bff);
    REQUIRE(f32_to_f16(kTie) == 0x7c00);
    REQUIRE(f32_to_f16(1e6f) == 0x7c00);
    REQUIRE(f32_to_f16(-kTie) == 0xfc00);
    REQUIRE(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7c00);
    REQUIRE(f32_to_f16(-std::numeric_limits<float>::infinity()) == 0xfc00);
    // A NaN stays a NaN (the payload may differ from the device's).
    const std::uint16_t nan = f32_to_f16(std::nanf(""));
    REQUIRE((nan & 0x7c00) == 0x7c00);
    REQUIRE((nan & 0x03ff) != 0);
    // The smallest subnormal's half rounds to zero (a tie, to even),
    // just above it to the smallest subnormal.
    const float kSubUlp = std::ldexp(1.0f, -24);
    REQUIRE(f32_to_f16(0.5f * kSubUlp) == 0x0000);
    REQUIRE(f32_to_f16(std::nextafter(0.5f * kSubUlp, 1.0f)) == 0x0001);
    REQUIRE(f32_to_f16(-0.0f) == 0x8000);
}

TEST_CASE("rmsnorm matches the closed form", "[ops]") {
    const float x[] = {3.0f, 4.0f};
    const float w[] = {1.0f, 2.0f};
    float out[2];
    rmsnorm(x, w, 0.0f, out);
    const float scale = 1.0f / std::sqrt((9.0f + 16.0f) / 2.0f);
    REQUIRE(out[0] == Approx(3.0f * scale));
    REQUIRE(out[1] == Approx(4.0f * 2.0f * scale));
}

TEST_CASE("layernorm matches the closed form", "[ops][layernorm]") {
    const float x[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w[] = {1.0f, 1.0f, 1.0f, 2.0f};
    float out[4];
    layernorm(x, w, 0.0f, out);
    // mean 2.5, variance ((1.5^2)*2 + (0.5^2)*2)/4 = 1.25.
    const float mean = 2.5f;
    const float scale = 1.0f / std::sqrt(1.25f);
    REQUIRE(out[0] == Approx((1.0f - mean) * scale));
    REQUIRE(out[1] == Approx((2.0f - mean) * scale));
    REQUIRE(out[2] == Approx((3.0f - mean) * scale));
    REQUIRE(out[3] == Approx((4.0f - mean) * scale * 2.0f));
    // Centered output sums to ~0 (before per-channel weights).
    float uw[4];
    const float ones[] = {1.0f, 1.0f, 1.0f, 1.0f};
    layernorm(x, ones, 0.0f, uw);
    REQUIRE(uw[0] + uw[1] + uw[2] + uw[3] == Approx(0.0f).margin(1e-6));
}

TEST_CASE("layernorm differs from rmsnorm on a non-zero mean",
          "[ops][layernorm]") {
    // A constant-offset input: rmsnorm keeps the offset, layernorm
    // removes it (mean-centering), so they must diverge.
    const float x[] = {5.0f, 5.0f, 5.0f, 5.0f};
    const float w[] = {1.0f, 1.0f, 1.0f, 1.0f};
    float rn[4], ln[4];
    rmsnorm(x, w, 1e-5f, rn);
    layernorm(x, w, 1e-5f, ln);
    for (float v : ln) {
        REQUIRE(v == Approx(0.0f).margin(1e-3));  // centered -> ~0
    }
    REQUIRE(rn[0] > 0.9f);  // rms keeps the constant
}

TEST_CASE("softmax normalizes and orders", "[ops]") {
    float x[] = {0.0f, std::log(3.0f)};
    softmax_inplace(x);
    REQUIRE(x[0] == Approx(0.25f));
    REQUIRE(x[1] == Approx(0.75f));
}

namespace {

/** The default softmax's float order, written out: std::exp, serial sum. */
void softmax_ref(std::span<float> x) {
    float mx = x[0];
    for (float v : x) {
        mx = std::max(mx, v);
    }
    float sum = 0.0f;
    for (float& v : x) {
        v = std::exp(v - mx);
        sum += v;
    }
    for (float& v : x) {
        v /= sum;
    }
}

/** Random attention-like rows: lengths 1..300, scores in [-30, 30]. */
std::vector<std::vector<float>> softmax_rows() {
    std::mt19937 rng(705);
    std::uniform_real_distribution<float> u(-30.0f, 30.0f);
    std::vector<std::vector<float>> rows;
    for (std::size_t n = 1; n <= 300; n += (n < 20 ? 1 : 37)) {
        std::vector<float> r(n);
        for (float& v : r) {
            v = u(rng);
        }
        rows.push_back(std::move(r));
    }
    return rows;
}

}  // namespace

TEST_CASE("exp_fast is within 2 ulp of std::exp", "[ops][fast]") {
    REQUIRE(exp_fast(0.0f) == 1.0f);
    for (float x = -87.0f; x <= 88.0f; x += 0.01171875f) {
        const float ref = std::exp(x);
        REQUIRE(std::abs(exp_fast(x) - ref) <= 2.4e-7f * ref);
    }
    // Below the range the result clamps to e^-87.3, not 0 or a NaN.
    const float lo = exp_fast(-std::numeric_limits<float>::infinity());
    REQUIRE(lo > 0.0f);
    REQUIRE(lo < 2e-38f);
    REQUIRE(exp_fast(-1000.0f) == lo);
}

TEST_CASE("softmax_fast_inplace is close to the default softmax",
          "[ops][fast]") {
    for (const auto& row : softmax_rows()) {
        std::vector<float> ref = row;
        std::vector<float> fast = row;
        softmax_ref(ref);
        softmax_fast_inplace(fast);
        float total = 0.0f;
        for (std::size_t i = 0; i < row.size(); ++i) {
            REQUIRE(fast[i] == Approx(ref[i]).epsilon(2e-6).margin(1e-30));
            total += fast[i];
        }
        REQUIRE(total == Approx(1.0f).epsilon(1e-5));
    }
}

TEST_CASE("softmax_fast_inplace is scalar exp_fast in 8 fixed lanes",
          "[ops][fast]") {
    for (const auto& row : softmax_rows()) {
        std::vector<float> ref = row;
        float m = ref[0];
        for (float v : ref) {
            m = v > m ? v : m;
        }
        float sum[8] = {};
        const std::size_t whole = ref.size() / 8 * 8;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            ref[i] = exp_fast(ref[i] - m);
            sum[i < whole ? i % 8 : i - whole] += ref[i];
        }
        const float s = ((sum[0] + sum[4]) + (sum[1] + sum[5])) +
                        ((sum[2] + sum[6]) + (sum[3] + sum[7]));
        for (float& v : ref) {
            v /= s;
        }
        std::vector<float> got = row;
        softmax_fast_inplace(got);
        REQUIRE(std::memcmp(got.data(), ref.data(),
                            ref.size() * sizeof(float)) == 0);
    }
}

// i#1244: softmax_inplace is softmax_fast_inplace for every caller.
TEST_CASE("softmax_inplace is softmax_fast_inplace", "[ops][fast]") {
    for (const auto& row : softmax_rows()) {
        std::vector<float> fast = row;
        std::vector<float> got = row;
        softmax_fast_inplace(fast);
        softmax_inplace(got);
        REQUIRE(std::memcmp(got.data(), fast.data(),
                            fast.size() * sizeof(float)) == 0);
    }
}

// i#1244: silu_mul and silu take exp_fast's polynomial, four lanes at a
// time: within 1e-6 of the std::exp form, and the 4-lane body equals
// the scalar tail (n = 11: two vectors and 3 alone).
TEST_CASE("silu_mul and silu track the std::exp form", "[ops][fast]") {
    std::mt19937 rng(1244);
    std::uniform_real_distribution<float> d(-30.0f, 30.0f);
    std::vector<float> g(4099), u(4099);
    for (auto& v : g) v = d(rng);
    for (auto& v : u) v = d(rng);
    std::vector<float> out(g.size()), s = g;
    silu_mul(g, u, out);
    silu(s);
    for (std::size_t i = 0; i < g.size(); ++i) {
        const float sig = g[i] / (1.0f + std::exp(-g[i]));
        REQUIRE(s[i] == Approx(sig).epsilon(1e-6).margin(1e-30));
        REQUIRE(out[i] == Approx(sig * u[i]).epsilon(1e-6).margin(1e-30));
    }
    // A lane's value does not depend on where it sits: the same input in
    // the vector body (index 4) and in the tail (index 9).
    std::vector<float> a(11, 0.37f), b(11, 2.0f), o(11);
    a[4] = a[9] = -3.25f;
    silu_mul(a, b, o);
    REQUIRE(o[4] == o[9]);
}

TEST_CASE("silu_mul limits", "[ops]") {
    const float gate[] = {0.0f, 100.0f, -100.0f};
    const float up[] = {5.0f, 2.0f, 3.0f};
    float out[3];
    silu_mul(gate, up, out);
    REQUIRE(out[0] == 0.0f);            // silu(0) = 0
    REQUIRE(out[1] == Approx(200.0f));  // silu(x) -> x for big x
    REQUIRE(out[2] == Approx(0.0f).margin(1e-6));
}

TEST_CASE("rope is identity at pos 0 and norm-preserving", "[ops]") {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    auto orig = x;
    rope_norm(x, 1, 4, 0, 10000.0f);
    REQUIRE(x == orig);

    rope_norm(x, 2, 2, 17, 10000.0f);  // two heads of dim 2
    float n0 = 0, n1 = 0;
    for (int i = 0; i < 4; ++i) {
        n0 += orig[i] * orig[i];
        n1 += x[i] * x[i];
    }
    REQUIRE(n1 == Approx(n0));
    REQUIRE(x[0] != orig[0]);  // actually rotated
}

TEST_CASE("rope factors divide the frequency", "[ops]") {
    // With factor 2 at pos p, the rotation equals factor 1 at
    // pos p/2 (theta scales linearly with pos).
    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = a;
    const float factors[] = {2.0f};
    rope_norm(a, 1, 2, 10, 10000.0f, factors);
    rope_norm(b, 1, 2, 5, 10000.0f);
    REQUIRE(a[0] == Approx(b[0]));
    REQUIRE(a[1] == Approx(b[1]));
}

TEST_CASE("rope rotates every head as one head of its own", "[ops]") {
    // The ropes share one angle table across heads: each head of an
    // eight-head call equals that head given alone, bit for bit, and
    // rope_norm equals its angles worked out pair by pair.
    constexpr std::uint32_t kHeads = 8;
    constexpr std::uint32_t kDim = 64;
    constexpr std::uint32_t kPos = 1234;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> x(std::size_t{kHeads} * kDim);
    for (float& v : x) v = u(rng);
    std::vector<float> factors(kDim / 2);
    for (float& f : factors) f = 1.0f + 0.25f * u(rng) * u(rng);
    Yarn yarn;
    yarn.freq_scale = 0.25f;
    yarn.mscale = 1.1f;
    yarn.n_ctx_orig = 4096;
    const auto per_head = [&](auto rope) {
        std::vector<float> all = x;
        rope(std::span<float>(all), kHeads);
        for (std::uint32_t h = 0; h < kHeads; ++h) {
            std::vector<float> one(x.begin() + h * kDim,
                                   x.begin() + (h + 1) * kDim);
            rope(std::span<float>(one), 1);
            for (std::uint32_t i = 0; i < kDim; ++i) {
                REQUIRE(std::bit_cast<std::uint32_t>(all[h * kDim + i]) ==
                        std::bit_cast<std::uint32_t>(one[i]));
            }
        }
        return all;
    };
    const std::vector<float> norm =
        per_head([&](std::span<float> v, std::uint32_t n) {
            rope_norm(v, n, kDim, kPos, 500000.0f, factors);
        });
    per_head([&](std::span<float> v, std::uint32_t n) {
        rope_neox_yarn(v, n, kDim, kPos, 1000000.0f, yarn);
    });
    per_head([&](std::span<float> v, std::uint32_t n) {
        rope_norm_yarn(v, n, kDim, kPos, 10000.0f, yarn);
    });
    for (std::uint32_t h = 0; h < kHeads; ++h) {
        for (std::uint32_t i = 0; i < kDim; i += 2) {
            const float theta =
                static_cast<float>(kPos) *
                std::pow(500000.0f, -static_cast<float>(i) /
                                        static_cast<float>(kDim)) /
                factors[i / 2];
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            const float x0 = x[h * kDim + i];
            const float x1 = x[h * kDim + i + 1];
            REQUIRE(norm[h * kDim + i] == Approx(x0 * c - x1 * s));
            REQUIRE(norm[h * kDim + i + 1] == Approx(x0 * s + x1 * c));
        }
    }
}

TEST_CASE("matvec f32 and f16 agree", "[ops]") {
    const std::vector<float> wf = {1, 2, 3, 4, 5, 6};  // 2x3
    std::vector<std::uint16_t> wh(6);
    for (int i = 0; i < 6; ++i) {
        wh[i] = f32_to_f16(wf[i]);
    }
    const float x[] = {1.0f, -1.0f, 2.0f};
    float out[2];

    Mat m32{TensorType::kF32,
            reinterpret_cast<const std::byte*>(wf.data()), 2, 3};
    matvec(m32, x, out);
    REQUIRE(out[0] == Approx(1 - 2 + 6));
    REQUIRE(out[1] == Approx(4 - 5 + 12));

    Mat m16{TensorType::kF16,
            reinterpret_cast<const std::byte*>(wh.data()), 2, 3};
    matvec(m16, x, out);
    REQUIRE(out[0] == Approx(5.0f));
    REQUIRE(out[1] == Approx(11.0f));
}

TEST_CASE("bf16 matvec / batch matvec / dequant read the high half",
          "[ops]") {
    // bfloat16 is the top 16 bits of an f32: these values (and the
    // sign / exponent edge ones) are exact in bf16.
    const std::vector<float> wf = {1.5f, -2.0f, 0.15625f,
                                   65536.0f, -0.0f, 3.0e-39f};  // 2x3
    std::vector<std::uint16_t> wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        std::uint32_t u;
        std::memcpy(&u, &wf[i], 4);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
    }
    Mat m{TensorType::kBF16, reinterpret_cast<const std::byte*>(wb.data()),
          2, 3};
    std::vector<float> row(3);
    for (std::uint32_t r = 0; r < 2; ++r) {
        dequant_row(m, r, row);
        for (std::uint32_t c = 0; c < 3; ++c) {
            float want = wf[r * 3 + c];
            std::uint32_t u;
            std::memcpy(&u, &want, 4);
            u &= 0xffff0000u;  // 3e-39 (subnormal) truncates
            std::memcpy(&want, &u, 4);
            REQUIRE(row[c] == want);
        }
    }
    const float x[] = {2.0f, 1.0f, -4.0f};
    float out[2];
    matvec(m, x, out);
    REQUIRE(out[0] == Approx(3.0f - 2.0f - 0.625f));
    REQUIRE(out[1] == Approx(131072.0f));
    // Two tokens through the batch path: rows x tokens, row-major.
    const float xs[] = {2.0f, 1.0f, -4.0f, 1.0f, 1.0f, 1.0f};
    float ob[4];
    matvec_batch_scalar(m, xs, ob, 2);
    REQUIRE(ob[0] == Approx(out[0]));
    REQUIRE(ob[1] == Approx(1.5f - 2.0f + 0.15625f));
    REQUIRE(ob[2] == Approx(out[1]));
}

namespace {

/** Builds one Q8_0 row (single block) with scale d and quants q. */
std::vector<std::byte> q8_0_row(float d,
                                const std::vector<int>& q) {
    std::vector<std::byte> row(34);
    std::uint16_t h = f32_to_f16(d);
    std::memcpy(row.data(), &h, 2);
    for (int i = 0; i < 32; ++i) {
        row[static_cast<std::size_t>(2 + i)] =
            static_cast<std::byte>(static_cast<std::int8_t>(q[
                static_cast<std::size_t>(i)]));
    }
    return row;
}

}  // namespace

TEST_CASE("matvec q8_0 dequantizes correctly", "[ops]") {
    std::vector<int> q(32, 0);
    q[0] = 4;
    q[31] = -2;
    auto row = q8_0_row(0.5f, q);

    std::vector<float> x(32, 1.0f);
    float out[1];
    Mat m{TensorType::kQ8_0, row.data(), 1, 32};
    matvec(m, x, out);
    REQUIRE(out[0] == Approx(0.5f * (4 - 2)));

    std::vector<float> dq(32);
    dequant_row(m, 0, dq);
    REQUIRE(dq[0] == Approx(2.0f));
    REQUIRE(dq[31] == Approx(-1.0f));
    REQUIRE(dq[15] == 0.0f);
}

TEST_CASE("matvec_batch_scalar: row-major layout; byte-identical "
          "to per-token matvec (R11 Ops contract)",
          "[ops][batch]") {
    constexpr std::uint32_t rows = 3, cols = 32, n = 4;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<std::byte> w;
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<int> q(32);
        for (auto& v : q) {
            v = qd(rng);
        }
        auto row = q8_0_row(0.1f + 0.05f * static_cast<float>(r), q);
        w.insert(w.end(), row.begin(), row.end());
    }
    Mat m{TensorType::kQ8_0, w.data(), rows, cols};

    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> xb(static_cast<std::size_t>(n) * cols);
    for (auto& v : xb) {
        v = xd(rng);
    }

    std::vector<float> got(static_cast<std::size_t>(rows) * n);
    matvec_batch_scalar(m, xb, got, n);

    // Output is row-major (out[r*n + t]) and each entry is bitwise a
    // matvec() of that row against token t.
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t t = 0; t < n; ++t) {
            float ref = 0.0f;
            matvec(mat_rows(m, r, 1),
                   {xb.data() + static_cast<std::size_t>(t) * cols,
                    cols},
                   {&ref, 1});
            REQUIRE(got[static_cast<std::size_t>(r) * n + t] == ref);
        }
    }
}

TEST_CASE("matvec q4_0 dequantizes correctly", "[ops]") {
    // One block: scale 2.0, all nibbles 8 (-> value 0) except
    // byte 0 = 0x9A: low nibble 10 (elem 0 -> +2), high nibble 9
    // (elem 16 -> +1).
    std::vector<std::byte> row(18, std::byte{0x88});
    std::uint16_t h = f32_to_f16(2.0f);
    std::memcpy(row.data(), &h, 2);
    row[2] = std::byte{0x9A};

    std::vector<float> x(32, 1.0f);
    float out[1];
    Mat m{TensorType::kQ4_0, row.data(), 1, 32};
    matvec(m, x, out);
    REQUIRE(out[0] == Approx(2.0f * ((10 - 8) + (9 - 8))));

    std::vector<float> dq(32);
    dequant_row(m, 0, dq);
    REQUIRE(dq[0] == Approx(4.0f));
    REQUIRE(dq[16] == Approx(2.0f));
    REQUIRE(dq[1] == 0.0f);
}

TEST_CASE("matvec rejects unsupported weight types", "[ops]") {
    Mat m{TensorType::kQ4_1, nullptr, 1, 256};
    std::vector<float> x(256, 0.0f);
    float out[1];
    REQUIRE_THROWS_AS(matvec(m, x, out), locus::gguf::Error);
}

namespace {

/** Random-but-sane K-quant row: qs random, f16 fields bounded. */
std::vector<std::byte> k_quant_row(TensorType t,
                                   std::uint32_t blocks,
                                   std::uint32_t seed) {
    struct Layout {
        std::size_t bytes;
        std::size_t d_off;
        int dmin_off;  // -1: none
    };
    const Layout lay = [t]() -> Layout {
        switch (t) {
            case TensorType::kQ2_K: return {84, 80, 82};
            case TensorType::kQ3_K: return {110, 108, -1};
            case TensorType::kQ4_K: return {144, 0, 2};
            case TensorType::kQ5_K: return {176, 0, 2};
            case TensorType::kQ6_K: return {210, 208, -1};
            case TensorType::kIQ2_XXS: return {66, 0, -1};
            case TensorType::kIQ2_XS: return {74, 0, -1};
            case TensorType::kIQ2_S: return {82, 0, -1};
            case TensorType::kIQ3_S: return {110, 0, -1};
            case TensorType::kIQ3_XXS: return {98, 0, -1};
            case TensorType::kIQ1_S: return {50, 0, -1};
            case TensorType::kIQ1_M: return {56, 0, -1};
            case TensorType::kTQ1_0: return {54, 52, -1};
            case TensorType::kTQ2_0: return {66, 64, -1};
            default: return {136, 0, -1};  // kIQ4_XS
        }
    }();
    std::vector<std::byte> row(blocks * lay.bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (auto& b : row) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    // Overwrite the f16 scale fields with sane magnitudes.
    for (std::uint32_t b = 0; b < blocks; ++b) {
        std::byte* blk = row.data() + b * lay.bytes;
        const std::uint16_t d =
            locus::backend::f32_to_f16(0.01f);
        const std::uint16_t dmin =
            locus::backend::f32_to_f16(0.005f);
        std::memcpy(blk + lay.d_off, &d, 2);
        if (lay.dmin_off >= 0) {
            std::memcpy(blk + lay.dmin_off, &dmin, 2);
        }
    }
    return row;
}

}  // namespace

TEST_CASE("k-quant matvec is consistent with dequant_row",
          "[ops]") {
    const std::uint32_t rows = 3, cols = 512;  // 2 blocks/row
    std::vector<float> x(cols);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (TensorType t :
         {TensorType::kQ2_K, TensorType::kQ3_K,
          TensorType::kQ4_K, TensorType::kQ5_K,
          TensorType::kQ6_K, TensorType::kIQ2_XXS,
          TensorType::kIQ2_XS, TensorType::kIQ2_S,
          TensorType::kIQ3_XXS, TensorType::kIQ3_S,
          TensorType::kIQ1_S, TensorType::kIQ4_XS,
          TensorType::kTQ1_0, TensorType::kTQ2_0}) {
        auto row0 = k_quant_row(t, 2, 40);
        auto row1 = k_quant_row(t, 2, 41);
        auto row2 = k_quant_row(t, 2, 42);
        std::vector<std::byte> w;
        for (auto* r : {&row0, &row1, &row2}) {
            w.insert(w.end(), r->begin(), r->end());
        }
        Mat m{t, w.data(), rows, cols};

        std::vector<float> mv(rows), dq(cols);
        matvec(m, x, mv);
        for (std::uint32_t r = 0; r < rows; ++r) {
            dequant_row(m, r, dq);
            float ref = 0.0f;
            for (std::uint32_t i = 0; i < cols; ++i) {
                ref += dq[i] * x[i];
            }
            INFO("type " << static_cast<int>(t) << " row " << r);
            REQUIRE(mv[r] == Approx(ref).margin(1e-4));
        }
        // Some value must be nonzero, or the test proves nothing.
        bool nonzero = false;
        for (float v : dq) {
            nonzero = nonzero || v != 0.0f;
        }
        REQUIRE(nonzero);
    }
}

// Hand-built golden blocks pin the ternary arithmetic to ggml's exact
// layout: TQ2_0 is 2 bits/elem (value (v-1)*d); TQ1_0 packs base-3
// digits per byte, digit n = ((uint8)(byte*pow3[n])*3)>>8 (uint8 wrap
// is load-bearing). Fill order is sequential, matching dequant_row.
TEST_CASE("ternary TQ1_0/TQ2_0 dequant matches the ggml layout",
          "[ops][ternary]") {
    using locus::backend::f32_to_f16;
    std::vector<float> y(256);
    // TQ2_0 (66B): qs[64] | d. qs[0]=0xE4 -> pairs l=0..3 = 0,1,2,3.
    {
        std::vector<std::byte> blk(66, std::byte{0});
        const std::uint16_t d = f32_to_f16(1.0f);
        std::memcpy(blk.data() + 64, &d, 2);
        blk[0] = std::byte{0xE4};
        Mat m{TensorType::kTQ2_0, blk.data(), 1, 256};
        dequant_row(m, 0, y);
        REQUIRE(y[0] == Approx(-1.0f));   // l=0 -> 0 -> -1
        REQUIRE(y[32] == Approx(0.0f));   // l=1 -> 1 ->  0
        REQUIRE(y[64] == Approx(1.0f));   // l=2 -> 2 ->  1
        REQUIRE(y[96] == Approx(2.0f));   // l=3 -> 3 ->  2
        REQUIRE(y[1] == Approx(-1.0f));   // qs[1]=0 -> -1
    }
    // TQ1_0 (54B): qs[48] | qh[4] | d.
    {
        std::vector<std::byte> blk(54, std::byte{0});
        const std::uint16_t d = f32_to_f16(1.0f);
        std::memcpy(blk.data() + 52, &d, 2);
        Mat m{TensorType::kTQ1_0, blk.data(), 1, 256};
        dequant_row(m, 0, y);
        for (float v : y) {
            REQUIRE(v == Approx(-1.0f));  // all-zero digits -> -d
        }
        // qs[0]=200: n=0 digit ((200*3)>>8)=2 -> +d at y[0];
        // n=1 digit ((uint8)(200*3)=88; (88*3)>>8=1) -> 0 at y[32].
        blk[0] = std::byte{200};
        dequant_row(m, 0, y);
        REQUIRE(y[0] == Approx(1.0f));
        REQUIRE(y[32] == Approx(0.0f));
        REQUIRE(y[1] == Approx(-1.0f));
    }
}

// IQ4_NL is a 32-ELEMENT block (18B), not a 256 super-block, so it
// rides the Q4_0-style row path (dot_iq4_nl) rather than dot_k_quant.
// Check matvec == dequant_row dot (scalar) and, when present, that the
// CUDA kernel agrees.
TEST_CASE("IQ4_NL 32-elem matvec matches dequant_row and CUDA",
          "[ops][iq4nl]") {
    constexpr std::uint32_t rows = 3, nblk = 4, cols = nblk * 32;
    std::mt19937 rng(88);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    std::vector<std::byte> w(static_cast<std::size_t>(rows) * nblk *
                             18);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    for (std::uint32_t i = 0; i < rows * nblk; ++i) {  // sane scales
        const std::uint16_t d = locus::backend::f32_to_f16(0.05f);
        std::memcpy(w.data() + i * 18, &d, 2);
    }
    Mat m{TensorType::kIQ4_NL, w.data(), rows, cols};
    std::vector<float> mv(rows), dq(cols);
    matvec(m, x, mv);
    for (std::uint32_t r = 0; r < rows; ++r) {
        dequant_row(m, r, dq);
        float ref = 0.0f;
        for (std::uint32_t i = 0; i < cols; ++i) {
            ref += dq[i] * x[i];
        }
        REQUIRE(mv[r] == Approx(ref).margin(1e-4));
    }
    if (cuda_backend_usable()) {
        cuda_pool_reset();
        std::vector<float> got(rows);
        matvec_cuda(m, x, got);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[r] ==
                    Approx(mv[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}

// MXFP4 (i#1901): the E8M0 scale at its edges, one block against the
// OCP spec's own form (E2M1 value x 2^(e - 127)), so a swap of the
// halved scale and the doubled table would show, and the matvec paths.
TEST_CASE("MXFP4 scale decodes E8M0 as ggml", "[ops][mxfp4]") {
    CHECK(mxfp4_scale(0) == std::ldexp(1.0f, -128));
    CHECK(mxfp4_scale(1) == std::ldexp(1.0f, -127));
    CHECK(mxfp4_scale(2) == std::ldexp(1.0f, -126));
    CHECK(mxfp4_scale(127) == 0.5f);
    CHECK(mxfp4_scale(128) == 1.0f);
    CHECK(mxfp4_scale(254) == std::ldexp(1.0f, 126));
    // The spec's NaN code: 2^127, as ggml (mxfp4.hpp).
    CHECK(mxfp4_scale(255) == std::ldexp(1.0f, 127));
}

TEST_CASE("MXFP4 block decodes to the spec values", "[ops][mxfp4]") {
    // E2M1 (sign, 2 exponent bits, 1 mantissa bit) as the spec lists.
    constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                                 4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
                                 -2.0f, -3.0f, -4.0f, -6.0f};
    for (const int e : {0, 1, 100, 127, 128, 131, 200}) {
        INFO("e " << e);
        // Weight i has code i % 16, weight i + 16 code 15 - i % 16, so
        // both nibbles take all 16 codes.
        std::vector<std::byte> blk(kMxfp4BlockBytes);
        blk[0] = static_cast<std::byte>(e);
        for (int i = 0; i < 16; ++i) {
            blk[1 + i] = static_cast<std::byte>(i | ((15 - i) << 4));
        }
        const Mat m{TensorType::kMXFP4, blk.data(), 1, 32};
        REQUIRE(mat_row_bytes(m) == kMxfp4BlockBytes);
        std::vector<float> dq(32);
        dequant_row(m, 0, dq);
        for (int i = 0; i < 16; ++i) {
            REQUIRE(dq[i] == std::ldexp(kE2M1[i], e - 127));
            REQUIRE(dq[i + 16] == std::ldexp(kE2M1[15 - i], e - 127));
        }
    }
}

TEST_CASE("MXFP4 matvec matches dequant_row q8 and CUDA", "[ops][mxfp4]") {
    constexpr std::uint32_t rows = 5, nblk = 9, cols = nblk * 32;
    std::mt19937 rng(39);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> e_d(118, 130);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    std::vector<std::byte> w(std::size_t{rows} * nblk * kMxfp4BlockBytes);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    for (std::uint32_t i = 0; i < rows * nblk; ++i) {
        w[i * kMxfp4BlockBytes] = static_cast<std::byte>(e_d(rng));
    }
    const Mat m{TensorType::kMXFP4, w.data(), rows, cols};
    REQUIRE(is_q8_0_act_type(TensorType::kMXFP4));
    std::vector<float> mv(rows), q8(rows), dq(cols);
    matvec(m, x, mv);
    matvec_q8k(m, x, q8);
    for (std::uint32_t r = 0; r < rows; ++r) {
        dequant_row(m, r, dq);
        float ref = 0.0f, mag = 0.0f;
        for (std::uint32_t i = 0; i < cols; ++i) {
            ref += dq[i] * x[i];
            mag += std::fabs(dq[i] * x[i]);
        }
        INFO("row " << r);
        REQUIRE(mv[r] == Approx(ref).margin(1e-4 * mag));
        // The Q8_0 activation rounds x to 8 bits: about 1 / 254 of the
        // row's absolute products.
        REQUIRE(q8[r] == Approx(ref).margin(mag / 100.0f));
    }
    if (cuda_backend_usable()) {
        // No CUDA kernel: the weight has no device size, so the host
        // path runs (never MXFP4 bytes read as floats, i#1902).
        cuda_pool_reset();
        std::vector<float> got(rows);
        matvec_cuda(m, x, got);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[r] == Approx(mv[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}

// IQ1_M has no d field -- its f16 scale is assembled from the top
// nibbles of 4 scale u16s -- so random bytes could yield an inf/nan
// scale. Build a block with a sane assembled scale (0.05) and zero
// sub-scale bits, then check matvec == dequant_row dot and CUDA.
TEST_CASE("IQ1_M matvec matches dequant_row and CUDA",
          "[ops][iq1m]") {
    constexpr std::uint32_t rows = 3, nsb = 2, cols = nsb * 256;
    std::mt19937 rng(91);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    const std::uint16_t T = locus::backend::f32_to_f16(0.05f);
    std::uint16_t sc[4];
    for (int k = 0; k < 4; ++k) {
        sc[k] = static_cast<std::uint16_t>(((T >> (4 * k)) & 0xf)
                                           << 12);
    }
    std::vector<std::byte> w(static_cast<std::size_t>(rows) * nsb *
                             56);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    for (std::uint32_t i = 0; i < rows * nsb; ++i) {
        std::memcpy(w.data() + i * 56 + 48, sc, 8);  // sane scale
    }
    Mat m{TensorType::kIQ1_M, w.data(), rows, cols};
    std::vector<float> mv(rows), dq(cols);
    matvec(m, x, mv);
    for (std::uint32_t r = 0; r < rows; ++r) {
        dequant_row(m, r, dq);
        float ref = 0.0f;
        for (std::uint32_t i = 0; i < cols; ++i) {
            ref += dq[i] * x[i];
        }
        REQUIRE(mv[r] == Approx(ref).margin(1e-4));
    }
    if (cuda_backend_usable()) {
        cuda_pool_reset();
        std::vector<float> got(rows);
        matvec_cuda(m, x, got);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[r] ==
                    Approx(mv[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}

// R16 Q8_K activation-dot: matvec_q8k quantizes x to Q8_K and does an
// integer dot (ggml parity), matching llama.cpp bit-for-bit on the
// model goldens. Here we validate the integer dot TIGHTLY against an
// f32 dot that uses the SAME Q8_K-rounded activation (x round-tripped
// through Q8_K): the two are mathematically equal, differing only in
// summation order, so a port bug shows up immediately.
namespace {
std::vector<float> q8k_roundtrip(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (std::size_t b = 0; b * 256 < x.size(); ++b) {
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float a = std::abs(x[b * 256 + j]);
            if (a > amax) {
                amax = a;
                mx = x[b * 256 + j];
            }
        }
        if (amax == 0.0f) {
            continue;
        }
        const float iscale = -127.0f / mx, d = 1.0f / iscale;
        for (int j = 0; j < 256; ++j) {
            const int v = std::min(
                127, static_cast<int>(
                         std::lround(iscale * x[b * 256 + j])));
            y[b * 256 + j] = d * static_cast<float>(v);
        }
    }
    return y;
}
}  // namespace

TEST_CASE("Q8_K matvec matches the f32 dot of the Q8_K activation "
          "(K-quants)",
          "[ops][q8k]") {
    constexpr std::uint32_t rows = 4, cols = 512;  // 2 blocks/row
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    const std::vector<float> xq = q8k_roundtrip(x);
    for (TensorType t : {TensorType::kQ2_K, TensorType::kQ3_K,
                         TensorType::kQ4_K, TensorType::kQ5_K,
                         TensorType::kQ6_K, TensorType::kTQ1_0,
                         TensorType::kTQ2_0, TensorType::kIQ2_XXS,
                         TensorType::kIQ2_XS, TensorType::kIQ2_S,
                         TensorType::kIQ3_XXS, TensorType::kIQ3_S,
                         TensorType::kIQ1_S, TensorType::kIQ1_M,
                         TensorType::kIQ4_XS}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(
                t, 2, 200u + r + 7u * static_cast<std::uint32_t>(t));
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> ref(rows), got(rows);
        matvec(m, xq, ref);       // f32 dot, Q8_K-rounded activation
        matvec_q8k(m, x, got);    // integer dot, Q8_K activation
        bool nonzero = false;
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(t) << " row " << r);
            REQUIRE(got[r] ==
                    Approx(ref[r]).epsilon(1e-3).margin(1e-3));
            nonzero = nonzero || got[r] != 0.0f;
        }
        REQUIRE(nonzero);
    }
}

#if defined(__aarch64__)
TEST_CASE("matvec_neon matches the scalar reference for K-quants",
          "[ops][neon]") {
    constexpr std::uint32_t rows = 3, nblk = 2, cols = nblk * 256;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K,
                         TensorType::kIQ1_S}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(
                t, nblk,
                1000u + r +
                    10u * static_cast<std::uint32_t>(t));
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> ref(rows), got(rows);
        matvec(m, x, ref);        // scalar reference
        matvec_neon(m, x, got);   // vectorized kernel
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(t) << " row " << r);
            REQUIRE(got[r] ==
                    Approx(ref[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}
#endif

// Guard on the arch only: matvec_sse4 is defined for all x86-64
// builds (matvec_sse4.cpp has an SSE4.1 target); __SSE4_1__ is NOT set
// in this TU, so guarding on it would silently drop the test. Gate
// execution at runtime instead, since a non-SSE4.1 CPU would fault.
#if defined(__x86_64__)
TEST_CASE("matvec_sse4 matches the scalar reference for K-quants",
          "[ops][sse4]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    constexpr std::uint32_t rows = 3, nblk = 2, cols = nblk * 256;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    // sse4 covers Q4_K/Q6_K (no IQ1_S kernel there yet).
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(
                t, nblk,
                1000u + r +
                    10u * static_cast<std::uint32_t>(t));
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> ref(rows), got(rows);
        matvec(m, x, ref);        // scalar reference
        matvec_sse4(m, x, got);   // vectorized kernel
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(t) << " row " << r);
            REQUIRE(got[r] ==
                    Approx(ref[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}

// R11: the register-blocked batch kernel must be BIT-identical to n
// per-token matvec_sse4() calls, in row-major layout (out[r*n + t]).
TEST_CASE("matvec_batch_sse4 Q4_K/Q6_K byte-identical to per-token "
          "matvec_sse4 (R11)",
          "[ops][batch][sse4]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    constexpr std::uint32_t rows = 3, nblk = 2, cols = nblk * 256,
                            n = 5;
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> xb(static_cast<std::size_t>(n) * cols);
    for (auto& v : xb) {
        v = xd(rng);
    }
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(
                t, nblk,
                500u + r + 7u * static_cast<std::uint32_t>(t));
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> got(static_cast<std::size_t>(rows) * n);
        matvec_batch_sse4(m, xb, got, n);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t tk = 0; tk < n; ++tk) {
                float ref = 0.0f;
                matvec_sse4(mat_rows(m, r, 1),
                            {xb.data() +
                                 static_cast<std::size_t>(tk) * cols,
                             cols},
                            {&ref, 1});
                INFO("type " << static_cast<int>(t) << " row " << r
                             << " tok " << tk);
                REQUIRE(got[static_cast<std::size_t>(r) * n + tk] ==
                        ref);  // exact, not Approx
            }
        }
    }
}

// i#982: the F32 and BF16 batch reads a row once for 4 tokens, each
// token in the per-token kernel's order, so every value has its bits:
// full tiles, the 1 to 3 tokens left, and a column tail. 9 rows of 8192
// columns span several row blocks (blocks of 4 rows in F32, 8 in BF16),
// with a short last block.
TEST_CASE("matvec_batch_sse4 F32 and BF16 tiles give the per-token bits",
          "[ops][batch][sse4]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    std::mt19937 rng(982);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const auto check = [&](std::uint32_t rows, std::uint32_t cols) {
        std::vector<float> wf(std::size_t{rows} * cols);
        for (auto& v : wf) {
            v = xd(rng);
        }
        std::vector<std::uint16_t> wb(wf.size());
        for (std::size_t i = 0; i < wf.size(); ++i) {
            std::uint32_t u;
            std::memcpy(&u, &wf[i], sizeof u);
            wb[i] = static_cast<std::uint16_t>(u >> 16);
        }
        const Mat mats[] = {
            {TensorType::kF32, reinterpret_cast<const std::byte*>(wf.data()),
             rows, cols},
            {TensorType::kBF16,
             reinterpret_cast<const std::byte*>(wb.data()), rows, cols}};
        for (const Mat& m : mats) {
            for (std::uint32_t n : {1u, 3u, 4u, 5u, 9u}) {
                std::vector<float> xb(std::size_t{n} * cols);
                for (auto& v : xb) {
                    v = xd(rng);
                }
                std::vector<float> got(std::size_t{rows} * n);
                matvec_batch_sse4(m, xb, got, n);
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    std::vector<float> ref(rows);
                    matvec_sse4(m,
                                {xb.data() + std::size_t{tk} * cols, cols},
                                ref);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        INFO("type " << static_cast<int>(m.type) << " rows "
                                     << rows << " cols " << cols << " n "
                                     << n << " row " << r << " tok " << tk);
                        REQUIRE(got[std::size_t{r} * n + tk] == ref[r]);
                    }
                }
            }
        }
    };
    check(5, 70);
    check(9, 8192);
}

// i#691: the SSE4 Q8_K / Q8_0-activation batch (prefill's matvec) and
// the per-token SSE4 kernel are bit-identical to scalar matvec_q8k, for
// every token of a batch, so batched prefill equals the per-token path.
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
// i#706: the SSE4 kernels built with AVX give the SSE4 build's bits on
// every entry point, per token and batched, but one-token Q4_K and Q6_K,
// which take llama.cpp's rows there (i#1244) and stay within 1e-5.
TEST_CASE("sse4_avx kernels give the sse4 bits", "[ops][batch][sse4]") {
    if (!locus::sys::detect().avx) {
        SKIP("CPU lacks AVX");
    }
    // 7 rows: the block-32 kernels' four-row step and a 3-row tail.
    constexpr std::uint32_t rows = 7;
    std::mt19937 rng(706);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const auto check = [&](const Mat& m, std::uint32_t n) {
        INFO("type " << static_cast<int>(m.type) << " n " << n);
        const std::uint32_t cols = m.cols;
        std::vector<float> xb(std::size_t{n} * cols);
        for (auto& v : xb) {
            v = xd(rng);
        }
        const std::span<const float> x0(xb.data(), cols);
        std::vector<float> a(std::size_t{rows} * n), b(a.size());
        const auto same = [&] {
            REQUIRE(std::memcmp(a.data(), b.data(),
                                a.size() * sizeof(float)) == 0);
        };
        a.resize(rows);
        b.resize(rows);
        matvec_sse4(m, x0, a);
        sse4_avx::matvec_sse4(m, x0, b);
        same();
        matvec_sse4_q8k(m, x0, a);
        sse4_avx::matvec_sse4_q8k(m, x0, b);
        if (m.type == TensorType::kQ4_K || m.type == TensorType::kQ6_K) {
            // One token: the AVX build takes llama.cpp's rows (i#1244),
            // another float order, so close, not equal.
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(b[r] == Approx(a[r]).epsilon(1e-5).margin(1e-5));
            }
        } else {
            same();
        }
        a.resize(std::size_t{rows} * n);
        b.resize(a.size());
        matvec_batch_sse4(m, xb, a, n);
        sse4_avx::matvec_batch_sse4(m, xb, b, n);
        same();
        matvec_batch_sse4_q8k(m, xb, a, n);
        sse4_avx::matvec_batch_sse4_q8k(m, xb, b, n);
        same();
    };
    for (TensorType t : {TensorType::kQ2_K, TensorType::kQ3_K,
                         TensorType::kQ4_K, TensorType::kQ5_K,
                         TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(t, 8, 700u + r);
            w.insert(w.end(), row.begin(), row.end());
        }
        for (std::uint32_t n : {1u, 4u, 50u}) {
            check(Mat{t, w.data(), rows, 8 * 256}, n);
        }
    }
    // 25 blocks a row, so the odd tail block runs.
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    for (const auto& [t, bytes] : {std::pair{TensorType::kQ8_0, 34u},
                                   std::pair{TensorType::kQ4_0, 18u}}) {
        std::vector<std::byte> w(std::size_t{rows} * 25 * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        for (std::uint32_t n : {1u, 4u, 7u}) {
            check(Mat{t, w.data(), rows, 800}, n);
        }
    }
    std::vector<float> wf(std::size_t{rows} * 70);
    for (auto& v : wf) {
        v = xd(rng);
    }
    check(Mat{TensorType::kF32, reinterpret_cast<const std::byte*>(wf.data()),
              rows, 70},
          5);
    // i#982: BF16, with the 6-column tail past the 8-wide steps.
    std::vector<std::uint16_t> wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        std::uint32_t u;
        std::memcpy(&u, &wf[i], sizeof u);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
    }
    check(Mat{TensorType::kBF16, reinterpret_cast<const std::byte*>(wb.data()),
              rows, 70},
          5);
}

// i#801: under LOCUS_CPU_FAST the sse4_avx Q4_K / Q6_K one-token rows
// take llama.cpp's __AVX__ float order. Not the scalar bits, but within
// a float reordering's error of scalar matvec_q8k; other types are left
// to the default path.
TEST_CASE("llama-order Q4_K and Q6_K rows track the scalar dots",
          "[ops][sse4][fast]") {
    if (!locus::sys::detect().avx) {
        SKIP("CPU lacks AVX");
    }
    constexpr std::uint32_t rows = 5;
    std::mt19937 rng(801);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        for (std::uint32_t nblk : {1u, 3u, 8u}) {
            std::vector<std::byte> w;
            for (std::uint32_t r = 0; r < rows; ++r) {
                auto row = k_quant_row(t, nblk, 800u + r);
                w.insert(w.end(), row.begin(), row.end());
            }
            const Mat m{t, w.data(), rows, nblk * 256};
            std::vector<float> x(m.cols);
            for (auto& v : x) {
                v = xd(rng);
            }
            std::vector<float> ref(rows), got(rows), again(rows);
            matvec_q8k(m, x, ref);
            REQUIRE(sse4_avx::matvec_q8k_llama_avx(m, x, got));
            REQUIRE(sse4_avx::matvec_q8k_llama_avx(m, x, again));
            REQUIRE(got == again);  // the same steps every call
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(t) << " blocks " << nblk
                             << " row " << r);
                CHECK(std::fabs(got[r] - ref[r]) <=
                      1e-5f * (1.0f + std::fabs(ref[r])));
            }
        }
    }
    // Other types go to the default path.
    auto row = k_quant_row(TensorType::kQ5_K, 1, 1);
    const Mat q5{TensorType::kQ5_K, row.data(), 1, 256};
    std::vector<float> x(256, 0.5f), out(1, -7.0f);
    REQUIRE_FALSE(sse4_avx::matvec_q8k_llama_avx(q5, x, out));
    REQUIRE(out[0] == -7.0f);
}
#endif

TEST_CASE("matvec_batch_sse4_q8k matches the per-token and scalar q8k "
          "dots",
          "[ops][batch][sse4]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    // 7 rows: the block-32 kernels' four-row step and a 3-row tail.
    constexpr std::uint32_t rows = 7;
    std::mt19937 rng(211);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const auto check = [&](const Mat& m, std::uint32_t n) {
        const std::uint32_t cols = m.cols;
        std::vector<float> xb(std::size_t{n} * cols);
        for (auto& v : xb) {
            v = xd(rng);
        }
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_sse4_q8k(m, xb, got, n);
        // i#1198's split: the batch quantized in two token ranges, then
        // two row slices (3 and 4 rows) dotted against it, as the model
        // runs them; the same bits.
        locus::backend::QuantBatch qb;
        if (q8k_batch_size_sse4(m, n, qb)) {
            q8k_batch_quantize_sse4(m, xb, 0, n / 2, qb);
            q8k_batch_quantize_sse4(m, xb, n / 2, n, qb);
            std::vector<float> split(std::size_t{rows} * n);
            const std::uint32_t r_mid = 3;
            matvec_q8k_batch_pre_sse4(
                locus::backend::mat_rows(m, 0, r_mid), qb,
                std::span(split.data(), std::size_t{r_mid} * n), n);
            matvec_q8k_batch_pre_sse4(
                locus::backend::mat_rows(m, r_mid, rows - r_mid), qb,
                std::span(split.data() + std::size_t{r_mid} * n,
                          std::size_t{rows - r_mid} * n),
                n);
            REQUIRE(split == got);
        }
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            const std::span<const float> x(xb.data() + std::size_t{tk} * cols,
                                           cols);
            std::vector<float> ref(rows), one(rows);
            matvec_q8k(m, x, ref);
            matvec_sse4_q8k(m, x, one);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(m.type) << " cols " << cols
                             << " r=" << r << " t=" << tk);
                // Q4_K and Q6_K fold their integer sums into 4 lanes
                // (i#1244): the scalar kernel's total in another f32
                // grouping. The batch keeps the one-token bits either way.
                if (m.type == TensorType::kQ4_K ||
                    m.type == TensorType::kQ6_K) {
                    REQUIRE(one[r] ==
                            Approx(ref[r]).epsilon(1e-5).margin(1e-4));
                } else {
                    REQUIRE(one[r] == ref[r]);
                }
                REQUIRE(got[std::size_t{r} * n + tk] == one[r]);
            }
        }
    };
    // 8 blocks (2048 columns): the token tile is 48, so n = 50 and 51
    // span two tiles, the second a tail of 2 and of 3 tokens.
    for (TensorType t : {TensorType::kQ2_K, TensorType::kQ3_K,
                         TensorType::kQ4_K, TensorType::kQ5_K,
                         TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(t, 8, 900u + r);
            w.insert(w.end(), row.begin(), row.end());
        }
        check(Mat{t, w.data(), rows, 8 * 256}, 50);
        check(Mat{t, w.data(), rows, 8 * 256}, 51);
    }
    // Block-32 weights, 25 blocks a row (the odd tail block runs): Q8_0
    // takes the SSE4 kernel, Q4_0 and IQ4_NL the nibble-decoding one,
    // Q5_0 the one that adds the high bits (i#1077); 1408 columns too
    // (Qwen1.5-MoE's expert down rows, 44 blocks).
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    for (const auto& [t, bytes] : {std::pair{TensorType::kQ8_0, 34u},
                                   std::pair{TensorType::kQ4_0, 18u},
                                   std::pair{TensorType::kQ5_0, 22u},
                                   std::pair{TensorType::kIQ4_NL, 18u}}) {
        std::vector<std::byte> w(std::size_t{rows} * 25 * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        // Tails of 3, 2 and 1 tokens after the four-token steps.
        check(Mat{t, w.data(), rows, 800}, 7);
        check(Mat{t, w.data(), rows, 800}, 6);
        // The token tile is 122 at 800 columns: 125 tokens end on a
        // second tile of 3, 245 on a third tile of 1 (the lone token).
        check(Mat{t, w.data(), rows, 800}, 125);
        check(Mat{t, w.data(), rows, 800}, 245);
        std::vector<std::byte> w2(std::size_t{rows} * 44 * bytes);
        for (auto& by : w2) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w2.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w2.data() + bl * bytes, &d, 2);
        }
        check(Mat{t, w2.data(), rows, 1408}, 9);
    }
    // The IQ types with an sse4 dot: random bytes are valid codes, signs
    // and scales; 8 blocks a row, 50 tokens over two tiles.
    for (const auto& [t, bytes] : {std::pair{TensorType::kIQ2_XXS, 66u},
                                   std::pair{TensorType::kIQ2_S, 82u},
                                   std::pair{TensorType::kIQ4_XS, 136u},
                                   std::pair{TensorType::kIQ3_XXS, 98u},
                                   std::pair{TensorType::kIQ3_S, 110u},
                                   std::pair{TensorType::kIQ1_S, 50u},
                                   std::pair{TensorType::kIQ1_M, 56u},
                                   std::pair{TensorType::kIQ2_XS, 74u},
                                   std::pair{TensorType::kTQ1_0, 54u},
                                   std::pair{TensorType::kTQ2_0, 66u}}) {
        std::vector<std::byte> w(std::size_t{rows} * 8 * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::byte* blk = w.data() + bl * bytes;
            if (t == TensorType::kTQ1_0 || t == TensorType::kTQ2_0) {
                // The ternary types keep their f16 scale last.
                std::memcpy(blk + bytes - 2, &d, 2);
                continue;
            }
            if (t != TensorType::kIQ1_M) {
                std::memcpy(blk, &d, 2);
                continue;
            }
            // IQ1_M's f16 scale is the top nibbles of the four 16-bit
            // words at 48 (random ones could be inf / NaN).
            std::uint16_t sc[4];
            std::memcpy(sc, blk + 48, 8);
            for (int k = 0; k < 4; ++k) {
                sc[k] = static_cast<std::uint16_t>(
                    (sc[k] & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
            }
            std::memcpy(blk + 48, sc, 8);
        }
        check(Mat{t, w.data(), rows, 8 * 256}, 50);
    }
    // The maddubs edges (i#708): every weight -128 (|w| reads as 128
    // unsigned) against activations that quantize to +-127 in every
    // lane, the largest pair sums (2 x 128 x 127, under int16's max).
    {
        constexpr std::uint32_t cols = 64, n = 5;
        std::vector<std::byte> w(std::size_t{rows} * (cols / 32) * 34);
        for (std::size_t bl = 0; bl < w.size() / 34; ++bl) {
            const std::uint16_t d = f32_to_f16(0.01f);
            std::memcpy(w.data() + bl * 34, &d, 2);
            std::memset(w.data() + bl * 34 + 2, 0x80, 32);  // -128
        }
        const Mat m{TensorType::kQ8_0, w.data(), rows, cols};
        std::vector<float> xb(std::size_t{n} * cols);
        for (std::size_t i = 0; i < xb.size(); ++i) {
            xb[i] = (i / 7) % 2 ? -3.0f : 3.0f;  // equal |x|: q = +-127
        }
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_sse4_q8k(m, xb, got, n);
        // i#1198's split: the batch quantized in two token ranges, then
        // two row slices (3 and 4 rows) dotted against it, as the model
        // runs them; the same bits.
        locus::backend::QuantBatch qb;
        if (q8k_batch_size_sse4(m, n, qb)) {
            q8k_batch_quantize_sse4(m, xb, 0, n / 2, qb);
            q8k_batch_quantize_sse4(m, xb, n / 2, n, qb);
            std::vector<float> split(std::size_t{rows} * n);
            const std::uint32_t r_mid = 3;
            matvec_q8k_batch_pre_sse4(
                locus::backend::mat_rows(m, 0, r_mid), qb,
                std::span(split.data(), std::size_t{r_mid} * n), n);
            matvec_q8k_batch_pre_sse4(
                locus::backend::mat_rows(m, r_mid, rows - r_mid), qb,
                std::span(split.data() + std::size_t{r_mid} * n,
                          std::size_t{rows - r_mid} * n),
                n);
            REQUIRE(split == got);
        }
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            const std::span<const float> x(xb.data() + std::size_t{tk} * cols,
                                           cols);
            std::vector<float> ref(rows), one(rows);
            matvec_q8k(m, x, ref);
            matvec_sse4_q8k(m, x, one);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(one[r] == ref[r]);
                REQUIRE(got[std::size_t{r} * n + tk] == ref[r]);
            }
        }
    }
    // The kernel moves the weights' sign onto the activations, so an
    // activation quant must never be -128: the quantizer's |q| <= 127.
    {
        std::uniform_real_distribution<float> big(-1e6f, 1e6f);
        std::vector<float> x(4096);
        for (auto& v : x) {
            v = big(rng);
        }
        x[0] = 0.0f;  // and a block whose max is reached exactly
        for (std::size_t j = 0; j < 32; ++j) {
            x[32 + j] = j % 2 ? -5.0f : 5.0f;
        }
        std::vector<float> d(x.size() / 32);
        std::vector<std::int8_t> q(x.size());
        quantize_activation_q8_0(x, d.data(), q.data());
        for (const std::int8_t v : q) {
            REQUIRE(v >= -127);
            REQUIRE(v <= 127);
        }
    }
}

TEST_CASE("sse4 block-32 four-row step takes rare f16 scales as the "
          "scalar does",
          "[ops][sse4]") {
    if (!locus::sys::detect().sse4) {
        SKIP("CPU lacks SSE4.1");
    }
    // The four-row step converts its four scales in one vector: zeros of
    // both signs, subnormals, negatives and the largest normal give the
    // scalar kernel's bits.
    const std::uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x83ff,
                                    0x03ff, 0x0400, 0xbc00, 0x7bff,
                                    0x1c00, 0xa155, 0x0200, 0x8001};
    constexpr std::uint32_t rows = 8, nb = 6;
    std::mt19937 rng(509);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 34);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 34; ++bl) {
        std::memcpy(w.data() + bl * 34, &scales[bl % std::size(scales)], 2);
    }
    std::vector<float> x(nb * 32);
    for (auto& v : x) {
        v = xd(rng);
    }
    const Mat m{TensorType::kQ8_0, w.data(), rows, nb * 32};
    std::vector<float> ref(rows), got(rows);
    matvec_q8k(m, x, ref);
    matvec_sse4_q8k(m, x, got);
    for (std::uint32_t r = 0; r < rows; ++r) {
        INFO("row " << r);
        REQUIRE(std::bit_cast<std::uint32_t>(got[r]) ==
                std::bit_cast<std::uint32_t>(ref[r]));
    }
}
#endif

// Per-token CUDA device kernels vs the scalar reference, across every
// GPU-handled K-/IQ-quant. The IQ/Q2_K kernels port dequant_block_*
// (grids + signs + codebook) onto the device; each materializes the
// super-block then dots i=0..255 matching dot_k_quant. Runtime-gated
// on a usable CUDA device (SKIP on non-CUDA builds / no GPU).
TEST_CASE("matvec_cuda matches the scalar reference for K-/IQ-quants",
          "[ops][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();  // drop any stale pages from prior test cases
    constexpr std::uint32_t rows = 3, nblk = 2, cols = nblk * 256;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = dist(rng);
    }
    for (TensorType t :
         {TensorType::kQ2_K, TensorType::kQ4_K, TensorType::kQ5_K,
          TensorType::kQ6_K, TensorType::kIQ1_S,
          TensorType::kIQ2_XXS, TensorType::kIQ2_XS,
          TensorType::kIQ2_S, TensorType::kIQ3_XXS,
          TensorType::kIQ3_S, TensorType::kIQ4_XS,
          TensorType::kTQ1_0, TensorType::kTQ2_0}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(
                t, nblk,
                2000u + r +
                    13u * static_cast<std::uint32_t>(t));
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> ref(rows), got(rows);
        matvec(m, x, ref);       // scalar reference
        // Reset per type: w's address is recycled across iterations
        // and some types share a byte size (TQ2_0 == IQ2_XXS = 396B),
        // which the pool's size-check alone would not disambiguate.
        cuda_pool_reset();
        matvec_cuda(m, x, got);  // device kernel
        for (std::uint32_t r = 0; r < rows; ++r) {
            INFO("type " << static_cast<int>(t) << " row " << r);
            REQUIRE(got[r] ==
                    Approx(ref[r]).epsilon(1e-4).margin(1e-4));
        }
    }
}

// R11 CUDA: the batched kernel must be BIT-identical to n per-token
// matvec_cuda() calls (row-major out[r*n + t]), also past 32 tokens,
// where it runs in 32-token slices. Not arch-guarded: gated at
// runtime on a usable CUDA device.
TEST_CASE("matvec_batch_cuda (K-quants / Q8_0 / IQ4 / Q4_0 / Q5_0 / BF16 / "
          "F16) matches per-token matvec_cuda (R11; exact below the GEMM)",
          "[ops][batch][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    cuda_pool_reset();  // drop any stale pages from prior test cases
    // 9 rows: two full 4-row (one warp per row) blocks and a partial one;
    // for the Q4_K, Q6_K and Q8_0 tiles (16 rows a block), one partial.
    // 1280 columns: the 40 blocks of Q8_0, IQ4_NL, Q4_0 and Q5_0 are one
    // full 32-block pass and a partial one.
    constexpr std::uint32_t rows = 9, nblk = 5, cols = nblk * 256;
    // One token (the per-token kernel); one slice; one slice plus one
    // token; two full slices; and two full slices plus one token.
    for (std::uint32_t n : {1u, 5u, 33u, 64u, 65u}) {
        std::mt19937 rng(41 + n);
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<float> xb(static_cast<std::size_t>(n) * cols);
        for (auto& v : xb) {
            v = xd(rng);
        }
        for (TensorType t : {TensorType::kQ4_K, TensorType::kQ5_K,
                             TensorType::kQ6_K, TensorType::kQ8_0,
                             TensorType::kIQ4_NL, TensorType::kIQ4_XS,
                             TensorType::kQ4_0, TensorType::kQ5_0,
                             TensorType::kBF16, TensorType::kF16}) {
            std::vector<std::byte> w;
            std::uniform_int_distribution<int> qd(-127, 127);
            std::uniform_real_distribution<float> dd(0.01f, 0.2f);
            std::uniform_int_distribution<int> byte_d(0, 255);
            std::uniform_real_distribution<float> wd(-0.2f, 0.2f);
            for (std::uint32_t r = 0; r < rows; ++r) {
                if (t == TensorType::kBF16 || t == TensorType::kF16) {
                    // 16-bit weights from random floats (random bit
                    // patterns hold NaN and infinity).
                    for (std::uint32_t c = 0; c < cols; ++c) {
                        const float f = wd(rng);
                        std::uint16_t h;
                        if (t == TensorType::kF16) {
                            h = locus::backend::f32_to_f16(f);
                        } else {
                            std::uint32_t u;
                            std::memcpy(&u, &f, 4);
                            h = static_cast<std::uint16_t>(u >> 16);
                        }
                        const auto* p = reinterpret_cast<const std::byte*>(&h);
                        w.insert(w.end(), p, p + 2);
                    }
                    continue;
                }
                if (t == TensorType::kIQ4_NL || t == TensorType::kQ4_0 ||
                    t == TensorType::kQ5_0) {
                    // 18- or 22-byte blocks: random nibbles (and high
                    // bits), a sane f16 scale.
                    const std::size_t bytes = t == TensorType::kQ5_0 ? 22 : 18;
                    for (std::uint32_t b = 0; b < cols / 32; ++b) {
                        std::byte blk[22];
                        for (std::size_t i = 0; i < bytes; ++i) {
                            blk[i] = static_cast<std::byte>(byte_d(rng));
                        }
                        const std::uint16_t d =
                            locus::backend::f32_to_f16(dd(rng));
                        std::memcpy(blk, &d, 2);
                        w.insert(w.end(), blk, blk + bytes);
                    }
                    continue;
                }
                if (t == TensorType::kQ8_0) {
                    for (std::uint32_t b = 0; b < cols / 32; ++b) {
                        std::vector<int> q(32);
                        for (auto& v : q) {
                            v = qd(rng);
                        }
                        auto blk = q8_0_row(dd(rng), q);
                        w.insert(w.end(), blk.begin(), blk.end());
                    }
                    continue;
                }
                auto row = k_quant_row(
                    t, nblk,
                    300u + r + 9u * static_cast<std::uint32_t>(t));
                w.insert(w.end(), row.begin(), row.end());
            }
            Mat m{t, w.data(), rows, cols};
            // Reset per weight: w's address is recycled across
            // iterations, and the per-row reference pages (keyed by
            // w + r * row bytes, one row's size) of an earlier weight of
            // the same type and size would match this one's.
            cuda_pool_reset();
            std::vector<float> got(static_cast<std::size_t>(rows) * n);
            matvec_batch_cuda(m, xb, got, n);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    float ref = 0.0f;
                    matvec_cuda(mat_rows(m, r, 1),
                                {xb.data() +
                                     static_cast<std::size_t>(tk) * cols,
                                 cols},
                                {&ref, 1});
                    INFO("type " << static_cast<int>(t) << " n " << n
                                 << " row " << r << " tok " << tk);
                    // From 32 tokens Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS,
                    // BF16 and F16 run a GEMM (i#1200, i#1422, i#1642;
                    // where cuBLAS is built in): its own sum order, so
                    // close, not exact. The random rows sum terms near
                    // 1 to results near 0.1 (Q6_K's int8 scales), so
                    // the order moves them by about 1e-4; a wrong
                    // dequantize would by about 1.
                    const bool gemm =
                        n >= 32 && (t == TensorType::kQ4_K ||
                                    t == TensorType::kQ5_K ||
                                    t == TensorType::kQ6_K ||
                                    t == TensorType::kQ8_0 ||
                                    t == TensorType::kIQ4_XS ||
                                    t == TensorType::kBF16 ||
                                    t == TensorType::kF16);
                    const float g = got[static_cast<std::size_t>(r) * n + tk];
                    if (gemm) {
                        // Q8_0's per-token kernel runs Q8_0 activations
                        // (i#1254), the GEMM f32 ones: the GEMM is held
                        // to the CPU's f32 matvec there.
                        if (t == TensorType::kQ8_0 &&
                            locus::backend::cuda_q8_int8_on()) {
                            matvec(mat_rows(m, r, 1),
                                   {xb.data() +
                                        static_cast<std::size_t>(tk) * cols,
                                    cols},
                                   {&ref, 1});
                        }
                        REQUIRE(g == Catch::Approx(ref).epsilon(1e-3).margin(
                                         1e-3));
                    } else {
                        REQUIRE(g == ref);  // exact
                    }
                }
            }
        }
    }
}

/**
 * Two-block (512-float) rows for checking a SIMD activation quantizer
 * against the scalar one: random rows (several scales), an all-zero
 * row (the d = 0 path), rows built so that x * iscale lands exactly on
 * k + 0.5 (the round-half-to-even ties where a different rounding would
 * show), and NaN rows (the scalar max scans skip them).
 */
[[maybe_unused]] std::vector<std::vector<float>> quantizer_edge_rows() {
    std::mt19937 rng(107);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::vector<float>> rows;
    for (const float s : {1.0f, 1e-3f, 37.5f}) {
        std::vector<float> r(512);
        for (auto& v : r) {
            v = ud(rng) * s;
        }
        rows.push_back(r);
    }
    rows.emplace_back(512, 0.0f);  // an all-zero block takes the d = 0 path
    {
        // Q8_K: max = -127 gives iscale = 1, so x = k + 0.5 is a tie.
        // Block 2 puts its maximum in the middle (first occurrence).
        std::vector<float> r(512);
        for (int j = 0; j < 256; ++j) {
            r[j] = j == 0 ? -127.0f : static_cast<float>(j % 120) - 60.5f;
        }
        for (int j = 256; j < 512; ++j) {
            r[j] = j == 400 ? 99.0f : (j == 450 ? -99.0f : 0.25f * (j % 7));
        }
        rows.push_back(r);
        // Q8_0: amax 127 gives d = 1, id = 1, so x = k + 0.5 is a tie.
        std::vector<float> t(512);
        for (int j = 0; j < 512; ++j) {
            t[j] = j % 32 == 0 ? 127.0f : static_cast<float>(j % 50) - 24.5f;
        }
        rows.push_back(t);
    }
    {
        // NaN: one in a block, one at index 0, and a whole NaN block;
        // the scalar max scans skip them.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> r = rows[0];
        r[5] = nan;
        r[256] = nan;
        rows.push_back(r);
        std::vector<float> all(512, nan);
        for (int j = 256; j < 512; ++j) {
            all[j] = rows[1][j];
        }
        rows.push_back(all);
        // A NaN with payload bits (i#473): nearest_int's bit trick would
        // turn them into a nonzero quant; both paths give 0.
        std::vector<float> pay = rows[0];
        pay[17] = std::bit_cast<float>(0x7fc12345u);
        pay[300] = std::bit_cast<float>(0xffc0abcdu);
        rows.push_back(pay);
    }
    return rows;
}

#if defined(__x86_64__)
// i#1198: the SSE4.1 Q8_K quantize (and its AVX build on an AVX CPU)
// gives the scalar's bits on the edge rows, plus two x86-only rows: a
// block whose largest |x| is a denormal (iscale overflows to inf, so
// nearest_int sees inf and NaN products: the scalar keeps an int's low
// byte, not a saturated one), and a block whose largest |x| comes twice
// with both signs (the first one's sign is kept).
TEST_CASE("sse4 q8k quantize is bit-identical to the scalar",
          "[ops][sse4][q8k]") {
    auto rows = quantizer_edge_rows();
    std::vector<float> e(512, 0.0f);
    e[3] = 1e-45f;  // the smallest denormal: -127 / x overflows
    e[7] = -1e-45f;
    e[300] = 0.5f;  // block 2: |x| 2.0 twice, the negative one first
    e[301] = -2.0f;
    e[302] = 2.0f;
    e[400] = 1.25f;
    rows.push_back(e);
    using Q = void (*)(std::span<const float>, float*, std::int8_t*,
                       std::int16_t*);
    std::vector<std::pair<const char*, Q>> impls = {
        {"sse4", &quantize_activation_q8k_sse4}};
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
    if (locus::sys::detect().avx) {
        impls.emplace_back("sse4_avx",
                           &sse4_avx::quantize_activation_q8k_sse4);
    }
#endif
    for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        const std::span<const float> x(rows[ri]);
        std::vector<float> da(2), db(2);
        std::vector<std::int8_t> qa(512), qb(512);
        std::vector<std::int16_t> sa(32), sb(32);
        quantize_activation_q8k(x, da.data(), qa.data(), sa.data());
        for (const auto& [name, fn] : impls) {
            INFO("row " << ri << " " << name);
            fn(x, db.data(), qb.data(), sb.data());
            REQUIRE(std::memcmp(da.data(), db.data(), 2 * sizeof(float)) ==
                    0);
            REQUIRE(qa == qb);
            REQUIRE(sa == sb);
        }
    }
}
#endif

#if defined(__aarch64__)
TEST_CASE("matvec_batch_neon is byte-identical to per-token neon",
          "[ops][batch][neon]") {
    // R11 register-blocked kernel must be bit-for-bit equal to n
    // separate matvec_neon() calls: Q4_K and Q6_K. The types with no
    // NEON dot (Q5_K, Q3_K, the IQ2 types) take the row-block dequant
    // path for n > 1 (i#1684), another sum order, so they are checked
    // within a tolerance instead (check_batch_dequant_types).
    constexpr std::uint32_t rows = 5, blocks = 2,
                            cols = blocks * 256, n = 6;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> xb(static_cast<std::size_t>(n) * cols);
    for (auto& v : xb) {
        v = xd(rng);
    }
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(t, blocks, 100 + r);
            w.insert(w.end(), row.begin(), row.end());
        }
        Mat m{t, w.data(), rows, cols};
        std::vector<float> got(static_cast<std::size_t>(rows) * n);
        matvec_batch_neon(m, xb, got, n);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t tk = 0; tk < n; ++tk) {
                float ref = 0.0f;
                matvec_neon(
                    mat_rows(m, r, 1),
                    {xb.data() +
                         static_cast<std::size_t>(tk) * cols,
                     cols},
                    {&ref, 1});
                INFO("type " << static_cast<int>(t) << " r=" << r
                             << " t=" << tk);
                REQUIRE(got[static_cast<std::size_t>(r) * n + tk] ==
                        ref);
            }
        }
    }
}

TEST_CASE("matvec_batch_neon BF16 and F16 tiles are byte-identical to "
          "per-token neon",
          "[ops][batch][neon]") {
    // 2-row x 4-token tiles, an odd last row, leftover tokens, and a
    // column count that is not a multiple of 8 (the scalar tail).
    constexpr std::uint32_t rows = 5;
    std::mt19937 rng(257);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (const TensorType type : {TensorType::kBF16, TensorType::kF16})
    for (std::uint32_t cols : {64u, 523u}) {
        std::vector<std::uint16_t> w(std::size_t{rows} * cols);
        for (auto& v : w) {
            const float f = xd(rng);
            if (type == TensorType::kF16) {
                v = f32_to_f16(f);
                continue;
            }
            std::uint32_t u;
            std::memcpy(&u, &f, sizeof u);
            v = static_cast<std::uint16_t>(u >> 16);
        }
        const Mat m{type, reinterpret_cast<const std::byte*>(w.data()),
                    rows, cols};
        for (std::uint32_t n : {1u, 4u, 6u, 9u}) {
            std::vector<float> xb(std::size_t{n} * cols);
            for (auto& v : xb) v = xd(rng);
            std::vector<float> got(std::size_t{rows} * n);
            matvec_batch_neon(m, xb, got, n);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    float ref = 0.0f;
                    matvec_neon(mat_rows(m, r, 1),
                                {xb.data() + std::size_t{tk} * cols, cols},
                                {&ref, 1});
                    INFO("type " << static_cast<int>(type) << " cols "
                                 << cols << " n " << n << " r=" << r
                                 << " t=" << tk);
                    REQUIRE(got[std::size_t{r} * n + tk] == ref);
                }
            }
        }
    }
}

// i#982: the F32 batch in the same 2-row x 4-token tiles, each dot in
// dot_f32_neon's order: the per-token bits (the CPU attention's score
// and value passes run on it).
TEST_CASE("matvec_batch_neon F32 tiles are byte-identical to per-token neon",
          "[ops][batch][neon]") {
    constexpr std::uint32_t rows = 5;
    std::mt19937 rng(982);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (std::uint32_t cols : {64u, 523u}) {
        std::vector<float> w(std::size_t{rows} * cols);
        for (auto& v : w) v = xd(rng);
        const Mat m{TensorType::kF32,
                    reinterpret_cast<const std::byte*>(w.data()), rows, cols};
        for (std::uint32_t n : {1u, 4u, 6u, 9u}) {
            std::vector<float> xb(std::size_t{n} * cols);
            for (auto& v : xb) v = xd(rng);
            std::vector<float> got(std::size_t{rows} * n);
            matvec_batch_neon(m, xb, got, n);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    float ref = 0.0f;
                    matvec_neon(mat_rows(m, r, 1),
                                {xb.data() + std::size_t{tk} * cols, cols},
                                {&ref, 1});
                    INFO("cols " << cols << " n " << n << " r=" << r
                                 << " t=" << tk);
                    REQUIRE(got[std::size_t{r} * n + tk] == ref);
                }
            }
        }
    }
}

TEST_CASE("matvec_batch_neon_q8k matches the per-token q8k dots",
          "[ops][batch][neon]") {
    // n = 11. Q4_K / Q6_K run two 4-token passes and a 3-token tail
    // through their multi-token sdot kernels (their own float order):
    // within f32 rounding of the scalar Q8_K dot, and a token's value
    // does not depend on its place in the batch. Q5_K, Q3_K, IQ2_XXS
    // and IQ2_S run one 8-token pass and a 3-token tail through kernels
    // whose every token gets the scalar dot's bits (i#733, i#739), and
    // block-32 types take the bit-identical 4-token kernel: all equal
    // matvec_neon_q8k exactly.
    constexpr std::uint32_t rows = 5, n = 11;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    // i#1198's split, as the model runs it: the batch quantized in two
    // token ranges, then two row slices (2 and 3 rows) dotted against
    // it; the same bits as the whole call, for the types it takes.
    const auto split = [&](const Mat& m, std::span<const float> xb,
                           const std::vector<float>& got) {
        locus::backend::QuantBatch qb;
        if (!q8k_batch_size_neon(m, n, qb)) {
            return;
        }
        q8k_batch_quantize_neon(m, xb, 0, n / 2, qb);
        q8k_batch_quantize_neon(m, xb, n / 2, n, qb);
        std::vector<float> s(std::size_t{rows} * n);
        matvec_q8k_batch_pre_neon(mat_rows(m, 0, 2), qb,
                                  std::span(s.data(), std::size_t{2} * n), n);
        matvec_q8k_batch_pre_neon(
            mat_rows(m, 2, rows - 2), qb,
            std::span(s.data() + std::size_t{2} * n,
                      std::size_t{rows - 2} * n),
            n);
        INFO("split, type " << static_cast<int>(m.type));
        REQUIRE(s == got);
    };
    const auto tokens = [&](std::uint32_t cols) {
        std::vector<float> xb(std::size_t{n} * cols);
        for (auto& v : xb) {
            v = xd(rng);
        }
        return xb;
    };
    const std::uint32_t kcols = 2 * 256;
    const auto xk = tokens(kcols);
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K,
                         TensorType::kQ5_K, TensorType::kQ3_K,
                         TensorType::kIQ2_XXS, TensorType::kIQ2_S}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(t, 2, 200 + r);
            w.insert(w.end(), row.begin(), row.end());
        }
        const Mat m{t, w.data(), rows, kcols};
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_neon_q8k(m, xk, got, n);
        split(m, xk, got);
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            const std::span<const float> x(xk.data() + std::size_t{tk} * kcols,
                                           kcols);
            std::vector<float> ref(rows), one(rows);
            matvec_q8k(m, x, ref);
            matvec_batch_neon_q8k(m, x, one, 1);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(t) << " r=" << r
                             << " t=" << tk);
                const float g = got[std::size_t{r} * n + tk];
                REQUIRE(g == one[r]);
                if (t != TensorType::kQ4_K && t != TensorType::kQ6_K) {
                    float neon = 0.0f;
                    matvec_neon_q8k(mat_rows(m, r, 1), x, {&neon, 1});
                    REQUIRE(g == neon);
                    REQUIRE(g == ref[r]);  // the scalar bits
                } else {
                    REQUIRE(g == Approx(ref[r]).epsilon(1e-5).margin(1e-4));
                }
            }
        }
    }
    // 25 blocks per row: the odd-block tail runs too. Every block-32
    // type, Q5_0 too (i#1077), equals the scalar dot as well.
    const std::uint32_t bcols = 800;
    const auto xq = tokens(bcols);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    for (const auto& [t, bytes] : {std::pair{TensorType::kQ8_0, 34u},
                                   std::pair{TensorType::kQ4_0, 18u},
                                   std::pair{TensorType::kQ5_0, 22u},
                                   std::pair{TensorType::kIQ4_NL, 18u}}) {
        std::vector<std::byte> w(std::size_t{rows} * (bcols / 32) * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        const Mat m{t, w.data(), rows, bcols};
        std::vector<float> got(std::size_t{rows} * n);
        matvec_batch_neon_q8k(m, xq, got, n);
        split(m, xq, got);
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            const std::span<const float> x(xq.data() + std::size_t{tk} * bcols,
                                           bcols);
            std::vector<float> ref(rows), scalar(rows);
            matvec_neon_q8k(m, x, ref);
            matvec_q8k(m, x, scalar);
            for (std::uint32_t r = 0; r < rows; ++r) {
                INFO("type " << static_cast<int>(t) << " r=" << r
                             << " t=" << tk);
                REQUIRE(got[std::size_t{r} * n + tk] == ref[r]);
                REQUIRE(ref[r] == scalar[r]);
            }
        }
    }
}

TEST_CASE("neon activation quantizers are bit-identical to the scalar",
          "[ops][neon][q8k]") {
    const auto rows = quantizer_edge_rows();
    for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        INFO("row " << ri);
        const std::span<const float> x(rows[ri]);
        std::vector<float> da(2), db(2);
        std::vector<std::int8_t> qa(512), qb(512);
        std::vector<std::int16_t> sa(32), sb(32);
        quantize_activation_q8k(x, da.data(), qa.data(), sa.data());
        quantize_activation_q8k_neon(x, db.data(), qb.data(), sb.data());
        REQUIRE(da == db);
        REQUIRE(qa == qb);
        REQUIRE(sa == sb);
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (std::isnan(x[j])) {
                INFO("q8k nan at " << j);
                REQUIRE(qa[j] == 0);
            }
        }
        std::vector<float> ea(16), eb(16);
        quantize_activation_q8_0(x, ea.data(), qa.data());
        quantize_activation_q8_0_neon(x, eb.data(), qb.data());
        REQUIRE(ea == eb);
        REQUIRE(qa == qb);
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (std::isnan(x[j])) {
                INFO("q8_0 nan at " << j);
                REQUIRE(qa[j] == 0);
            }
        }
    }
}

#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
TEST_CASE("neon dotprod variant is bit-identical to the baseline neon",
          "[ops][batch][neon]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // The four entry points of matvec_neon_dotprod.cpp against the
    // baseline build, on the types whose kernels use 8-bit dots (and
    // F32 for the f32 paths), one token and a batch of 7.
    constexpr std::uint32_t rows = 5, n = 7;
    std::mt19937 rng(103);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const std::uint32_t cols = 2 * 256;
    std::vector<float> xb(std::size_t{n} * cols);
    for (auto& v : xb) {
        v = xd(rng);
    }
    std::vector<std::vector<std::byte>> store;
    std::vector<Mat> mats;
    for (TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto row = k_quant_row(t, 2, 300 + r);
            w.insert(w.end(), row.begin(), row.end());
        }
        store.push_back(std::move(w));
        mats.push_back(Mat{t, store.back().data(), rows, cols});
    }
    {
        // Every block-32 type: n 7 runs a four-token step of the batch
        // kernel and a tail (i#1239).
        std::uniform_int_distribution<int> byte_d(0, 255);
        for (const auto& [t, bytes] : {std::pair{TensorType::kQ8_0, 34u},
                                       std::pair{TensorType::kQ4_0, 18u},
                                       std::pair{TensorType::kQ5_0, 22u},
                                       std::pair{TensorType::kIQ4_NL, 18u}}) {
            std::vector<std::byte> w(std::size_t{rows} * (cols / 32) * bytes);
            for (auto& by : w) {
                by = static_cast<std::byte>(byte_d(rng));
            }
            for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
                const std::uint16_t d = f32_to_f16(0.01f);
                std::memcpy(w.data() + bl * bytes, &d, 2);
            }
            store.push_back(std::move(w));
            mats.push_back(Mat{t, store.back().data(), rows, cols});
        }
        std::vector<std::byte> f(std::size_t{rows} * cols * 4);
        for (std::size_t i = 0; i < std::size_t{rows} * cols; ++i) {
            const float v = xd(rng);
            std::memcpy(f.data() + i * 4, &v, 4);
        }
        store.push_back(std::move(f));
        mats.push_back(Mat{TensorType::kF32, store.back().data(), rows, cols});
    }
    const std::span<const float> x1(xb.data(), cols);
    for (const Mat& m : mats) {
        INFO("type " << static_cast<int>(m.type));
        std::vector<float> a(rows), b(rows);
        matvec_neon(m, x1, a);
        neon_dotprod::matvec_neon(m, x1, b);
        REQUIRE(a == b);
        matvec_neon_q8k(m, x1, a);
        neon_dotprod::matvec_neon_q8k(m, x1, b);
        REQUIRE(a == b);
        std::vector<float> ab(std::size_t{rows} * n), bb(ab.size());
        matvec_batch_neon(m, xb, ab, n);
        neon_dotprod::matvec_batch_neon(m, xb, bb, n);
        REQUIRE(ab == bb);
        matvec_batch_neon_q8k(m, xb, ab, n);
        neon_dotprod::matvec_batch_neon_q8k(m, xb, bb, n);
        REQUIRE(ab == bb);
    }
}
#endif

#if defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)
TEST_CASE("neon dotprod fast Q8_0 follows llama.cpp's order alone and "
          "batched",
          "[ops][neon][fast]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // 37 rows: a last quad of one row. 70 tokens: more than one token
    // tile (64 at 256 columns), 4-token passes and a one-by-one tail.
    const std::uint32_t rows = 37, cols = 256, n = 70;
    const std::size_t nb = cols / 32;
    std::mt19937 rng(1076);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 34);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 34; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        std::memcpy(w.data() + bl * 34, &d, 2);
    }
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = ud(rng);
    }
    const Mat m{TensorType::kQ8_0, w.data(), rows, cols};
    std::vector<float> got(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
    // i#1198's split: quantized in two token ranges, two row slices (16
    // and 21 rows: the first ends on a quad, the second has a short
    // last quad) dotted apart; the same bits as the whole call, from
    // the rows as stored and from a registered load-time copy (i#1243).
    const auto split_check = [&](const std::vector<float>& whole) {
        locus::backend::QuantBatch qb;
        REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
        neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 33, qb);
        neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 33, n, qb);
        std::vector<float> s(std::size_t{rows} * n);
        neon_dotprod_fast::matvec_q8k_batch_pre_neon(
            mat_rows(m, 0, 16), qb, std::span(s.data(), std::size_t{16} * n),
            n);
        neon_dotprod_fast::matvec_q8k_batch_pre_neon(
            mat_rows(m, 16, rows - 16), qb,
            std::span(s.data() + std::size_t{16} * n,
                      std::size_t{rows - 16} * n),
            n);
        REQUIRE(s == whole);
    };
    split_check(got);
    {
        locus::backend::PackedBlock32 pk(m);
        locus::backend::PackedBlock32* set[] = {&pk};
        locus::backend::register_packed(set);
        REQUIRE(locus::backend::find_packed(m) != nullptr);
        std::vector<float> whole(std::size_t{rows} * n);
        neon_dotprod_fast::matvec_batch_neon_q8k(m, x, whole, n);
        split_check(whole);
        locus::backend::unregister_packed(set);
    }
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        const std::span<const float> xt(x.data() + std::size_t{tk} * cols,
                                        cols);
        // The reference order: per block an exact integer dot, times
        // d_w * d_x, added to the sum (a multiply, then an add).
        std::vector<float> xd(nb);
        std::vector<std::int8_t> xq(cols);
        quantize_activation_q8_0(xt, xd.data(), xq.data());
        std::vector<float> one(rows);
        neon_dotprod_fast::matvec_neon_q8k(m, xt, one);
        // i#1076: the baseline one-row kernel and the scalar reference
        // take the same order, so all three agree bit for bit.
        std::vector<float> base(rows), scal(rows);
        matvec_neon_q8k(m, xt, base);
        matvec_q8k(m, xt, scal);
        REQUIRE(base == one);
        REQUIRE(scal == one);
        for (std::uint32_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::byte* blk = w.data() + (r * nb + b) * 34;
                std::uint16_t h;
                std::memcpy(&h, blk, 2);
                const auto* q = reinterpret_cast<const std::int8_t*>(blk + 2);
                int isum = 0;
                for (int k = 0; k < 32; ++k) {
                    isum += q[k] * xq[b * 32 + k];
                }
                const float sc = f16_to_f32(h) * xd[b];
                const float p = static_cast<float>(isum) * sc;
                sum = sum + p;
            }
            INFO("r=" << r << " t=" << tk);
            const float g = got[std::size_t{r} * n + tk];
            REQUIRE(g == sum);
            REQUIRE(one[r] == g);
        }
    }
    // Other types go to the baseline kernels unchanged.
    std::vector<std::byte> w4(std::size_t{rows} * nb * 18);
    for (auto& by : w4) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w4.size() / 18; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        std::memcpy(w4.data() + bl * 18, &d, 2);
    }
    const Mat m4{TensorType::kQ4_0, w4.data(), rows, cols};
    std::vector<float> a(std::size_t{rows} * n), b(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m4, x, a, n);
    matvec_batch_neon_q8k(m4, x, b, n);
    REQUIRE(a == b);
}

TEST_CASE("neon dotprod fast Q8_0 gives the same bits from a load-time "
          "copy",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // 37 rows (a last quad of one row), 70 tokens (two token tiles,
    // 4-token passes and a tail), as above, with and without the copy.
    const std::uint32_t rows = 37, cols = 256, n = 70;
    const std::size_t nb = cols / 32;
    std::mt19937 rng(1243);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 34);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 34; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        std::memcpy(w.data() + bl * 34, &d, 2);
    }
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = ud(rng);
    }
    const Mat m{TensorType::kQ8_0, w.data(), rows, cols};
    // Without a copy: the batch (packed per tile) and the scalar order.
    std::vector<float> plain(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, plain, n);
    std::vector<std::vector<float>> scal(n, std::vector<float>(rows));
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        matvec_q8k(m, {x.data() + std::size_t{tk} * cols, cols}, scal[tk]);
    }
    {
        locus::backend::PackedBlock32 pk(m);
        REQUIRE(pk.bytes() == std::size_t{10} * 4 * nb * 34);
        REQUIRE(locus::backend::find_packed(m) == nullptr);  // not yet
        locus::backend::PackedBlock32* const one[] = {&pk};
        locus::backend::register_packed(one);
        REQUIRE(locus::backend::find_packed(m) != nullptr);
        std::vector<float> got(plain.size());
        neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
        REQUIRE(got == plain);
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            INFO("t=" << tk);
            std::vector<float> one(rows);
            neon_dotprod_fast::matvec_neon_q8k(
                m, {x.data() + std::size_t{tk} * cols, cols}, one);
            REQUIRE(one == scal[tk]);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(got[std::size_t{r} * n + tk] == scal[tk][r]);
            }
        }
        // A slice on a quad reads the copy; one off a quad, the rows as
        // stored: the same bits either way.
        for (const std::uint32_t r0 : {8u, 5u}) {
            INFO("r0=" << r0);
            const Mat s = locus::backend::mat_rows(m, r0, rows - r0);
            REQUIRE((locus::backend::find_packed(s) != nullptr) ==
                    (r0 % 4 == 0));
            std::vector<float> sg(std::size_t{s.rows} * n);
            neon_dotprod_fast::matvec_batch_neon_q8k(s, x, sg, n);
            for (std::uint32_t r = 0; r < s.rows; ++r) {
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    REQUIRE(sg[std::size_t{r} * n + tk] == scal[tk][r0 + r]);
                }
            }
            std::vector<float> one(s.rows);
            neon_dotprod_fast::matvec_neon_q8k(s, {x.data(), cols}, one);
            for (std::uint32_t r = 0; r < s.rows; ++r) {
                REQUIRE(one[r] == scal[0][r0 + r]);
            }
        }
    }
    // The copy is gone with its owner.
    REQUIRE(locus::backend::find_packed(m) == nullptr);
}

TEST_CASE("neon dotprod fast Q4_0 from a load-time copy gives the scalar "
          "bits",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // 37 rows (a last quad of one row), 70 tokens (two token tiles,
    // 4-token passes and a tail). Without a copy Q4_0 takes the dotprod
    // build's kernels; with one, the four-row kernel on block_q4_0x4.
    const std::uint32_t rows = 37, cols = 256, n = 70;
    const std::size_t nb = cols / 32;
    std::mt19937 rng(12432);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 18);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 18; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        std::memcpy(w.data() + bl * 18, &d, 2);
    }
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = ud(rng);
    }
    const Mat m{TensorType::kQ4_0, w.data(), rows, cols};
    std::vector<std::vector<float>> scal(n, std::vector<float>(rows));
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        matvec_q8k(m, {x.data() + std::size_t{tk} * cols, cols}, scal[tk]);
    }
    std::vector<float> plain(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, plain, n);
    locus::backend::PackedBlock32 pk(m);
    REQUIRE(pk.bytes() == std::size_t{10} * 4 * nb * 18);
    locus::backend::PackedBlock32* const one[] = {&pk};
    locus::backend::register_packed(one);
    REQUIRE(locus::backend::find_packed(m) != nullptr);
    std::vector<float> got(plain.size());
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
    REQUIRE(got == plain);
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        INFO("t=" << tk);
        std::vector<float> o1(rows);
        neon_dotprod_fast::matvec_neon_q8k(
            m, {x.data() + std::size_t{tk} * cols, cols}, o1);
        REQUIRE(o1 == scal[tk]);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[std::size_t{r} * n + tk] == scal[tk][r]);
        }
    }
    // A slice on a quad reads the copy; one off a quad, the rows as
    // stored: the same bits either way.
    for (const std::uint32_t r0 : {8u, 5u}) {
        INFO("r0=" << r0);
        const Mat s = locus::backend::mat_rows(m, r0, rows - r0);
        REQUIRE((locus::backend::find_packed(s) != nullptr) ==
                (r0 % 4 == 0));
        std::vector<float> sg(std::size_t{s.rows} * n);
        neon_dotprod_fast::matvec_batch_neon_q8k(s, x, sg, n);
        for (std::uint32_t r = 0; r < s.rows; ++r) {
            for (std::uint32_t tk = 0; tk < n; ++tk) {
                REQUIRE(sg[std::size_t{r} * n + tk] == scal[tk][r0 + r]);
            }
        }
    }
    // The split batch (#1261's hooks: quantized once in two halves, then
    // rows 0 .. 15 and 16 .. 36 dotted apart) reads the copy too, with
    // the whole call's bits.
    locus::backend::QuantBatch qb;
    REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 33, qb);
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 33, n, qb);
    std::vector<float> sp(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 0, 16), qb,
        std::span(sp.data(), std::size_t{16} * n), n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 16, rows - 16), qb,
        std::span(sp.data() + std::size_t{16} * n,
                  std::size_t{rows - 16} * n),
        n);
    REQUIRE(sp == got);
}

TEST_CASE("neon dotprod fast IQ4_NL and Q5_0 from a load-time copy give "
          "the scalar bits",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // As the Q4_0 test: 37 rows, 256 columns, 70 tokens. IQ4_NL's copy
    // keeps its nibbles (table lookups in the kernel); Q5_0's its
    // nibbles and high bits, rearranged.
    for (const auto& [type, bytes, packed] :
         {std::tuple{TensorType::kIQ4_NL, std::size_t{18}, std::size_t{72}},
          std::tuple{TensorType::kQ5_0, std::size_t{22}, std::size_t{88}}}) {
        INFO("type " << static_cast<int>(type));
        const std::uint32_t rows = 37, cols = 256, n = 70;
        const std::size_t nb = cols / 32;
        std::mt19937 rng(12438);
        std::uniform_int_distribution<int> byte_d(0, 255);
        std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<std::byte> w(std::size_t{rows} * nb * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
        }
        std::vector<float> x(std::size_t{n} * cols);
        for (auto& v : x) {
            v = ud(rng);
        }
        const Mat m{type, w.data(), rows, cols};
        std::vector<std::vector<float>> scal(n, std::vector<float>(rows));
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            matvec_q8k(m, {x.data() + std::size_t{tk} * cols, cols},
                       scal[tk]);
        }
        locus::backend::PackedBlock32 pk(m);
        REQUIRE(pk.bytes() == std::size_t{10} * nb * packed);
        locus::backend::PackedBlock32* const one[] = {&pk};
        locus::backend::register_packed(one);
        REQUIRE(locus::backend::find_packed(m) != nullptr);
        std::vector<float> got(std::size_t{rows} * n);
        neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
        for (std::uint32_t tk = 0; tk < n; ++tk) {
            INFO("t=" << tk);
            std::vector<float> o1(rows);
            neon_dotprod_fast::matvec_neon_q8k(
                m, {x.data() + std::size_t{tk} * cols, cols}, o1);
            REQUIRE(o1 == scal[tk]);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(got[std::size_t{r} * n + tk] == scal[tk][r]);
            }
        }
        // A slice on a quad reads the copy at its scaled offset; one off
        // a quad, the rows as stored.
        for (const std::uint32_t r0 : {8u, 5u}) {
            INFO("r0=" << r0);
            const Mat s = locus::backend::mat_rows(m, r0, rows - r0);
            REQUIRE((locus::backend::find_packed(s) != nullptr) ==
                    (r0 % 4 == 0));
            std::vector<float> sg(std::size_t{s.rows} * n);
            neon_dotprod_fast::matvec_batch_neon_q8k(s, x, sg, n);
            for (std::uint32_t r = 0; r < s.rows; ++r) {
                for (std::uint32_t tk = 0; tk < n; ++tk) {
                    REQUIRE(sg[std::size_t{r} * n + tk] ==
                            scal[tk][r0 + r]);
                }
            }
        }
        REQUIRE(locus::backend::find_packed(
                    locus::backend::mat_rows(m, 8, 4)) ==
                locus::backend::find_packed(m) + 2 * nb * packed);
        // The split batch (#1261's hooks) reads the copy too.
        locus::backend::QuantBatch qb;
        REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
        neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 33, qb);
        neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 33, n, qb);
        std::vector<float> sp(std::size_t{rows} * n);
        neon_dotprod_fast::matvec_q8k_batch_pre_neon(
            locus::backend::mat_rows(m, 0, 16), qb,
            std::span(sp.data(), std::size_t{16} * n), n);
        neon_dotprod_fast::matvec_q8k_batch_pre_neon(
            locus::backend::mat_rows(m, 16, rows - 16), qb,
            std::span(sp.data() + std::size_t{16} * n,
                      std::size_t{rows - 16} * n),
            n);
        REQUIRE(sp == got);
    }
}

/** Turns the Q4_0 asm gemm off for a scope (tests that hold the
 *  intrinsics kernel's bits), then back to its setting. */
struct Q4_0AsmOff {
    bool was = neon_dotprod_fast::set_q4_0_asm(false);
    ~Q4_0AsmOff() { neon_dotprod_fast::set_q4_0_asm(was); }
    Q4_0AsmOff() = default;
    Q4_0AsmOff(const Q4_0AsmOff&) = delete;
    Q4_0AsmOff& operator=(const Q4_0AsmOff&) = delete;
};

// i#1334: llama.cpp's asm Q4_0 gemm (the copy's token-major batch)
// within the matmul tolerance of the intrinsics kernel, its reference:
// token counts below 4, a 16-token pass and its tails, a last quad of
// one row, two row slices into one output.
TEST_CASE("neon dotprod fast Q4_0 asm gemm stays within tolerance of the "
          "intrinsics kernel",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    const std::uint32_t rows = 37;
    std::mt19937 rng(13340);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (const std::uint32_t cols : {256u, 2048u}) {
        const std::size_t nb = cols / 32;
        std::vector<std::byte> w(std::size_t{rows} * nb * 18);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < nb * rows; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * 18, &d, 2);
        }
        const Mat m{TensorType::kQ4_0, w.data(), rows, cols};
        locus::backend::PackedBlock32 pk(m);
        locus::backend::PackedBlock32* const one[] = {&pk};
        locus::backend::register_packed(one);
        for (const std::uint32_t n : {3u, 4u, 21u, 70u}) {
            INFO("cols " << cols << " n " << n);
            std::vector<float> x(std::size_t{n} * cols);
            for (auto& v : x) {
                v = ud(rng);
            }
            // The batch sized with the asm gemm on (whatever
            // LOCUS_CPU_ASM says), so it makes room for the packed
            // groups; the setting comes back at the scope's end.
            struct AsmOn {
                bool was = neon_dotprod_fast::set_q4_0_asm(true);
                ~AsmOn() { neon_dotprod_fast::set_q4_0_asm(was); }
            } const asm_on;
            locus::backend::QuantBatch qb;
            REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
            neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, n, qb);
            const auto run = [&](bool on,
                                 const locus::backend::QuantBatch& q) {
                const bool was = neon_dotprod_fast::set_q4_0_asm(on);
                std::vector<float> o(std::size_t{n} * rows, -1.0f);
                REQUIRE(neon_dotprod_fast::matvec_q8k_batch_pre_tm_neon(
                    locus::backend::mat_rows(m, 0, 8), q, o.data(), rows,
                    n));
                REQUIRE(neon_dotprod_fast::matvec_q8k_batch_pre_tm_neon(
                    locus::backend::mat_rows(m, 8, rows - 8), q,
                    o.data() + 8, rows, n));
                neon_dotprod_fast::set_q4_0_asm(was);
                return o;
            };
            const std::vector<float> ref = run(false, qb);
            const std::vector<float> got = run(true, qb);
            for (std::size_t i = 0; i < ref.size(); ++i) {
                INFO("element " << i);
                REQUIRE(got[i] == Catch::Approx(ref[i])
                                      .epsilon(1e-4)
                                      .margin(1e-3));
            }
            // i#1320: quantized whole, every 4-token group was packed
            // once into qb.x4 for both row slices (got read it); cut at
            // 5, the group across the cut is missing, so each slice
            // packs for itself: the same bytes, so the same bits.
            REQUIRE(qb.x4_groups == n / 4);
            REQUIRE(qb.x4_packed == n / 4);
            if (n >= 8) {
                locus::backend::QuantBatch cut5;
                REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, cut5));
                neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 5, cut5);
                neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 5, n, cut5);
                REQUIRE(cut5.x4_packed == n / 4 - 1);
                REQUIRE(run(true, cut5) == got);
            }
        }
    }
}

TEST_CASE("neon dotprod fast split batch writes token major the same "
          "values",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // i#1323: matvec_q8k_batch_pre_tm_neon == matvec_q8k_batch_pre_neon
    // transposed, for Q8_0 without a copy and Q4_0, Q5_0 and Q4_K with
    // one; rows 0 .. 7 and 8 .. 36 as two slices into one output (ldo
    // 37, a last quad of one row); Q4_K without a copy is declined.
    // Q4_0's asm gemm (its own float order) is off here: its test below.
    const Q4_0AsmOff asm_off;
    const std::uint32_t rows = 37, n = 21;
    std::mt19937 rng(13230);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (const auto& [type, cols, bytes, copy] :
         {std::tuple{TensorType::kQ8_0, 256u, std::size_t{34}, false},
          std::tuple{TensorType::kQ4_0, 256u, std::size_t{18}, true},
          std::tuple{TensorType::kQ5_0, 256u, std::size_t{22}, true},
          std::tuple{TensorType::kQ4_K, 512u, std::size_t{144}, true},
          std::tuple{TensorType::kQ4_K, 512u, std::size_t{144}, false}}) {
        INFO("type " << static_cast<int>(type) << " copy " << copy);
        const std::size_t blk = type == TensorType::kQ4_K ? 256 : 32;
        std::vector<std::byte> w(std::size_t{rows} * cols / blk * bytes);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / bytes; ++bl) {
            const std::uint16_t d = f32_to_f16(scale_d(rng));
            std::memcpy(w.data() + bl * bytes, &d, 2);
            if (type == TensorType::kQ4_K) {
                const std::uint16_t dmin = f32_to_f16(scale_d(rng));
                std::memcpy(w.data() + bl * bytes + 2, &dmin, 2);
            }
        }
        std::vector<float> x(std::size_t{n} * cols);
        for (auto& v : x) {
            v = ud(rng);
        }
        const Mat m{type, w.data(), rows, cols};
        std::unique_ptr<locus::backend::PackedBlock32> pk;
        if (copy) {
            pk = std::make_unique<locus::backend::PackedBlock32>(m);
            locus::backend::PackedBlock32* const one[] = {pk.get()};
            locus::backend::register_packed(one);
        }
        locus::backend::QuantBatch qb;
        REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
        neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, n, qb);
        std::vector<float> rm(std::size_t{rows} * n);
        neon_dotprod_fast::matvec_q8k_batch_pre_neon(m, qb, rm, n);
        std::vector<float> tm(std::size_t{n} * rows, -1.0f);
        const bool took = neon_dotprod_fast::matvec_q8k_batch_pre_tm_neon(
            locus::backend::mat_rows(m, 0, 8), qb, tm.data(), rows, n);
        if (type == TensorType::kQ4_K && !copy) {
            REQUIRE_FALSE(took);
            continue;
        }
        REQUIRE(took);
        REQUIRE(neon_dotprod_fast::matvec_q8k_batch_pre_tm_neon(
            locus::backend::mat_rows(m, 8, rows - 8), qb, tm.data() + 8,
            rows, n));
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                REQUIRE(tm[std::size_t{t} * rows + r] ==
                        rm[std::size_t{r} * n + t]);
            }
        }
    }
}

TEST_CASE("neon dotprod fast Q4_K from a load-time copy gives the row "
          "kernel's bits",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // 37 rows (a last quad of one row), 512 columns (two 256-blocks), 70
    // tokens (two token tiles, 4-token passes and a tail). Without a
    // copy Q4_K takes the dotprod build's rows_q4_k_q8k_xt; with one,
    // the four-row kernel on the decoded 608-byte quad blocks.
    const std::uint32_t rows = 37, cols = 512, n = 70;
    const std::size_t nb = cols / 256;
    std::mt19937 rng(12434);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 144);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 144; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        const std::uint16_t dmin = f32_to_f16(scale_d(rng));
        std::memcpy(w.data() + bl * 144, &d, 2);
        std::memcpy(w.data() + bl * 144 + 2, &dmin, 2);
    }
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = ud(rng);
    }
    const Mat m{TensorType::kQ4_K, w.data(), rows, cols};
    std::vector<float> plain(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, plain, n);
    std::vector<std::vector<float>> one0(n, std::vector<float>(rows));
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        neon_dotprod_fast::matvec_neon_q8k(
            m, {x.data() + std::size_t{tk} * cols, cols}, one0[tk]);
    }
    locus::backend::PackedBlock32 pk(m);
    REQUIRE(pk.bytes() == std::size_t{10} * nb * 608);
    locus::backend::PackedBlock32* const one[] = {&pk};
    locus::backend::register_packed(one);
    REQUIRE(locus::backend::find_packed(m) != nullptr);
    std::vector<float> got(plain.size());
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
    REQUIRE(got == plain);
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        INFO("t=" << tk);
        std::vector<float> o1(rows);
        neon_dotprod_fast::matvec_neon_q8k(
            m, {x.data() + std::size_t{tk} * cols, cols}, o1);
        REQUIRE(o1 == one0[tk]);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[std::size_t{r} * n + tk] == one0[tk][r]);
        }
    }
    // A slice on a quad reads the copy at its scaled offset; one off a
    // quad, the rows as stored.
    for (const std::uint32_t r0 : {8u, 5u}) {
        INFO("r0=" << r0);
        const Mat s = locus::backend::mat_rows(m, r0, rows - r0);
        REQUIRE((locus::backend::find_packed(s) != nullptr) ==
                (r0 % 4 == 0));
        std::vector<float> sg(std::size_t{s.rows} * n);
        neon_dotprod_fast::matvec_batch_neon_q8k(s, x, sg, n);
        for (std::uint32_t r = 0; r < s.rows; ++r) {
            for (std::uint32_t tk = 0; tk < n; ++tk) {
                REQUIRE(sg[std::size_t{r} * n + tk] == one0[tk][r0 + r]);
            }
        }
    }
    if (const std::byte* p8 = locus::backend::find_packed(
            locus::backend::mat_rows(m, 8, 4))) {
        REQUIRE(p8 == locus::backend::find_packed(m) + 2 * nb * 608);
    }
    // The split batch (#1261's hooks) reads the copy too.
    locus::backend::QuantBatch qb;
    REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 33, qb);
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 33, n, qb);
    std::vector<float> sp(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 0, 16), qb,
        std::span(sp.data(), std::size_t{16} * n), n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 16, rows - 16), qb,
        std::span(sp.data() + std::size_t{16} * n,
                  std::size_t{rows - 16} * n),
        n);
    REQUIRE(sp == got);
}

TEST_CASE("neon dotprod fast Q6_K from a load-time copy gives the row "
          "kernel's bits",
          "[ops][neon][fast][repack]") {
    if (!locus::sys::detect().dotprod) {
        SKIP("CPU has no dotprod");
    }
    // 37 rows (a last quad of one row), 512 columns (two 256-blocks), 70
    // tokens (two token tiles, 4-token passes and a tail). Without a
    // copy Q6_K takes the dotprod build's rows_q6_k_q8k_xt; with one,
    // the four-row kernel on the 848-byte quad blocks. Random bytes
    // give every code and int8 scale, -128 too.
    const std::uint32_t rows = 37, cols = 512, n = 70;
    const std::size_t nb = cols / 256;
    std::mt19937 rng(12436);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.001f, 0.05f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<std::byte> w(std::size_t{rows} * nb * 210);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 210; ++bl) {
        const std::uint16_t d = f32_to_f16(scale_d(rng));
        std::memcpy(w.data() + bl * 210 + 208, &d, 2);
    }
    std::vector<float> x(std::size_t{n} * cols);
    for (auto& v : x) {
        v = ud(rng);
    }
    const Mat m{TensorType::kQ6_K, w.data(), rows, cols};
    std::vector<float> plain(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, plain, n);
    std::vector<std::vector<float>> one0(n, std::vector<float>(rows));
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        neon_dotprod_fast::matvec_neon_q8k(
            m, {x.data() + std::size_t{tk} * cols, cols}, one0[tk]);
    }
    locus::backend::PackedBlock32 pk(m);
    REQUIRE(pk.bytes() == std::size_t{10} * nb * 848);
    locus::backend::PackedBlock32* const one[] = {&pk};
    locus::backend::register_packed(one);
    REQUIRE(locus::backend::find_packed(m) != nullptr);
    std::vector<float> got(plain.size());
    neon_dotprod_fast::matvec_batch_neon_q8k(m, x, got, n);
    REQUIRE(got == plain);
    for (std::uint32_t tk = 0; tk < n; ++tk) {
        INFO("t=" << tk);
        std::vector<float> o1(rows);
        neon_dotprod_fast::matvec_neon_q8k(
            m, {x.data() + std::size_t{tk} * cols, cols}, o1);
        REQUIRE(o1 == one0[tk]);
        for (std::uint32_t r = 0; r < rows; ++r) {
            REQUIRE(got[std::size_t{r} * n + tk] == one0[tk][r]);
        }
    }
    // A slice on a quad reads the copy at its scaled offset; one off a
    // quad, the rows as stored.
    for (const std::uint32_t r0 : {8u, 5u}) {
        INFO("r0=" << r0);
        const Mat s = locus::backend::mat_rows(m, r0, rows - r0);
        REQUIRE((locus::backend::find_packed(s) != nullptr) ==
                (r0 % 4 == 0));
        std::vector<float> sg(std::size_t{s.rows} * n);
        neon_dotprod_fast::matvec_batch_neon_q8k(s, x, sg, n);
        for (std::uint32_t r = 0; r < s.rows; ++r) {
            for (std::uint32_t tk = 0; tk < n; ++tk) {
                REQUIRE(sg[std::size_t{r} * n + tk] == one0[tk][r0 + r]);
            }
        }
    }
    REQUIRE(locus::backend::find_packed(locus::backend::mat_rows(m, 8, 4)) ==
            locus::backend::find_packed(m) + 2 * nb * 848);
    // The split batch (#1261's hooks) reads the copy too.
    locus::backend::QuantBatch qb;
    REQUIRE(neon_dotprod_fast::q8k_batch_size_neon(m, n, qb));
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 0, 33, qb);
    neon_dotprod_fast::q8k_batch_quantize_neon(m, x, 33, n, qb);
    std::vector<float> sp(std::size_t{rows} * n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 0, 16), qb,
        std::span(sp.data(), std::size_t{16} * n), n);
    neon_dotprod_fast::matvec_q8k_batch_pre_neon(
        locus::backend::mat_rows(m, 16, rows - 16), qb,
        std::span(sp.data() + std::size_t{16} * n,
                  std::size_t{rows - 16} * n),
        n);
    REQUIRE(sp == got);
}
#endif
#endif

TEST_CASE("pack_iq4_nl_quad and pack_q5_0_quad keep every weight",
          "[ops][repack]") {
    // 6 rows, 2 blocks: quad 1 holds rows 4 and 5, then row 5 twice more.
    const std::uint32_t rows = 6, cols = 64;
    const std::size_t nb = cols / 32;
    std::mt19937 rng(12439);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const auto u = [](std::byte b) { return std::to_integer<int>(b); };
    // IQ4_NL: block_q4_0x4's layout with the nibbles as stored.
    {
        std::vector<std::byte> w(std::size_t{rows} * nb * 18);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        const Mat m{TensorType::kIQ4_NL, w.data(), rows, cols};
        REQUIRE(locus::backend::packs_block32(m));
        REQUIRE(locus::backend::packed_size(m) == 2 * nb * 72);
        std::vector<std::byte> out(nb * 72);
        for (const std::uint32_t r0 : {0u, 4u}) {
            locus::backend::pack_iq4_nl_quad(m, r0, out.data());
            for (std::size_t b = 0; b < nb; ++b) {
                const std::byte* o = out.data() + b * 72;
                for (std::uint32_t j = 0; j < 4; ++j) {
                    const std::uint32_t r = std::min(r0 + j, rows - 1);
                    const std::byte* src = w.data() + (r * nb + b) * 18;
                    REQUIRE(o[2 * j] == src[0]);
                    REQUIRE(o[2 * j + 1] == src[1]);
                    for (std::size_t k = 0; k < 4; ++k) {
                        for (std::size_t i = 0; i < 4; ++i) {
                            REQUIRE(o[8 + 16 * k + 4 * j + i] ==
                                    src[2 + 4 * k + i]);
                        }
                    }
                }
            }
        }
    }
    // Q5_0: each weight decoded by kPackedQ5_0Block's layout, times d,
    // is dequant_row's.
    {
        std::vector<std::byte> w(std::size_t{rows} * nb * 22);
        for (auto& by : w) {
            by = static_cast<std::byte>(byte_d(rng));
        }
        for (std::size_t bl = 0; bl < w.size() / 22; ++bl) {
            const std::uint16_t d = f32_to_f16(0.01f * float(bl + 1));
            std::memcpy(w.data() + bl * 22, &d, 2);
        }
        const Mat m{TensorType::kQ5_0, w.data(), rows, cols};
        REQUIRE(locus::backend::packs_block32(m));
        REQUIRE(locus::backend::packed_size(m) == 2 * nb * 88);
        std::vector<std::byte> out(nb * 88);
        for (const std::uint32_t r0 : {0u, 4u}) {
            locus::backend::pack_q5_0_quad(m, r0, out.data());
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::uint32_t r = std::min(r0 + j, rows - 1);
                std::vector<float> want(cols);
                dequant_row(m, r, want);
                for (std::size_t b = 0; b < nb; ++b) {
                    INFO("r0=" << r0 << " j=" << j << " b=" << b);
                    const std::byte* o = out.data() + b * 88;
                    const std::byte* src = w.data() + (r * nb + b) * 22;
                    REQUIRE(o[2 * j] == src[0]);
                    REQUIRE(o[2 * j + 1] == src[1]);
                    const float d = f16_to_f32(
                        static_cast<std::uint16_t>(u(src[0]) |
                                                   u(src[1]) << 8));
                    for (std::size_t e = 0; e < 32; ++e) {
                        const std::size_t hi = e / 16, k = e % 16 / 4,
                                          i = e % 4;
                        const int nib =
                            (u(o[8 + 16 * k + 4 * j + i]) >> (4 * hi)) & 15;
                        const int hb =
                            (u(o[72 + 4 * j + i]) >> (k + 4 * hi)) & 1;
                        const int q = (nib | (hb << 4)) - 16;
                        REQUIRE(d * float(q) == want[b * 32 + e]);
                    }
                }
            }
        }
    }
}

TEST_CASE("pack_q6_k_quad keeps every row's codes / scales / d",
          "[ops][repack]") {
    // 6 rows, 2 blocks: quad 1 holds rows 4 and 5, then row 5 twice
    // more. Each row's 256 codes per block are decoded as ggml's
    // dequantize_row_q6_K does, and from the copy by its layout
    // (repack.hpp).
    const std::uint32_t rows = 6, cols = 512;
    const std::size_t nb = cols / 256;
    std::vector<std::byte> w(std::size_t{rows} * nb * 210);
    std::mt19937 rng(12437);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (auto& by : w) {
        by = static_cast<std::byte>(byte_d(rng));
    }
    for (std::size_t bl = 0; bl < w.size() / 210; ++bl) {
        const std::uint16_t d = f32_to_f16(0.01f * float(bl + 1));
        std::memcpy(w.data() + bl * 210 + 208, &d, 2);
    }
    const Mat m{TensorType::kQ6_K, w.data(), rows, cols};
    REQUIRE(locus::backend::packs_block32(m));
    REQUIRE(locus::backend::packed_size(m) == 2 * nb * 848);
    const auto u = [](std::byte b) { return std::to_integer<int>(b); };
    std::vector<std::byte> out(nb * locus::backend::kPackedQ6KBlock);
    for (const std::uint32_t r0 : {0u, 4u}) {
        locus::backend::pack_q6_k_quad(m, r0, out.data());
        for (std::size_t b = 0; b < nb; ++b) {
            const std::byte* o = out.data() + b * 848;
            for (std::uint32_t j = 0; j < 4; ++j) {
                INFO("r0=" << r0 << " b=" << b << " j=" << j);
                const std::uint32_t r = std::min(r0 + j, rows - 1);
                const std::byte* src = w.data() + (r * nb + b) * 210;
                std::uint16_t h;
                std::memcpy(&h, src + 208, 2);
                float d;
                std::memcpy(&d, o + 4 * j, 4);
                REQUIRE(d == f16_to_f32(h));
                for (std::size_t g = 0; g < 16; ++g) {
                    REQUIRE(o[16 + 4 * g + j] == src[192 + g]);
                }
                int want[256];
                for (int hn = 0; hn < 2; ++hn) {
                    const std::byte* ql = src + 64 * hn;
                    const std::byte* qh = src + 128 + 32 * hn;
                    int* y = want + 128 * hn;
                    for (int l = 0; l < 32; ++l) {
                        y[l] = (u(ql[l]) & 15) | ((u(qh[l]) & 3) << 4);
                        y[l + 32] = (u(ql[l + 32]) & 15) |
                                    (((u(qh[l]) >> 2) & 3) << 4);
                        y[l + 64] =
                            (u(ql[l]) >> 4) | (((u(qh[l]) >> 4) & 3) << 4);
                        y[l + 96] = (u(ql[l + 32]) >> 4) |
                                    (((u(qh[l]) >> 6) & 3) << 4);
                    }
                }
                for (int e = 0; e < 256; ++e) {
                    const int hn = e / 128, rr = e % 128, hi = rr >= 64;
                    const int lp = rr % 64, s = lp / 32, c = (lp % 32) / 4,
                              i = lp % 4;
                    const int lb =
                        u(o[80 + 16 * (16 * hn + 8 * s + c) + 4 * j + i]);
                    const int hb = u(o[592 + 16 * (8 * hn + c) + 4 * j + i]);
                    const int code = (hi ? lb >> 4 : lb & 15) |
                                     (((hb >> (2 * s + 4 * hi)) & 3) << 4);
                    INFO("e=" << e);
                    REQUIRE(code == want[e]);
                }
            }
        }
    }
}

TEST_CASE("pack_q8_0_quad writes llama.cpp's block_q8_0x4 layout",
          "[ops][repack]") {
    // 6 rows: quad 1 holds rows 4 and 5, then row 5 twice more.
    const std::uint32_t rows = 6, cols = 64;
    const std::size_t nb = cols / 32;
    std::vector<std::byte> w(std::size_t{rows} * nb * 34);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = static_cast<std::byte>(i * 7 + 3);
    }
    const Mat m{TensorType::kQ8_0, w.data(), rows, cols};
    REQUIRE(locus::backend::packs_block32(m));
    std::vector<std::byte> out(nb * locus::backend::kPackedQ8_0Block);
    for (const std::uint32_t r0 : {0u, 4u}) {
        locus::backend::pack_q8_0_quad(m, r0, out.data());
        for (std::size_t b = 0; b < nb; ++b) {
            const std::byte* o = out.data() + b * 136;
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::uint32_t r = std::min(r0 + j, rows - 1);
                const std::byte* src = w.data() + (r * nb + b) * 34;
                INFO("r0=" << r0 << " b=" << b << " j=" << j);
                REQUIRE(std::memcmp(o + 2 * j, src, 2) == 0);
                for (std::size_t k = 0; k < 8; ++k) {
                    REQUIRE(std::memcmp(o + 8 + 16 * k + 4 * j,
                                        src + 2 + 4 * k, 4) == 0);
                }
            }
        }
    }
    // Only a registered matrix's quads are found, at the same width.
    locus::backend::PackedBlock32 pk(m);
    locus::backend::PackedBlock32* const one[] = {&pk};
    locus::backend::register_packed(one);
    locus::backend::register_packed(one);  // a second is a no-op
    REQUIRE(locus::backend::find_packed(m) != nullptr);
    REQUIRE(locus::backend::find_packed(locus::backend::mat_rows(m, 4, 2)) ==
            locus::backend::find_packed(m) + nb * 136);
    REQUIRE(locus::backend::find_packed(locus::backend::mat_rows(m, 1, 4)) ==
            nullptr);
    const Mat wide{TensorType::kQ8_0, w.data(), rows / 2, cols * 2};
    REQUIRE(locus::backend::find_packed(wide) == nullptr);
    // Another type over the same bytes is not this copy.
    const Mat other{TensorType::kQ4_0, w.data(), rows, cols};
    REQUIRE(locus::backend::find_packed(other) == nullptr);
    // A set unregisters in one step; the copy's own destructor then has
    // nothing left to do.
    locus::backend::unregister_packed(one);
    REQUIRE(locus::backend::find_packed(m) == nullptr);
}

TEST_CASE("pack_q4_0_quad writes llama.cpp's block_q4_0x4 layout",
          "[ops][repack]") {
    // 6 rows: quad 1 holds rows 4 and 5, then row 5 twice more.
    const std::uint32_t rows = 6, cols = 64;
    const std::size_t nb = cols / 32;
    std::vector<std::byte> w(std::size_t{rows} * nb * 18);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = static_cast<std::byte>(i * 11 + 5);
    }
    const Mat m{TensorType::kQ4_0, w.data(), rows, cols};
    REQUIRE(locus::backend::packs_block32(m));
    std::vector<std::byte> out(nb * locus::backend::kPackedQ4_0Block);
    for (const std::uint32_t r0 : {0u, 4u}) {
        locus::backend::pack_q4_0_quad(m, r0, out.data());
        for (std::size_t b = 0; b < nb; ++b) {
            const std::byte* o = out.data() + b * 72;
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::uint32_t r = std::min(r0 + j, rows - 1);
                const std::byte* src = w.data() + (r * nb + b) * 18;
                INFO("r0=" << r0 << " b=" << b << " j=" << j);
                REQUIRE(std::memcmp(o + 2 * j, src, 2) == 0);
                for (std::size_t k = 0; k < 4; ++k) {
                    for (std::size_t i = 0; i < 4; ++i) {
                        const int got =
                            std::to_integer<int>(o[8 + 16 * k + 4 * j + i]);
                        const int want =
                            std::to_integer<int>(src[2 + 4 * k + i]) ^ 0x88;
                        REQUIRE(got == want);
                    }
                }
            }
        }
    }
    locus::backend::PackedBlock32 pk(m);
    REQUIRE(pk.bytes() == std::size_t{2} * 4 * nb * 18);
    locus::backend::PackedBlock32* const one[] = {&pk};
    locus::backend::register_packed(one);
    REQUIRE(locus::backend::find_packed(locus::backend::mat_rows(m, 4, 2)) ==
            locus::backend::find_packed(m) + nb * 72);
    const Mat other{TensorType::kQ8_0, w.data(), rows / 2, cols};
    REQUIRE(locus::backend::find_packed(other) == nullptr);
}

TEST_CASE("conv1d dense matches a hand-computed same-padded case",
          "[ops][conv1d]") {
    // 1 -> 1 channel, k=3, stride 1, pad 1 (same length), filter
    // [1,0,-1] is a discrete first-difference.
    const float in[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w[] = {1.0f, 0.0f, -1.0f};
    float out[4];
    conv1d(in, 1, 4, w, 1, 3, {}, 1, 1, 1, 1, out);
    const float want[] = {-2.0f, -2.0f, -2.0f, 3.0f};
    for (int i = 0; i < 4; ++i) {
        REQUIRE(out[i] == Approx(want[i]));
    }
}

TEST_CASE("conv1d depthwise convolves each channel with its own filter",
          "[ops][conv1d]") {
    // in_ch == out_ch == groups == 2, k=3, pad 1. ch0 filter is all
    // ones (box), ch1 filter [0,1,0] is identity.
    const float in[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float w[] = {1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    float out[6];
    conv1d(in, 2, 3, w, 2, 3, {}, 1, 1, 1, 2, out);
    const float want[] = {3.0f, 6.0f, 5.0f, 4.0f, 5.0f, 6.0f};
    for (int i = 0; i < 6; ++i) {
        REQUIRE(out[i] == Approx(want[i]));
    }
}

TEST_CASE("conv1d honors stride and dilation", "[ops][conv1d]") {
    // k=2, dilation 2 (taps span 3), stride 2, no pad: out_len 2.
    const float in[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float w[] = {1.0f, 1.0f};
    float out[2];
    conv1d(in, 1, 6, w, 1, 2, {}, 2, 2, 0, 1, out);
    REQUIRE(out[0] == Approx(4.0f));  // in[0] + in[2]
    REQUIRE(out[1] == Approx(8.0f));  // in[2] + in[4]
}

TEST_CASE("conv1d_transpose matches the scatter definition",
          "[ops][conv1d]") {
    // The hand case: 1 -> 1, k=2, stride 1. out = [a w0, a w1 + b w0,
    // b w1].
    const float in[] = {2.0f, 3.0f};
    const float w[] = {1.0f, 10.0f};
    float out[3];
    conv1d_transpose(in, 1, 2, w, 1, 2, {}, 1, 1, 0, 1, out);
    REQUIRE(out[0] == Approx(2.0f));
    REQUIRE(out[1] == Approx(23.0f));
    REQUIRE(out[2] == Approx(30.0f));

    // A SNAC-shaped upsample (k = 2*stride, pad = (k-stride)/2) scales
    // length by exactly the stride; cross-check the gather against an
    // independent scatter on random weights.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    const std::uint32_t ic = 2, oc = 2, k = 4, stride = 2, pad = 1,
                        ilen = 3;
    const std::uint32_t olen = (ilen - 1) * stride - 2 * pad + (k - 1) + 1;
    REQUIRE(olen == ilen * stride);
    std::vector<float> x(ic * ilen), wt(ic * oc * k);
    for (auto& v : x) v = d(rng);
    for (auto& v : wt) v = d(rng);
    std::vector<float> got(oc * olen), ref(oc * olen, 0.0f);
    conv1d_transpose(x, ic, ilen, wt, oc, k, {}, stride, 1, pad, 1, got);
    for (std::uint32_t c = 0; c < ic; ++c) {
        for (std::uint32_t ix = 0; ix < ilen; ++ix) {
            for (std::uint32_t t = 0; t < k; ++t) {
                const long ox = (long)ix * stride - (long)pad + (long)t;
                if (ox < 0 || ox >= (long)olen) continue;
                for (std::uint32_t o = 0; o < oc; ++o) {
                    ref[o * olen + ox] +=
                        x[c * ilen + ix] * wt[(c * oc + o) * k + t];
                }
            }
        }
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(got[i] == Approx(ref[i]));
    }
}

TEST_CASE("snake1d applies the per-channel nonlinearity",
          "[ops][conv1d]") {
    // x + (1/(alpha+eps)) * sin(alpha*x)^2, one alpha per channel.
    std::vector<float> x = {0.0f, 1.0f, 2.0f, 0.5f, -1.0f, 3.0f};
    const float alpha[] = {1.0f, 2.0f};
    std::vector<float> want = x;
    for (std::uint32_t c = 0; c < 2; ++c) {
        const float a = alpha[c];
        for (std::uint32_t i = 0; i < 3; ++i) {
            const float v = x[c * 3 + i];
            const float s = std::sin(a * v);
            want[c * 3 + i] = v + (1.0f / (a + 1e-9f)) * s * s;
        }
    }
    snake1d(x, 2, 3, alpha);
    for (std::size_t i = 0; i < x.size(); ++i) {
        REQUIRE(x[i] == Approx(want[i]));
    }
}

TEST_CASE("conv1d_transpose grouped path matches the scatter definition",
          "[conv1d]") {
    // groups == 2: in-ch {0,1} -> out-ch {0}, {2,3} -> {1}. Exercises
    // the ic0 / ocl / weight[ic][ocl][k] indexing the groups==1 cases
    // leave degenerate. Weight is input-channel-first (ConvTranspose1d).
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    // oc = 4, groups = 2 -> ocg = 2, so the group-local output index
    // ocl takes both 0 and 1 (oc == 2 left it degenerate at 0).
    const std::uint32_t ic = 4, oc = 4, groups = 2, k = 3, stride = 2,
                        pad = 1, ilen = 4;
    const std::uint32_t icg = ic / groups, ocg = oc / groups;
    const std::uint32_t olen =
        conv1d_transpose_out_len(ilen, k, stride, 1, pad);
    std::vector<float> x(ic * ilen), wt(static_cast<std::size_t>(ic) *
                                        ocg * k);
    for (auto& v : x) v = d(rng);
    for (auto& v : wt) v = d(rng);
    std::vector<float> got(oc * olen), ref(oc * olen, 0.0f);
    conv1d_transpose(x, ic, ilen, wt, oc, k, {}, stride, 1, pad, groups,
                     got);
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::uint32_t ci = 0; ci < icg; ++ci) {
            const std::uint32_t c = g * icg + ci;
            for (std::uint32_t ix = 0; ix < ilen; ++ix) {
                for (std::uint32_t t = 0; t < k; ++t) {
                    const long ox = (long)ix * stride - (long)pad + (long)t;
                    if (ox < 0 || ox >= (long)olen) continue;
                    for (std::uint32_t ol = 0; ol < ocg; ++ol) {
                        const std::uint32_t o = g * ocg + ol;
                        ref[o * olen + ox] +=
                            x[c * ilen + ix] * wt[(c * ocg + ol) * k + t];
                    }
                }
            }
        }
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(got[i] == Approx(ref[i]));
    }
}

TEST_CASE("conv1d out_len helpers match the kernels' shapes",
          "[conv1d]") {
    // The shared shape definition #151/#152 also use.
    REQUIRE(conv1d_out_len(4, 3, 1, 1, 1) == 4);   // same padding
    REQUIRE(conv1d_out_len(6, 2, 2, 2, 0) == 2);   // stride+dilation
    REQUIRE(conv1d_out_len(3, 8, 1, 1, 0) == 0);   // kernel wider -> 0
    REQUIRE(conv1d_transpose_out_len(3, 4, 2, 1, 1) == 6);  // upsample x2
    REQUIRE(conv1d_transpose_out_len(2, 2, 1, 1, 0) == 3);
}

namespace {

/** Runs one conv (forward or transpose) on the GPU and on the scalar
 *  reference over random data and asserts they agree. */
void check_conv1d_cuda(bool transpose, std::uint32_t in_ch,
                       std::uint32_t in_len, std::uint32_t out_ch,
                       std::uint32_t k, std::uint32_t stride,
                       std::uint32_t dilation, std::uint32_t pad,
                       std::uint32_t groups, bool with_bias,
                       std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    const std::uint32_t icg = in_ch / groups, ocg = out_ch / groups;
    const std::uint32_t out_len =
        transpose
            ? conv1d_transpose_out_len(in_len, k, stride, dilation, pad)
            : conv1d_out_len(in_len, k, stride, dilation, pad);
    std::vector<float> in(static_cast<std::size_t>(in_ch) * in_len);
    // Forward weight is [out_ch][icg][k]; transpose is [in_ch][ocg][k].
    std::vector<float> w(transpose
                             ? static_cast<std::size_t>(in_ch) * ocg * k
                             : static_cast<std::size_t>(out_ch) * icg * k);
    std::vector<float> bias(with_bias ? out_ch : 0u);
    for (auto& v : in) v = d(rng);
    for (auto& v : w) v = d(rng);
    for (auto& v : bias) v = d(rng);
    std::vector<float> ref(static_cast<std::size_t>(out_ch) * out_len);
    std::vector<float> got(static_cast<std::size_t>(out_ch) * out_len);
    if (transpose) {
        conv1d_transpose(in, in_ch, in_len, w, out_ch, k, bias, stride,
                         dilation, pad, groups, ref);
        conv1d_transpose_cuda(in, in_ch, in_len, w, out_ch, k, bias, stride,
                              dilation, pad, groups, got);
    } else {
        conv1d(in, in_ch, in_len, w, out_ch, k, bias, stride, dilation, pad,
               groups, ref);
        conv1d_cuda(in, in_ch, in_len, w, out_ch, k, bias, stride, dilation,
                    pad, groups, got);
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("i=" << i);
        REQUIRE(got[i] == Approx(ref[i]).epsilon(1e-5).margin(1e-5));
    }
}

}  // namespace

// The threaded kernels sum each output in the scalar kernels' order, so
// they must match them bit for bit, not just within a tolerance. Shapes
// span several 1024-wide tiles (and a ragged last one), padding on both
// edges, groups and every SNAC upsample stride (i#173).
TEST_CASE("conv1d_mt and conv1d_transpose_mt are bit-identical to the "
          "scalar kernels",
          "[ops][conv1d]") {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto fill = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = d(rng);
        return v;
    };
    struct C {
        bool transpose;
        std::uint32_t in_ch, in_len, out_ch, k, stride, dil, pad, groups;
        bool bias;
    };
    const C cases[] = {
        // conv1d: SNAC's depthwise k7 at dilations 1/3/9, the pointwise
        // 1x1, the 64 -> 1 tail, and a strided one (scalar fallback).
        {false, 8, 2500, 8, 7, 1, 1, 3, 8, true},
        {false, 8, 2500, 8, 7, 1, 3, 9, 8, true},
        {false, 8, 2500, 8, 7, 1, 9, 27, 8, true},
        {false, 16, 3000, 24, 1, 1, 1, 0, 1, true},
        {false, 64, 1100, 1, 7, 1, 1, 3, 1, true},
        {false, 6, 40, 4, 3, 1, 1, 1, 2, false},
        // Strided (i#1683: the threaded path, no scalar fallback): s 2
        // and 4, pad 0 to 2, grouped, dilated, odd lengths, and a tap
        // wholly in the right pad (in_len 2, k 5, pad 2).
        {false, 4, 300, 4, 3, 2, 1, 1, 1, true},
        {false, 6, 2501, 4, 4, 4, 1, 0, 2, false},
        {false, 4, 1033, 6, 5, 2, 2, 2, 2, true},
        {false, 3, 2, 2, 5, 2, 1, 2, 1, true},
        {false, 2, 1, 2, 3, 2, 1, 2, 1, false},
        // conv1d_transpose: k = 2s, pad = s/2 for s = 2/4/8, grouped,
        // no bias, and a dilated one (scalar fallback).
        {true, 6, 700, 4, 4, 2, 1, 1, 1, true},
        {true, 6, 300, 4, 8, 4, 1, 2, 1, true},
        {true, 6, 200, 4, 16, 8, 1, 4, 1, true},
        {true, 4, 900, 2, 3, 2, 1, 1, 2, false},
        // Several m-tiles per phase (m_end 2501, 3 tiles of 1024), so
        // the tile bounds run without the SNAC GGUFs.
        {true, 4, 2500, 2, 4, 2, 1, 1, 1, true},
        {true, 3, 50, 2, 5, 3, 1, 0, 1, true},
        {true, 2, 40, 2, 3, 2, 2, 1, 1, true},
    };
    for (const auto& c : cases) {
        INFO("transpose " << c.transpose << " in " << c.in_ch << "x"
                          << c.in_len << " out_ch " << c.out_ch << " k "
                          << c.k << " s " << c.stride << " d " << c.dil
                          << " p " << c.pad << " g " << c.groups);
        const auto in = fill(std::size_t{c.in_ch} * c.in_len);
        const auto bias = c.bias ? fill(c.out_ch) : std::vector<float>{};
        std::vector<float> ref, got;
        if (!c.transpose) {
            const auto w = fill(std::size_t{c.out_ch} *
                                (c.in_ch / c.groups) * c.k);
            const std::uint32_t ol = locus::backend::conv1d_out_len(
                c.in_len, c.k, c.stride, c.dil, c.pad);
            ref.assign(std::size_t{c.out_ch} * ol, 0.0f);
            got.assign(ref.size(), -1.0f);
            conv1d(in, c.in_ch, c.in_len, w, c.out_ch, c.k, bias, c.stride,
                   c.dil, c.pad, c.groups, ref);
            locus::backend::conv1d_mt(in, c.in_ch, c.in_len, w, c.out_ch,
                                      c.k, bias, c.stride, c.dil, c.pad,
                                      c.groups, got);
        } else {
            const auto w = fill(std::size_t{c.in_ch} *
                                (c.out_ch / c.groups) * c.k);
            const std::uint32_t ol =
                locus::backend::conv1d_transpose_out_len(
                    c.in_len, c.k, c.stride, c.dil, c.pad);
            ref.assign(std::size_t{c.out_ch} * ol, 0.0f);
            got.assign(ref.size(), -1.0f);
            conv1d_transpose(in, c.in_ch, c.in_len, w, c.out_ch, c.k, bias,
                             c.stride, c.dil, c.pad, c.groups, ref);
            locus::backend::conv1d_transpose_mt(
                in, c.in_ch, c.in_len, w, c.out_ch, c.k, bias, c.stride,
                c.dil, c.pad, c.groups, got);
        }
        REQUIRE(!ref.empty());
        // memcmp: bit-identical, and every output written (got starts
        // at -1, which no output here equals bit for bit by chance).
        REQUIRE(std::memcmp(ref.data(), got.data(),
                            ref.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("snake1d_mt is bit-identical to snake1d", "[ops][conv1d]") {
    constexpr std::uint32_t ch = 5, len = 2600;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> d(-3.0f, 3.0f);
    std::uniform_real_distribution<float> da(0.2f, 2.0f);
    std::vector<float> x(static_cast<std::size_t>(ch) * len), alpha(ch);
    for (auto& v : x) v = d(rng);
    for (auto& v : alpha) v = da(rng);
    std::vector<float> ref = x, got = x;
    snake1d(ref, ch, len, alpha);
    locus::backend::snake1d_mt(got, ch, len, alpha);
    REQUIRE(std::memcmp(ref.data(), got.data(),
                        ref.size() * sizeof(float)) == 0);
}

// i#222: the scalar conv2d is the oracle for every other variant, so
// it is pinned against hand-computed values first.
TEST_CASE("conv2d matches a hand-computed 3x3 same-padded case",
          "[ops][conv2d]") {
    // One 3x3 input channel, one 3x3 all-ones filter, padding 1: each
    // output is the sum of the input's in-bounds 3x3 neighbourhood.
    const std::vector<float> in = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<float> w(9, 1.0f);
    const std::vector<float> bias = {0.5f};
    std::vector<float> out(9);
    locus::backend::conv2d(in, 1, 3, 3, w, 1, 3, 3, bias, 1, 1, 1, out);
    const std::vector<float> want = {12.5f, 21.5f, 16.5f, 27.5f, 45.5f,
                                     33.5f, 24.5f, 39.5f, 28.5f};
    REQUIRE(out == want);

    // Stride 2, no padding, 2 groups of 1 in / 1 out channel, 2x2
    // filters (+1 and -1): each group reads only its own channel.
    // 2 channels of 3 rows x 4 columns.
    const std::vector<float> in2 = {1,  2,  3,  4,   // channel 0
                                    5,  6,  7,  8,
                                    9,  10, 11, 12,
                                    13, 14, 15, 16,  // channel 1
                                    0,  0,  0,  0,
                                    1,  1,  1,  1};
    const std::vector<float> w2 = {1, 1, 1, 1, -1, -1, -1, -1};
    std::vector<float> out2(2 * 1 * 2);  // out 1 x 2 (k2, s2, no pad)
    locus::backend::conv2d(in2, 2, 3, 4, w2, 2, 2, 2, {}, 2, 0, 2, out2);
    // Channel 0, rows 0-1: windows {1,2,5,6} = 14 and {3,4,7,8} = 22.
    // Channel 1, rows 0-1: -(13+14+0+0) and -(15+16+0+0).
    REQUIRE(out2 == std::vector<float>{14, 22, -27, -31});
}

// The threaded conv2d sums each output in the reference's order, so it
// must match bit for bit: memcmp, over decoder-shaped cases (3x3 and
// 1x1, padding on every edge, odd sizes, groups, no bias) and strided
// ones (i#1683: VAE downsamplers, patch embeds, and taps wholly in the
// pad on a tiny input).
TEST_CASE("conv2d_mt is bit-identical to conv2d", "[ops][conv2d]") {
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto fill = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = d(rng);
        return v;
    };
    struct C {
        std::uint32_t in_ch, in_h, in_w, out_ch, k, stride, pad, groups;
        bool bias;
    };
    const C cases[] = {
        {8, 17, 23, 12, 3, 1, 1, 1, true},   // 3x3 same
        {16, 9, 31, 8, 1, 1, 0, 1, true},    // 1x1
        {6, 12, 12, 6, 3, 1, 1, 3, false},   // grouped, no bias
        {4, 5, 7, 4, 3, 1, 0, 1, true},      // valid (no padding)
        {3, 40, 40, 5, 3, 1, 2, 1, true},    // padding wider than 1
        {4, 11, 13, 6, 3, 2, 1, 1, true},    // stride 2
        {8, 33, 31, 8, 3, 2, 0, 1, true},    // the VAE downsampler
        {6, 17, 19, 4, 3, 2, 2, 2, false},   // stride 2, pad 2, grouped
        {3, 32, 36, 5, 4, 4, 0, 1, true},    // a 4x4 patch embed
        {3, 13, 9, 4, 5, 4, 2, 1, true},     // stride 4, padded
        {2, 1, 1, 3, 3, 2, 2, 1, true},      // 1x1 input, k 3, pad 2
        {2, 2, 2, 2, 5, 2, 2, 2, false},     // a tap wholly in the pad
    };
    for (const auto& c : cases) {
        INFO("in " << c.in_ch << "x" << c.in_h << "x" << c.in_w
                   << " out_ch " << c.out_ch << " k " << c.k << " s "
                   << c.stride << " p " << c.pad << " g " << c.groups);
        const auto in = fill(std::size_t{c.in_ch} * c.in_h * c.in_w);
        const auto w =
            fill(std::size_t{c.out_ch} * (c.in_ch / c.groups) * c.k * c.k);
        const auto bias = c.bias ? fill(c.out_ch) : std::vector<float>{};
        const std::uint32_t oh = locus::backend::conv1d_out_len(
            c.in_h, c.k, c.stride, 1, c.pad);
        const std::uint32_t ow = locus::backend::conv1d_out_len(
            c.in_w, c.k, c.stride, 1, c.pad);
        std::vector<float> ref(std::size_t{c.out_ch} * oh * ow, 0.0f);
        std::vector<float> got(ref.size(), -1.0f);
        locus::backend::conv2d(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch,
                               c.k, c.k, bias, c.stride, c.pad, c.groups,
                               ref);
        locus::backend::conv2d_mt(in, c.in_ch, c.in_h, c.in_w, w,
                                  c.out_ch, c.k, c.k, bias, c.stride,
                                  c.pad, c.groups, got);
        REQUIRE(!ref.empty());
        REQUIRE(std::memcmp(ref.data(), got.data(),
                            ref.size() * sizeof(float)) == 0);
    }
}

// i#1683: a VAE encoder downsampler (3x3, stride 2, 128 channels at
// 256 x 256, about 2.4 GFLOP): the scalar conv2d (the old strided path
// of conv2d_mt) against the threaded one, best of 3 each.
TEST_CASE("bench: strided conv2d scalar against threaded",
          "[.][bench][conv2d]") {
    constexpr std::uint32_t c = 128, h = 256, w = 256, k = 3;
    std::mt19937 rng(1683);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> in(std::size_t{c} * h * w),
        wt(std::size_t{c} * c * k * k), bias(c);
    for (auto* v : {&in, &wt, &bias}) {
        for (auto& x : *v) x = d(rng);
    }
    const std::uint32_t oh = locus::backend::conv1d_out_len(h, k, 2, 1, 0);
    const std::uint32_t ow = locus::backend::conv1d_out_len(w, k, 2, 1, 0);
    std::vector<float> ref(std::size_t{c} * oh * ow), got(ref.size());
    const auto best = [](auto&& f) {
        double s = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            s = std::min(s, std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0)
                                .count());
        }
        return s;
    };
    const double scalar = best([&] {
        locus::backend::conv2d(in, c, h, w, wt, c, k, k, bias, 2, 0, 1, ref);
    });
    const double threaded = best([&] {
        locus::backend::conv2d_mt(in, c, h, w, wt, c, k, k, bias, 2, 0, 1,
                                  got);
    });
    WARN("3x3 s2 conv " << c << " ch " << h << "x" << w << ": scalar "
                        << scalar << " s, threaded " << threaded << " s, "
                        << scalar / threaded << "x");
    REQUIRE(std::memcmp(ref.data(), got.data(),
                        ref.size() * sizeof(float)) == 0);
}

TEST_CASE("conv1d_cuda matches the scalar reference", "[conv1d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // Dense same-padded 1 -> 1, the hand case's shape.
    check_conv1d_cuda(false, 1, 20, 1, 3, 1, 1, 1, 1, false, 1);
    // The SNAC workhorse: depthwise k7 at dilation 1, 3, 9, 'same'
    // padding = dilation * (k - 1) / 2 so length is preserved.
    check_conv1d_cuda(false, 8, 24, 8, 7, 1, 1, 3, 8, false, 2);
    check_conv1d_cuda(false, 8, 24, 8, 7, 1, 3, 9, 8, false, 3);
    check_conv1d_cuda(false, 8, 24, 8, 7, 1, 9, 27, 8, false, 4);
    // Pointwise k1 dense (channel mixing), and the final dense k7
    // 64 -> 1 reduction.
    check_conv1d_cuda(false, 16, 20, 32, 1, 1, 1, 0, 1, false, 5);
    check_conv1d_cuda(false, 64, 12, 1, 7, 1, 1, 3, 1, false, 6);
    // Stride + dilation, and a bias.
    check_conv1d_cuda(false, 1, 16, 1, 2, 2, 2, 0, 1, false, 7);
    check_conv1d_cuda(false, 4, 16, 6, 3, 1, 1, 1, 1, true, 8);
}

TEST_CASE("conv1d_transpose_cuda matches the scalar reference",
          "[conv1d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // SNAC upsample blocks: dense, k = 2*stride, pad = stride / 2, so
    // length scales by exactly the stride.
    for (std::uint32_t s : {2u, 4u, 8u}) {
        check_conv1d_cuda(true, 6, 10, 4, 2 * s, s, 1, s / 2, 1, false,
                          100 + s);
    }
    // Grouped transpose (groups == 2), the input-channel-first weight.
    check_conv1d_cuda(true, 4, 8, 2, 3, 2, 1, 1, 2, false, 120);
    // With a bias.
    check_conv1d_cuda(true, 2, 6, 2, 4, 2, 1, 1, 1, true, 121);
}

// conv2d_cuda sums each output in conv2d's order with no fused
// multiply-add, so on a host whose build has no FMA (the x86 baseline)
// it must match the reference bit for bit: memcmp. aarch64 and FMA x86
// builds fuse the scalar reference, so this holds only without FMA.
// Cases cover 3x3 and 1x1, a non-square kernel, padding on every edge
// and wider than 1, groups, stride 2, no bias, a kernel wider than the
// padded input (empty output), and a plane big enough for many blocks
// with a ragged tail.
TEST_CASE("conv2d_cuda is bit-identical to conv2d", "[conv2d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    std::mt19937 rng(29);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto fill = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = d(rng);
        return v;
    };
    struct C {
        std::uint32_t in_ch, in_h, in_w, out_ch, kh, kw, stride, pad, groups;
        bool bias;
    };
    const C cases[] = {
        {8, 17, 23, 12, 3, 3, 1, 1, 1, true},     // 3x3 same
        {16, 9, 31, 8, 1, 1, 1, 0, 1, true},      // 1x1
        {6, 12, 12, 6, 3, 3, 1, 1, 3, false},     // grouped, no bias
        {6, 10, 10, 6, 3, 3, 1, 1, 6, true},      // depthwise
        {4, 5, 7, 4, 3, 3, 1, 0, 1, true},        // valid (no padding)
        {3, 40, 40, 5, 3, 3, 1, 2, 1, true},      // padding wider than 1
        {4, 11, 13, 6, 3, 3, 2, 1, 1, true},      // stride 2
        {5, 9, 14, 3, 2, 4, 1, 1, 1, true},       // non-square kernel
        {64, 24, 24, 32, 3, 3, 1, 1, 1, true},    // decoder-like width
        {3, 301, 299, 4, 3, 3, 1, 1, 1, true},    // many blocks, ragged
        {2, 2, 2, 3, 5, 5, 1, 0, 1, true},        // empty output
    };
    for (const auto& c : cases) {
        INFO("in " << c.in_ch << "x" << c.in_h << "x" << c.in_w
                   << " out_ch " << c.out_ch << " k " << c.kh << "x" << c.kw
                   << " s " << c.stride << " p " << c.pad << " g "
                   << c.groups);
        const auto in = fill(std::size_t{c.in_ch} * c.in_h * c.in_w);
        const auto w = fill(std::size_t{c.out_ch} * (c.in_ch / c.groups) *
                            c.kh * c.kw);
        const auto bias = c.bias ? fill(c.out_ch) : std::vector<float>{};
        const std::uint32_t oh = conv1d_out_len(c.in_h, c.kh, c.stride, 1,
                                                c.pad);
        const std::uint32_t ow = conv1d_out_len(c.in_w, c.kw, c.stride, 1,
                                                c.pad);
        std::vector<float> ref(std::size_t{c.out_ch} * oh * ow, 0.0f);
        std::vector<float> got(ref.size(), -1.0f);
        conv2d(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch, c.kh, c.kw, bias,
               c.stride, c.pad, c.groups, ref);
        // The weight pool keys the conv weight by its host address
        // (i#1610), which the next case's vector may reuse: drop it.
        cuda_pool_reset();
        conv2d_cuda(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch, c.kh, c.kw,
                    bias, c.stride, c.pad, c.groups, got);
        REQUIRE(std::memcmp(ref.data(), got.data(),
                            ref.size() * sizeof(float)) == 0);
        // Again on the cached weight and bias.
        std::fill(got.begin(), got.end(), -1.0f);
        conv2d_cuda(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch, c.kh, c.kw,
                    bias, c.stride, c.pad, c.groups, got);
        REQUIRE(std::memcmp(ref.data(), got.data(),
                            ref.size() * sizeof(float)) == 0);
    }
}

// i#1659: a conv that does not fit a full card runs in row tiles, each
// with its input slab (the kh - 1 row halo, stride-aware); a budget too
// small for one row falls back to the threaded host conv. Both keep
// conv2d's bits. LOCUS_CUDA_CONV_TILE_BYTES forces the budget.
TEST_CASE("conv2d_cuda in row tiles is bit-identical to conv2d",
          "[conv2d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    struct EnvGuard {
        ~EnvGuard() { ::unsetenv("LOCUS_CUDA_CONV_TILE_BYTES"); }
    } guard;
    std::mt19937 rng(1659);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto fill = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = d(rng);
        return v;
    };
    struct C {
        std::uint32_t in_ch, in_h, in_w, out_ch, kh, kw, stride, pad, groups;
    };
    // Same-padded 3x3; stride 2 with pad 1 and with pad 0 (the VAE's
    // Downsample pads by hand, then runs pad 0); pad 2; grouped; a 1x1.
    const C cases[] = {{6, 37, 23, 5, 3, 3, 1, 1, 1},
                       {6, 37, 23, 5, 3, 3, 2, 1, 1},
                       {4, 33, 19, 7, 3, 3, 2, 0, 1},
                       {3, 29, 17, 4, 5, 5, 1, 2, 1},
                       {6, 31, 21, 6, 3, 3, 1, 1, 3},
                       {8, 25, 13, 6, 1, 1, 1, 0, 1}};
    for (const auto& c : cases) {
        const auto in = fill(std::size_t{c.in_ch} * c.in_h * c.in_w);
        const auto w = fill(std::size_t{c.out_ch} * (c.in_ch / c.groups) *
                            c.kh * c.kw);
        const auto bias = fill(c.out_ch);
        const std::uint32_t oh =
            conv1d_out_len(c.in_h, c.kh, c.stride, 1, c.pad);
        const std::uint32_t ow =
            conv1d_out_len(c.in_w, c.kw, c.stride, 1, c.pad);
        std::vector<float> ref(std::size_t{c.out_ch} * oh * ow);
        conv2d(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch, c.kh, c.kw, bias,
               c.stride, c.pad, c.groups, ref);
        // About 3 output rows a tile, so several tiles and their edges;
        // then 1 byte, which no row fits (the host fallback).
        const std::size_t three_rows =
            sizeof(float) *
            (std::size_t{c.in_ch} * (2 * c.stride + c.kh) * c.in_w +
             std::size_t{c.out_ch} * 3 * ow);
        for (const std::size_t budget : {three_rows, std::size_t{1}}) {
            INFO("in " << c.in_ch << "x" << c.in_h << "x" << c.in_w << " k "
                       << c.kh << " s " << c.stride << " p " << c.pad
                       << " g " << c.groups << " budget " << budget);
            ::setenv("LOCUS_CUDA_CONV_TILE_BYTES",
                     std::to_string(budget).c_str(), 1);
            cuda_pool_reset();  // the vectors' addresses recycle
            std::vector<float> got(ref.size(), -1.0f);
            conv2d_cuda(in, c.in_ch, c.in_h, c.in_w, w, c.out_ch, c.kh, c.kw,
                        bias, c.stride, c.pad, c.groups, got);
            REQUIRE(std::memcmp(ref.data(), got.data(),
                                ref.size() * sizeof(float)) == 0);
        }
    }
}

// i#1659: on a card the weight pool fills, a conv too large for the free
// memory makes room (evicts unpinned pages, LRU first) and runs in one
// tile on the device, with no tile budget forced. The conv's own weight
// is pinned before the eviction: if it were evicted, the kernel would
// read freed memory and the bits would not match.
TEST_CASE("conv2d_cuda makes room on a card the weight pool fills",
          "[conv2d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // Ballast: device buffers that fill the card past the pool, freed
    // at the end.
    struct Guard {
        std::vector<float*> ballast;
        ~Guard() {
            for (float* p : ballast) cuda_dev_free(p);
            cuda_pool_reset();
            cuda_pool_set_budget(0);
        }
    } guard;
    cuda_pool_reset();
    cuda_pool_set_budget(std::size_t{1} << 40);
    // 8 unpinned pool pages of 64 MB (F32 weights)...
    const std::uint32_t wr = 2048, wc = 8192;
    std::vector<std::vector<float>> fill;
    std::vector<PoolClaim> claims;  // heap weights get pages: i#1837
    std::vector<float> fx(wc, 0.5f), fo(wr);
    for (int i = 0; i < 8; ++i) {
        fill.emplace_back(std::size_t{wr} * wc, 0.001f);
        claims.emplace_back(fill.back().data(),
                            fill.back().size() * sizeof(float));
        const Mat fw{TensorType::kF32,
                     reinterpret_cast<const std::byte*>(fill.back().data()),
                     wr, wc};
        matvec_cuda(fw, fx, fo);
    }
    // ...then ballast in 16 MB buffers until less than 160 MB is free.
    // Each buffer fits, so nothing is evicted yet; the pool's own
    // budget cannot stop this fill short of the card (it did on a card
    // where the pool hit its cap first).
    constexpr std::size_t kMB = std::size_t{1} << 20;
    while (cuda_free_bytes() > 160 * kMB) {
        float* p = cuda_dev_alloc(4 * kMB);  // floats: 16 MB
        if (p == nullptr) break;
        guard.ballast.push_back(p);
    }
    REQUIRE(cuda_free_bytes() <= 160 * kMB);
    // Resident bytes, not pages: the conv's own weight and bias join the
    // pool as two small pages, so the page count can rise while
    // make_room evicts a 64 MB page.
    const std::size_t bytes = cuda_pool_resident().second;
    REQUIRE(cuda_pool_resident().first >= 2);
    // 3x3 same-padded, 16 -> 16 channels on 1024 x 1024: 64 MB in and
    // 64 MB out, plus make_room's 64 MB headroom, more than the 160 MB
    // left free.
    const std::uint32_t ch = 16, h = 1024, w = 1024;
    std::mt19937 rng(16590);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> in(std::size_t{ch} * h * w);
    for (auto& v : in) v = d(rng);
    std::vector<float> wt(std::size_t{ch} * ch * 9), bias(ch);
    for (auto& v : wt) v = d(rng);
    for (auto& v : bias) v = d(rng);
    // The conv's weight and bias pooled (pinned while make_room runs).
    const PoolClaim wt_claim(wt.data(), wt.size() * sizeof(float));
    const PoolClaim bias_claim(bias.data(), bias.size() * sizeof(float));
    std::vector<float> ref(in.size()), got(in.size(), -1.0f);
    conv2d(in, ch, h, w, wt, ch, 3, 3, bias, 1, 1, 1, ref);
    conv2d_cuda(in, ch, h, w, wt, ch, 3, 3, bias, 1, 1, 1, got);
    CHECK(cuda_pool_resident().second < bytes);
    REQUIRE(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) ==
            0);
}

// A bad shape must throw, not reach the scalar fallback: conv2d only
// asserts its contract, so in Release stride 0 divides by zero and a
// short span reads or writes out of bounds. Runs on every build (the
// non-CUDA stub checks the same way), no device needed.
TEST_CASE("conv2d_cuda rejects bad shapes", "[conv2d]") {
    // A valid 2 -> 2 3x3 same-padded case on a 4x4 plane, then one
    // argument broken at a time.
    const std::vector<float> in(2 * 4 * 4, 1.0f), w(2 * 2 * 3 * 3, 1.0f),
        bias(2, 0.0f);
    std::vector<float> out(2 * 4 * 4);
    REQUIRE_NOTHROW(conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias, 1, 1, 1, out));
    // stride 0
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias, 0, 1, 1, out),
        std::invalid_argument);
    // short weight span
    const std::span<const float> w_short(w.data(), w.size() - 1);
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w_short, 2, 3, 3, bias, 1, 1, 1, out),
        std::invalid_argument);
    // groups 0, and groups not dividing the channels
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias, 1, 1, 0, out),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias, 1, 1, 3, out),
        std::invalid_argument);
    // short input, wrong-size bias, short output
    const std::span<const float> in_short(in.data(), in.size() - 1);
    REQUIRE_THROWS_AS(
        conv2d_cuda(in_short, 2, 4, 4, w, 2, 3, 3, bias, 1, 1, 1, out),
        std::invalid_argument);
    const std::vector<float> bias3(3, 0.0f);
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias3, 1, 1, 1, out),
        std::invalid_argument);
    const std::span<float> out_short(out.data(), out.size() - 1);
    REQUIRE_THROWS_AS(
        conv2d_cuda(in, 2, 4, 4, w, 2, 3, 3, bias, 1, 1, 1, out_short),
        std::invalid_argument);
}

TEST_CASE("snake1d_cuda matches the scalar reference", "[conv1d][cuda]") {
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    constexpr std::uint32_t ch = 5, len = 37;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> d(-3.0f, 3.0f);
    std::uniform_real_distribution<float> da(0.2f, 2.0f);
    std::vector<float> x(static_cast<std::size_t>(ch) * len), alpha(ch);
    for (auto& v : x) v = d(rng);
    for (auto& v : alpha) v = da(rng);
    std::vector<float> ref = x, got = x;
    snake1d(ref, ch, len, alpha);
    snake1d_cuda(got, ch, len, alpha);
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("i=" << i);
        REQUIRE(got[i] == Approx(ref[i]).epsilon(1e-5).margin(1e-5));
    }
}

TEST_CASE("matvec_q8k dots block-32 weights against a Q8_0 activation",
          "[ops]") {
    // llama.cpp's vec_dot_type for Q8_0 / Q4_0 / IQ4_NL is Q8_0: the
    // activation is quantized per 32 (d = amax / 127 as f16, quants
    // rounded to nearest even) and integer-dotted.
    std::mt19937 rng(73);
    std::uniform_int_distribution<int> qd(-127, 127), bd(0, 255);
    SECTION("an exactly representable activation matches the f32 dot") {
        // amax 127 per block: d = 1, so x quantizes losslessly.
        std::vector<float> x(96);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(i % 32 == 0 ? 127 : qd(rng));
        }
        std::vector<std::byte> w(5 * 3 * 34);
        for (std::size_t b = 0; b < 15; ++b) {
            const std::uint16_t h = f32_to_f16(0.0625f);
            std::memcpy(&w[b * 34], &h, 2);
            for (int j = 0; j < 32; ++j) {
                w[b * 34 + 2 + j] = static_cast<std::byte>(
                    static_cast<std::int8_t>(qd(rng)));
            }
        }
        const Mat m{TensorType::kQ8_0, w.data(), 5, 96};
        std::vector<float> f32(5), q8(5);
        matvec(m, x, f32);
        matvec_q8k(m, x, q8);
        for (int r = 0; r < 5; ++r) {
            REQUIRE(q8[r] == f32[r]);  // small exact integers
        }
    }
    SECTION("quants round half to even") {
        // d = 1: 2.5 -> 2 and 0.5 -> 0 (round-away would give 3 and 1).
        std::vector<float> x(32, 0.0f);
        x[0] = 127.0f;
        x[1] = 2.5f;
        x[2] = 0.5f;
        std::vector<std::byte> w(34);
        const std::uint16_t one = f32_to_f16(1.0f);
        std::memcpy(w.data(), &one, 2);
        for (int j = 0; j < 32; ++j) {
            w[2 + j] = static_cast<std::byte>(1);
        }
        const Mat m{TensorType::kQ8_0, w.data(), 1, 32};
        float out = 0.0f;
        matvec_q8k(m, x, {&out, 1});
        REQUIRE(out == 129.0f);
    }
    SECTION("Q8_0, Q4_0, Q5_0 and IQ4_NL track the f32 dot") {
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<float> x(96);  // 3 blocks: the odd tail runs too
        for (auto& v : x) {
            v = xd(rng);
        }
        struct C {
            TensorType type;
            std::size_t block;
        };
        for (const C c : {C{TensorType::kQ8_0, 34}, C{TensorType::kQ4_0, 18},
                          C{TensorType::kQ5_0, 22},
                          C{TensorType::kIQ4_NL, 18}}) {
            INFO("type " << static_cast<int>(c.type));
            std::vector<std::byte> w(7 * 3 * c.block);
            for (auto& b : w) {
                b = static_cast<std::byte>(bd(rng));
            }
            for (std::size_t b = 0; b < 21; ++b) {
                const std::uint16_t h = f32_to_f16(0.01f);
                std::memcpy(&w[b * c.block], &h, 2);
            }
            const Mat m{c.type, w.data(), 7, 96};
            std::vector<float> f32(7), q8(7);
            matvec(m, x, f32);
            matvec_q8k(m, x, q8);
            for (int r = 0; r < 7; ++r) {
                // Q8_0 activation error: about amax / 254 per element,
                // so about 1% of a 96-term dot.
                REQUIRE(q8[r] == Approx(f32[r]).epsilon(0.01).margin(0.05));
            }
        }
    }
}

TEST_CASE("scalar activation quantizers map NaN to 0", "[ops][q8k]") {
    // i#473: converting a NaN to an integer is undefined (x86 gives
    // INT_MIN), and nearest_int's bit trick turns a NaN's payload into
    // a quant; on every host both quantizers give 0 there.
    std::vector<float> x(256);
    for (int j = 0; j < 256; ++j) {
        x[j] = 0.01f * static_cast<float>(j - 128);
    }
    x[3] = std::numeric_limits<float>::quiet_NaN();
    x[40] = std::bit_cast<float>(0x7fc12345u);
    x[200] = std::bit_cast<float>(0xffc0abcdu);
    float d8k = 0.0f;
    std::vector<std::int8_t> q(256);
    std::vector<std::int16_t> s(16);
    quantize_activation_q8k(x, &d8k, q.data(), s.data());
    CHECK(std::isfinite(d8k));
    for (const int j : {3, 40, 200}) {
        INFO("q8k j " << j);
        CHECK(q[j] == 0);
    }
    std::vector<float> d(8);
    quantize_activation_q8_0(x, d.data(), q.data());
    for (const int j : {3, 40, 200}) {
        INFO("q8_0 j " << j);
        CHECK(q[j] == 0);
    }
}

TEST_CASE("a matvec gives the same bits for any row split",
          "[ops][threads]") {
    // The model splits a matvec's rows across threads (matvec_mt), so a
    // row's result must not depend on which slice it lands in, or the
    // output would change with the thread count (i#479). Every CPU
    // backend, f32 and Q8 activations, the types DBRX's IQ2_XXS file
    // uses plus the other K-quants; 7 rows of 6144 columns.
    constexpr std::uint32_t rows = 7, nblk = 24, cols = nblk * 256;
    std::mt19937 rng(479);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x(cols);
    for (auto& v : x) {
        v = xd(rng);
    }
    for (const Backend& b : backends()) {
        if (!b.available || !b.selectable ||
            std::string_view(b.name) == "vulkan" ||
            std::string_view(b.name) == "cuda") {
            continue;
        }
        for (TensorType t : {TensorType::kQ2_K, TensorType::kQ4_K,
                             TensorType::kQ5_K, TensorType::kQ6_K,
                             TensorType::kIQ2_XXS}) {
            std::vector<std::byte> w;
            for (std::uint32_t r = 0; r < rows; ++r) {
                const auto row = k_quant_row(
                    t, nblk,
                    900u + r + 11u * static_cast<std::uint32_t>(t));
                w.insert(w.end(), row.begin(), row.end());
            }
            const Mat m{t, w.data(), rows, cols};
            for (const bool q8 : {false, true}) {
                const auto mv = q8 ? b.ops.matvec_q8k : b.ops.matvec;
                if (mv == nullptr) {
                    continue;
                }
                std::vector<float> whole(rows);
                mv(m, x, whole);
                for (std::uint32_t s = 2; s <= 4; ++s) {
                    INFO(b.name << " type " << static_cast<int>(t)
                                << (q8 ? " q8" : " f32") << " split " << s);
                    std::vector<float> got(rows);
                    for (std::uint32_t i = 0; i < s; ++i) {
                        const std::uint32_t r0 = rows * i / s;
                        const std::uint32_t r1 = rows * (i + 1) / s;
                        mv(mat_rows(m, r0, r1 - r0), x,
                           std::span<float>(got).subspan(r0, r1 - r0));
                    }
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        REQUIRE(std::bit_cast<std::uint32_t>(got[r]) ==
                                std::bit_cast<std::uint32_t>(whole[r]));
                    }
                }
            }
        }
    }
}

// i#782: Accelerate's sgemm (LOCUS_CPU_FAST, Apple) against the scalar
// matvec, per weight type, within a float reordering's error: F32 as
// is, the other types dequantized a block of rows at a time (600 rows
// of 8192 Q8_0 columns span two 16 MB blocks).
TEST_CASE("sgemm_batch matches the scalar matvec within rounding",
          "[ops][batch][accelerate]") {
    if (!accelerate_available()) {
        SKIP("this build has no Accelerate");
    }
    std::mt19937 rng(782);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const auto check = [&](const Mat& m, std::uint32_t n) {
        const std::size_t cols = m.cols;
        std::vector<float> x(std::size_t{n} * cols);
        for (auto& v : x) {
            v = xd(rng);
        }
        std::vector<float> got(std::size_t{n} * m.rows);
        REQUIRE(sgemm_batch(m, x, got, n));
        std::vector<float> ref(m.rows), row(cols);
        for (std::uint32_t t = 0; t < n; ++t) {
            const float* xt = x.data() + t * cols;
            matvec(m, {xt, cols}, ref);
            for (std::uint32_t r = 0; r < m.rows; ++r) {
                dequant_row(m, r, row);
                double mag = 0.0;  // the sum of |w x|: what reordering moves
                for (std::size_t i = 0; i < cols; ++i) {
                    mag += std::fabs(double{row[i]} * xt[i]);
                }
                INFO("type " << static_cast<int>(m.type) << " rows "
                             << m.rows << " n " << n << " row " << r
                             << " tok " << t);
                REQUIRE(std::fabs(double{got[std::size_t{t} * m.rows + r]} -
                                  ref[r]) <= 1e-5 * mag + 1e-6);
            }
        }
    };
    constexpr std::uint32_t rows = 37, cols = 512;
    std::vector<float> wf(std::size_t{rows} * cols);
    for (auto& v : wf) {
        v = xd(rng);
    }
    check(Mat{TensorType::kF32, reinterpret_cast<const std::byte*>(wf.data()),
              rows, cols},
          40);
    std::vector<std::uint16_t> wh(wf.size()), wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) {
        wh[i] = f32_to_f16(wf[i]);
        std::uint32_t u;
        std::memcpy(&u, &wf[i], sizeof u);
        wb[i] = static_cast<std::uint16_t>(u >> 16);
    }
    check(Mat{TensorType::kF16, reinterpret_cast<const std::byte*>(wh.data()),
              rows, cols},
          33);
    check(Mat{TensorType::kBF16, reinterpret_cast<const std::byte*>(wb.data()),
              rows, cols},
          33);
    for (const TensorType t : {TensorType::kQ4_K, TensorType::kQ6_K}) {
        std::vector<std::byte> w;
        for (std::uint32_t r = 0; r < rows; ++r) {
            const auto q = k_quant_row(t, cols / 256, 782u + r);
            w.insert(w.end(), q.begin(), q.end());
        }
        check(Mat{t, w.data(), rows, cols}, 40);
    }
    // Q8_0: 34-byte blocks of an f16 scale and 32 int8 values.
    const auto q8 = [&](std::uint32_t nr, std::uint32_t nc) {
        std::vector<std::byte> w(std::size_t{nr} * (nc / 32) * 34);
        std::uniform_int_distribution<int> qd(-127, 127);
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
    const auto small = q8(rows, cols);
    check(Mat{TensorType::kQ8_0, small.data(), rows, cols}, 40);
    const auto large = q8(600, 8192);
    check(Mat{TensorType::kQ8_0, large.data(), 600, 8192}, 33);
}

// i#1198: the activation quantize runs in SSE2 on x86-64; it must give
// the scalar form's bits: random blocks, a zero block, NaN and inf
// inputs, products on a .5 tie (round to even), tiny values, an amax
// near 1e-38 (1 / d overflows, so x * id is +-inf) and one of 1e-45.
TEST_CASE("quantize_activation_q8_0 gives the scalar form's bits", "[ops]") {
    const auto scalar = [](const float* xb, float& d_out, std::int8_t* qs) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(xb[j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        d_out = f16_to_f32(f32_to_f16(d));
        // A non-finite product is 0 on every path (i#1269).
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j] * id;
            qs[j] = std::isfinite(v)
                        ? static_cast<std::int8_t>(std::nearbyint(v))
                        : std::int8_t{0};
        }
    };
    constexpr std::size_t nb = 64;
    std::vector<float> x(nb * 32);
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (auto& v : x) {
        v = dist(rng);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (int j = 0; j < 32; ++j) {
        x[32 + j] = 0.0f;                        // block 1: zeros
        x[64 + j] = static_cast<float>(j) - 16;  // block 2
        x[96 + j] = 1e-30f * dist(rng);          // block 3: tiny
    }
    x[64] = 127.0f;  // block 2: id is 1, so x * id is x exactly
    x[64 + 5] = 2.5f;
    x[64 + 6] = -3.5f;
    x[64 + 7] = 0.5f;
    x[128 + 3] = nan;   // block 4: one NaN among values
    x[160 + 9] = inf;   // block 5: inf, so id is 0 and inf * 0 is NaN
    x[160 + 10] = -inf;
    for (int j = 0; j < 32; ++j) {
        x[192 + j] = nan;  // block 6: all NaN
        // Block 7: amax about 1e-38, so 1 / d overflows to inf and each
        // nonzero x * id is +-inf, a quant of 0 (i#1269).
        x[224 + j] = 1e-38f * dist(rng);
        // Block 8: amax 1e-45, so d rounds to 0 and id is 0.
        x[256 + j] = j % 2 == 0 ? 1e-45f : -1e-45f;
    }
    std::vector<float> d(nb), want_d(nb);
    std::vector<std::int8_t> qs(nb * 32), want_qs(nb * 32);
    quantize_activation_q8_0(x, d.data(), qs.data());
    for (std::size_t b = 0; b < nb; ++b) {
        scalar(x.data() + b * 32, want_d[b], want_qs.data() + b * 32);
    }
    for (std::size_t b = 0; b < nb; ++b) {
        INFO("block " << b);
        REQUIRE(std::bit_cast<std::uint32_t>(d[b]) ==
                std::bit_cast<std::uint32_t>(want_d[b]));
        for (int j = 0; j < 32; ++j) {
            REQUIRE(qs[b * 32 + j] == want_qs[b * 32 + j]);
        }
    }
    REQUIRE(qs[64 + 5] == 2);   // 2.5 rounds to even
    REQUIRE(qs[64 + 6] == -4);  // -3.5 rounds to even
    REQUIRE(qs[64 + 7] == 0);
    for (int j = 0; j < 32; ++j) {
        REQUIRE(qs[224 + j] == 0);  // block 7: +-inf products are 0
    }
#if defined(__aarch64__)
    // The NEON form on the same blocks (i#1269: it saturated +inf to a
    // low byte of 0xff, -1, where the others give 0).
    std::vector<float> dn(nb);
    std::vector<std::int8_t> qn(nb * 32);
    quantize_activation_q8_0_neon(x, dn.data(), qn.data());
    for (std::size_t b = 0; b < nb; ++b) {
        INFO("neon block " << b);
        REQUIRE(std::bit_cast<std::uint32_t>(dn[b]) ==
                std::bit_cast<std::uint32_t>(want_d[b]));
        for (int j = 0; j < 32; ++j) {
            REQUIRE(qn[b * 32 + j] == want_qs[b * 32 + j]);
        }
    }
#endif
}
