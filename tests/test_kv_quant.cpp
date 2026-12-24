#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/kv/kv_quant.hpp"
#include "locus/kv/paged_cache.hpp"

using locus::kv::KvType;
using locus::kv::kv_dequantize_row;
using locus::kv::kv_quantize_row;
using locus::kv::kv_row_bytes;
using locus::kv::PagedKvCache;

namespace {

/** Root-mean-square error between two equal-length rows. */
double rmse(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s / a.size());
}

std::vector<float> round_trip(const std::vector<float>& x,
                              KvType type) {
    std::vector<std::uint8_t> packed(kv_row_bytes(x.size(), type));
    kv_quantize_row(x.data(), x.size(), packed.data(), type);
    std::vector<float> out(x.size());
    kv_dequantize_row(packed.data(), x.size(), out.data(), type);
    return out;
}

}  // namespace

TEST_CASE("kv_row_bytes matches the block layout", "[kv]") {
    // 128 elements = 4 blocks of 32.
    REQUIRE(kv_row_bytes(128, KvType::kF32) == 128 * 4);
    REQUIRE(kv_row_bytes(128, KvType::kQ8) == 4 * (2 + 32));
    REQUIRE(kv_row_bytes(128, KvType::kQ4) == 4 * (2 + 16));
    REQUIRE(kv_row_bytes(128, KvType::kF16) == 128 * 2);
}

TEST_CASE("kv F16 round-trips to half precision", "[kv]") {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> x(200);  // not a block multiple: F16 has none
    for (auto& v : x) {
        v = nd(rng);
    }
    x[0] = 0.5f;  // exactly representable values come back exactly
    x[1] = -1.25f;
    const auto y = round_trip(x, KvType::kF16);
    REQUIRE(y[0] == 0.5f);
    REQUIRE(y[1] == -1.25f);
    for (std::size_t i = 0; i < x.size(); ++i) {
        // 11 significant bits: relative error <= 2^-11 (normals).
        REQUIRE(std::fabs(y[i] - x[i]) <=
                std::fabs(x[i]) * (1.0 / 2048.0) + 1e-7);
    }
}

TEST_CASE("kv F32 round-trips exactly", "[kv]") {
    std::vector<float> x{0.5f, -1.25f, 3.0f, -0.0f};
    const auto y = round_trip(x, KvType::kF32);
    REQUIRE(y == x);
}

TEST_CASE("kv Q8 round-trip is accurate", "[kv]") {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x(256);
    for (auto& v : x) {
        v = nd(rng);
    }
    const auto y = round_trip(x, KvType::kQ8);
    // Q8 keeps ~7 bits of mantissa per block; error << the signal.
    double amax = 0.0;
    for (float v : x) {
        amax = std::max(amax, static_cast<double>(std::fabs(v)));
    }
    REQUIRE(rmse(x, y) < amax / 100.0);
}

TEST_CASE("kv Q4 round-trip is bounded and coarser than Q8", "[kv]") {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(256);
    for (auto& v : x) {
        v = nd(rng);
    }
    const auto q4 = round_trip(x, KvType::kQ4);
    const auto q8 = round_trip(x, KvType::kQ8);
    // Both bounded; Q4 (4-bit) is no more accurate than Q8 (8-bit).
    REQUIRE(rmse(x, q4) < 0.5);
    REQUIRE(rmse(x, q8) <= rmse(x, q4) + 1e-6);
}

TEST_CASE("kv quant preserves the constant-zero row", "[kv]") {
    std::vector<float> z(64, 0.0f);
    for (KvType t : {KvType::kQ8, KvType::kQ4}) {
        const auto y = round_trip(z, t);
        for (float v : y) {
            REQUIRE(v == 0.0f);
        }
    }
}

// i#1756: a NaN, an inf, a max past the f16 scale's range and a block
// of subnormals must not reach the float-to-int cast out of range (UB).
// Each block dequantizes to finite values: an inf max or an
// all-subnormal block to zeros, a huge block to saturated values, a NaN
// element to 0 while the block's finite elements keep their usual
// accuracy.
TEST_CASE("kv quant keeps non-finite and extreme blocks finite",
          "[kv][kv-quant]") {
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();
    // A large subnormal: its block scale is subnormal too, and 1 / d
    // overflows to inf.
    constexpr float kSub = std::numeric_limits<float>::min() * 0.5f;
    const auto ramp = [] {
        std::vector<float> x(32);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = 0.1f * static_cast<float>(i) - 1.5f;
        }
        return x;
    };
    for (KvType t : {KvType::kQ8, KvType::kQ4}) {
        INFO((t == KvType::kQ8 ? "Q8" : "Q4"));
        // The tolerance a plain ramp block keeps.
        const double tol = t == KvType::kQ8 ? 0.01 : 0.12;
        SECTION("a NaN element") {
            auto x = ramp();
            x[7] = kNan;
            const auto y = round_trip(x, t);
            for (std::size_t i = 0; i < y.size(); ++i) {
                REQUIRE(std::isfinite(y[i]));
                if (i != 7) {
                    REQUIRE(std::fabs(y[i] - x[i]) <= tol);
                }
            }
            REQUIRE(std::fabs(y[7]) <= tol);  // 0, up to Q4's offset
        }
        SECTION("an inf max gives zeros") {
            for (float inf : {kInf, -kInf}) {
                auto x = ramp();
                x[3] = inf;
                for (float v : round_trip(x, t)) {
                    REQUIRE(v == 0.0f);
                }
            }
        }
        SECTION("only subnormal values give zeros") {
            std::vector<float> x(32, 0.25f * kSub);
            x[0] = -kSub;
            for (float v : round_trip(x, t)) {
                REQUIRE(v == 0.0f);
            }
        }
        SECTION("a scale past the f16 range saturates, finite") {
            // The scale is stored as f16 (largest 65504): Q8 overflows
            // it above |x| 8.3e6, Q4 above 5.2e5. It is clamped to
            // 65504, so the codes saturate and every value reads back
            // finite with its sign; near FLT_MAX, the clamp before the
            // cast also keeps x * inv in range.
            constexpr float kF16Max = 65504.0f;
            for (const float big : {1.0e7f, 3.0e38f}) {
                INFO("max " << big);
                std::vector<float> x(32);
                for (std::size_t i = 0; i < x.size(); ++i) {
                    x[i] = (i % 2 == 0 ? big : -big) *
                           (1.0f - 0.01f * static_cast<float>(i));
                }
                std::vector<std::uint8_t> packed(kv_row_bytes(32, t));
                kv_quantize_row(x.data(), x.size(), packed.data(), t);
                std::vector<float> y(32);
                kv_dequantize_row(packed.data(), 32, y.data(), t);
                for (std::size_t i = 0; i < 32; ++i) {
                    REQUIRE(std::isfinite(y[i]));
                    REQUIRE((y[i] > 0.0f) == (x[i] > 0.0f));
                }
                if (t == KvType::kQ8) {
                    // Codes +-127 at scale 65504.
                    REQUIRE(static_cast<std::int8_t>(packed[2]) == 127);
                    REQUIRE(static_cast<std::int8_t>(packed[3]) == -127);
                    REQUIRE(y[0] == 127.0f * kF16Max);
                    REQUIRE(y[1] == -127.0f * kF16Max);
                } else {
                    // max = x[0], d = max / -8 clamped to -65504: x[0]
                    // gets nibble 0 (value 8 * 65504) and x[1] = -x[0]
                    // nibble 15 (value -7 * 65504). Element j < 16 is
                    // q[j]'s low nibble.
                    REQUIRE((packed[2] & 0x0F) == 0);
                    REQUIRE((packed[3] & 0x0F) == 15);
                    REQUIRE(y[0] == 8.0f * kF16Max);
                    REQUIRE(y[1] == -7.0f * kF16Max);
                }
            }
        }
    }
}

TEST_CASE("kv quant handles a single dominant spike", "[kv]") {
    // One large element among small ones stresses the block scale.
    std::vector<float> x(32, 0.01f);
    x[5] = 9.0f;
    const auto y = round_trip(x, KvType::kQ8);
    REQUIRE(std::fabs(y[5] - 9.0f) < 0.1f);
}

TEST_CASE("quantized cache wraps external GPU-mapped byte storage",
          "[kv]") {
    PagedKvCache::Geometry geom;
    geom.n_layers = 2;
    geom.kv_dim = 64;  // 2 blocks of 32
    geom.block_tokens = 16;
    geom.n_blocks = 4;
    geom.kv_type = KvType::kQ8;

    // Caller-owned byte buffer (stands in for a GPU-mapped pool).
    std::vector<std::uint8_t> storage(PagedKvCache::pool_bytes(geom));
    PagedKvCache cache(geom, storage.data());
    REQUIRE(cache.quantized());
    REQUIRE(cache.qpool_data() == storage.data());
    // Strides are exposed for the backend/shader to index the pool.
    REQUIRE(cache.q_row_bytes() == kv_row_bytes(64, KvType::kQ8));
    REQUIRE(cache.q_layer_stride() ==
            geom.block_tokens * 2 * cache.q_row_bytes());
    REQUIRE(cache.q_block_stride() ==
            geom.n_layers * cache.q_layer_stride());

    // The CPU codec round-trips through the external buffer (no GPU
    // needed to validate the host seam).
    PagedKvCache::Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 1));
    std::vector<float> k(64), v(64), out(64);
    for (int i = 0; i < 64; ++i) {
        k[i] = 0.1f * static_cast<float>(i - 32);
        v[i] = -0.05f * static_cast<float>(i);
    }
    cache.store_row(seq, /*layer=*/1, /*pos=*/0, /*value=*/false, k);
    cache.store_row(seq, 1, 0, true, v);
    // The write landed in the caller's buffer, not an internal pool.
    bool nonzero = false;
    for (std::uint8_t b : storage) {
        nonzero = nonzero || b != 0;
    }
    REQUIRE(nonzero);
    cache.load_row(seq, 1, 0, false, out);
    double err = 0.0;
    for (int i = 0; i < 64; ++i) {
        err = std::max(err, std::abs(double(out[i] - k[i])));
    }
    REQUIRE(err < 0.05);  // Q8 block round-trip
    cache.release(seq);
}

TEST_CASE("byte and float external ctors reject the wrong kv_type",
          "[kv]") {
    PagedKvCache::Geometry q;
    q.n_layers = 1;
    q.kv_dim = 32;
    q.block_tokens = 16;
    q.n_blocks = 1;
    q.kv_type = KvType::kQ4;
    std::vector<float> f(PagedKvCache::pool_floats(q));
    // A quantized geometry cannot take float external storage...
    REQUIRE_THROWS_AS(PagedKvCache(q, f.data()), std::invalid_argument);

    PagedKvCache::Geometry g = q;
    g.kv_type = KvType::kF32;
    std::vector<std::uint8_t> b(64);
    // ...and an F32 geometry cannot take byte external storage.
    REQUIRE_THROWS_AS(PagedKvCache(g, b.data()), std::invalid_argument);
}
