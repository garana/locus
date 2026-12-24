#include "locus/kv/kv_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "locus/backend/cpu_ops.hpp"  // f16_to_f32, f32_to_f16

namespace locus::kv {

namespace {

using backend::f16_to_f32;
using backend::f32_to_f16;

void store_u16(void* p, std::uint16_t v) {
    std::memcpy(p, &v, sizeof v);
}
std::uint16_t load_u16(const void* p) {
    std::uint16_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

/** The largest finite f16, the stored scale's range. */
constexpr float kF16Max = 65504.0f;

/**
 * A block scale's reciprocal (i#1756).
 * @param d The scale. Set to 0 when it is not finite (an inf element)
 *     or its reciprocal overflows (only subnormal elements), so such a
 *     block stores 0 and dequantizes to zeros. Clamped to the f16
 *     range otherwise, as it is stored as f16 and a larger one would
 *     read back as inf (inf times code 0 is NaN): the codes of a huge
 *     block saturate and it dequantizes to finite values. Then rounded
 *     to f16, so the codes are taken against the scale that is stored
 *     (one too small for f16 becomes 0).
 * @returns 1 / d, or 0 when d is (or was set to) 0.
 */
float block_inv(float& d) {
    if (!std::isfinite(d)) {
        d = 0.0f;
        return 0.0f;
    }
    d = f16_to_f32(f32_to_f16(std::clamp(d, -kF16Max, kF16Max)));
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    if (!std::isfinite(inv)) {
        d = 0.0f;
        return 0.0f;
    }
    return inv;
}

/**
 * @param v An element times its block's reciprocal, in [-8, 8] when
 *     finite.
 * @returns Its Q4 nibble: 8 (the value 0) for a NaN, else v + 8.5
 *     clamped to [0, 15] before the cast, so the cast never sees a
 *     value out of int range (i#1756).
 */
int q4_nibble(float v) {
    const float t = v + 8.5f;
    if (std::isnan(t)) {
        return 8;
    }
    return static_cast<int>(std::clamp(t, 0.0f, 15.0f));
}

}  // namespace

std::size_t kv_row_bytes(std::size_t n, KvType type) {
    switch (type) {
        case KvType::kF32:
            return n * sizeof(float);
        case KvType::kQ8:
            return (n / kKvBlock) * kQ8Block;
        case KvType::kQ4:
            return (n / kKvBlock) * kQ4Block;
        case KvType::kF16:
            return n * sizeof(std::uint16_t);
    }
    return 0;
}

void kv_quantize_row(const float* src, std::size_t n, void* dst,
                     KvType type) {
    if (type == KvType::kF32) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    auto* out = static_cast<std::uint8_t*>(dst);
    if (type == KvType::kF16) {
        for (std::size_t i = 0; i < n; ++i) {
            store_u16(out + 2 * i, f32_to_f16(src[i]));
        }
        return;
    }
    const std::size_t nb = n / kKvBlock;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * kKvBlock;
        if (type == KvType::kQ8) {
            // Symmetric: d = amax/127, q = round(x/d) in [-127,127].
            float amax = 0.0f;
            for (std::size_t i = 0; i < kKvBlock; ++i) {
                amax = std::max(amax, std::fabs(x[i]));
            }
            // A NaN element is skipped here and stores 0 below.
            float d = amax / 127.0f;
            const float inv = block_inv(d);
            std::uint8_t* blk = out + b * kQ8Block;
            store_u16(blk, f32_to_f16(d));
            auto* q = reinterpret_cast<std::int8_t*>(blk + 2);
            for (std::size_t i = 0; i < kKvBlock; ++i) {
                const float v = std::round(x[i] * inv);
                q[i] = static_cast<std::int8_t>(
                    std::isnan(v) ? 0.0f : std::clamp(v, -127.0f, 127.0f));
            }
        } else {  // kQ4, ggml Q4_0-style asymmetric-around-8
            // d from the largest-magnitude signed element / -8.
            float max = 0.0f;
            for (std::size_t i = 0; i < kKvBlock; ++i) {
                if (std::fabs(x[i]) > std::fabs(max)) {
                    max = x[i];
                }
            }
            // A NaN element is skipped here and stores nibble 8 below.
            float d = max / -8.0f;
            const float inv = block_inv(d);
            std::uint8_t* blk = out + b * kQ4Block;
            store_u16(blk, f32_to_f16(d));
            std::uint8_t* q = blk + 2;
            for (std::size_t i = 0; i < kKvBlock / 2; ++i) {
                const int lo = q4_nibble(x[i] * inv);
                const int hi = q4_nibble(x[i + kKvBlock / 2] * inv);
                q[i] = static_cast<std::uint8_t>(
                    (lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
    }
}

void kv_dequantize_row(const void* src, std::size_t n, float* dst,
                       KvType type) {
    if (type == KvType::kF32) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    const auto* in = static_cast<const std::uint8_t*>(src);
    if (type == KvType::kF16) {
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = f16_to_f32(load_u16(in + 2 * i));
        }
        return;
    }
    const std::size_t nb = n / kKvBlock;
    for (std::size_t b = 0; b < nb; ++b) {
        float* y = dst + b * kKvBlock;
        if (type == KvType::kQ8) {
            const std::uint8_t* blk = in + b * kQ8Block;
            const float d = f16_to_f32(load_u16(blk));
            const auto* q =
                reinterpret_cast<const std::int8_t*>(blk + 2);
            for (std::size_t i = 0; i < kKvBlock; ++i) {
                y[i] = q[i] * d;
            }
        } else {  // kQ4
            const std::uint8_t* blk = in + b * kQ4Block;
            const float d = f16_to_f32(load_u16(blk));
            const std::uint8_t* q = blk + 2;
            for (std::size_t i = 0; i < kKvBlock / 2; ++i) {
                const int lo = q[i] & 0x0F;
                const int hi = q[i] >> 4;
                y[i] = (lo - 8) * d;
                y[i + kKvBlock / 2] = (hi - 8) * d;
            }
        }
    }
}

}  // namespace locus::kv
