#include "locus/sys/f16.hpp"

namespace locus::sys {

float f16_to_f32_rare(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u)
                               << 16;
    std::uint32_t exp = (h >> 10) & 0x1f;
    std::uint32_t mant = h & 0x3ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // +-0
        } else {
            // Subnormal: renormalize into the f32 exponent range.
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);  // inf/nan
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::uint16_t f32_to_f16(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint16_t sign =
        static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::int32_t exp =
        static_cast<std::int32_t>((bits >> 23) & 0xff) - 127 + 15;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp >= 31) {
        // Overflow or inf/nan.
        const bool nan = ((bits >> 23) & 0xff) == 0xff && mant != 0;
        return sign | 0x7c00 | (nan ? 0x200 : 0);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;  // underflows to zero
        }
        mant |= 0x800000u;  // implicit bit
        const std::uint32_t shift =
            static_cast<std::uint32_t>(14 - exp);
        const std::uint16_t sub =
            static_cast<std::uint16_t>(mant >> shift);
        const std::uint32_t rem = mant & ((1u << shift) - 1);
        // Round to nearest even on the dropped bits, as below: an
        // exact tie goes to the even neighbour, not toward zero, so
        // subnormals agree with the GPU's packHalf2x16.
        const std::uint32_t half = 1u << (shift - 1);
        return sign |
               static_cast<std::uint16_t>(
                   sub + ((rem > half || (rem == half && (sub & 1)))
                              ? 1
                              : 0));
    }
    std::uint16_t out = static_cast<std::uint16_t>(
        sign | (exp << 10) | (mant >> 13));
    // Round to nearest even on the dropped 13 bits.
    const std::uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1))) {
        ++out;
    }
    return out;
}

}  // namespace locus::sys
