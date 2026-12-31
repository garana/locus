#pragma once

// MXFP4 (OCP Microscaling Formats v1.0; GGUF type 39, i#1901): a block
// of 32 weights is one E8M0 scale byte e, then 16 bytes of 4-bit E2M1
// codes (byte i: weight i in the low nibble, weight i + 16 in the
// high one), as ggml's block_mxfp4. ggml stores the E2M1 values doubled
// ({0, 1, 2, 3, 4, 6, 8, 12} and their negatives) and halves the
// scale, so weight = kMxfp4Values[code] x 2^(e - 128), which equals the
// spec's E2M1 value x 2^(e - 127).

#include <bit>
#include <cstddef>
#include <cstdint>

namespace locus::backend {

/** Bytes of one MXFP4 block of 32 weights. */
inline constexpr std::size_t kMxfp4BlockBytes = 17;

/** The 16 E2M1 codes, doubled (ggml's kvalues_mxfp4). */
inline constexpr std::int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

/**
 * The scale of an MXFP4 block, built bit by bit as ggml's
 * ggml_e8m0_to_fp32_half: codes 0 and 1 give the denormals 2^-128 and
 * 2^-127. The spec reads code 255 as NaN; ggml (and locus) read it as
 * 2^127, so a file that ggml loads gives the same numbers here.
 *
 * @param e The E8M0 byte.
 * @returns 2^(e - 128).
 */
inline float mxfp4_scale(std::uint8_t e) {
    const std::uint32_t bits = e < 2 ? 0x00200000u << e
                                     : static_cast<std::uint32_t>(e - 1)
                                           << 23;
    return std::bit_cast<float>(bits);
}

}  // namespace locus::backend
