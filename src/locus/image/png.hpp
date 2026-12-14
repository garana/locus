#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace locus::image {

/** @returns The CRC-32 (ISO-HDLC, as PNG chunks and zlib use) of d. */
std::uint32_t crc32(std::span<const std::byte> d);

/**
 * The reference's pixel conversion for a decoder output in about
 * [-1, 1]: clip((x + 1) / 2 * 255, 0, 255) in f32, then a TRUNCATING
 * cast to uint8 (numpy float -> uint8 assignment), interleaved to RGB.
 *
 * @param chw [3][h][w] floats.
 * @returns h * w * 3 bytes, row-major RGB.
 */
std::vector<std::uint8_t> to_rgb8(std::span<const float> chw,
                                  std::uint32_t h, std::uint32_t w);

/**
 * An image's sides (i#1509). Callers name them,
 * `{.w = width, .h = height}`, so a call shows which value is which; a
 * pair given out of order fails on GCC and warns on clang
 * (-Wreorder-init-list), as C++20 wants declaration order.
 */
struct ImageSize {
    std::uint32_t w = 0;  ///< columns
    std::uint32_t h = 0;  ///< rows
};

/**
 * An 8-bit RGB PNG with no compression: IHDR, one IDAT holding a zlib
 * stream of stored deflate blocks (filter 0 per row), IEND, with the
 * CRC-32 and Adler-32 the format needs. No dependency; larger than a
 * compressed PNG (about 3 bytes per pixel), which is fine for an API
 * response.
 *
 * @param rgb size.h * size.w * 3 bytes, row-major.
 * @param size The image's sides, named.
 * @returns The PNG file bytes.
 * @throws std::invalid_argument on a zero side or a wrong byte count.
 */
std::vector<std::byte> encode_png(std::span<const std::uint8_t> rgb,
                                  ImageSize size);

}  // namespace locus::image
