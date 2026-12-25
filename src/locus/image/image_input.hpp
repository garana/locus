#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace locus::image {

/** An 8-bit RGB image, row-major, 3 bytes per pixel. */
struct Rgb8 {
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint8_t> rgb;
};

/** Caps for decode_image, checked on the header before any pixel
 * buffer is allocated. */
struct DecodeLimits {
    std::size_t max_bytes = 16u << 20;   ///< encoded input size
    std::uint64_t max_pixels = 4096ull * 4096;  ///< width x height
};

/**
 * Decodes a PNG or JPEG (request input, so untrusted bytes) to RGB with
 * locus's own decoders (png_decode.hpp, jpeg_decode.hpp), which give
 * stb_image's 3-channel result. Gray and palette images become RGB; an
 * alpha channel is dropped, as Pillow's convert("RGB") does.
 *
 * @param data The encoded file.
 * @param lim Size caps.
 * @throws std::invalid_argument on an unsupported format, a corrupt or
 *     truncated file, or an image over the caps.
 */
Rgb8 decode_image(std::span<const std::byte> data,
                  const DecodeLimits& lim = {});

/** A request's decoded pixels, all images together (i#1691): 64 M
 *  pixels, 192 MB of RGB (four 4096 x 4096 images, five 12 MP photos).
 *  The models use about 1 M pixels of a reference. */
inline constexpr std::uint64_t kRequestPixels = 64ull << 20;

/**
 * Decodes a request's images in order, each under lim, and all of them
 * under total_pixels: each header is checked against what is left
 * before its pixel buffer is allocated.
 *
 * @param files The encoded files.
 * @param lim The per-image caps.
 * @param total_pixels The request's budget of width x height.
 * @throws std::invalid_argument as decode_image, or past the budget.
 */
std::vector<Rgb8> decode_images(
    std::span<const std::vector<std::byte>> files, const DecodeLimits& lim,
    std::uint64_t total_pixels = kRequestPixels);

/**
 * The Pillow version whose resize a call matches (i#1553). Pillow 12
 * and earlier run the horizontal pass first; Pillow 13 runs the
 * vertical pass first when the height shrinks by more than twice as
 * many pixels as the width. Each pass rounds to bytes, so the order
 * changes the result. A model takes the Pillow of its reference's lock
 * (scripts/pyenv): v13 for the qwen21 lock (Qwen-Image 2.1, Ideogram
 * 4.6), the hidream lock (HiDream-O1), the qwen2511 lock
 * (Qwen-Image-Edit-2509 / 2511 and FLUX.2), the vl lock
 * (Qwen-Image-Edit, Qwen2.5-VL), the janus lock (Janus-Pro's
 * fit_square) and the lora lock (FLUX.1 Kontext, LTX-Video); v12 for
 * the others.
 */
enum class Pillow { v12, v13 };

/**
 * Pillow's Image.resize((w, h), BICUBIC) for an RGB image, bit-exact:
 * the same separable passes (each only when that side changes, in
 * pillow's order), antialiased support, 22-bit fixed-point weights and
 * rounding to uint8 after each pass.
 *
 * @throws std::invalid_argument on a zero size.
 */
Rgb8 resize_bicubic(const Rgb8& in, std::uint32_t w, std::uint32_t h,
                    Pillow pillow = Pillow::v12);

/**
 * Pillow's Image.resize((w, h), LANCZOS), the same way as
 * resize_bicubic with the lanczos kernel (sinc(x) sinc(x / 3), support
 * 3): VaeImageProcessor's default resample.
 *
 * @throws std::invalid_argument on a zero size.
 */
Rgb8 resize_lanczos(const Rgb8& in, std::uint32_t w, std::uint32_t h,
                    Pillow pillow = Pillow::v12);

/**
 * Pillow's Image.resize((w, h), BILINEAR), the same way as
 * resize_bicubic with the triangle kernel (support 1): torchvision's
 * Resize on a PIL image, as timm's CNN eval transforms use it.
 *
 * @throws std::invalid_argument on a zero size.
 */
Rgb8 resize_bilinear(const Rgb8& in, std::uint32_t w, std::uint32_t h,
                     Pillow pillow = Pillow::v12);

/**
 * Pillow's Image.resize((w, h), BOX), the same way as resize_bicubic
 * with the box kernel (support 0.5): HiDream-O1's halving of large
 * reference images (resize_pilimage).
 *
 * @throws std::invalid_argument on a zero size.
 */
Rgb8 resize_box(const Rgb8& in, std::uint32_t w, std::uint32_t h,
                Pillow pillow = Pillow::v12);

/**
 * The Janus reference preprocessing up to the normalization
 * (VLMImageProcessor.resize): resize so the longer side is `side`,
 * each side max(int(side_px / max_side * side), min_size), with
 * resize_bicubic, then pad to a side x side square with `background`,
 * centered at (side - w) / 2, (side - h) / 2 (integer division).
 */
Rgb8 fit_square(const Rgb8& in, std::uint32_t side, std::uint32_t min_size,
                std::array<std::uint8_t, 3> background);

}  // namespace locus::image
