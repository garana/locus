#include "locus/image/qwen_edit_image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "locus/image/flux_sampler.hpp"

namespace locus::image {

namespace {

/** Python's round(x) for a float: to the nearest, ties to even (the
 *  default rounding mode). */
double py_round(double x) { return std::nearbyint(x); }

}  // namespace

std::pair<std::uint32_t, std::uint32_t> qwen_edit_dimensions(
    std::uint32_t w, std::uint32_t h, std::uint64_t area) {
    if (w == 0 || h == 0 || area == 0) {
        throw std::invalid_argument("qwen edit: empty image");
    }
    const double ratio = static_cast<double>(w) / static_cast<double>(h);
    const double width = std::sqrt(static_cast<double>(area) * ratio);
    const double height = width / ratio;
    // At least 32 a side: a small area (auto_resize false at a small
    // output) or a thin image would otherwise round a side to 0.
    // diffusers' 1024 x 1024 never rounds below 32 for an aspect the
    // vision tower takes.
    return {static_cast<std::uint32_t>(
                std::max(1.0, py_round(width / 32)) * 32),
            static_cast<std::uint32_t>(
                std::max(1.0, py_round(height / 32)) * 32)};
}

std::pair<std::uint32_t, std::uint32_t> qwen_smart_resize(
    std::uint32_t h, std::uint32_t w, std::uint32_t factor,
    std::uint64_t min_pixels, std::uint64_t max_pixels) {
    if (h == 0 || w == 0 || factor == 0) {
        throw std::invalid_argument("smart_resize: empty image");
    }
    const double hd = h, wd = w, f = factor;
    if (std::max(hd, wd) / std::min(hd, wd) > 200) {
        throw std::invalid_argument(
            "smart_resize: the aspect ratio must be under 200");
    }
    double hb = py_round(hd / f) * f, wb = py_round(wd / f) * f;
    if (hb * wb > static_cast<double>(max_pixels)) {
        const double beta =
            std::sqrt(hd * wd / static_cast<double>(max_pixels));
        hb = std::max(f, std::floor(hd / beta / f) * f);
        wb = std::max(f, std::floor(wd / beta / f) * f);
    } else if (hb * wb < static_cast<double>(min_pixels)) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (hd * wd));
        hb = std::ceil(hd * beta / f) * f;
        wb = std::ceil(wd * beta / f) * f;
    }
    return {static_cast<std::uint32_t>(hb), static_cast<std::uint32_t>(wb)};
}

EditReference qwen_edit_reference(const Rgb8& img, std::uint64_t area,
                                  std::uint64_t vision_area, Pillow pillow) {
    if (img.w == 0 || img.h == 0 ||
        img.rgb.size() != std::size_t{img.w} * img.h * 3) {
        throw std::invalid_argument("qwen edit: empty or bad image");
    }
    EditReference r;
    const auto [vw, vh] = qwen_edit_dimensions(img.w, img.h, area);
    // Pillow returns a copy when the size does not change.
    r.vae_image = (vw == img.w && vh == img.h)
                      ? img
                      : resize_lanczos(img, vw, vh, pillow);
    const std::size_t plane = std::size_t{vw} * vh;
    r.vae_input.resize(3 * plane);
    for (std::size_t p = 0; p < plane; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            // VaeImageProcessor: to [0, 1] in float32, then 2x - 1.
            const float v = static_cast<float>(r.vae_image.rgb[p * 3 + c]) /
                            255.0f;
            r.vae_input[c * plane + p] = 2.0f * v - 1.0f;
        }
    }
    // The processor's input: the VAE image (QwenImageEditPipeline), or
    // the original resized to about vision_area pixels (the Plus
    // pipeline's condition image, i#1496).
    Rgb8 cond;
    if (vision_area != 0) {
        const auto [cw, ch] = qwen_edit_dimensions(img.w, img.h, vision_area);
        cond = (cw == img.w && ch == img.h)
                   ? img
                   : resize_lanczos(img, cw, ch, pillow);
    }
    const Rgb8& src = vision_area != 0 ? cond : r.vae_image;
    const auto [th, tw] = qwen_smart_resize(src.h, src.w);
    r.text_image = (tw == src.w && th == src.h)
                       ? src
                       : resize_bicubic(src, tw, th, pillow);
    return r;
}

EditLatents qwen_edit_reference_latents(const QwenVae& vae,
                                        std::span<const float> chw,
                                        std::uint32_t h, std::uint32_t w,
                                        const backend::Ops& op) {
    const std::uint32_t s = vae.scale();
    if (h == 0 || w == 0 || h % (2 * s) != 0 || w % (2 * s) != 0) {
        throw std::invalid_argument(
            "qwen edit: the reference's sides must be multiples of 2 x "
            "the VAE scale");
    }
    auto z = vae.encode(chw, h, w, op);
    vae.normalize(z);
    EditLatents out;
    out.rows = h / s / 2;
    out.cols = w / s / 2;
    out.tokens = FluxSampler::pack(z, vae.z_dim(), h / s, w / s);
    return out;
}

}  // namespace locus::image
