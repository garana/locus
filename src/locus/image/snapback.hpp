#pragma once

#include <vector>

#include "locus/image/image_input.hpp"

namespace locus::image {

/** diff_snapback's knobs, at the reference's defaults. */
struct SnapbackOptions {
    float change_thr = 15.0f;  ///< blurred mean |diff| that marks a change
    float blur = 8.0f;         ///< Gaussian sigma on the difference
    float feather = 60.0f;     ///< pixels over which the edit fades out
    bool shade_match = true;   ///< shift the output's Lab mean to the ref's
};

/**
 * Ideogram 4.6's edit post-process (ideogram-oss/ideogram4.6
 * snapback.py, diff_snapback, i#1552): restores the pixels of output
 * that the edit did not change from reference.
 *
 * The mean per-pixel |output - reference| is blurred (OpenCV's
 * GaussianBlur); pixels at or above change_thr form the changed core.
 * Each pixel's weight is a smoothstep of its distance to the core
 * (OpenCV's 5 x 5 chamfer distance) over feather. With shade_match, the
 * output's Lab color is shifted so its mean over a ring around the core
 * (the core dilated by an ellipse 2 feather + 1 wide, less the core)
 * equals the reference's. The result is reference (1 - a) + output a.
 * Only the reference's default call is ported: no mask, and the
 * reference already at the output's size.
 *
 * The blend weight matches OpenCV's; the result is within one byte of
 * the reference (OpenCV's float RGB -> Lab is a fixed-point table, up
 * to 0.47 from the formulas used here).
 *
 * @param output The edited image.
 * @param reference The image it edits, the same size.
 * @param alpha When not null, receives the blend weight of each pixel
 *     (h x w).
 * @returns The restored image.
 * @throws std::invalid_argument on different sizes or an empty image.
 */
Rgb8 diff_snapback(const Rgb8& output, const Rgb8& reference,
                   const SnapbackOptions& opt = {},
                   std::vector<float>* alpha = nullptr);

}  // namespace locus::image
