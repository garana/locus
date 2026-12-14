#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * Ideogram 4.6 dev's CFG-free sampler (i#1545), as the reference
 * pipeline's __call__ runs it (ideogram-oss/ideogram4.6, scheduler.py):
 * the logit-normal schedule
 *   sched(u) = clamp(1 - expit(mean + std ndtri(u)), t_min, t_max),
 * in float64, cast to float32, with
 *   mean = mu + alpha log(h w / (512 512)),
 *   t_min = 1 / (1 + exp(logsnr_max / 2)),
 *   t_max = 1 / (1 + exp(logsnr_min / 2)),
 * at u = torch.linspace(0, 1, steps + 1) (float32). Time runs from
 * about 0 (noise) to about 1 (image): step i = steps - 1 down to 0
 * calls the DiT at t = sched(u[i + 1]) and moves z by v (s - t),
 * s = sched(u[i]).
 */
struct Ideogram46Sampler {
    std::uint32_t steps = 12;  ///< V4_6_TURBO_12
    double mu = 1.25, std_dev = 2.25, alpha = 0.25;
    double logsnr_min = -15.0, logsnr_max = 18.0;
    std::uint32_t known_side = 512;  ///< the mean's reference resolution

    /**
     * Reads ideogram46.sampler.* (convert-ideogram46.py writes the
     * reference's V4_6_TURBO_12 preset there); missing keys keep the
     * defaults above.
     *
     * @throws gguf::Error on a bad value.
     */
    static Ideogram46Sampler load(const gguf::GgufFile& g);

    /**
     * @param steps The step count (the preset's 12 when 0).
     * @param height, width The output image's pixels.
     * @returns steps + 1 times sched(u_k), k = 0..steps: from t_max
     *     down to t_min.
     * @throws std::invalid_argument on a zero side.
     */
    std::vector<float> times(std::uint32_t steps, std::uint32_t height,
                             std::uint32_t width) const;

    /**
     * Runs the loop: for i = steps - 1 down to 0, v = model(z, t) with
     * t = times[i + 1], then z += v (times[i] - t).
     *
     * @param z The start noise; replaced by the final latents.
     * @param times This sampler's times() for the request.
     * @param model Returns the velocity for z at t; an empty result
     *     cancels the loop.
     * @returns false when the model cancelled.
     */
    template <class Model>
    static bool run(std::vector<float>& z, std::span<const float> times,
                    const Model& model) {
        if (times.size() < 2) return true;  // no step to take
        for (std::size_t i = times.size() - 1; i-- > 0;) {
            const float t = times[i + 1], s = times[i];
            const auto v = model(z, t);
            if (v.empty()) return false;
            const float dt = s - t;
            for (std::size_t j = 0; j < z.size(); ++j) z[j] += v[j] * dt;
        }
        return true;
    }

    /** torch.special.ndtri: the standard normal's inverse CDF, in
     *  double; -inf at 0, +inf at 1. */
    static double ndtri(double p);

    /** torch.linspace(0, 1, n) in float32, as torch's CPU kernel
     *  computes it (from each end towards the middle). */
    static std::vector<float> linspace01(std::uint32_t n);
};

}  // namespace locus::image
