#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "locus/image/hidream.hpp"

namespace locus::image {

/**
 * HiDream-O1-Image's scheduler (i#1487): FlowUniPCMultistepScheduler
 * (models/fm_solvers_unipc.py at 2c2d29ff) as the full model's pipeline
 * configures it: solver order 2, bh2, x0 prediction of a flow velocity,
 * lower order on the last step, the corrector on every step but the
 * first. Scalars are float32, as the reference's 0-d tensors; the
 * schedule itself is computed in double, as its numpy arrays.
 */
class HiDreamUniPC {
  public:
    /**
     * Sigmas: linspace(sigma_max, 0, steps + 1) without its last value,
     * shifted s -> shift s / (1 + (shift - 1) s), then 0; sigma_max is
     * the 1000-step training schedule's first sigma, shifted in float32.
     * Timesteps: the shifted sigmas x 1000, truncated.
     *
     * @throws std::invalid_argument when steps is 0 or shift <= 0.
     */
    HiDreamUniPC(std::uint32_t steps, float shift);

    /** @returns steps + 1 sigmas (float32), the last 0. */
    const std::vector<float>& sigmas() const { return sigmas_; }
    /** @returns steps integer timesteps, decreasing. */
    const std::vector<std::int32_t>& timesteps() const { return steps_; }

    /**
     * One scheduler step at the next timestep: sample (z at sigmas()[k])
     * becomes the sample at sigmas()[k + 1].
     *
     * @param model_output The flow velocity the scheduler takes (the
     *     pipeline's -v), the same size as sample.
     * @throws std::logic_error past the last step.
     */
    void step(std::span<const float> model_output, std::span<float> sample);

  private:
    std::vector<float> sigmas_;
    std::vector<std::int32_t> steps_;
    std::uint32_t k_ = 0;           // step index
    std::uint32_t lower_ = 0;       // lower_order_nums
    std::uint32_t order_ = 0;       // this_order of the last step
    std::vector<float> m0_, m1_;    // model_outputs[-1], [-2] (x0s)
    std::vector<float> last_;       // last_sample
};

/** Text-to-image settings; the defaults are the full model's. */
struct HiDreamParams {
    std::uint32_t width = 1024, height = 1024;  ///< multiples of 32
    std::uint32_t steps = 50;
    float guidance = 5.0f;    ///< > 1: CFG against the " " prompt
    float shift = 3.0f;
    float noise_scale = 8.0f;  ///< the start noise's standard deviation
    std::uint64_t seed = 42;
};

/**
 * Generates an image (i#1487): generate_image's text-to-image loop.
 * Each step at integer timestep T calls predict() at t = 1 - T / 1000
 * for the prompt (and the unconditional prompt when guidance > 1),
 * turns each x0 into v = (x0 - z) / max(T / 1000, 0.001), mixes
 * v = v_u + guidance (v_c - v_u), steps the scheduler with -v and
 * rounds z to BF16. The start is noise_scale x standard normal noise
 * from locus's generator (PixArtPipeline::normal_latent), so a seed gives
 * a repeatable image, not torch's.
 *
 * @param prompt The conditional prompt ids, ending with the timestep
 *     token (HiDreamO1::prefill).
 * @param uncond The unconditional prompt ids, same form; may be empty
 *     when guidance <= 1.
 * @param on_step Called after each step with (done, total); may be
 *     empty.
 * @param alive Polled before each step; false stops the loop (a client
 *     gone, i#1489). May be empty.
 * @returns height x width x 3 bytes, RGB, row-major; empty when stopped.
 * @throws std::invalid_argument on bad sizes.
 */
std::vector<std::uint8_t> hidream_generate(
    const HiDreamO1& hd, const model::TransformerModel& m,
    std::span<const tok::TokenId> prompt,
    std::span<const tok::TokenId> uncond, const HiDreamParams& p,
    const std::function<void(std::uint32_t, std::uint32_t)>& on_step = {},
    const std::function<bool()>& alive = {});

/**
 * Patches (row-major, channel-major inside, as the reference's
 * (C p1 p2)) to 8-bit RGB: (z + 1) / 2 in BF16, x 255, rounded half to
 * even and clipped, as generate_image's last lines.
 */
std::vector<std::uint8_t> hidream_to_rgb(std::span<const float> z,
                                         std::uint32_t gh, std::uint32_t gw,
                                         std::uint32_t patch);

}  // namespace locus::image
