#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_dit.hpp"
#include "locus/image/ideogram46_sampler.hpp"
#include "locus/image/ideogram46_text.hpp"
#include "locus/image/sd_vae.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * Ideogram 4.6 dev text to image (i#1546), as the reference pipeline's
 * __call__ runs it (ideogram-oss/ideogram4.6, pipeline_ideogram4_6.py)
 * without reference images: the prompt's chat turn through Qwen3-VL-8B
 * (ideogram46_text, 13 taps), one packed sequence of the text tokens and
 * the image tokens (positions (l, l, l), then (0, h, w) + 65536), the
 * CFG-free sampler (Ideogram46Sampler, one DiT call a step), then the
 * latents unpacked in Ideogram's patch order and decoded by FLUX.2's
 * VAE. Weights: Ideogram 4.6 Non-Commercial license.
 *
 * By design the start noise comes from locus's seeded normal sampler,
 * not torch's: a seed gives a repeatable image, not the reference's.
 */
class Ideogram46Pipeline {
  public:
    /** One generation. */
    struct Request {
        std::string prompt;
        std::uint32_t width = 1024, height = 1024;  ///< multiples of 16
        std::uint32_t steps = 0;  ///< 0: the sampler's preset (12)
        std::uint64_t seed = 0;
        /** The text encoder's taps (kTaps; fewer layers in tests). */
        std::vector<std::uint32_t> text_taps{
            std::begin(ideogram46_text::kTaps),
            std::end(ideogram46_text::kTaps)};
    };

    /** Where the time went, in milliseconds. */
    struct Timing {
        double encode = 0, denoise = 0, decode = 0;
    };

    /** The reference's limits (Ideogram4_6PipelineConfig). */
    static constexpr std::uint32_t kMinSide = 256, kMaxSide = 8192;
    static constexpr std::uint32_t kMaxAspect = 6;
    static constexpr std::uint32_t kMaxTextTokens = 2048;

    /**
     * Loads every *.gguf in dir and picks each part by its
     * general.architecture: "qwen3vl" (the text encoder and its
     * tokenizer), "ideogram46" (the DiT, with the sampler keys) and
     * "autoencoder_kl" with the latent batch norm (the VAE), as
     * convert-ideogram46.py writes them.
     *
     * @throws gguf::Error when a part is missing, twice, or the parts do
     *     not fit together.
     */
    static std::unique_ptr<Ideogram46Pipeline> load_dir(const std::string& dir);

    /**
     * Builds the pipeline from GGUFs the caller keeps alive (tests).
     *
     * @throws gguf::Error when the parts do not fit together.
     */
    static std::unique_ptr<Ideogram46Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

    /**
     * Checks a request's size and steps: each side a multiple of 16
     * from kMinSide to kMaxSide, at most 4096^2 pixels and an aspect up
     * to kMaxAspect (the reference's checks), within the VAE's decode
     * limit (SdVaeDecoder::latent_fits), and at most 100 steps.
     *
     * @throws std::invalid_argument with the reason.
     */
    static void validate(const Request& req);

    /**
     * The image, as RGB bytes.
     *
     * @param op The backend ops for the DiT and the VAE (the text
     *     encoder runs on the CPU).
     * @param alive Polled before each step; false cancels.
     * @returns height x width x 3 bytes, row-major; empty when cancelled.
     * @throws std::invalid_argument on a bad request.
     */
    std::vector<std::uint8_t> generate(const Request& req,
                                       const backend::Ops& op,
                                       const std::function<bool()>& alive,
                                       Timing* timing = nullptr) const;

    /**
     * The image from given start noise (tests: the reference's).
     *
     * @param noise (height / 16) x (width / 16) tokens of channels()
     *     values, row-major, Ideogram's channel order.
     * @returns [3][height][width] floats, the VAE's output before the
     *     postprocess; empty when cancelled.
     */
    std::vector<float> generate_from(std::span<const float> noise,
                                     const Request& req,
                                     const backend::Ops& op,
                                     const std::function<bool()>& alive,
                                     Timing* timing = nullptr) const;

    /** @returns The latent channels per token (128). */
    std::uint32_t channels() const { return dit_->channels(); }
    /** @returns The GGUFs load_dir used, by name. */
    const std::vector<std::string>& file_paths() const { return paths_; }

  private:
    Ideogram46Pipeline() = default;

    std::vector<std::unique_ptr<gguf::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
    std::unique_ptr<Ideogram46Dit> dit_;
    Ideogram46Sampler sampler_;
    std::unique_ptr<SdVaeDecoder> vae_;
};

}  // namespace locus::image
