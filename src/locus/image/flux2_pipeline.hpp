#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_dit.hpp"
#include "locus/image/flux2_text.hpp"
#include "locus/image/sd_vae.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * FLUX.2 klein text to image (i#1506), as diffusers 0.37.0's
 * Flux2KleinPipeline runs the distilled model: the prompt through
 * Qwen3-4B (flux2_text, 512 rows), the start noise as packed latents,
 * FlowMatchEulerDiscreteScheduler with dynamic shifting at
 * compute_empirical_mu (FluxSampler::dynamic_sigmas), one Flux2Dit call
 * a step (no CFG: the distilled model ignores the guidance scale), then
 * the VAE's decode_packed.
 *
 * By design the start noise comes from locus's seeded normal sampler
 * (PixArtPipeline::normal_latent), not torch's: a seed gives a
 * repeatable image, not the reference's.
 */
class Flux2Pipeline {
  public:
    /** One generation. */
    struct Request {
        std::string prompt;
        std::uint32_t width = 1024, height = 1024;  ///< multiples of 16
        std::uint32_t steps = 4;  ///< klein's distilled default
        std::uint64_t seed = 0;
        /** The prompt's padded length (the pipeline's 512; smaller in
         *  tests). */
        std::uint32_t max_sequence_length = flux2_text::kMaxLength;
        /** The text encoder's taps (the pipeline's 9, 18, 27; fewer
         *  layers in tests). */
        std::vector<std::uint32_t> text_taps{std::begin(flux2_text::kTaps),
                                             std::end(flux2_text::kTaps)};
    };

    /** Where the time went, in milliseconds. */
    struct Timing {
        double encode = 0, denoise = 0, decode = 0;
    };

    /**
     * Loads every *.gguf in dir and picks each part by its
     * general.architecture: "qwen3" (the text encoder and its
     * tokenizer), "flux2" (the DiT) and "autoencoder_kl" with the latent
     * batch-norm statistics (the VAE), as convert-flux2.py writes them.
     *
     * @throws gguf::Error when a part is missing, twice, or the parts
     *     do not fit together.
     */
    static std::unique_ptr<Flux2Pipeline> load_dir(const std::string& dir);

    /**
     * Builds the pipeline from GGUFs the caller keeps alive (tests).
     *
     * @throws gguf::Error when the parts do not fit together.
     */
    static std::unique_ptr<Flux2Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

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
     * @param noise The packed latents: (height / 16) x (width / 16)
     *     tokens of channels() values, row-major.
     * @returns [3][height][width] floats, the VAE's output before the
     *     postprocess; empty when cancelled.
     */
    std::vector<float> generate_from(std::span<const float> noise,
                                     const Request& req,
                                     const backend::Ops& op,
                                     const std::function<bool()>& alive,
                                     Timing* timing = nullptr) const;

    /** @returns The packed latent channels per token (128). */
    std::uint32_t channels() const { return dit_->channels(); }
    /** @returns The GGUFs load_dir used, by name. */
    const std::vector<std::string>& file_paths() const { return paths_; }

  private:
    Flux2Pipeline() = default;

    std::vector<std::unique_ptr<gguf::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
    std::unique_ptr<Flux2Dit> dit_;
    std::unique_ptr<SdVaeDecoder> vae_;
    tok::TokenId pad_ = 0;
};

}  // namespace locus::image
