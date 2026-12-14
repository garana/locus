#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/qwen_image_21_dit.hpp"
#include "locus/image/qwen_image_sampler.hpp"
#include "locus/image/qwen_vae.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * Qwen-Image 2.1 text to image (i#1526), as diffusers 0.43.0's
 * QwenImage21Pipeline.__call__ runs it without guidance (its default):
 * the prompt through Qwen3-VL-8B (qwen_image_21_text), the transformer's
 * prefix filled once (QwenImage21Dit::prefill), then each step the
 * target's tokens (QwenImage21Dit::step at the sampler's sigma) and an
 * Euler step; the tokens unpacked to a [64][h / 16][w / 16] latent,
 * denormalized and decoded by the VAE (4 channels: RGB and alpha).
 */
class QwenImage21Pipeline {
  public:
    /** One request. Sides are multiples of 32. */
    struct Request {
        std::string prompt;
        std::uint32_t width = 1024, height = 1024;
        std::uint32_t steps = 40;  ///< the pipeline's default
        std::uint64_t seed = 0;
    };

    /**
     * Loads the three GGUFs of a directory convert-qwen-image-21.py
     * wrote: the text encoder (qwen3vl), the transformer
     * (qwen_image_21) and the VAE (qwen_image_vae with is_residual).
     *
     * @throws gguf::Error on a missing or extra part.
     */
    static std::unique_ptr<QwenImage21Pipeline> load_dir(
        const std::string& dir);

    /** The parts, already open; the files must outlive the pipeline.
     *  @throws gguf::Error on a mismatch (widths, channels). */
    static std::unique_ptr<QwenImage21Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

    /** @returns The GGUFs load_dir opened (empty after from_parts). */
    std::vector<std::string> file_paths() const { return paths_; }

    /**
     * The denoising loop and the decode from given start tokens.
     *
     * @param noise (h / 16) (w / 16) tokens of 64, row-major, as the
     *     pipeline's packed latents.
     * @param alive Polled before each step; false stops (may be empty).
     * @returns [4][h][w] in [-1, 1]; empty when stopped.
     * @throws std::invalid_argument on a bad size.
     */
    std::vector<float> generate_from(std::span<const float> noise,
                                     const Request& r,
                                     const backend::Ops& op,
                                     const std::function<bool()>& alive) const;

    /**
     * generate_from with locus's seeded start noise
     * (PixArtPipeline::normal_latent in [64][h][w] order, then packed),
     * as RGB bytes: (x / 2 + 0.5) clipped and rounded, the alpha
     * dropped.
     *
     * @returns h * w * 3 bytes; empty when stopped.
     */
    std::vector<std::uint8_t> generate(const Request& r,
                                       const backend::Ops& op,
                                       const std::function<bool()>& alive)
        const;

    /** @throws std::invalid_argument on a bad request. */
    static void validate(const Request& r);

  private:
    QwenImage21Pipeline() = default;
    std::vector<std::unique_ptr<gguf::GgufFile>> owned_;
    std::vector<std::string> paths_;
    std::unique_ptr<model::TransformerModel> lm_;
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<QwenImage21Dit> dit_;
    std::unique_ptr<QwenVae> vae_;
    std::unique_ptr<QwenImageSampler> sampler_;
};

}  // namespace locus::image
