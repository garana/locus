#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/qwen3_vision.hpp"
#include "locus/image/qwen_image_21_dit.hpp"
#include "locus/image/qwen_image_21_text_encoder.hpp"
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
     * @param encoder A text encoder to use instead of the folder's (a
     *     pipeline::RemoteQwenImage21Encoder, i#1626), or null. With
     *     one, a qwen3vl GGUF in dir is unmapped after its header is
     *     read (its weights never read, not in file_paths()); the
     *     pipeline edits when that encoder has the vision tower.
     * @throws gguf::Error on a missing or extra part.
     */
    static std::unique_ptr<QwenImage21Pipeline> load_dir(
        const std::string& dir,
        std::unique_ptr<QwenImage21TextEncoder> encoder = nullptr);

    /** The parts, already open; the files must outlive the pipeline.
     *  @throws gguf::Error on a mismatch (widths, channels). */
    static std::unique_ptr<QwenImage21Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

    /** As from_parts, with a given text encoder (a remote one, i#1626).
     *  @throws gguf::Error on a mismatch. */
    static std::unique_ptr<QwenImage21Pipeline> from_parts(
        std::unique_ptr<QwenImage21TextEncoder> encoder,
        const gguf::GgufFile& dit, const gguf::GgufFile& vae);

    /** @returns The GGUFs load_dir opened (empty after from_parts). */
    std::vector<std::string> file_paths() const { return paths_; }

    /** Milliseconds per stage (i#1617): the text encoder; the
     *  transformer's text prefix and steps; the VAE. */
    struct Timing {
        double encode = 0, denoise = 0, decode = 0;
    };

    /**
     * The denoising loop and the decode from given start tokens.
     *
     * @param noise (h / 16) (w / 16) tokens of 64, row-major, as the
     *     pipeline's packed latents.
     * @param alive Polled before each step; false stops (may be empty).
     * @param op The transformer's ops.
     * @param timing Filled with each stage's time when not null.
     * @param vae_op The VAE's ops; null: op (i#1661).
     * @returns [4][h][w] in [-1, 1]; empty when stopped.
     * @throws std::invalid_argument on a bad size.
     */
    std::vector<float> generate_from(
        std::span<const float> noise, const Request& r,
        const backend::Ops& op, const std::function<bool()>& alive,
        Timing* timing = nullptr,
        const backend::Ops* vae_op = nullptr) const;

    /**
     * generate_from with locus's seeded start noise
     * (PixArtPipeline::normal_latent in [64][h][w] order, then packed),
     * as RGB bytes: (x / 2 + 0.5) clipped and rounded, the alpha
     * dropped.
     *
     * @returns h * w * 3 bytes; empty when stopped.
     */
    std::vector<std::uint8_t> generate(
        const Request& r, const backend::Ops& op,
        const std::function<bool()>& alive, Timing* timing = nullptr,
        const backend::Ops* vae_op = nullptr) const;

    /** @throws std::invalid_argument on a bad request. */
    static void validate(const Request& r);

    /** @returns Whether the text encoder, local or remote, has the
     *  vision tower (edits). */
    bool may_edit() const { return enc_->has_vision(); }

    /**
     * The pipeline's calculate_dimensions: (width, height) of about
     * area pixels at aspect ratio (width / height), each rounded (half
     * to even, as Python's round) to a multiple of 32.
     */
    static std::pair<std::uint32_t, std::uint32_t> dimensions(
        double area, double ratio);

    /**
     * An edit (i#1528), as __call__ with `image`: each reference resized
     * (LANCZOS) to dimensions(resolution^2, its aspect), its RGBA copy
     * (alpha 1: the references are opaque RGB) VAE-encoded (the mode,
     * normalized) and its RGB copy through the vision tower; the
     * image-conditioned prompt (qwen_image_21_text::prompt_ids_edit);
     * the transformer's prefix with each reference as an image block
     * (QwenImage21Dit::prefill_edit); then generate_from's loop.
     *
     * @param refs One or more opaque references.
     * @param resolution The pipeline's output_resolution (1024).
     * @param vae_op The ops for the VAE (encode and decode) and the
     *     vision tower; null: op (i#1661).
     * @returns [4][h][w] in [-1, 1]; empty when stopped.
     * @throws std::invalid_argument on a bad request or no vision tower.
     */
    std::vector<float> edit_from(
        std::span<const float> noise, const Request& r,
        std::span<const Rgb8> refs, std::uint32_t resolution,
        const backend::Ops& op, const std::function<bool()>& alive,
        const backend::Ops* vae_op = nullptr) const;

    /** edit_from with locus's seeded noise, as RGB bytes (generate's
     *  form). */
    std::vector<std::uint8_t> edit(
        const Request& r, std::span<const Rgb8> refs,
        std::uint32_t resolution, const backend::Ops& op,
        const std::function<bool()>& alive,
        const backend::Ops* vae_op = nullptr) const;

  private:
    QwenImage21Pipeline() = default;
    /** The loop (on op) and the decode (on vae_op) from a filled prefix;
     *  adds the steps' time to timing->denoise and the VAE's to
     *  timing->decode. */
    std::vector<float> denoise(const QwenImage21Dit::Prefix& prefix,
                               std::span<const float> noise,
                               const Request& r, const backend::Ops& op,
                               const backend::Ops& vae_op,
                               const std::function<bool()>& alive,
                               Timing* timing = nullptr) const;
    /** locus's seeded start noise, packed. */
    std::vector<float> start_noise(const Request& r) const;
    /** h x w x 3 bytes from [4][h][w]. */
    static std::vector<std::uint8_t> to_rgb(std::span<const float> img,
                                            std::uint32_t h, std::uint32_t w);
    std::vector<std::unique_ptr<gguf::GgufFile>> owned_;
    std::vector<std::string> paths_;
    std::unique_ptr<QwenImage21TextEncoder> enc_;
    std::unique_ptr<QwenImage21Dit> dit_;
    std::unique_ptr<QwenVae> vae_;
    std::unique_ptr<QwenImageSampler> sampler_;
};

}  // namespace locus::image
