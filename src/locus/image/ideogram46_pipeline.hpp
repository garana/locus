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
#include "locus/image/ideogram46_dit.hpp"
#include "locus/image/ideogram46_sampler.hpp"
#include "locus/image/ideogram46_text.hpp"
#include "locus/image/ideogram46_text_encoder.hpp"
#include "locus/image/image_input.hpp"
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
    static constexpr std::uint32_t kMaxTextTokens = kIdeogram46MaxTokens;

    /**
     * Loads every *.gguf in dir and picks each part by its
     * general.architecture: "qwen3vl" (the text encoder and its
     * tokenizer), "ideogram46" (the DiT, with the sampler keys) and
     * "autoencoder_kl" with the latent batch norm (the VAE), as
     * convert-ideogram46.py writes them.
     *
     * @param encoder A text encoder to use instead of the folder's (a
     *     pipeline::RemoteIdeogram46Encoder, i#1626), or null. With one,
     *     a qwen3vl GGUF in dir is unmapped after its header is read
     *     (its weights never read, not in file_paths()).
     * @throws gguf::Error when a part is missing, twice, or the parts do
     *     not fit together.
     */
    static std::unique_ptr<Ideogram46Pipeline> load_dir(
        const std::string& dir,
        std::unique_ptr<Ideogram46TextEncoder> encoder = nullptr);

    /**
     * Builds the pipeline from GGUFs the caller keeps alive (tests).
     *
     * @throws gguf::Error when the parts do not fit together.
     */
    static std::unique_ptr<Ideogram46Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

    /** As from_parts, with a given text encoder (a remote one, i#1626).
     *  @throws gguf::Error when the parts do not fit together. */
    static std::unique_ptr<Ideogram46Pipeline> from_parts(
        std::unique_ptr<Ideogram46TextEncoder> encoder,
        const gguf::GgufFile& dit, const gguf::GgufFile& vae);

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

    /** A reference image as the DiT reads it (i#1547). */
    struct Reference {
        /** gh x gw tokens of ref_channels() values: a 4 x 4 latent patch
         *  each, [patch row][patch col][channel] fastest last. */
        std::vector<float> tokens;
        std::uint32_t gh = 0, gw = 0;
    };

    /** Pixels a side of one reference token (ae 8 x patch 4). */
    static constexpr std::uint32_t kRefPixels = 32;
    /** The reference's caps: a larger reference image is scaled down to
     *  this many pixels; all of a request's references together take at
     *  most kMaxReferenceTokens tokens. */
    static constexpr std::uint64_t kMaxReferencePixels = 4096ull * 4096;
    static constexpr std::uint32_t kMaxReferenceTokens = 20480;

    /**
     * _snap_reference_size: scale = min(1, sqrt(kMaxReferencePixels /
     * (w h))), then each side int(side x scale) floored to a multiple of
     * kRefPixels, at least kRefPixels.
     *
     * @returns (width, height).
     */
    static std::pair<std::uint32_t, std::uint32_t> snap_reference_size(
        std::uint32_t width, std::uint32_t height);

    /**
     * _encode_reference_image: the image snapped (a BICUBIC resize when
     * the size changes), x / 127.5 - 1, the VAE encoder's mean normalized
     * by its batch-norm statistics (Ideogram's order), then packed into
     * 4 x 4 latent patches.
     *
     * @throws std::invalid_argument when the snapped size breaks the
     *     reference's size rules (validate()'s, but any multiple of 32).
     */
    Reference encode_reference(const Rgb8& image,
                               const backend::Ops& op) const;

    /**
     * An edit (i#1547), as __call__ with reference images and
     * snapback=False: the chat turn without the assistant turn; each
     * reference's tokens after the text tokens, with position ids
     * (0, h, w) + 1 per grid, each grid starting max(gh, gw) + 1 after the
     * previous one, all shifted to start at the text's length
     * (_reference_position_ids); then generate_from's loop. With no
     * reference this is generate_from.
     *
     * @throws std::invalid_argument on a bad request, or references over
     *     kMaxReferenceTokens tokens.
     */
    std::vector<float> edit_from(std::span<const float> noise,
                                 const Request& req,
                                 std::span<const Reference> refs,
                                 const backend::Ops& op,
                                 const std::function<bool()>& alive,
                                 Timing* timing = nullptr) const;

    /** edit_from on encode_reference(refs) with generate's seeded noise,
     *  as RGB bytes at req's size; empty when cancelled. */
    std::vector<std::uint8_t> edit(const Request& req,
                                   std::span<const Rgb8> refs,
                                   const backend::Ops& op,
                                   const std::function<bool()>& alive,
                                   Timing* timing = nullptr) const;

    /** @returns Whether the VAE GGUF holds the encoder (edits). */
    bool may_edit() const { return vae_->has_encoder(); }

    /** @returns The latent channels per token (128). */
    std::uint32_t channels() const { return dit_->channels(); }
    /** @returns The GGUFs load_dir used, by name. */
    const std::vector<std::string>& file_paths() const { return paths_; }

  private:
    Ideogram46Pipeline() = default;

    /** generate's seeded start noise, token-major. */
    std::vector<float> seeded_noise(const Request& req) const;

    std::vector<std::unique_ptr<gguf::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::unique_ptr<Ideogram46TextEncoder> enc_;
    std::unique_ptr<Ideogram46Dit> dit_;
    Ideogram46Sampler sampler_;
    std::unique_ptr<SdVaeDecoder> vae_;
};

}  // namespace locus::image
