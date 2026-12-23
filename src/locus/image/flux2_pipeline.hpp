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
#include "locus/image/flux2_text_encoder.hpp"
#include "locus/image/image_input.hpp"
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
 * FLUX.2 dev (i#1472), as Flux2Pipeline runs it, differs in the text
 * path only (Mistral Small 3.1's language model, dev_prompt_ids, taps
 * 10, 20 and 30, padding on the left) and in its guidance embedding,
 * which takes Request::guidance; the schedule is the same.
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
        /** klein's distilled default; default_steps() gives the
         *  model's. */
        std::uint32_t steps = 4;
        std::uint64_t seed = 0;
        /** dev's guidance scale (the pipeline's default, 4); klein has
         *  no guidance embedding and ignores it. */
        float guidance = 4.0f;
        /** The prompt's padded length (the pipeline's 512; smaller in
         *  tests). */
        std::uint32_t max_sequence_length = flux2_text::kMaxLength;
        /** The text encoder's taps; empty: the model's (klein's 9, 18,
         *  27, dev's 10, 20, 30). Fewer layers in tests. */
        std::vector<std::uint32_t> text_taps;
    };

    /** Where the time went, in milliseconds. */
    struct Timing {
        double encode = 0, denoise = 0, decode = 0;
    };

    /**
     * Loads every *.gguf in dir and picks each part by its
     * general.architecture: "qwen3" (klein's text encoder and its
     * tokenizer) or "llama" (dev's), "flux2" (the DiT) and
     * "autoencoder_kl" with the latent
     * batch-norm statistics (the VAE), as convert-flux2.py writes them.
     *
     * @param encoder A text encoder to use instead of the folder's (a
     *     pipeline::RemoteTextEncoder, i#1621), or null. With one, a
     *     qwen3 or llama GGUF in dir is closed (unmapped) after its
     *     header is read: its weights are never read, and it is not in
     *     file_paths().
     * @throws gguf::Error when a part is missing, twice, or the parts
     *     do not fit together.
     */
    static std::unique_ptr<Flux2Pipeline> load_dir(
        const std::string& dir,
        std::unique_ptr<Flux2TextEncoder> encoder = nullptr);

    /**
     * Builds the pipeline from GGUFs the caller keeps alive (tests).
     *
     * @throws gguf::Error when the parts do not fit together.
     */
    static std::unique_ptr<Flux2Pipeline> from_parts(
        const gguf::GgufFile& text, const gguf::GgufFile& dit,
        const gguf::GgufFile& vae);

    /** As from_parts, with a given text encoder (a remote one, i#1621).
     *  @throws gguf::Error when the parts do not fit together. */
    static std::unique_ptr<Flux2Pipeline> from_parts(
        std::unique_ptr<Flux2TextEncoder> encoder,
        const gguf::GgufFile& dit, const gguf::GgufFile& vae);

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

    /** A reference image as the pipeline hands it to the VAE. */
    struct Reference {
        std::vector<float> chw;  ///< [3][h][w] in [-1, 1]
        std::uint32_t w = 0, h = 0;  ///< multiples of 16
    };

    /**
     * __call__'s preprocessing of one `image` (i#1516): each side 64 or
     * more and an aspect ratio up to 8 (Flux2ImageProcessor's
     * check_image_input); over 1024 x 1024 pixels, a LANCZOS resize to
     * int(side x sqrt(2^20 / area)) a side; each side floored to a
     * multiple of 16 by a center crop (no resample); then x / 255 x 2 - 1
     * in float32.
     *
     * @throws std::invalid_argument on a size the reference refuses.
     */
    static Reference prepare_reference(const Rgb8& img);

    /** @returns Whether the VAE GGUF holds the encoder (edits). */
    bool may_edit() const { return vae_->has_encoder(); }

    /**
     * An edit (i#1516), as __call__ with `image`: each reference's VAE
     * latents (encode_packed) follow the noise tokens in every DiT call,
     * with position ids (10 + 10 k, row, column, 0) for reference k; the
     * velocity of the noise tokens alone steps them. The schedule's mu
     * counts the noise tokens only, as the reference's does. With no
     * reference this is generate_from.
     *
     * @param refs prepare_reference's results.
     * @throws std::invalid_argument on a bad request, or references
     *     without may_edit().
     */
    std::vector<float> edit_from(std::span<const float> noise,
                                 const Request& req,
                                 std::span<const Reference> refs,
                                 const backend::Ops& op,
                                 const std::function<bool()>& alive,
                                 Timing* timing = nullptr) const;

    /** edit_from with generate's seeded noise, as RGB bytes; empty when
     *  cancelled. */
    std::vector<std::uint8_t> edit(const Request& req,
                                   std::span<const Reference> refs,
                                   const backend::Ops& op,
                                   const std::function<bool()>& alive,
                                   Timing* timing = nullptr) const;

    /** @returns The packed latent channels per token (128). */
    std::uint32_t channels() const { return dit_->channels(); }
    /** @returns Whether this is FLUX.2 dev (a llama text encoder). */
    bool is_dev() const { return dev_; }
    /** @returns The pipeline's default step count: dev's 50, klein's
     *  4. */
    std::uint32_t default_steps() const { return dev_ ? 50 : 4; }
    /** @returns The GGUFs load_dir used, by name. */
    const std::vector<std::string>& file_paths() const { return paths_; }

  private:
    Flux2Pipeline() = default;

    /** generate's seeded start noise, packed. */
    std::vector<float> seeded_noise(const Request& req) const;

    std::vector<std::unique_ptr<gguf::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::unique_ptr<Flux2TextEncoder> enc_;
    std::unique_ptr<Flux2Dit> dit_;
    std::unique_ptr<SdVaeDecoder> vae_;
    bool dev_ = false;
};

}  // namespace locus::image
