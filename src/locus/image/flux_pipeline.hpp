#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/clip_text.hpp"
#include "locus/image/flux_dit.hpp"
#include "locus/image/flux_sampler.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/sd_vae.hpp"
#include "locus/image/t5_encoder.hpp"
#include "locus/image/t5_text_encoder.hpp"
#include "locus/tok/clip_tokenizer.hpp"
#include "locus/tok/ugm_tokenizer.hpp"

namespace locus::image {

/**
 * FLUX.1 text to image (i#372), as diffusers' FluxPipeline runs it:
 * CLIP-L's pooled prompt, T5-XXL's states of the prompt padded to
 * max_sequence_length (no attention mask: the pipeline runs T5 on the
 * padded ids), the flow-matching Euler loop with the guidance scale
 * embedded (dev, Kontext; schnell has no guidance embedding), and the
 * VAE decoder.
 *
 * Differences from the reference, by design: the start latent comes
 * from locus's seeded normal sampler (PixArtPipeline::normal_latent),
 * not torch's, so a seed gives a different (but repeatable) image.
 */
class FluxPipeline {
  public:
    /** One image request. */
    struct Request {
        std::string prompt;
        std::uint32_t width = 1024, height = 1024;  ///< multiples of 16
        std::uint32_t steps = 0;   ///< 0: the model's default
        float guidance = 3.5f;     ///< ignored without a guidance embedding
        std::uint32_t max_sequence_length = 512;  ///< T5 tokens
        std::uint64_t seed = 0;
        /**
         * Kontext: the image to edit or keep consistent with. It is
         * resized (auto_resize: to the nearest of Kontext's 17 training
         * resolutions by aspect; else its own size floored to 16) with
         * Pillow's Lanczos. FluxKontextPipeline also fits the output
         * size to 1024^2 pixels: callers do that with kontext_size.
         */
        std::optional<Rgb8> reference;
        bool auto_resize = true;
        /**
         * LoRAs for this request (i#372), or null. They are attached to
         * the DiT for the call and detached after it; the set and its
         * GGUFs must outlive the call. With LoRAs the DiT runs per op,
         * not the whole-step GPU forward.
         */
        const LoraSet* lora = nullptr;
    };

    /**
     * Checks that a LoRA set fits this model's DiT, without keeping it
     * attached: for a server to refuse a bad --lora-dir at startup. It
     * attaches the set and detaches it, so it must not run while
     * generate does (that would detach the request's LoRAs).
     *
     * @throws std::invalid_argument when a LoRA layer is not a linear
     *     layer of the DiT, or its matrices do not fit the weight.
     */
    void check_lora(const LoraSet& set) {
        dit_->set_lora(&set);
        dit_->set_lora(nullptr);
    }

    /**
     * FluxKontextPipeline's output size for a requested one: the same
     * aspect at max_area pixels (its default 1024^2), each side floored
     * to a multiple of 16.
     */
    static std::pair<std::uint32_t, std::uint32_t> kontext_size(
        std::uint32_t width, std::uint32_t height, std::uint32_t max_area);

    /**
     * The reference image's size before encoding: its sides floored to
     * multiples of 16, then with auto_resize the Kontext training
     * resolution nearest to that aspect (ties to the smaller width).
     *
     * @throws std::invalid_argument for a side under 16.
     */
    static std::pair<std::uint32_t, std::uint32_t> reference_size(
        std::uint32_t width, std::uint32_t height, bool auto_resize);

    /** Where the time went, in milliseconds. */
    struct Timing {
        double encode = 0, denoise = 0, decode = 0;
    };

    /**
     * Loads every *.gguf in `dir` and picks each part by its
     * general.architecture: "t5encoder" (with the T5 tokenizer),
     * "clip_text" (with the CLIP tokenizer), "flux" and
     * "autoencoder_kl".
     *
     * @param t5 A T5 to use instead of the folder's (a
     *     pipeline::RemoteT5Encoder, i#1626), or null; CLIP stays
     *     local. With one, a t5encoder GGUF in dir is unmapped after
     *     its header is read: its weights are never read, and it is
     *     not in file_paths().
     * @throws gguf::Error when a part is missing, twice, or the parts
     *     do not fit together (T5 and CLIP widths, latent channels).
     */
    static std::unique_ptr<FluxPipeline> load_dir(
        const std::string& dir, std::unique_ptr<T5TextEncoder> t5 = nullptr);

    /**
     * Checks a request's size and fields; generate runs it before it
     * draws the noise, so a bad size allocates nothing.
     *
     * @throws std::invalid_argument naming the bad field.
     */
    static void validate(const Request& req);

    /** @returns The default step count: 4 without a guidance embedding
     *  (schnell), else 28. */
    std::uint32_t default_steps() const {
        return dit_->guidance_embeds() ? 28 : 4;
    }
    /** @returns Whether the model takes a guidance scale. */
    bool guidance_embeds() const { return dit_->guidance_embeds(); }
    /** @returns Whether the checkpoint edits (FluxDit::may_edit): only
     *  then does the server list image-edit and serve edits. */
    bool may_edit() const { return dit_->may_edit(); }

    /**
     * Text to an RGB image.
     *
     * @param req The request: sides 16 to 1024, multiples of 16; steps
     *     0 to 1000; max_sequence_length 1 to 512.
     * @param op The backend ops (a CPU backend).
     * @param alive Polled before each transformer call; false cancels.
     * @param timing Filled when not null.
     * @param enc_op The ops for CLIP, T5 and the VAE when not null (else
     *     op): the DiT on Metal and these on Vulkan or the CPU, since
     *     Metal runs T5's BF16 batches on the scalar CPU (i#1057).
     * @returns width * height * 3 bytes, row-major RGB, or empty when
     *     cancelled.
     * @throws std::invalid_argument on a bad request.
     */
    std::vector<std::uint8_t> generate(const Request& req,
                                       const backend::Ops& op,
                                       const std::function<bool()>& alive,
                                       Timing* timing = nullptr,
                                       const backend::Ops* enc_op = nullptr)
        const;

    /**
     * The loop and the decode from a given start latent (for tests: the
     * reference's latent).
     *
     * @param latent [16][height / 8][width / 8].
     * @returns [3][height][width] in about [-1, 1], or empty when
     *     cancelled.
     */
    std::vector<float> generate_from(
        std::span<const float> latent, const Request& req,
        const backend::Ops& op, const std::function<bool()>& alive,
        Timing* timing = nullptr,
        const backend::Ops* enc_op = nullptr) const;

    /**
     * The pipeline's T5 ids: the prompt with </s>, truncated to
     * max_length (the last kept id </s>) and padded with <pad> to
     * max_length, as T5TokenizerFast with padding="max_length" gives.
     *
     * @throws std::logic_error with a remote T5 (no tokenizer here).
     */
    std::vector<tok::TokenId> t5_ids(const std::string& prompt,
                                     std::uint32_t max_length) const;

    /** @returns The GGUFs load_dir used, by name; others it skipped. */
    const std::vector<std::string>& file_paths() const { return paths_; }

  private:
    std::vector<std::unique_ptr<gguf::GgufFile>> files_;
    std::vector<std::string> paths_;
    /** The tensor bytes of the T5 and DiT GGUFs, for
     *  backend::vulkan_release_weights. */
    std::span<const std::byte> t5_bytes_, dit_bytes_;
    std::unique_ptr<tok::ClipTokenizer> clip_tok_;
    std::unique_ptr<T5TextEncoder> t5_;
    std::unique_ptr<ClipTextEncoder> clip_;
    std::unique_ptr<FluxDit> dit_;
    std::unique_ptr<FluxSampler> sampler_;
    std::unique_ptr<SdVaeDecoder> vae_;
};

}  // namespace locus::image
