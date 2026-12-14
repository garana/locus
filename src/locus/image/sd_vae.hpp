#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * The decoder half of diffusers' AutoencoderKL, the Stable Diffusion
 * VAE that PixArt-alpha uses (i#146; docs/models/pixart-alpha.md
 * section 6). It turns a [4][h][w] latent into a [3][8h][8w] image in
 * [-1, 1] (for the four-level SD VAE).
 *
 * The latent is first divided by the scaling factor (0.18215) and, for
 * FLUX's 16-channel VAE, shifted by the shift factor (0.1159), as the
 * pipelines do; then a 1x1 post-quant conv (not in FLUX's VAE), a 3x3
 * conv_in, a mid
 * block (resnet, single-head attention, resnet), up blocks of
 * layers_per_block + 1 resnets each followed (but the last) by a
 * nearest 2x upsample and a 3x3 conv, and GroupNorm, SiLU, a 3x3
 * conv_out. Resnets are GroupNorm, SiLU, conv, twice, plus the input
 * (through a 1x1 conv when the width changes).
 *
 * Weights come from an "autoencoder_kl" GGUF
 * (scripts/image/convert-sd-vae.py, checkpoint names). Tensors stay in the
 * GGUF mapping, so the GgufFile must outlive the decoder.
 */
class SdVaeDecoder {
  public:
    /**
     * The largest latent decode and encode accept: kMaxLatent^2
     * positions (the mid attention runs over all of them: a 1024^2
     * pixel image), and kMaxLatentSide on either side (2048 px).
     */
    static constexpr std::uint32_t kMaxLatent = 128;
    static constexpr std::uint32_t kMaxLatentSide = 256;

    /** @returns Whether an h x w latent is within those limits. */
    static bool latent_fits(std::uint32_t h, std::uint32_t w) {
        return h != 0 && w != 0 && h <= kMaxLatentSide &&
               w <= kMaxLatentSide &&
               std::uint64_t{h} * w <= std::uint64_t{kMaxLatent} * kMaxLatent;
    }

    /**
     * @param g A GGUF whose general.architecture is "autoencoder_kl".
     * @throws gguf::Error on a missing or wrong key or tensor.
     */
    static SdVaeDecoder load(const gguf::GgufFile& g);

    /** @returns The latent channels (4; 16 for FLUX). */
    std::uint32_t latent_channels() const { return latent_; }
    /** @returns The image side over the latent side (8). */
    std::uint32_t upscale() const { return 1u << (chans_.size() - 1); }

    /**
     * @param latent [latent_channels][h][w], as the sampler leaves it
     *     (not yet divided by the scaling factor).
     * @param op The backend ops for the attention's matrices.
     * @returns [3][h * upscale][w * upscale], about [-1, 1], unclamped.
     * @throws std::invalid_argument on a wrong size or a latent past
     *     latent_fits.
     */
    std::vector<float> decode(std::span<const float> latent, std::uint32_t h,
                              std::uint32_t w, const backend::Ops& op) const;

    /** @returns Whether the GGUF holds the encoder half too. */
    bool has_encoder() const { return has_encoder_; }

    /** @returns Whether the GGUF holds FLUX.2's latent batch-norm
     *  statistics (bn.running_mean / running_var, i#1499). */
    bool has_latent_bn() const { return !bn_mean_.empty(); }

    /** The order of a packed token's 4 latent_channels() values. */
    enum class PatchOrder {
        /** c * 4 + dy * 2 + dx: diffusers' _patchify_latents (FLUX.2). */
        kChannelMajor,
        /** (dy * 2 + dx) * latent_channels() + c: Ideogram 4.6's
         *  _decode view (i#1546). */
        kPatchMajor,
    };

    /**
     * FLUX.2's decode (Flux2KleinPipeline's last steps, i#1499): the
     * denoiser's tokens, one per 2 x 2 latent patch, row-major over a
     * hp x wp grid with 4 latent_channels() values each (in `order`),
     * denormalized with the batch-norm statistics by token value index
     * (x sqrt(var + eps) + mean), unpatchified to
     * [latent_channels][2 hp][2 wp], then decode().
     *
     * @throws std::invalid_argument without the statistics, or on a
     *     wrong size.
     */
    std::vector<float> decode_packed(
        std::span<const float> tokens, std::uint32_t hp, std::uint32_t wp,
        const backend::Ops& op,
        PatchOrder order = PatchOrder::kChannelMajor) const;

    /**
     * FLUX.2's encode (Flux2KleinPipeline._encode_vae_image, then
     * _pack_latents; i#1499): encode()'s mode, patchified 2 x 2, then
     * (x - mean) / sqrt(var + eps) with the batch-norm statistics, as
     * tokens in decode_packed()'s layout.
     *
     * @param image [in_channels][h][w] in [-1, 1]; h and w multiples of
     *     2 upscale().
     * @returns (h / 2 upscale()) x (w / 2 upscale()) tokens of 4
     *     latent_channels() values.
     * @throws std::invalid_argument without the statistics or an
     *     encoder, or on a bad size.
     */
    std::vector<float> encode_packed(std::span<const float> image,
                                     std::uint32_t h, std::uint32_t w,
                                     const backend::Ops& op) const;

    /**
     * Ideogram 4.6's reference encode (i#1547): encode()'s mode, each
     * value (c, y, x) normalized by the batch-norm statistics of its
     * 2 x 2 patch slot (y % 2, x % 2) as `order` indexes them:
     * (z - mean) / sqrt(var + eps). The caller packs the grid.
     *
     * @param image [in_channels][h][w] in [-1, 1]; h and w multiples of
     *     2 upscale().
     * @returns [latent_channels][h / upscale()][w / upscale()].
     * @throws std::invalid_argument without the statistics or an
     *     encoder, or on a bad size.
     */
    std::vector<float> encode_normalized(std::span<const float> image,
                                         std::uint32_t h, std::uint32_t w,
                                         const backend::Ops& op,
                                         PatchOrder order) const;

    /**
     * The encoder half (diffusers' Encoder): conv_in, down blocks of
     * layers_per_block resnets, each but the last followed by a 3x3
     * stride-2 conv after one zero row and column at the bottom and
     * right, the mid block, GroupNorm, SiLU and conv_out to the
     * latent's mean and log-variance (then quant_conv, when the VAE has
     * one). Returns the mode (the mean) as the pipelines' denoisers take
     * it: (mean - shift) * scale.
     *
     * @param image [in_channels][h][w] in [-1, 1]; h and w multiples of
     *     upscale(), whose latent passes latent_fits.
     * @param op The backend ops for the attention's matrices.
     * @returns [latent_channels][h / upscale()][w / upscale()].
     * @throws std::invalid_argument without an encoder or on a bad size.
     */
    std::vector<float> encode(std::span<const float> image, std::uint32_t h,
                              std::uint32_t w, const backend::Ops& op) const;

    /**
     * The pipeline's postprocess: round(clamp(y / 2 + 0.5, 0, 1) * 255),
     * half to even, from [3][h][w] to row-major RGB bytes.
     */
    static std::vector<std::uint8_t> to_rgb8(std::span<const float> image,
                                             std::uint32_t h,
                                             std::uint32_t w);

  private:
    /** @returns tensor `name`, which must be F32 with n values. */
    std::span<const float> t(const std::string& name, std::size_t n) const;

    const gguf::GgufFile* g_ = nullptr;
    std::uint32_t latent_ = 0, out_ch_ = 0, layers_ = 0, groups_ = 0;
    float eps_ = 0.0f, scaling_ = 0.0f, shift_ = 0.0f;
    /** FLUX.2: the batch norm over the 2 x 2 patchified latents. */
    std::span<const float> bn_mean_, bn_var_;
    float bn_eps_ = 0.0f;
    bool post_quant_ = true;
    bool has_encoder_ = false, quant_ = true;
    std::uint32_t in_ch_ = 3;

    struct Run;  ///< the conv / norm / resnet / attention steps
    std::vector<std::uint32_t> chans_;  ///< block_out_channels
};

}  // namespace locus::image
