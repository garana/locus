#pragma once

#include <atomic>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "locus/backend/pool_claim.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * Qwen-Image's VAE (diffusers AutoencoderKLQwenImage, i#533) on one
 * image: the Wan-style causal 3D VAE with a time axis of size 1.
 *
 * With a single frame every causal Conv3d sees two zero frames before
 * the image, so only its kernel's last time slice touches it, and it
 * is a Conv2d with that slice. The 3D resamplers skip their time conv
 * on the first frame, as the 2D ones do, so the encoder and decoder
 * are 2D networks:
 *
 * - residual blocks: RMS norm (x / |x| * sqrt(C) * gamma, over the
 *   channels of each pixel), SiLU, 3 x 3 conv, twice, plus a 1 x 1
 *   shortcut when the width changes;
 * - a mid block with one single-head attention over the pixels;
 * - downsample: zero pad right and bottom, 3 x 3 stride 2; upsample:
 *   nearest x 2, then a 3 x 3 conv to half the channels.
 *
 * Qwen-Image 2.1's VAE (AutoencoderKLQwenImage21, i#1519; is_residual)
 * has 2D kernels, 4 image channels (RGB and alpha), a wider decoder
 * (decoder_base_dim) and residual up and down blocks: each adds a
 * Shortcut of its input, and its upsampler keeps the width.
 *
 * Weights are the qwen_image_vae GGUF (diffusers names, F32, Conv3d
 * kernels as [out][in][kt * kh * kw]). The kernels are copied out at
 * load, so the GgufFile may close after it.
 */
class QwenVae {
  public:
    /**
     * @throws gguf::Error on a missing key or tensor, or a wrong size.
     */
    static QwenVae load(const gguf::GgufFile& g);

    /** @returns Latent channels (16). */
    std::uint32_t z_dim() const { return z_; }
    /** @returns Pixels per latent side: 2^(downsamples), 8 for the real
     *  model. */
    std::uint32_t scale() const;
    /** @returns Whether the GGUF holds the encoder. */
    bool has_encoder() const { return !enc_.empty(); }
    /** @returns The encoder's image channels: 3, or 4 (RGB and alpha)
     *  for Qwen-Image 2.1's VAE. */
    std::uint32_t in_channels() const { return in_ch_; }
    /** @returns The decoder's image channels (3, or 4). */
    std::uint32_t out_channels() const { return out_ch_; }

    /**
     * The encoder's mean (the posterior's mode, as the edit pipeline
     * takes it), before latents_mean / latents_std.
     *
     * @param chw [in_channels()][h][w] pixels in [-1, 1]; h and w
     *     multiples of scale().
     * @returns [z_dim][h / scale()][w / scale()].
     * @throws std::invalid_argument on a bad size or no encoder.
     */
    std::vector<float> encode(std::span<const float> chw, std::uint32_t h,
                              std::uint32_t w,
                              const backend::Ops& op =
                                  backend::best_backend().ops) const;

    /**
     * The decoder, clamped to [-1, 1] as the reference.
     *
     * @param z [z_dim][h][w] latents, after latents_mean / latents_std
     *     are undone (denormalize()).
     * @returns [out_channels()][h * scale()][w * scale()].
     */
    std::vector<float> decode(std::span<const float> z, std::uint32_t h,
                              std::uint32_t w,
                              const backend::Ops& op =
                                  backend::best_backend().ops) const;

    /** z = (z - latents_mean) / latents_std, per channel, in place. */
    void normalize(std::span<float> z) const;
    /** z = z * latents_std + latents_mean, per channel, in place. */
    void denormalize(std::span<float> z) const;

    /**
     * One conv as 2D: [out][in][k][k] weights and a bias. claim(), the
     * last step of load, registers w and b with the CUDA weight pool
     * (i#1844), so their pages stay on the card across calls; w and b
     * do not change after it. A copy claims its own new vectors; a
     * move takes the claims with the buffers they cover.
     */
    struct Conv {
        std::vector<float> w, b;
        std::uint32_t in = 0, out = 0, k = 0;
        // After w and b: they end before the vectors are freed.
        backend::PoolClaim cw, cb;

        Conv() = default;
        Conv(const Conv& o) : w(o.w), b(o.b), in(o.in), out(o.out), k(o.k) {
            if (o.cw.active() || o.cb.active()) claim();
        }
        Conv(Conv&&) noexcept = default;
        Conv& operator=(const Conv& o) {
            if (this != &o) *this = Conv(o);
            return *this;
        }
        /** Ends this conv's claims before its vectors are replaced. */
        Conv& operator=(Conv&& o) noexcept {
            if (this != &o) {
                cw = backend::PoolClaim();
                cb = backend::PoolClaim();
                w = std::move(o.w);
                b = std::move(o.b);
                in = o.in;
                out = o.out;
                k = o.k;
                cw = std::move(o.cw);
                cb = std::move(o.cb);
            }
            return *this;
        }

        /** Registers w and b with the CUDA weight pool (no-op without
         *  CUDA); call once they hold their final values. */
        void claim() {
            if (!w.empty()) {
                cw = backend::PoolClaim(w.data(), w.size() * sizeof(float));
            }
            if (!b.empty()) {
                cb = backend::PoolClaim(b.data(), b.size() * sizeof(float));
            }
        }
    };
    /** A residual block (shortcut.out == 0 when there is none). */
    struct Res {
        std::vector<float> g1, g2;
        Conv c1, c2, shortcut;
    };
    /** The mid block's attention. */
    struct Attn {
        std::vector<float> g;
        Conv qkv, proj;
    };
    /** A residual up or down block's shortcut (Qwen-Image 2.1, i#1519):
     *  the block's input with each factor_s x factor_s pixel group and
     *  factor_t time slots folded into channels (down: averaged into
     *  out groups, the single frame in the last slot behind zeros) or
     *  unfolded from them (up: each input channel repeated, the last
     *  time slot kept). */
    struct Shortcut {
        std::uint32_t in = 0, out = 0, ft = 1, fs = 1;
    };
    /** One layer of the encoder's or decoder's sequence. */
    struct Layer {
        /** kSave keeps the block's input for the kDupUp / kAvgDown
         *  that ends the block. */
        enum class Kind { kRes, kAttn, kDown, kUp, kSave, kDupUp, kAvgDown }
            kind;
        Res res;
        Attn attn;
        Conv conv;  ///< the resampler's conv
        Shortcut sc;
    };

    QwenVae() = default;
    /** A copy owns new buffers; a moved-from VAE holds none. */
    QwenVae(const QwenVae&) = default;
    QwenVae(QwenVae&&) = default;
    /** Deleted: assigning over a VAE that ran on the GPU would free its
     *  conv buffers without dropping their GPU copies (see ~QwenVae). */
    QwenVae& operator=(const QwenVae&) = delete;
    QwenVae& operator=(QwenVae&&) = delete;
    /** Drops the GPU copies of the conv weights, when a call ran on
     *  backend::vulkan_image_ops(): they are cached by host pointer, and
     *  these are this object's own buffers (the 2D slices of the 3D
     *  kernels), so a later allocation at the same address must not
     *  find them. */
    ~QwenVae();

  private:
    std::vector<float> run(const std::vector<Layer>& layers,
                           std::vector<float> x, std::uint32_t& c,
                           std::uint32_t& h, std::uint32_t& w,
                           const backend::Ops& op) const;
    /** Calls fn on every conv. */
    template <class F>
    void each_conv(F&& fn) const;

    /** An atomic flag that keeps QwenVae's constructors defaulted: a
     *  copy has its own host weights, none of them uploaded, so it starts
     *  false; a move takes the source's uploads and clears its flag. */
    struct Flag {
        std::atomic<bool> v{false};
        Flag() = default;
        Flag(const Flag&) {}
        Flag(Flag&& o) noexcept : v(o.v.exchange(false)) {}
    };
    /** Set by a call on the Vulkan image ops (see ~QwenVae); atomic, as
     *  encode / decode are const and may run on several threads. */
    mutable Flag gpu_used_;

    std::uint32_t z_ = 0, downs_ = 0;
    std::uint32_t in_ch_ = 3, out_ch_ = 3;  ///< image channels
    std::vector<float> mean_, std_;
    // encoder: conv_in, layers (down blocks, then the mid block),
    // norm_out, conv_out, quant_conv
    Conv enc_in_, enc_out_, quant_;
    std::vector<Layer> enc_;
    std::vector<float> enc_norm_;
    // decoder: post_quant_conv, conv_in, layers, norm_out, conv_out
    Conv post_quant_, dec_in_, dec_out_;
    std::vector<Layer> dec_;
    std::vector<float> dec_norm_;
};

}  // namespace locus::image
