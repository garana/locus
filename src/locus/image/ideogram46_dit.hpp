#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * Ideogram 4.6 dev's transformer (i#1544): the reference's
 * Ideogram4_6Transformer (ideogram-oss/ideogram4.6,
 * modeling_ideogram4_6.py) from an "ideogram46" GGUF
 * (convert-ideogram46.py --dit-out).
 *
 * One packed sequence of three token kinds, each projected to the
 * width and summed into one stream: the text encoder's features (an
 * RMS norm, then a linear), reference-image latents and the noise
 * latents (a linear each); every token also adds the two indicator
 * embeddings, row 1 when it is an image (or reference) token, else
 * row 0. Then single-stream blocks: a scale-only AdaLN with tanh gates
 * and an RMS norm before and after both the attention and the SwiGLU
 * MLP; per-head RMS norms on q and k, then interleaved M-RoPE in the
 * rotate-half form over (t, h, w) positions. Attention covers the
 * whole sequence (one sample, one segment). The final layer is a
 * LayerNorm without affine times 1 + a linear of silu(c), then a
 * linear to the latent channels.
 *
 * The conditioning c = silu(adaln_proj(t_embedding(t))): t's
 * sinusoidal embedding of 1e4 t (sin, then cos), through a two-layer
 * MLP.
 */
class Ideogram46Dit {
  public:
    /** The rows after a block, for the goldens. */
    struct Trace {
        std::vector<float> block0;  ///< all tokens, [L][width], text first
    };

    /**
     * @param g An "ideogram46" GGUF.
     * @throws gguf::Error on a missing or badly shaped tensor or key.
     */
    static Ideogram46Dit load(const gguf::GgufFile& g);

    /**
     * One denoiser call for one sample (CPU), the sequence laid out as
     * the reference pipeline's _build_inputs lays it out: the n_txt
     * text tokens, the n_ref reference tokens, then the n_img noise
     * tokens.
     *
     * @param text n_txt x context_width() features (the text
     *     encoder's taps).
     * @param ref n_ref x ref_channels() reference latents.
     * @param x n_img x channels() noise latents.
     * @param pos (n_txt + n_ref + n_img) x 3 positions (t, h, w),
     *     token-major.
     * @param t The flow time in [0, 1] the reference passes.
     * @param trace When not null, receives the rows after block 0.
     * @returns n_img x channels() floats: the velocity of the noise
     *     tokens.
     * @throws std::invalid_argument on wrong sizes.
     */
    std::vector<float> forward(std::span<const float> text,
                               std::uint32_t n_txt,
                               std::span<const float> ref,
                               std::uint32_t n_ref,
                               std::span<const float> x, std::uint32_t n_img,
                               std::span<const std::int32_t> pos, float t,
                               const backend::Ops& op,
                               Trace* trace = nullptr) const;

    /**
     * The RoPE tables of Ideogram4_6MRoPE: frequency j of hd / 2 is
     * theta^(-2 j / hd) (float32); slots j = 1, 4, 7, ... below
     * 3 sec[1] take the h position, j = 2, 5, 8, ... below 3 sec[2]
     * the w position, the rest the t position; angle = position x
     * frequency in float32, repeated for both halves of the head.
     *
     * @param pos n x 3 positions.
     * @param cos_out, sin_out n x head_dim floats.
     */
    void rope(std::span<const std::int32_t> pos, std::uint32_t n,
              std::vector<float>& cos_out, std::vector<float>& sin_out) const;

    /** @returns The latent channels of a noise token (128). */
    std::uint32_t channels() const { return in_ch_; }
    /** @returns The channels of a reference token (512). */
    std::uint32_t ref_channels() const { return ref_ch_; }
    /** @returns The width of a text token's features (53248). */
    std::uint32_t context_width() const { return ctx_; }
    /** @returns The hidden width (4608). */
    std::uint32_t width() const { return width_; }
    /** @returns The block count. */
    std::uint32_t blocks() const {
        return static_cast<std::uint32_t>(blocks_.size());
    }

  private:
    /** forward() with every block on the GPU sequence Seq
     *  (backend::VulkanSeq, metal::Seq or CudaSeq;
     *  ideogram46_dit_vulkan.cpp, i#1556): c is the conditioning
     *  silu(adaln_proj(.)), cosv / sinv the RoPE tables of the
     *  sequence; op runs the host's per-step modulation linears. */
    template <class Seq>
    std::vector<float> forward_gpu(std::span<const float> text,
                                   std::uint32_t n_txt,
                                   std::span<const float> ref,
                                   std::uint32_t n_ref,
                                   std::span<const float> x,
                                   std::uint32_t n_img,
                                   std::span<const float> c,
                                   const std::vector<float>& cosv,
                                   const std::vector<float>& sinv,
                                   const backend::Ops& op,
                                   Trace* trace) const;

    struct Linear {
        backend::Mat w;
        std::vector<float> b;  ///< empty: no bias
    };
    struct Block {
        backend::Mat q, k, v, o, w1, w2, w3;
        std::vector<float> norm_q, norm_k;
        std::vector<float> attn_norm1, attn_norm2, ffn_norm1, ffn_norm2;
        Linear mod;  ///< adaln_modulation: 4 width, from adaln
    };

    std::uint32_t in_ch_ = 0, ref_ch_ = 0, ctx_ = 0, width_ = 0,
                  heads_ = 0, head_dim_ = 0, ffn_ = 0, adaln_ = 0;
    float eps_ = 0.0f, attn_eps_ = 0.0f, ctx_eps_ = 0.0f, final_eps_ = 0.0f;
    float theta_ = 0.0f;
    std::uint32_t sec_[3] = {0, 0, 0};
    Linear input_, ref_in_, ctx_in_, t_in_, t_out_, adaln_proj_, final_mod_,
        final_out_;
    std::vector<float> ctx_norm_;
    std::vector<float> img_ind_, ref_ind_;  ///< [2][width] each
    std::vector<Block> blocks_;
};

}  // namespace locus::image
