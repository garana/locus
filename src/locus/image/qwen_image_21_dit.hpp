#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * Qwen-Image 2.1's transformer (i#1521), diffusers 0.43.0's
 * QwenImage21Transformer2DModel: one stream of text and image tokens
 * through single-stream blocks (LayerNorm with a modulated scale,
 * attention with per-head RMS norms on q and k and 3-axis RoPE, a
 * tanh-gated residual; then the same around a SwiGLU MLP). One shared
 * modulation (scale and gate per sub-block, no shift) feeds every block;
 * no layer has a bias.
 *
 * With causal_condition the prefix (the text, and condition images
 * later) is modulated from t = 0 and attends block-causally (text
 * causal, each image block open inside), so its keys and values do not
 * depend on the step: prefill() runs it once and keeps them, and each
 * step() runs only the target image's tokens against them and
 * themselves, as the reference's KV cache does.
 *
 * Weights come from convert-qwen-image-21.py --dit-out; matrices stay
 * in the GGUF mapping, so the GgufFile must outlive the transformer.
 */
class QwenImage21Dit {
  public:
    /** The prefix's per-layer keys and values (after RoPE), and the next
     *  free RoPE position. */
    struct Prefix {
        std::uint32_t n = 0;       ///< tokens
        std::uint32_t next = 0;    ///< the position after the prefix
        std::vector<std::vector<float>> k, v;  ///< per layer, n x width
    };

    /** @throws gguf::Error on a missing or misshapen tensor or key. */
    static QwenImage21Dit load(const gguf::GgufFile& g);

    /** @returns The latent channels (64). */
    std::uint32_t channels() const { return in_ch_; }
    /** @returns The text states' width (4096). */
    std::uint32_t context_dim() const { return ctx_; }
    /** @returns The blocks. */
    std::uint32_t blocks() const {
        return static_cast<std::uint32_t>(blocks_.size());
    }

    /**
     * The text-only prefix (text to image): txt_in on the text states,
     * then every block at t = 0 with causal attention; text token i at
     * RoPE position (i, i, i).
     *
     * @param text n_text rows of context_dim() floats.
     * @throws std::invalid_argument on a bad size.
     */
    Prefix prefill(std::span<const float> text, std::uint32_t n_text,
                   const backend::Ops& op) const;

    /**
     * One evaluation of the target: img_in on its latent tokens, every
     * block at t with full attention over the prefix and the target,
     * then norm_out and proj_out. Token (r, c) sits at RoPE position
     * (p.next, r - (gh - gh / 2), c - (gw - gw / 2)).
     *
     * @param latents gh * gw rows of channels() floats, row-major.
     * @param t The timestep in [0, 1] (the scheduler's t / 1000).
     * @param out gh * gw rows of channels() floats.
     * @throws std::invalid_argument on a bad size.
     */
    void step(const Prefix& p, std::span<const float> latents,
              std::uint32_t gh, std::uint32_t gw, float t,
              const backend::Ops& op, std::span<float> out) const;

  private:
    struct Linear {
        backend::Mat w;
    };
    struct Block {
        std::span<const float> norm_q, norm_k;
        Linear q, k, v, o, gate, up, down;
    };

    /** The four modulation vectors (scale1, gate1, scale2, gate2), each
     *  width, and the final norm's scale, at timestep t. */
    void modulation(float t, const backend::Ops& op, std::vector<float>& mod,
                    std::vector<float>& out_scale) const;
    /** RoPE cos / sin for n tokens at (frame, h, w) positions, per pair of
     *  a head (head_dim / 2 each). */
    void rope(std::span<const std::int32_t> pos, std::uint32_t n,
              std::vector<float>& c, std::vector<float>& s) const;
    /** One block on n tokens x: the attention reads the given extra keys
     *  and values (kv_n rows, may be 0) before the tokens' own; causal
     *  makes the tokens' own part causal. k_out / v_out, when set, get
     *  the tokens' keys and values. */
    void block(const Block& b, std::span<float> x, std::uint32_t n,
               std::span<const float> mod, std::span<const float> c,
               std::span<const float> s, std::span<const float> kv_k,
               std::span<const float> kv_v, std::uint32_t kv_n, bool causal,
               const backend::Ops& op, std::vector<float>* k_out,
               std::vector<float>* v_out) const;

    std::uint32_t width_ = 0, heads_ = 0, head_dim_ = 0, ffn_ = 0,
                  in_ch_ = 0, out_ch_ = 0, ctx_ = 0, t_ch_ = 0;
    float eps_ = 0.0f, theta_ = 0.0f;
    std::vector<std::uint32_t> axes_;
    std::span<const float> txt_norm_;
    Linear txt_in_, txt_out_, img_in_, t1_, t2_, mod_, norm_out_, proj_out_;
    std::vector<Block> blocks_;
};

}  // namespace locus::image
