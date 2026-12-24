#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * FLUX.2's denoiser (i#1501): diffusers' Flux2Transformer2DModel. One
 * call predicts the flow velocity of one packed latent at one noise
 * level, given one prompt's text rows.
 *
 * - Image tokens are the latent's 2x2 patches (128 values: 32 channels
 *   x 2 x 2) through x_embedder; the text rows (three stacked hidden
 *   layers of the text encoder) through context_embedder. No biases
 *   anywhere.
 * - One conditioning vector: the sinusoidal features of the noise level
 *   times 1000 through an MLP (plus the guidance scale's, for a model
 *   with a guidance embedding). Three model-level linears on its silu
 *   give every block's modulation: the double blocks' image and text
 *   streams (two sets of shift, scale, gate each) and the single
 *   blocks' (one set), shared by all blocks.
 * - Positions are 4-axis RoPE from 4 ids per token, the pairs
 *   interleaved, each axis rotating its own slice of every head.
 * - Double blocks: per stream a modulated LayerNorm, q / k / v with a
 *   per-head RMS norm on q and k, one joint attention over text then
 *   image tokens, a gated residual, then a modulated, gated SwiGLU FFN.
 * - Single blocks, on the joined sequence: one modulated LayerNorm, one
 *   projection to q / k / v and the MLP's two halves, attention beside
 *   the SwiGLU MLP, one projection of both, gated.
 * - A final modulated LayerNorm (scale first, then shift) and a Linear
 *   on the image tokens give 128 values per token.
 *
 * Weights come from a "flux2" GGUF (scripts/image/convert-flux2.py);
 * matrices stay in its mapping, so the GgufFile must outlive the model.
 */
class Flux2Dit {
  public:
    /** Intermediate states for tests: the image and text rows after the
     *  first double block, and the joined rows after the first single
     *  block, token-major. */
    struct Trace {
        std::vector<float> double0_img, double0_txt, single0;
    };

    /**
     * @param g A GGUF whose general.architecture is "flux2".
     * @throws gguf::Error on a missing or wrong key or tensor.
     */
    static Flux2Dit load(const gguf::GgufFile& g);

    /** @returns The packed channels per image token (128). */
    std::uint32_t channels() const { return in_ch_; }
    /** @returns The text width context_embedder takes (7680 for klein
     *  4B). */
    std::uint32_t text_width() const { return joint_; }
    /** @returns The model width (3072 for klein 4B). */
    std::uint32_t width() const { return width_; }
    /** @returns Whether the model takes a guidance scale. */
    bool guidance_embeds() const { return guidance_; }
    /** @returns The double block count. */
    std::uint32_t double_blocks() const {
        return static_cast<std::uint32_t>(doubles_.size());
    }
    /** @returns The single block count. */
    std::uint32_t single_blocks() const {
        return static_cast<std::uint32_t>(singles_.size());
    }

    /**
     * One denoiser call for one batch row (CPU).
     *
     * @param x n_img x channels() floats, token-major.
     * @param img_ids n_img x 4 position ids, token-major.
     * @param text n_txt x text_width() floats.
     * @param txt_ids n_txt x 4 position ids.
     * @param sigma The noise level in [0, 1] (the pipeline's t / 1000).
     * @param guidance The guidance scale; ignored without a guidance
     *     embedding.
     * @param trace When not null, receives the intermediate states.
     * @returns n_img x channels() floats: the velocity.
     * @throws std::invalid_argument on wrong sizes.
     */
    std::vector<float> forward(std::span<const float> x,
                               std::span<const float> img_ids,
                               std::uint32_t n_img,
                               std::span<const float> text,
                               std::span<const float> txt_ids,
                               std::uint32_t n_txt, float sigma,
                               float guidance, const backend::Ops& op,
                               Trace* trace = nullptr) const;

    /**
     * The RoPE angles' cosines and sines per token, as diffusers'
     * Flux2PosEmbed: per axis i of width d_i, frequency j is
     * theta^(-2 j / d_i) in double on the float32 position, cos and sin
     * cast to float32, each repeated for its pair.
     *
     * @param ids n x 4 position ids.
     * @param cos_out, sin_out n x head_dim floats.
     */
    void rope(std::span<const float> ids, std::uint32_t n,
              std::vector<float>& cos_out,
              std::vector<float>& sin_out) const;

  private:
    /** forward() with every block on the GPU sequence Seq
     *  (backend::VulkanSeq, metal::Seq or CudaSeq; flux2_dit_vulkan.cpp,
     *  i#1517, i#1612): mods holds the image, text and single-block modulations
     *  and norm_out's (6 w, 6 w, 3 w, 2 w floats), cosv / sinv the RoPE
     *  tables of the joined sequence. */
    template <class Seq>
    std::vector<float> forward_gpu(std::span<const float> x,
                                   std::uint32_t n_img,
                                   std::span<const float> text,
                                   std::uint32_t n_txt,
                                   const std::vector<float>& mods,
                                   const std::vector<float>& cosv,
                                   const std::vector<float>& sinv,
                                   Trace* trace) const;

    struct Stream {
        backend::Mat q, k, v, out, ff_in, ff_out;
        std::vector<float> q_norm, k_norm;
    };
    struct DoubleBlock {
        Stream img, txt;
    };
    struct SingleBlock {
        backend::Mat qkv_mlp, out;
        std::vector<float> q_norm, k_norm;
    };

    std::uint32_t in_ch_ = 0, out_ch_ = 0, joint_ = 0, width_ = 0,
                  heads_ = 0, head_dim_ = 0, ffn_ = 0, t_ch_ = 0;
    float eps_ = 0.0f, theta_ = 0.0f;
    bool guidance_ = false;
    std::vector<std::uint32_t> axes_;
    backend::Mat t1_, t2_, g1_, g2_;    // timestep / guidance MLPs
    backend::Mat mod_img_, mod_txt_, mod_single_, norm_out_;
    backend::Mat x_in_, ctx_in_, proj_out_;
    std::vector<DoubleBlock> doubles_;
    std::vector<SingleBlock> singles_;
};

}  // namespace locus::image
