#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * HiDream-O1-Image's denoiser (i#1469, i#1484): a Qwen3-VL language
 * model (the `qwen3vl` arch) that reads the prompt, one timestep token
 * and the noisy image's 32 x 32 x 3 pixel patches in one sequence, and
 * predicts the clean image (x0) for every patch. The image path's
 * weights (hidream.* in the same GGUF, convert-hidream-o1.py) map the
 * timestep and the patches to input embeddings, and the final hidden
 * states back to patches.
 *
 * The prompt's text, up to the timestep token, attends causally and does
 * not see the image, so its K and V are the same at every step: prefill()
 * stores them once, and each predict() runs only the timestep token and
 * the patches (which attend to every token, both ways) against them,
 * then drops their rows. Reference: Qwen3VLModel._forward_generation in
 * HiDream-ai/HiDream-O1-Image's models/qwen3_vl_transformers.py at
 * 2c2d29ff.
 */
class HiDreamO1 {
  public:
    /**
     * Loads the hidream.* tensors and keys. The weights are views into
     * g's mapping, so g must outlive the HiDreamO1.
     *
     * @param m The language model, loaded from g.
     * @throws gguf::Error when a tensor or key is missing or misshapen.
     */
    static HiDreamO1 load(const gguf::GgufFile& g,
                          const model::TransformerModel& m);

    /** @returns The patch side in pixels (32). */
    std::uint32_t patch() const { return patch_; }
    /** @returns Floats per patch: patch^2 x channels (3072), channel
     * major (c, py, px), as the reference's (C p1 p2). */
    std::uint32_t patch_dim() const { return patch_ * patch_ * channels_; }
    /** @returns The timestep token, the prompt's last. */
    tok::TokenId timestep_token() const { return tms_; }

    /**
     * The prompt ids for `text` (i#1489), as build_t2i_text_sample makes
     * them: the processor's chat template on one user message with the
     * generation prompt, "<|im_start|>user\n" text "<|im_end|>\n"
     * "<|im_start|>assistant\n", then "<|boi_token|><|tms_token|>". The
     * text is encoded literally: a control token's text inside it stays
     * text (the reference would read it as the token).
     *
     * @param tok The model's tokenizer (from the same GGUF).
     * @param text The image description; " " for the unconditional
     *     prompt, as the reference.
     * @throws std::runtime_error when the ids do not end with the
     *     timestep token (a tokenizer without the HiDream tokens).
     */
    std::vector<tok::TokenId> prompt_ids(const tok::Tokenizer& tok,
                                         std::string_view text) const;

    /**
     * Stores the prompt's K and V up to (not including) its last token,
     * the timestep token, in seq, which must be empty. The positions
     * are the tokens' indices (text: t = h = w).
     *
     * @param prompt The chat-templated prompt, then <|boi_token|>, then
     *     timestep_token() (the reference's build_t2i_text_sample).
     * @throws std::invalid_argument when the prompt does not end with
     *     the timestep token or seq is not empty.
     */
    void prefill(const model::TransformerModel& m,
                 std::span<const tok::TokenId> prompt,
                 kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                 model::TransformerModel::Workspace& ws) const;

    /**
     * One model evaluation: the x0 prediction for every patch of z at
     * time t, with seq holding prefill()'s rows (left as it was). The
     * timestep token sits at position prompt_len - 1; patch (r, c) at
     * (4096, 4096 + r, 4096 + c).
     *
     * @param prompt_len The prompt's length, timestep token included.
     * @param z gh * gw patches, row-major, patch_dim() floats each.
     * @param t The reference's t_pixeldit: 1 - sigma (0 noise, 1 clean).
     * @param x0 Out, the same layout as z.
     * @throws std::invalid_argument on misuse.
     */
    void predict(const model::TransformerModel& m, kv::PagedKvCache& cache,
                 kv::PagedKvCache::Seq& seq,
                 model::TransformerModel::Workspace& ws,
                 std::uint32_t prompt_len, std::uint32_t gh,
                 std::uint32_t gw, std::span<const float> z, float t,
                 std::span<float> x0) const;

    /**
     * The timestep token's embedding: t_embed2(SiLU(t_embed1(s))), s the
     * sinusoid of timestep_scale * t, freq_dim wide (cos then sin, max
     * period 10000).
     */
    void timestep_embed(const backend::Ops& op, float t,
                        std::span<float> out) const;

    /** Fixed position base of the image patches (4096). */
    static constexpr std::uint32_t kImageBase = 4096;

  private:
    struct Linear {
        backend::Mat w;
        std::vector<float> b;  // empty: no bias
    };
    Linear x1_, x2_, t1_, t2_, final_;
    std::uint32_t patch_ = 0, channels_ = 0, freq_dim_ = 0, n_embd_ = 0;
    float t_scale_ = 0.0f;
    tok::TokenId tms_ = 0;
};

}  // namespace locus::image
