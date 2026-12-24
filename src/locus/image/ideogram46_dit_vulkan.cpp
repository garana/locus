// Ideogram 4.6's DiT on a GPU sequence (i#1556): Ideogram46Dit::forward's
// blocks with the activations resident, on Vulkan, Metal or CUDA.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/image/dense.hpp"
#include "locus/image/ideogram46_dit.hpp"

namespace locus::image {

namespace {

/** The sequence's slots. */
enum : std::uint32_t {
    kH,      ///< the stream [n][w]: text, references, then image rows
    kNrm,    ///< a normed copy [n][w]
    kQ,      ///< [n][w]
    kK,      ///< [n][w]
    kV,      ///< [n][w]
    kAtt,    ///< attention output [n][w]
    kO,      ///< a projection's output [n][w]
    kF1,     ///< the MLP's w1 then silu(w1) * w3 [n][ffn]
    kF3,     ///< the MLP's w3 [n][ffn]
    kMods,   ///< the per-step vectors (see forward_gpu)
    kCos,    ///< RoPE tables [n][hd]
    kSin,
    kIn,     ///< the inputs: text features, references, noise
    kTxtN,   ///< the normed text features [n_txt][context]
    kCtxW,   ///< llm_cond_norm's weight, then zeros [2][context]
    kKh,     ///< VulkanSeq's attention scratch
    kVt,
    kScores,
};

}  // namespace

template <class Seq>
std::vector<float> Ideogram46Dit::forward_gpu(
    std::span<const float> text, std::uint32_t n_txt,
    std::span<const float> ref, std::uint32_t n_ref,
    std::span<const float> x, std::uint32_t n_img,
    std::span<const float> c, const std::vector<float>& cosv,
    const std::vector<float>& sinv, const backend::Ops& op,
    Trace* trace) const {
    using Rows = typename Seq::Rows;
    const std::uint32_t w = width_, hd = head_dim_, nh = heads_, ff = ffn_;
    const std::uint32_t n = n_txt + n_ref + n_img;
    const std::size_t nw = std::size_t{n} * w;
    const auto nb = static_cast<std::uint32_t>(blocks_.size());

    // The per-step vectors, each w wide: per block [w1 (1 + scale_msa),
    // tanh(gate_msa), w_ffn1 (1 + scale_mlp), tanh(gate_mlp), attention
    // post-norm weight, MLP post-norm weight]; then zeros (the "no
    // shift" of each norm); then the final layer's scale.
    const std::size_t per = std::size_t{6} * w;
    const auto zero_off = static_cast<std::uint32_t>(nb * per);
    const std::uint32_t final_off = zero_off + w;
    std::vector<float> mods(std::size_t{final_off} + w, 0.0f), mod(4 * w);
    for (std::uint32_t b = 0; b < nb; ++b) {
        const Block& k = blocks_[b];
        dense::linear1(op, k.mod.w, k.mod.b, c, mod);
        float* m = mods.data() + b * per;
        for (std::uint32_t i = 0; i < w; ++i) {
            m[i] = k.attn_norm1[i] * (1.0f + mod[i]);
            m[w + i] = std::tanh(mod[w + i]);
            m[2 * w + i] = k.ffn_norm1[i] * (1.0f + mod[2 * w + i]);
            m[3 * w + i] = std::tanh(mod[3 * w + i]);
            m[4 * w + i] = k.attn_norm2[i];
            m[5 * w + i] = k.ffn_norm2[i];
        }
    }
    {
        std::vector<float> sc_in(adaln_), sc(w);
        for (std::uint32_t i = 0; i < adaln_; ++i) sc_in[i] = dense::silu(c[i]);
        dense::linear1(op, final_mod_.w, final_mod_.b, sc_in, sc);
        std::copy(sc.begin(), sc.end(), mods.begin() + final_off);
    }
    // Each kind's projection bias with its two indicator rows folded in
    // (every token adds embed_image_indicator[is image] and
    // reference_latent_indicator[is reference]).
    const auto bias = [&](const std::vector<float>& b, bool img, bool rf) {
        std::vector<float> out(b);
        for (std::uint32_t i = 0; i < w; ++i) {
            out[i] += img_ind_[(img ? w : 0) + i] + ref_ind_[(rf ? w : 0) + i];
        }
        return out;
    };
    const auto b_txt = bias(ctx_in_.b, false, false);
    const auto b_ref = bias(ref_in_.b, false, true);
    const auto b_img = bias(input_.b, true, false);

    Seq q;
    for (std::uint32_t s : {kH, kNrm, kQ, kK, kV, kAtt, kO}) q.reserve(s, nw);
    q.reserve(kF1, std::size_t{n} * ff);
    q.reserve(kF3, std::size_t{n} * ff);
    q.reserve(kMods, mods.size());
    q.reserve(kCos, cosv.size());
    q.reserve(kSin, sinv.size());
    const std::size_t in_n = text.size() + ref.size() + x.size();
    q.reserve(kIn, in_n);
    q.write(kMods, 0, mods);
    q.write(kCos, 0, cosv);
    q.write(kSin, 0, sinv);
    q.write(kIn, 0, text);
    q.write(kIn, text.size(), ref);
    q.write(kIn, text.size() + ref.size(), x);
    const auto off = [](std::size_t v) {
        return static_cast<std::uint32_t>(v);
    };

    // The stream.
    if (n_txt > 0) {
        std::vector<float> cw(std::size_t{2} * ctx_, 0.0f);
        std::copy(ctx_norm_.begin(), ctx_norm_.end(), cw.begin());
        q.reserve(kCtxW, cw.size());
        q.write(kCtxW, 0, cw);
        q.reserve(kTxtN, text.size());
        q.rms_norm(Rows{kIn, 0, ctx_}, Rows{kTxtN, 0, ctx_}, n_txt, ctx_,
                   kCtxW, ctx_, 0, ctx_eps_);
        q.linear(ctx_in_.w, b_txt, Rows{kTxtN, 0, ctx_}, Rows{kH, 0, w},
                 n_txt);
    }
    if (n_ref > 0) {
        q.linear(ref_in_.w, b_ref, Rows{kIn, off(text.size()), ref_ch_},
                 Rows{kH, n_txt * w, w}, n_ref);
    }
    q.linear(input_.w, b_img, Rows{kIn, off(text.size() + ref.size()), in_ch_},
             Rows{kH, (n_txt + n_ref) * w, w}, n_img);

    const auto lin = [&](const backend::Mat& m, Rows in, Rows out) {
        q.linear(m, {}, in, out, n);
    };
    for (std::uint32_t b = 0; b < nb; ++b) {
        const Block& k = blocks_[b];
        const auto mb = static_cast<std::uint32_t>(b * per);
        q.rms_norm({kH, 0, w}, {kNrm, 0, w}, n, w, kMods, zero_off, mb, eps_);
        lin(k.q, {kNrm, 0, w}, {kQ, 0, w});
        lin(k.k, {kNrm, 0, w}, {kK, 0, w});
        lin(k.v, {kNrm, 0, w}, {kV, 0, w});
        q.head_norm_rope({kQ, 0, w}, n, nh, hd, k.norm_q, kCos, kSin, 0,
                         attn_eps_, true);
        q.head_norm_rope({kK, 0, w}, n, nh, hd, k.norm_k, kCos, kSin, 0,
                         attn_eps_, true);
        q.attention({kQ, 0, w}, {kK, 0, w}, {kV, 0, w}, {kAtt, 0, w}, n, nh,
                    hd, kKh, kVt, kScores);
        lin(k.o, {kAtt, 0, w}, {kO, 0, w});
        q.rms_norm({kO, 0, w}, {kO, 0, w}, n, w, kMods, zero_off, mb + 4 * w,
                   eps_);
        q.gated_add({kH, 0, w}, {kO, 0, w}, n, w, kMods, mb + w);
        q.rms_norm({kH, 0, w}, {kNrm, 0, w}, n, w, kMods, zero_off,
                   mb + 2 * w, eps_);
        lin(k.w1, {kNrm, 0, w}, {kF1, 0, ff});
        lin(k.w3, {kNrm, 0, w}, {kF3, 0, ff});
        q.swiglu({kF1, 0, ff}, {kF3, 0, ff}, n, ff);
        lin(k.w2, {kF1, 0, ff}, {kO, 0, w});
        q.rms_norm({kO, 0, w}, {kO, 0, w}, n, w, kMods, zero_off, mb + 5 * w,
                   eps_);
        q.gated_add({kH, 0, w}, {kO, 0, w}, n, w, kMods, mb + 3 * w);
        q.flush();
        if (trace != nullptr && b == 0) {
            trace->block0.assign(nw, 0.0f);
            q.read(kH, 0, trace->block0);
        }
    }

    // Final layer on the image rows: LayerNorm (no affine) times
    // 1 + scale, then the linear.
    const std::uint32_t i0 = (n_txt + n_ref) * w;
    q.ln_mod({kH, i0, w}, {kNrm, 0, w}, n_img, w, kMods, zero_off, final_off,
             final_eps_);
    q.linear(final_out_.w, final_out_.b, Rows{kNrm, 0, w},
             Rows{kO, 0, in_ch_}, n_img);
    std::vector<float> out(std::size_t{n_img} * in_ch_);
    q.read(kO, 0, out);
    return out;
}

template std::vector<float> Ideogram46Dit::forward_gpu<backend::VulkanSeq>(
    std::span<const float>, std::uint32_t, std::span<const float>,
    std::uint32_t, std::span<const float>, std::uint32_t,
    std::span<const float>, const std::vector<float>&,
    const std::vector<float>&, const backend::Ops&, Trace*) const;
template std::vector<float> Ideogram46Dit::forward_gpu<backend::metal::Seq>(
    std::span<const float>, std::uint32_t, std::span<const float>,
    std::uint32_t, std::span<const float>, std::uint32_t,
    std::span<const float>, const std::vector<float>&,
    const std::vector<float>&, const backend::Ops&, Trace*) const;
template std::vector<float> Ideogram46Dit::forward_gpu<backend::CudaSeq>(
    std::span<const float>, std::uint32_t, std::span<const float>,
    std::uint32_t, std::span<const float>, std::uint32_t,
    std::span<const float>, const std::vector<float>&,
    const std::vector<float>&, const backend::Ops&, Trace*) const;

}  // namespace locus::image
