// FLUX.2 klein's DiT on a GPU sequence (i#1517): Flux2Dit::forward's
// blocks with the activations resident, on Vulkan or Metal.

#include <cstddef>
#include <cstdint>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/image/flux2_dit.hpp"
#include "locus/image/mmdit_vulkan.hpp"

namespace locus::image {

namespace {

using namespace mmdit;

/** klein's own scratch slots, after the shared ones. */
enum : std::uint32_t {
    kF2 = kFirst,  ///< the SwiGLU input: [a, b] per row [n][2 ffn]
    kCat,          ///< [attention, swiglu(mlp)] (single) [n][w + ffn]
};

}  // namespace

template <class Seq>
std::vector<float> Flux2Dit::forward_gpu(std::span<const float> x,
                                         std::uint32_t n_img,
                                         std::span<const float> text,
                                         std::uint32_t n_txt,
                                         const std::vector<float>& mods,
                                         const std::vector<float>& cosv,
                                         const std::vector<float>& sinv,
                                         Trace* trace) const {
    using Rows = typename Seq::Rows;
    const Dims d{width_, head_dim_, heads_, ffn_, n_img, n_txt, eps_};
    const std::uint32_t w = width_, hd = head_dim_, nh = heads_, ff = ffn_;
    const std::uint32_t n = d.n();
    const std::uint32_t ti = n_txt * w;  // first image row of a [n][w]
    // The modulations sit in kSt (setup's conditioning slot), computed
    // on the host once a step: image (shift, scale, gate; shift, scale,
    // gate), text likewise, single (shift, scale, gate), norm_out
    // (scale, shift).
    const std::uint32_t m_img = 0, m_txt = 6 * w, m_single = 12 * w,
                        m_out = 15 * w;
    Seq q;
    setup(q, d, x, text, mods, cosv, sinv);
    q.reserve(kF2, std::size_t{n} * 2 * ff);
    q.reserve(kCat, std::size_t{n} * (w + ff));

    const auto lin = [&](const backend::Mat& l, Rows in, Rows out,
                         std::uint32_t rows) {
        q.linear(l, {}, in, out, rows);
    };
    lin(x_in_, {kIn, 0, in_ch_}, {kH, ti, w}, n_img);
    lin(ctx_in_, {kIn, static_cast<std::uint32_t>(x.size()), joint_},
        {kH, 0, w}, n_txt);
    q.reserve(kScores, 1);  // kIn's inputs are no longer needed

    // One stream's q / k / v over rows [r0, r0 + cnt), head-normed and
    // roped (kNrm holds its modulated LayerNorm).
    const auto qkv = [&](const Stream& s, std::uint32_t r0,
                         std::uint32_t cnt) {
        const std::uint32_t at = r0 * w;
        lin(s.q, {kNrm, at, w}, {kQ, at, w}, cnt);
        lin(s.k, {kNrm, at, w}, {kK, at, w}, cnt);
        lin(s.v, {kNrm, at, w}, {kV, at, w}, cnt);
        q.head_norm_rope({kQ, at, w}, cnt, nh, hd, s.q_norm, kCos, kSin, r0,
                         eps_);
        q.head_norm_rope({kK, at, w}, cnt, nh, hd, s.k_norm, kCos, kSin, r0,
                         eps_);
    };
    // One stream's gated attention residual, then its gated SwiGLU FFN:
    // ff_in writes [a, b] per row, silu(a) * b replaces a in place, and
    // ff_out reads the a halves.
    const auto finish = [&](const Stream& s, std::uint32_t r0,
                            std::uint32_t cnt, std::uint32_t mo) {
        const std::uint32_t at = r0 * w, fa = r0 * 2 * ff;
        lin(s.out, {kAtt, at, w}, {kO, at, w}, cnt);
        q.gated_add({kH, at, w}, {kO, at, w}, cnt, w, kSt, mo + 2 * w);
        q.ln_mod({kH, at, w}, {kNrm, at, w}, cnt, w, kSt, mo + 3 * w,
                 mo + 4 * w, eps_);
        lin(s.ff_in, {kNrm, at, w}, {kF2, fa, 2 * ff}, cnt);
        q.swiglu({kF2, fa, 2 * ff}, {kF2, fa + ff, 2 * ff}, cnt, ff);
        lin(s.ff_out, {kF2, fa, 2 * ff}, {kO, at, w}, cnt);
        q.gated_add({kH, at, w}, {kO, at, w}, cnt, w, kSt, mo + 5 * w);
    };

    for (std::size_t bi = 0; bi < doubles_.size(); ++bi) {
        const DoubleBlock& b = doubles_[bi];
        q.ln_mod({kH, 0, w}, {kNrm, 0, w}, n_txt, w, kSt, m_txt, m_txt + w,
                 eps_);
        q.ln_mod({kH, ti, w}, {kNrm, ti, w}, n_img, w, kSt, m_img, m_img + w,
                 eps_);
        qkv(b.txt, 0, n_txt);
        qkv(b.img, n_txt, n_img);
        q.attention({kQ, 0, w}, {kK, 0, w}, {kV, 0, w}, {kAtt, 0, w}, n, nh,
                    hd, kKh, kVt, kScores);
        finish(b.img, n_txt, n_img, m_img);
        finish(b.txt, 0, n_txt, m_txt);
        q.flush();
        if (trace != nullptr && bi == 0) {
            trace->double0_img = read_rows(q, d, n_txt, n_img);
            trace->double0_txt = read_rows(q, d, 0, n_txt);
        }
    }

    // Single blocks on the joined rows. The fused projection's rows are
    // q, k, v, then the SwiGLU's a and b halves: each slice gets its own
    // matmul, so a lands in kCat beside the attention output and
    // proj_out reads [attention, swiglu] in one matmul.
    const std::uint32_t cw = w + ff;
    for (std::size_t bi = 0; bi < singles_.size(); ++bi) {
        const SingleBlock& b = singles_[bi];
        q.ln_mod({kH, 0, w}, {kNrm, 0, w}, n, w, kSt, m_single,
                 m_single + w, eps_);
        lin(backend::mat_rows(b.qkv_mlp, 0, w), {kNrm, 0, w}, {kQ, 0, w}, n);
        lin(backend::mat_rows(b.qkv_mlp, w, w), {kNrm, 0, w}, {kK, 0, w}, n);
        lin(backend::mat_rows(b.qkv_mlp, 2 * w, w), {kNrm, 0, w},
            {kV, 0, w}, n);
        lin(backend::mat_rows(b.qkv_mlp, 3 * w, ff), {kNrm, 0, w},
            {kCat, w, cw}, n);
        lin(backend::mat_rows(b.qkv_mlp, 3 * w + ff, ff), {kNrm, 0, w},
            {kF2, 0, ff}, n);
        q.swiglu({kCat, w, cw}, {kF2, 0, ff}, n, ff);
        q.head_norm_rope({kQ, 0, w}, n, nh, hd, b.q_norm, kCos, kSin, 0, eps_);
        q.head_norm_rope({kK, 0, w}, n, nh, hd, b.k_norm, kCos, kSin, 0, eps_);
        q.attention({kQ, 0, w}, {kK, 0, w}, {kV, 0, w}, {kCat, 0, cw}, n, nh,
                    hd, kKh, kVt, kScores);
        lin(b.out, {kCat, 0, cw}, {kO, 0, w}, n);
        q.gated_add({kH, 0, w}, {kO, 0, w}, n, w, kSt, m_single + 2 * w);
        q.flush();
        if (trace != nullptr && bi == 0) trace->single0 = read_rows(q, d, 0, n);
    }

    // norm_out (scale, then shift) on the image rows, then proj_out.
    q.ln_mod({kH, ti, w}, {kNrm, 0, w}, n_img, w, kSt, m_out + w, m_out,
             eps_);
    lin(proj_out_, {kNrm, 0, w}, {kO, 0, out_ch_}, n_img);
    std::vector<float> out(std::size_t{n_img} * out_ch_);
    q.read(kO, 0, out);
    return out;
}

template std::vector<float> Flux2Dit::forward_gpu<backend::VulkanSeq>(
    std::span<const float> x, std::uint32_t n_img, std::span<const float> text,
    std::uint32_t n_txt, const std::vector<float>& mods,
    const std::vector<float>& cosv, const std::vector<float>& sinv,
    Trace* trace) const;
template std::vector<float> Flux2Dit::forward_gpu<backend::metal::Seq>(
    std::span<const float> x, std::uint32_t n_img, std::span<const float> text,
    std::uint32_t n_txt, const std::vector<float>& mods,
    const std::vector<float>& cosv, const std::vector<float>& sinv,
    Trace* trace) const;
template std::vector<float> Flux2Dit::forward_gpu<backend::CudaSeq>(
    std::span<const float> x, std::uint32_t n_img, std::span<const float> text,
    std::uint32_t n_txt, const std::vector<float>& mods,
    const std::vector<float>& cosv, const std::vector<float>& sinv,
    Trace* trace) const;

}  // namespace locus::image
