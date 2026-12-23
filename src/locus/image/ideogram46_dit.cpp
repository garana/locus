#include "locus/image/ideogram46_dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/image/dense.hpp"
#include "locus/image/tensor_read.hpp"

namespace locus::image {

namespace {

constexpr const char* kName = "ideogram46";

using dense::silu;

/** The (token, d) row of a [n][w] buffer. */
std::span<float> rows(std::vector<float>& v, std::uint32_t r0,
                      std::uint32_t cnt, std::uint32_t w) {
    return std::span<float>(v).subspan(std::size_t{r0} * w,
                                       std::size_t{cnt} * w);
}

/** In place: x = x cos + rotate_half(x) sin per head of hd, where
 *  rotate_half(x) = (-x[hd/2:], x[:hd/2]). */
void rope_half(std::span<float> x, std::uint32_t n, std::uint32_t heads,
               std::uint32_t hd, const std::vector<float>& cosv,
               const std::vector<float>& sinv) {
    const std::uint32_t h2 = hd / 2;
    dense::parallel(n, [&](std::size_t t) {
        const float* c = cosv.data() + t * hd;
        const float* s = sinv.data() + t * hd;
        for (std::uint32_t h = 0; h < heads; ++h) {
            float* p = x.data() + (t * heads + h) * hd;
            for (std::uint32_t i = 0; i < h2; ++i) {
                const float a = p[i], b = p[i + h2];
                p[i] = a * c[i] - b * s[i];
                p[i + h2] = b * c[i + h2] + a * s[i + h2];
            }
        }
    });
}

}  // namespace

Ideogram46Dit Ideogram46Dit::load(const gguf::GgufFile& g) {
    Ideogram46Dit d;
    const auto u = [&](const char* k) -> std::uint32_t {
        const auto v = g.get_uint(std::string("ideogram46.") + k);
        if (!v || *v == 0) {
            throw gguf::Error(std::string("ideogram46: missing ideogram46.") +
                              k);
        }
        return static_cast<std::uint32_t>(*v);
    };
    const auto f = [&](const char* k) -> float {
        const gguf::Value* v = g.find(std::string("ideogram46.") + k);
        if (v == nullptr || v->type != gguf::ValueType::kFloat32) {
            throw gguf::Error(std::string("ideogram46: missing ideogram46.") +
                              k);
        }
        return static_cast<float>(v->f);
    };
    const std::uint32_t n_blocks = u("block_count");
    d.heads_ = u("attention.head_count");
    d.head_dim_ = u("attention.key_length");
    d.width_ = u("embedding_length");
    d.ffn_ = u("feed_forward_length");
    d.adaln_ = u("adaln_length");
    d.in_ch_ = u("in_channels");
    d.ref_ch_ = u("ref_in_channels");
    d.ctx_ = u("context_in_dim");
    d.eps_ = f("norm_epsilon");
    d.attn_eps_ = f("attention.norm_epsilon");
    d.ctx_eps_ = f("context_norm_epsilon");
    d.final_eps_ = f("final_norm_epsilon");
    d.theta_ = f("rope.theta");
    const gguf::Value* sec = g.find("ideogram46.rope.mrope_section");
    if (sec == nullptr || sec->type != gguf::ValueType::kArray ||
        sec->arr.size() != 3) {
        throw gguf::Error("ideogram46: missing rope.mrope_section");
    }
    for (std::size_t i = 0; i < 3; ++i) {
        using VT = gguf::ValueType;
        const gguf::Value& e = sec->arr[i];
        const std::int64_t a = e.type == VT::kInt32 || e.type == VT::kInt64
                                   ? e.i
                                   : static_cast<std::int64_t>(e.u);
        if (a <= 0 || a > 4096) {
            throw gguf::Error("ideogram46: bad rope.mrope_section");
        }
        d.sec_[i] = static_cast<std::uint32_t>(a);
    }
    if (d.heads_ * d.head_dim_ != d.width_ || d.head_dim_ % 2 != 0 ||
        3 * std::max({d.sec_[0], d.sec_[1], d.sec_[2]}) > d.head_dim_ / 2) {
        throw gguf::Error(
            "ideogram46: heads x head_dim must be the width, and the M-RoPE "
            "sections fit head_dim / 2");
    }

    const std::uint32_t w = d.width_;
    const auto mat = [&](const std::string& name, std::uint32_t r,
                         std::uint32_t c) {
        const gguf::TensorInfo* ti = require_tensor(g, kName, name);
        if ((ti->type != gguf::TensorType::kBF16 &&
             ti->type != gguf::TensorType::kQ8_0 &&
             ti->type != gguf::TensorType::kF32) ||
            ti->n_dims != 2 || ti->ne[0] != c || ti->ne[1] != r) {
            throw gguf::Error("ideogram46: " + name + " is not " +
                              std::to_string(r) + " x " + std::to_string(c));
        }
        return backend::Mat{ti->type, g.tensor_data(*ti).data(), r, c};
    };
    const auto vec = [&](const std::string& name, std::size_t n) {
        return read_floats(g, kName, name, n);
    };
    const auto lin = [&](const std::string& p, std::uint32_t r,
                         std::uint32_t c) {
        return Linear{mat(p + ".weight", r, c), vec(p + ".bias", r)};
    };
    // A 2-row embedding table, dequantized: [2][w].
    const auto table = [&](const std::string& name) {
        const backend::Mat m = mat(name, 2, w);
        std::vector<float> out(std::size_t{2} * w);
        backend::dequant_row(m, 0, std::span<float>(out).first(w));
        backend::dequant_row(m, 1, std::span<float>(out).subspan(w));
        return out;
    };
    d.input_ = lin("input_proj", w, d.in_ch_);
    d.ref_in_ = lin("ref_latent_proj", w, d.ref_ch_);
    d.ctx_in_ = lin("llm_cond_proj", w, d.ctx_);
    d.ctx_norm_ = vec("llm_cond_norm.weight", d.ctx_);
    d.t_in_ = lin("t_embedding.mlp_in", w, w);
    d.t_out_ = lin("t_embedding.mlp_out", w, w);
    d.adaln_proj_ = lin("adaln_proj", d.adaln_, w);
    d.final_mod_ = lin("final_layer.adaln_modulation", w, d.adaln_);
    d.final_out_ = lin("final_layer.linear", d.in_ch_, w);
    d.img_ind_ = table("embed_image_indicator.weight");
    d.ref_ind_ = table("reference_latent_indicator.weight");
    const std::uint32_t hd = d.head_dim_, ff = d.ffn_;
    for (std::uint32_t i = 0; i < n_blocks; ++i) {
        const std::string b = "layers." + std::to_string(i) + ".";
        Block k;
        k.q = mat(b + "attention.to_q.weight", w, w);
        k.k = mat(b + "attention.to_k.weight", w, w);
        k.v = mat(b + "attention.to_v.weight", w, w);
        k.o = mat(b + "attention.to_out.0.weight", w, w);
        k.norm_q = vec(b + "attention.norm_q.weight", hd);
        k.norm_k = vec(b + "attention.norm_k.weight", hd);
        k.w1 = mat(b + "feed_forward.w1.weight", ff, w);
        k.w2 = mat(b + "feed_forward.w2.weight", w, ff);
        k.w3 = mat(b + "feed_forward.w3.weight", ff, w);
        k.attn_norm1 = vec(b + "attention_norm1.weight", w);
        k.attn_norm2 = vec(b + "attention_norm2.weight", w);
        k.ffn_norm1 = vec(b + "ffn_norm1.weight", w);
        k.ffn_norm2 = vec(b + "ffn_norm2.weight", w);
        k.mod = lin(b + "adaln_modulation", 4 * w, d.adaln_);
        d.blocks_.push_back(std::move(k));
    }
    return d;
}

void Ideogram46Dit::rope(std::span<const std::int32_t> pos, std::uint32_t n,
                         std::vector<float>& cos_out,
                         std::vector<float>& sin_out) const {
    if (pos.size() != std::size_t{n} * 3) {
        throw std::invalid_argument("ideogram46: rope needs n x 3 positions");
    }
    const std::uint32_t hd = head_dim_, h2 = hd / 2;
    // inv_freq = 1 / theta^(arange(0, hd, 2) / hd), all in float32.
    std::vector<float> inv(h2);
    for (std::uint32_t j = 0; j < h2; ++j) {
        const float e = static_cast<float>(2 * j) / static_cast<float>(hd);
        inv[j] = 1.0f / std::pow(theta_, e);
    }
    // The axis each frequency slot takes (interleaved M-RoPE).
    std::vector<std::uint32_t> axis(h2, 0);
    for (std::uint32_t a = 1; a < 3; ++a) {
        for (std::uint32_t j = a; j < 3 * sec_[a]; j += 3) axis[j] = a;
    }
    cos_out.assign(std::size_t{n} * hd, 0.0f);
    sin_out.assign(cos_out.size(), 0.0f);
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t j = 0; j < h2; ++j) {
            const float p = static_cast<float>(pos[std::size_t{t} * 3 +
                                                   axis[j]]);
            const float ang = p * inv[j];
            const float c = std::cos(ang), s = std::sin(ang);
            const std::size_t k = std::size_t{t} * hd + j;
            cos_out[k] = cos_out[k + h2] = c;
            sin_out[k] = sin_out[k + h2] = s;
        }
    }
}

std::vector<float> Ideogram46Dit::forward(
    std::span<const float> text, std::uint32_t n_txt,
    std::span<const float> ref, std::uint32_t n_ref,
    std::span<const float> x, std::uint32_t n_img,
    std::span<const std::int32_t> pos, float t, const backend::Ops& op,
    Trace* trace) const {
    const std::uint32_t n = n_txt + n_ref + n_img;
    if (n_img == 0 || text.size() != std::size_t{n_txt} * ctx_ ||
        ref.size() != std::size_t{n_ref} * ref_ch_ ||
        x.size() != std::size_t{n_img} * in_ch_ ||
        pos.size() != std::size_t{n} * 3) {
        throw std::invalid_argument("ideogram46: forward sizes");
    }
    using dense::linear;
    using dense::linear1;
    const std::uint32_t w = width_, hd = head_dim_, nh = heads_, ff = ffn_;

    // The conditioning: Ideogram4_6EmbedScalar on 1e4 t, then
    // silu(adaln_proj(.)), all in float32 as the reference computes it.
    const std::uint32_t half = w / 2;
    const auto fstep =
        static_cast<float>(std::log(1e4) / static_cast<double>(half - 1));
    const float ts = 1e4f * t;
    std::vector<float> emb(w, 0.0f);
    for (std::uint32_t i = 0; i < half; ++i) {
        const float fr = std::exp(static_cast<float>(i) * -fstep);
        const float a = ts * fr;
        emb[i] = std::sin(a);
        emb[half + i] = std::cos(a);
    }
    std::vector<float> h1(w), tc(w), c(adaln_);
    linear1(op, t_in_.w, t_in_.b, emb, h1);
    for (float& v : h1) v = silu(v);
    linear1(op, t_out_.w, t_out_.b, h1, tc);
    linear1(op, adaln_proj_.w, adaln_proj_.b, tc, c);
    for (float& v : c) v = silu(v);

    std::vector<float> cosv, sinv;
    rope(pos, n, cosv, sinv);

    // On the Vulkan, Metal or CUDA image ops every block runs on the GPU
    // (i#1556, i#1615), which builds the stream itself (i#1559);
    // LOCUS_FLUX_GPU=0 keeps it on the CPU, as for FLUX.
    const bool vk = &op == &backend::vulkan_image_ops() &&
                    backend::VulkanSeq::available();
    const bool mt = &op == &backend::metal::image_ops() &&
                    backend::metal::Seq::available();
    const bool cu = &op == &backend::cuda_image_ops() &&
                    backend::CudaSeq::available();
    const char* env = std::getenv("LOCUS_FLUX_GPU");
    if ((vk || mt || cu) && (env == nullptr || std::string(env) != "0")) {
        if (vk) {
            return forward_gpu<backend::VulkanSeq>(text, n_txt, ref, n_ref, x,
                                                   n_img, c, cosv, sinv, op,
                                                   trace);
        }
        if (cu) {
            return forward_gpu<backend::CudaSeq>(text, n_txt, ref, n_ref, x,
                                                 n_img, c, cosv, sinv, op,
                                                 trace);
        }
        return forward_gpu<backend::metal::Seq>(text, n_txt, ref, n_ref, x,
                                                n_img, c, cosv, sinv, op,
                                                trace);
    }

    // The stream: each kind's projection, plus both indicator rows.
    std::vector<float> h(std::size_t{n} * w);
    if (n_txt > 0) {
        std::vector<float> nt(text.size());
        dense::rms_norm(text, ctx_norm_, ctx_eps_, n_txt, ctx_, nt);
        linear(op, ctx_in_.w, ctx_in_.b, nt, n_txt, rows(h, 0, n_txt, w));
    }
    if (n_ref > 0) {
        linear(op, ref_in_.w, ref_in_.b, ref, n_ref, rows(h, n_txt, n_ref, w));
    }
    linear(op, input_.w, input_.b, x, n_img, rows(h, n_txt + n_ref, n_img, w));
    for (std::uint32_t r = 0; r < n; ++r) {
        const bool img = r >= n_txt + n_ref, rf = r >= n_txt && !img;
        const float* a = img_ind_.data() + (img ? w : 0);
        const float* b = ref_ind_.data() + (rf ? w : 0);
        float* o = h.data() + std::size_t{r} * w;
        for (std::uint32_t i = 0; i < w; ++i) o[i] += a[i] + b[i];
    }

    std::vector<float> nrm(std::size_t{n} * w), q(nrm.size()), k(nrm.size()),
        v(nrm.size()), att(nrm.size()), o(nrm.size()),
        g1(std::size_t{n} * ff), g3(g1.size()), mod(std::size_t{4} * w);
    // x * (1 + scale), the scale shared by every token.
    const auto scaled = [&](std::span<float> a, const float* sc) {
        dense::parallel(n, [&](std::size_t r) {
            float* p = a.data() + r * w;
            for (std::uint32_t i = 0; i < w; ++i) p[i] *= 1.0f + sc[i];
        });
    };
    // h += tanh(gate) * rms_norm(y).
    const auto gated = [&](std::vector<float>& y,
                           const std::vector<float>& norm, const float* gate) {
        dense::rms_norm(y, norm, eps_, n, w, y);
        std::vector<float> tg(w);
        for (std::uint32_t i = 0; i < w; ++i) tg[i] = std::tanh(gate[i]);
        dense::gated_add(h, y, tg.data(), n, w);
    };
    for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
        const Block& b = blocks_[bi];
        // mod: scale_msa, gate_msa, scale_mlp, gate_mlp.
        linear1(op, b.mod.w, b.mod.b, c, mod);
        dense::rms_norm(h, b.attn_norm1, eps_, n, w, nrm);
        scaled(nrm, &mod[0]);
        linear(op, b.q, {}, nrm, n, q);
        linear(op, b.k, {}, nrm, n, k);
        linear(op, b.v, {}, nrm, n, v);
        dense::rms_norm(q, b.norm_q, attn_eps_, n * nh, hd, q);
        dense::rms_norm(k, b.norm_k, attn_eps_, n * nh, hd, k);
        rope_half(q, n, nh, hd, cosv, sinv);
        rope_half(k, n, nh, hd, cosv, sinv);
        dense::attention(op, q, n, k, v, n, nh, hd, att);
        linear(op, b.o, {}, att, n, o);
        gated(o, b.attn_norm2, &mod[w]);
        dense::rms_norm(h, b.ffn_norm1, eps_, n, w, nrm);
        scaled(nrm, &mod[2 * w]);
        linear(op, b.w1, {}, nrm, n, g1);
        linear(op, b.w3, {}, nrm, n, g3);
        for (std::size_t i = 0; i < g1.size(); ++i) g1[i] = silu(g1[i]) * g3[i];
        linear(op, b.w2, {}, g1, n, o);
        gated(o, b.ffn_norm2, &mod[3 * w]);
        if (trace != nullptr && bi == 0) trace->block0 = h;
    }

    // Final layer on the noise tokens: LayerNorm (no affine) times
    // 1 + adaln_modulation(silu(c)), then the linear.
    std::vector<float> sc(w), sc_in(adaln_), zero(w, 0.0f);
    for (std::uint32_t i = 0; i < adaln_; ++i) sc_in[i] = silu(c[i]);
    linear1(op, final_mod_.w, final_mod_.b, sc_in, sc);
    auto ni = rows(nrm, 0, n_img, w);
    dense::ln_modulate(rows(h, n_txt + n_ref, n_img, w), n_img, w, final_eps_,
                       zero.data(), sc.data(), ni);
    std::vector<float> out(std::size_t{n_img} * in_ch_);
    linear(op, final_out_.w, final_out_.b, ni, n_img, out);
    return out;
}

}  // namespace locus::image
