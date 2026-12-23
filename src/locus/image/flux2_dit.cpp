#include "locus/image/flux2_dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/image/dense.hpp"
#include "locus/image/pixart_dit.hpp"
#include "locus/image/tensor_read.hpp"

namespace locus::image {

namespace {

constexpr const char* kName = "flux2";

float silu(float x) { return x / (1.0f + std::exp(-x)); }

/** silu(a) * b over n rows of [a (f), b (f)], into n rows of f. */
void swiglu(std::span<const float> in, std::uint32_t n, std::uint32_t f,
            std::span<float> out) {
    for (std::uint32_t t = 0; t < n; ++t) {
        const float* a = in.data() + std::size_t{t} * 2 * f;
        float* o = out.data() + std::size_t{t} * f;
        for (std::uint32_t i = 0; i < f; ++i) o[i] = silu(a[i]) * a[f + i];
    }
}

}  // namespace

void Flux2Dit::rope(std::span<const float> ids, std::uint32_t n,
                    std::vector<float>& cos_out,
                    std::vector<float>& sin_out) const {
    const auto na = static_cast<std::uint32_t>(axes_.size());
    if (ids.size() != std::size_t{na} * n) {
        throw std::invalid_argument("flux2: rope ids must be n x axes");
    }
    cos_out.assign(std::size_t{n} * head_dim_, 0.0f);
    sin_out.assign(cos_out.size(), 0.0f);
    for (std::uint32_t t = 0; t < n; ++t) {
        std::uint32_t off = 0;
        for (std::uint32_t a = 0; a < na; ++a) {
            const std::uint32_t d = axes_[a];
            // get_1d_rotary_pos_embed(repeat_interleave_real, float64
            // frequencies) on the float32 position.
            const double pos =
                static_cast<double>(ids[std::size_t{t} * na + a]);
            for (std::uint32_t j = 0; j < d / 2; ++j) {
                const double f =
                    1.0 / std::pow(static_cast<double>(theta_),
                                   static_cast<double>(2 * j) / d);
                const double ang = pos * f;
                const auto c = static_cast<float>(std::cos(ang));
                const auto s = static_cast<float>(std::sin(ang));
                const std::size_t k =
                    std::size_t{t} * head_dim_ + off + 2 * j;
                cos_out[k] = cos_out[k + 1] = c;
                sin_out[k] = sin_out[k + 1] = s;
            }
            off += d;
        }
    }
}

Flux2Dit Flux2Dit::load(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != kName) {
        throw gguf::Error("flux2: general.architecture is not flux2");
    }
    Flux2Dit d;
    const auto u = [&](const char* k) -> std::uint32_t {
        const auto v = g.get_uint(std::string("flux2.") + k);
        if (!v || *v == 0) {
            throw gguf::Error(std::string("flux2: missing flux2.") + k);
        }
        return static_cast<std::uint32_t>(*v);
    };
    const auto f = [&](const char* k) -> float {
        const gguf::Value* v = g.find(std::string("flux2.") + k);
        if (v == nullptr || v->type != gguf::ValueType::kFloat32) {
            throw gguf::Error(std::string("flux2: missing flux2.") + k);
        }
        return static_cast<float>(v->f);
    };
    const std::uint32_t n_double = u("block_count");
    const std::uint32_t n_single = u("single_block_count");
    d.heads_ = u("attention.head_count");
    d.head_dim_ = u("attention.key_length");
    d.width_ = d.heads_ * d.head_dim_;
    d.ffn_ = u("feed_forward_length");
    d.in_ch_ = u("in_channels");
    d.out_ch_ = u("out_channels");
    d.joint_ = u("joint_attention_dim");
    d.t_ch_ = u("timestep.channels");
    d.eps_ = f("norm_epsilon");
    d.theta_ = f("rope.theta");
    d.guidance_ = g.get_bool("flux2.guidance_embeds").value_or(false);
    const gguf::Value* ax = g.find("flux2.rope.axes");
    if (ax == nullptr || ax->type != gguf::ValueType::kArray ||
        ax->arr.empty()) {
        throw gguf::Error("flux2: missing flux2.rope.axes");
    }
    std::uint32_t sum = 0;
    for (const gguf::Value& e : ax->arr) {
        // The converter writes Python ints, which gguf stores as int32.
        using VT = gguf::ValueType;
        const std::int64_t a = e.type == VT::kInt32 || e.type == VT::kInt64
                                   ? e.i
                                   : static_cast<std::int64_t>(e.u);
        if (a <= 0 || a % 2 != 0 || a > 4096) {
            throw gguf::Error("flux2: bad rope.axes entry");
        }
        d.axes_.push_back(static_cast<std::uint32_t>(a));
        sum += d.axes_.back();
    }
    if (sum != d.head_dim_ || d.out_ch_ != d.in_ch_ ||
        d.t_ch_ % 2 != 0) {
        throw gguf::Error("flux2: the RoPE axes must sum to head_dim, and "
                          "out_channels equal in_channels");
    }

    const std::uint32_t w = d.width_, ff = d.ffn_, hd = d.head_dim_;
    // A Linear without bias [rows, cols]: BF16, Q8_0, Q5_0, Q4_0 or F32
    // (FLUX.2 dev's 32B DiT needs 4 or 5 bits on a 36 GB host).
    const auto lin = [&](const std::string& name, std::uint32_t rows,
                         std::uint32_t cols) {
        const gguf::TensorInfo* ti = require_tensor(g, kName, name);
        if ((ti->type != gguf::TensorType::kBF16 &&
             ti->type != gguf::TensorType::kQ8_0 &&
             ti->type != gguf::TensorType::kQ5_0 &&
             ti->type != gguf::TensorType::kQ4_0 &&
             ti->type != gguf::TensorType::kF32) ||
            ti->n_dims != 2 || ti->ne[0] != cols || ti->ne[1] != rows) {
            throw gguf::Error("flux2: " + name + " is not " +
                              std::to_string(rows) + " x " +
                              std::to_string(cols));
        }
        return backend::Mat{ti->type, g.tensor_data(*ti).data(), rows, cols};
    };
    const auto vec = [&](const std::string& name, std::size_t n) {
        return read_floats(g, kName, name, n);
    };
    const std::string te = "time_guidance_embed.";
    d.t1_ = lin(te + "timestep_embedder.linear_1.weight", w, d.t_ch_);
    d.t2_ = lin(te + "timestep_embedder.linear_2.weight", w, w);
    if (d.guidance_) {
        d.g1_ = lin(te + "guidance_embedder.linear_1.weight", w, d.t_ch_);
        d.g2_ = lin(te + "guidance_embedder.linear_2.weight", w, w);
    }
    d.mod_img_ = lin("double_stream_modulation_img.linear.weight", 6 * w, w);
    d.mod_txt_ = lin("double_stream_modulation_txt.linear.weight", 6 * w, w);
    d.mod_single_ = lin("single_stream_modulation.linear.weight", 3 * w, w);
    d.norm_out_ = lin("norm_out.linear.weight", 2 * w, w);
    d.x_in_ = lin("x_embedder.weight", w, d.in_ch_);
    d.ctx_in_ = lin("context_embedder.weight", w, d.joint_);
    d.proj_out_ = lin("proj_out.weight", d.out_ch_, w);
    for (std::uint32_t i = 0; i < n_double; ++i) {
        const std::string b = "transformer_blocks." + std::to_string(i) + ".";
        DoubleBlock k;
        k.img.q = lin(b + "attn.to_q.weight", w, w);
        k.img.k = lin(b + "attn.to_k.weight", w, w);
        k.img.v = lin(b + "attn.to_v.weight", w, w);
        k.img.out = lin(b + "attn.to_out.0.weight", w, w);
        k.img.q_norm = vec(b + "attn.norm_q.weight", hd);
        k.img.k_norm = vec(b + "attn.norm_k.weight", hd);
        k.img.ff_in = lin(b + "ff.linear_in.weight", 2 * ff, w);
        k.img.ff_out = lin(b + "ff.linear_out.weight", w, ff);
        k.txt.q = lin(b + "attn.add_q_proj.weight", w, w);
        k.txt.k = lin(b + "attn.add_k_proj.weight", w, w);
        k.txt.v = lin(b + "attn.add_v_proj.weight", w, w);
        k.txt.out = lin(b + "attn.to_add_out.weight", w, w);
        k.txt.q_norm = vec(b + "attn.norm_added_q.weight", hd);
        k.txt.k_norm = vec(b + "attn.norm_added_k.weight", hd);
        k.txt.ff_in = lin(b + "ff_context.linear_in.weight", 2 * ff, w);
        k.txt.ff_out = lin(b + "ff_context.linear_out.weight", w, ff);
        d.doubles_.push_back(std::move(k));
    }
    for (std::uint32_t i = 0; i < n_single; ++i) {
        const std::string b =
            "single_transformer_blocks." + std::to_string(i) + ".attn.";
        SingleBlock k;
        k.qkv_mlp = lin(b + "to_qkv_mlp_proj.weight", 3 * w + 2 * ff, w);
        k.out = lin(b + "to_out.weight", w, w + ff);
        k.q_norm = vec(b + "norm_q.weight", hd);
        k.k_norm = vec(b + "norm_k.weight", hd);
        d.singles_.push_back(std::move(k));
    }
    return d;
}

std::vector<float> Flux2Dit::forward(std::span<const float> x,
                                     std::span<const float> img_ids,
                                     std::uint32_t n_img,
                                     std::span<const float> text,
                                     std::span<const float> txt_ids,
                                     std::uint32_t n_txt, float sigma,
                                     float guidance, const backend::Ops& op,
                                     Trace* trace) const {
    const auto na = static_cast<std::uint32_t>(axes_.size());
    if (n_img == 0 || n_txt == 0 ||
        x.size() != std::size_t{n_img} * in_ch_ ||
        text.size() != std::size_t{n_txt} * joint_ ||
        img_ids.size() != std::size_t{n_img} * na ||
        txt_ids.size() != std::size_t{n_txt} * na) {
        throw std::invalid_argument("flux2: forward sizes");
    }
    using dense::linear;
    using dense::linear1;
    const std::uint32_t w = width_, hd = head_dim_, nh = heads_, ff = ffn_;
    const std::uint32_t n = n_txt + n_img;

    // The conditioning vector: the timestep MLP (plus the guidance's),
    // then silu of it for every modulation (Flux2Modulation and
    // AdaLayerNormContinuous both take silu(temb)).
    const auto embed = [&](const backend::Mat& l1, const backend::Mat& l2,
                           float t, std::vector<float>& out) {
        std::vector<float> h(w);
        linear1(op, l1, {}, PixArtDit::timestep_features(t * 1000.0f, t_ch_),
                h);
        for (float& v : h) v = silu(v);
        out.assign(w, 0.0f);
        linear1(op, l2, {}, h, out);
    };
    std::vector<float> temb;
    embed(t1_, t2_, sigma, temb);
    if (guidance_) {
        std::vector<float> gemb;
        embed(g1_, g2_, guidance, gemb);
        for (std::uint32_t i = 0; i < w; ++i) temb[i] += gemb[i];
    }
    std::vector<float> st(w);
    for (std::uint32_t i = 0; i < w; ++i) st[i] = silu(temb[i]);
    std::vector<float> m_img(std::size_t{6} * w), m_txt(m_img.size()),
        m_single(std::size_t{3} * w);
    linear1(op, mod_img_, {}, st, m_img);
    linear1(op, mod_txt_, {}, st, m_txt);
    linear1(op, mod_single_, {}, st, m_single);

    // RoPE of the joined sequence: text ids, then image ids.
    std::vector<float> ids(std::size_t{n} * na);
    std::copy(txt_ids.begin(), txt_ids.end(), ids.begin());
    std::copy(img_ids.begin(), img_ids.end(),
              ids.begin() + std::size_t{n_txt} * na);
    std::vector<float> cosv, sinv;
    rope(ids, n, cosv, sinv);

    // On the Vulkan, Metal or CUDA image ops, every block runs on the GPU
    // (i#1517, i#1612); LOCUS_FLUX_GPU=0 keeps it on the CPU, as for
    // FLUX.1.
    const bool vk = &op == &backend::vulkan_image_ops() &&
                    backend::VulkanSeq::available();
    const bool mt = &op == &backend::metal::image_ops() &&
                    backend::metal::Seq::available();
    const bool cu = &op == &backend::cuda_image_ops() &&
                    backend::CudaSeq::available();
    const char* env = std::getenv("LOCUS_FLUX_GPU");
    if ((vk || mt || cu) && (env == nullptr || std::string(env) != "0")) {
        std::vector<float> mods(std::size_t{17} * w);
        std::copy(m_img.begin(), m_img.end(), mods.begin());
        std::copy(m_txt.begin(), m_txt.end(), mods.begin() + 6 * w);
        std::copy(m_single.begin(), m_single.end(), mods.begin() + 12 * w);
        std::vector<float> ss(std::size_t{2} * w);
        linear1(op, norm_out_, {}, st, ss);
        std::copy(ss.begin(), ss.end(), mods.begin() + 15 * w);
        if (vk) {
            return forward_gpu<backend::VulkanSeq>(x, n_img, text, n_txt,
                                                   mods, cosv, sinv, trace);
        }
        if (cu) {
            return forward_gpu<backend::CudaSeq>(x, n_img, text, n_txt, mods,
                                                 cosv, sinv, trace);
        }
        return forward_gpu<backend::metal::Seq>(x, n_img, text, n_txt, mods,
                                                cosv, sinv, trace);
    }

    // The joined hidden rows: text first, then image.
    std::vector<float> h(std::size_t{n} * w);
    const auto rows = [&](std::vector<float>& v, std::uint32_t r0,
                          std::uint32_t cnt, std::uint32_t width) {
        return std::span<float>(v).subspan(std::size_t{r0} * width,
                                           std::size_t{cnt} * width);
    };
    linear(op, x_in_, {}, x, n_img, rows(h, n_txt, n_img, w));
    linear(op, ctx_in_, {}, text, n_txt, rows(h, 0, n_txt, w));

    std::vector<float> nrm(std::size_t{n} * w), q(nrm.size()), k(nrm.size()),
        v(nrm.size()), att(nrm.size()), o(nrm.size()),
        f2(std::size_t{n} * 2 * ff), f1(std::size_t{n} * ff);

    // One stream's q / k / v into rows [r0, r0 + cnt), head-normed.
    const auto qkv = [&](const Stream& s, std::uint32_t r0,
                         std::uint32_t cnt) {
        const auto in = rows(nrm, r0, cnt, w);
        linear(op, s.q, {}, in, cnt, rows(q, r0, cnt, w));
        linear(op, s.k, {}, in, cnt, rows(k, r0, cnt, w));
        linear(op, s.v, {}, in, cnt, rows(v, r0, cnt, w));
        dense::rms_norm(rows(q, r0, cnt, w), s.q_norm, eps_, cnt * nh, hd,
                        rows(q, r0, cnt, w));
        dense::rms_norm(rows(k, r0, cnt, w), s.k_norm, eps_, cnt * nh, hd,
                        rows(k, r0, cnt, w));
    };
    // One stream's gated attention residual, then its gated SwiGLU FFN.
    // mod: shift, scale, gate (attention); shift, scale, gate (FFN).
    const auto finish = [&](const Stream& s, std::uint32_t r0,
                            std::uint32_t cnt, const std::vector<float>& m) {
        auto hs = rows(h, r0, cnt, w);
        linear(op, s.out, {}, rows(att, r0, cnt, w), cnt, rows(o, r0, cnt, w));
        dense::gated_add(hs, rows(o, r0, cnt, w), &m[2 * w], cnt, w);
        dense::ln_modulate(hs, cnt, w, eps_, &m[3 * w], &m[4 * w],
                           rows(nrm, r0, cnt, w));
        linear(op, s.ff_in, {}, rows(nrm, r0, cnt, w), cnt,
               rows(f2, r0, cnt, 2 * ff));
        swiglu(rows(f2, r0, cnt, 2 * ff), cnt, ff, rows(f1, r0, cnt, ff));
        linear(op, s.ff_out, {}, rows(f1, r0, cnt, ff), cnt,
               rows(o, r0, cnt, w));
        dense::gated_add(hs, rows(o, r0, cnt, w), &m[5 * w], cnt, w);
    };

    for (std::size_t bi = 0; bi < doubles_.size(); ++bi) {
        const DoubleBlock& b = doubles_[bi];
        dense::ln_modulate(rows(h, 0, n_txt, w), n_txt, w, eps_, &m_txt[0],
                           &m_txt[w], rows(nrm, 0, n_txt, w));
        dense::ln_modulate(rows(h, n_txt, n_img, w), n_img, w, eps_, &m_img[0],
                           &m_img[w], rows(nrm, n_txt, n_img, w));
        qkv(b.txt, 0, n_txt);
        qkv(b.img, n_txt, n_img);
        dense::rope_pairs(q, n, nh, hd, cosv, sinv);
        dense::rope_pairs(k, n, nh, hd, cosv, sinv);
        dense::attention(op, q, n, k, v, n, nh, hd, att);
        finish(b.img, n_txt, n_img, m_img);
        finish(b.txt, 0, n_txt, m_txt);
        if (trace != nullptr && bi == 0) {
            trace->double0_img.assign(h.begin() + std::size_t{n_txt} * w,
                                      h.end());
            trace->double0_txt.assign(h.begin(),
                                      h.begin() + std::size_t{n_txt} * w);
        }
    }

    // Single blocks on the joined rows: one modulated LayerNorm, the
    // fused projection, attention beside the SwiGLU MLP, one projection
    // of [attention, mlp], gated.
    const std::uint32_t wide = 3 * w + 2 * ff;
    std::vector<float> fused(std::size_t{n} * wide),
        cat(std::size_t{n} * (w + ff));
    for (std::size_t bi = 0; bi < singles_.size(); ++bi) {
        const SingleBlock& b = singles_[bi];
        dense::ln_modulate(h, n, w, eps_, &m_single[0], &m_single[w], nrm);
        linear(op, b.qkv_mlp, {}, nrm, n, fused);
        for (std::uint32_t t = 0; t < n; ++t) {
            const float* r = fused.data() + std::size_t{t} * wide;
            const std::size_t o0 = std::size_t{t} * w;
            std::copy_n(r, w, q.data() + o0);
            std::copy_n(r + w, w, k.data() + o0);
            std::copy_n(r + 2 * w, w, v.data() + o0);
            float* c = cat.data() + std::size_t{t} * (w + ff);
            const float* m = r + 3 * w;
            for (std::uint32_t i = 0; i < ff; ++i) {
                c[w + i] = silu(m[i]) * m[ff + i];
            }
        }
        dense::rms_norm(q, b.q_norm, eps_, n * nh, hd, q);
        dense::rms_norm(k, b.k_norm, eps_, n * nh, hd, k);
        dense::rope_pairs(q, n, nh, hd, cosv, sinv);
        dense::rope_pairs(k, n, nh, hd, cosv, sinv);
        dense::attention(op, q, n, k, v, n, nh, hd, att);
        for (std::uint32_t t = 0; t < n; ++t) {
            std::copy_n(att.data() + std::size_t{t} * w, w,
                        cat.data() + std::size_t{t} * (w + ff));
        }
        linear(op, b.out, {}, cat, n, o);
        dense::gated_add(h, o, &m_single[2 * w], n, w);
        if (trace != nullptr && bi == 0) trace->single0 = h;
    }

    // norm_out (AdaLayerNormContinuous: scale, then shift) on the image
    // rows, then proj_out.
    std::vector<float> ss(std::size_t{2} * w);
    linear1(op, norm_out_, {}, st, ss);
    auto ni = rows(nrm, 0, n_img, w);
    dense::ln_modulate(rows(h, n_txt, n_img, w), n_img, w, eps_, &ss[w],
                       &ss[0], ni);
    std::vector<float> out(std::size_t{n_img} * out_ch_);
    linear(op, proj_out_, {}, ni, n_img, out);
    return out;
}

}  // namespace locus::image
