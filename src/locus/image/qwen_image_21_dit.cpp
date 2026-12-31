#include "locus/image/qwen_image_21_dit.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/image/dense.hpp"
#include "locus/image/tensor_read.hpp"

namespace locus::image {

namespace {

constexpr const char* kName = "qwen_image_21";

using dense::silu;

/** x[t][i] += g[i] * o[t][i] over n rows of width w, rows in parallel. */
void gated_add(std::span<float> x, std::span<const float> g,
               std::span<const float> o, std::uint32_t n, std::uint32_t w) {
    dense::parallel(n, [&](std::size_t t) {
        float* xr = &x[t * w];
        const float* orow = &o[t * w];
        for (std::uint32_t i = 0; i < w; ++i) xr[i] += g[i] * orow[i];
    });
}

/** The values per thread-pool item of to_half and widen. */
constexpr std::size_t kHalfChunk = std::size_t{1} << 16;

/**
 * Packs src into dst as binary16, chunks in parallel.
 *
 * @throws std::range_error when a value is not finite in binary16
 *     (|x| > 65504, inf or NaN): a loud error, not a wrong image.
 */
void to_half(std::span<const float> src, std::vector<std::uint16_t>& dst) {
    dst.resize(src.size());
    std::atomic<bool> bad{false};
    const std::size_t chunks = (src.size() + kHalfChunk - 1) / kHalfChunk;
    dense::parallel(chunks, [&](std::size_t c) {
        const std::size_t e = std::min(src.size(), (c + 1) * kHalfChunk);
        bool any = false;
        for (std::size_t i = c * kHalfChunk; i < e; ++i) {
            dst[i] = backend::f32_to_f16(src[i]);
            any |= (dst[i] & 0x7c00u) == 0x7c00u;
        }
        if (any) bad.store(true, std::memory_order_relaxed);
    });
    if (bad.load()) {
        throw std::range_error(std::string(kName) +
                               ": a prefix key or value is out of the "
                               "binary16 range");
    }
}

/** dst[i] = the float of src[i], chunks in parallel. */
void widen(std::span<const std::uint16_t> src, std::span<float> dst) {
    const std::size_t chunks = (src.size() + kHalfChunk - 1) / kHalfChunk;
    dense::parallel(chunks, [&](std::size_t c) {
        const std::size_t e = std::min(src.size(), (c + 1) * kHalfChunk);
        for (std::size_t i = c * kHalfChunk; i < e; ++i) {
            dst[i] = backend::f16_to_f32(src[i]);
        }
    });
}

/** RMSNorm over each of n rows of width d: x * rsqrt(mean(x^2) + eps) *
 *  (w + add), in place (add 1 for the zero-centered norm). */
void rms_rows(float* x, std::size_t n, std::uint32_t d,
              std::span<const float> w, float eps, float add) {
    for (std::size_t r = 0; r < n; ++r) {
        float* row = x + r * d;
        float ss = 0.0f;
        for (std::uint32_t i = 0; i < d; ++i) ss += row[i] * row[i];
        const float rr = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
        for (std::uint32_t i = 0; i < d; ++i) {
            row[i] = row[i] * rr * (w[i] + add);
        }
    }
}

}  // namespace

QwenImage21Dit QwenImage21Dit::load(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != kName) {
        throw gguf::Error("qwen image 21: architecture is not qwen_image_21");
    }
    QwenImage21Dit d;
    const auto key = [](const char* k) { return std::string(kName) + "." + k; };
    // Every size is at most 2^20, as Qwen-Image's loader caps them, so
    // the products below fit 32 bits (R34: a head count past 2^31 made
    // heads * head_dim wrap to the width).
    const auto u = [&](const char* k) -> std::uint32_t {
        const auto v = g.get_uint(key(k));
        if (!v || *v == 0 || *v > (1u << 20)) {
            throw gguf::Error("qwen image 21: missing or bad " + key(k));
        }
        return static_cast<std::uint32_t>(*v);
    };
    const auto f = [&](const char* k) -> float {
        const gguf::Value* v = g.find(key(k));
        if (v == nullptr || v->type != gguf::ValueType::kFloat32) {
            throw gguf::Error("qwen image 21: missing " + key(k));
        }
        return static_cast<float>(v->f);
    };
    const std::uint32_t n_blocks = u("block_count");
    d.width_ = u("embedding_length");
    d.heads_ = u("attention.head_count");
    d.head_dim_ = u("attention.key_length");
    d.ffn_ = u("feed_forward_length");
    d.in_ch_ = u("in_channels");
    d.out_ch_ = u("out_channels");
    d.ctx_ = u("context_in_dim");
    d.t_ch_ = u("timestep.channels");
    d.eps_ = f("norm_epsilon");
    d.theta_ = f("rope.theta");
    const auto* ax = g.get_array(key("rope.axes"));
    if (ax == nullptr || ax->empty()) {
        throw gguf::Error("qwen image 21: missing rope.axes");
    }
    std::uint32_t sum = 0;
    for (const auto& e : *ax) {
        using VT = gguf::ValueType;
        const std::int64_t a = e.type == VT::kInt32 || e.type == VT::kInt64
                                   ? e.i
                                   : static_cast<std::int64_t>(e.u);
        if (a <= 0 || a % 2 != 0 || a > 1024) {
            throw gguf::Error("qwen image 21: bad rope.axes entry");
        }
        d.axes_.push_back(static_cast<std::uint32_t>(a));
        sum += d.axes_.back();
    }
    if (sum != d.head_dim_ ||
        std::uint64_t{d.heads_} * d.head_dim_ != d.width_ ||
        d.t_ch_ % 2 != 0 || d.out_ch_ != d.in_ch_) {
        throw gguf::Error("qwen image 21: inconsistent sizes");
    }

    // A linear is BF16, Q8_0 (--dit-type q8_0) or F32: a type with no
    // kernel would reach a null dot function in the CPU matvec.
    const auto mat = [&](const std::string& name, std::uint32_t rows,
                         std::uint32_t cols) {
        const gguf::TensorInfo* ti = require_tensor(g, "qwen image 21", name);
        if ((ti->type != gguf::TensorType::kBF16 &&
             ti->type != gguf::TensorType::kQ8_0 &&
             ti->type != gguf::TensorType::kF32) ||
            ti->n_dims != 2 || ti->ne[0] != cols || ti->ne[1] != rows) {
            throw gguf::Error("qwen image 21: " + name + " is not a BF16, "
                              "Q8_0 or F32 " + std::to_string(rows) + " x " +
                              std::to_string(cols) + " matrix");
        }
        return Linear{backend::Mat{ti->type, g.tensor_data(*ti).data(), rows,
                                   cols}};
    };
    const auto vec = [&](const std::string& name, std::size_t n) {
        const gguf::TensorInfo* ti = require_tensor(g, "qwen image 21", name);
        if (ti->type != gguf::TensorType::kF32 || ti->nelements() != n) {
            throw gguf::Error("qwen image 21: " + name + " must be F32 with " +
                              std::to_string(n) + " values");
        }
        return std::span<const float>(
            reinterpret_cast<const float*>(g.tensor_data(*ti).data()), n);
    };
    const std::uint32_t w = d.width_;
    d.txt_norm_ = vec("txt_in.text_norm.weight", d.ctx_);
    d.txt_in_ = mat("txt_in.in_layer.weight", w, d.ctx_);
    d.txt_out_ = mat("txt_in.out_layer.weight", w, w);
    d.img_in_ = mat("img_in.weight", w, d.in_ch_);
    d.t1_ = mat("time_text_embed.timestep_embedder.linear_1.weight", w,
                d.t_ch_);
    d.t2_ = mat("time_text_embed.timestep_embedder.linear_2.weight", w, w);
    d.mod_ = mat("modulation.1.weight", 4 * w, w);
    d.norm_out_ = mat("norm_out.linear.weight", w, w);
    d.proj_out_ = mat("proj_out.weight", d.out_ch_, w);
    for (std::uint32_t i = 0; i < n_blocks; ++i) {
        const std::string b = "transformer_blocks." + std::to_string(i) + ".";
        Block k;
        k.norm_q = vec(b + "attn.norm_q.weight", d.head_dim_);
        k.norm_k = vec(b + "attn.norm_k.weight", d.head_dim_);
        k.q = mat(b + "attn.to_q.weight", w, w);
        k.k = mat(b + "attn.to_k.weight", w, w);
        k.v = mat(b + "attn.to_v.weight", w, w);
        k.o = mat(b + "attn.to_out.0.weight", w, w);
        k.gate = mat(b + "img_mlp.gate_layer.weight", d.ffn_, w);
        k.up = mat(b + "img_mlp.proj.weight", d.ffn_, w);
        k.down = mat(b + "img_mlp.out.weight", w, d.ffn_);
        d.blocks_.push_back(k);
    }
    return d;
}

void QwenImage21Dit::modulation(float t, const backend::Ops& op,
                                std::vector<float>& mod,
                                std::vector<float>& out_scale) const {
    // QwenImage21TemporalTimesteps: cos then sin of (1000 t) * freqs,
    // freqs = exp(-ln(10000) * i / half), in float32.
    const std::uint32_t half = t_ch_ / 2;
    std::vector<float> s(t_ch_);
    const float arg_t = 1000.0f * t;
    for (std::uint32_t i = 0; i < half; ++i) {
        const float fr = std::exp(-std::log(10000.0f) * static_cast<float>(i) /
                                  static_cast<float>(half));
        const float a = arg_t * fr;
        s[i] = std::cos(a);
        s[half + i] = std::sin(a);
    }
    std::vector<float> h(width_), temb(width_);
    dense::linear1(op, t1_.w, {}, s, h);
    for (float& v : h) v = silu(v);
    dense::linear1(op, t2_.w, {}, h, temb);
    for (float& v : temb) v = silu(v);  // both heads take SiLU(temb)
    mod.assign(std::size_t{4} * width_, 0.0f);
    dense::linear1(op, mod_.w, {}, temb, mod);
    out_scale.assign(width_, 0.0f);
    dense::linear1(op, norm_out_.w, {}, temb, out_scale);
}

void QwenImage21Dit::rope(std::span<const std::int32_t> pos, std::uint32_t n,
                          std::vector<float>& c, std::vector<float>& s) const {
    const std::uint32_t pairs = head_dim_ / 2;
    c.assign(std::size_t{n} * pairs, 0.0f);
    s.assign(c.size(), 0.0f);
    // QwenImage21Rope.rope_params: 1 / theta^(2j / d) in float32; the
    // angle is the (possibly negative) index times it.
    std::vector<float> inv;
    std::vector<std::uint32_t> axis_of;
    for (std::uint32_t a = 0; a < axes_.size(); ++a) {
        const std::uint32_t d = axes_[a];
        for (std::uint32_t j = 0; j < d / 2; ++j) {
            inv.push_back(1.0f / std::pow(theta_, static_cast<float>(2 * j) /
                                                      static_cast<float>(d)));
            axis_of.push_back(a);
        }
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t p = 0; p < pairs; ++p) {
            const std::int32_t idx = pos[std::size_t{t} * 3 + axis_of[p]];
            const float ang = static_cast<float>(idx) * inv[p];
            c[std::size_t{t} * pairs + p] = std::cos(ang);
            s[std::size_t{t} * pairs + p] = std::sin(ang);
        }
    }
}

void QwenImage21Dit::block(const Block& b, std::span<float> x, std::uint32_t n,
                           std::span<const float> mod, std::span<const float> c,
                           std::span<const float> s,
                           std::span<float> kv_k, std::span<float> kv_v,
                           std::uint32_t kv_n,
                           std::span<const std::uint32_t> horizon,
                           const backend::Ops& op,
                           std::vector<float>* k_out,
                           std::vector<float>* v_out) const {
    const std::uint32_t w = width_, hd = head_dim_, pairs = hd / 2;
    const std::size_t nw = std::size_t{n} * w;
    const std::vector<float> zero(w, 0.0f);
    const float* scale1 = mod.data();
    const float* gate1 = mod.data() + w;
    const float* scale2 = mod.data() + 2 * w;
    const float* gate2 = mod.data() + 3 * w;

    std::vector<float> h(nw), q(nw), k(nw), v(nw);
    dense::ln_modulate(x, n, w, eps_, zero.data(), scale1, h);
    dense::linear(op, b.q.w, {}, h, n, q);
    dense::linear(op, b.k.w, {}, h, n, k);
    dense::linear(op, b.v.w, {}, h, n, v);
    // Per-head RMS norms, then RoPE on interleaved pairs (2p, 2p + 1).
    dense::parallel(n, [&](std::size_t t) {
        rms_rows(&q[t * w], heads_, hd, b.norm_q, eps_, 0.0f);
        rms_rows(&k[t * w], heads_, hd, b.norm_k, eps_, 0.0f);
        for (std::uint32_t hh = 0; hh < heads_; ++hh) {
            for (float* base : {&q[t * w + hh * hd], &k[t * w + hh * hd]}) {
                for (std::uint32_t p = 0; p < pairs; ++p) {
                    const float cc = c[t * pairs + p], ss = s[t * pairs + p];
                    const float x0 = base[2 * p], x1 = base[2 * p + 1];
                    base[2 * p] = x0 * cc - x1 * ss;
                    base[2 * p + 1] = x0 * ss + x1 * cc;
                }
            }
        }
    });
    if (k_out != nullptr) *k_out = k;
    if (v_out != nullptr) *v_out = v;

    std::vector<float> att(nw);
    const std::uint32_t nk = kv_n + n;
    if (horizon.empty()) {
        // The target: full attention over the prefix and itself. The
        // prefix rows already sit in kv_k / kv_v; only the tokens' own
        // n rows are written, so a step copies no prefix rows (R35).
        if (kv_k.size() != std::size_t{nk} * w ||
            kv_v.size() != kv_k.size()) {
            throw std::invalid_argument(
                "qwen image 21: block needs kv_n + n key and value rows");
        }
        const auto at = static_cast<std::ptrdiff_t>(std::size_t{kv_n} * w);
        std::copy(k.begin(), k.end(), kv_k.begin() + at);
        std::copy(v.begin(), v.end(), kv_v.begin() + at);
        dense::attention(op, q, n, kv_k, kv_v, nk, heads_, hd, att);
    } else {
        // The prefix, block-causal: token i sees the extra rows and
        // tokens 0 .. horizon[i] - 1 (i + 1 for text, its block's end
        // for an image token). A run of tokens with one horizon h (an
        // image block) and no extra rows attends over k's first h rows
        // in one dense::attention call; the rest (text tokens, one
        // horizon each) take the scalar loop below.
        constexpr std::uint32_t kMinRun = 8;
        std::vector<std::uint32_t> lone;
        for (std::uint32_t t = 0; t < n;) {
            std::uint32_t e = t + 1;
            while (e < n && horizon[e] == horizon[t]) ++e;
            const std::uint32_t hz = horizon[t];
            if (kv_n == 0 && e - t >= kMinRun && hz <= n) {
                const std::size_t r0 = std::size_t{t} * w;
                const std::size_t rn = std::size_t{e - t} * w;
                const std::size_t kn = std::size_t{hz} * w;
                dense::attention(op, std::span<const float>(q).subspan(r0, rn),
                                 e - t, std::span<const float>(k).first(kn),
                                 std::span<const float>(v).first(kn), hz,
                                 heads_, hd,
                                 std::span<float>(att).subspan(r0, rn));
            } else {
                for (std::uint32_t i = t; i < e; ++i) lone.push_back(i);
            }
            t = e;
        }
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        dense::parallel(lone.size() * heads_, [&](std::size_t item) {
            const std::size_t t = lone[item / heads_], hh = item % heads_;
            const float* qi = &q[t * w + hh * hd];
            const std::size_t m = kv_n + horizon[t];
            thread_local std::vector<float> p;
            p.resize(m);
            float mx = -INFINITY;
            for (std::size_t j = 0; j < m; ++j) {
                const float* kj = j < kv_n ? &kv_k[j * w + hh * hd]
                                           : &k[(j - kv_n) * w + hh * hd];
                float dot = 0.0f;
                for (std::uint32_t i = 0; i < hd; ++i) dot += qi[i] * kj[i];
                p[j] = dot * sc;
                mx = std::max(mx, p[j]);
            }
            float sum = 0.0f;
            for (float& e : p) {
                e = std::exp(e - mx);
                sum += e;
            }
            float* o = &att[t * w + hh * hd];
            std::fill(o, o + hd, 0.0f);
            for (std::size_t j = 0; j < m; ++j) {
                const float* vj = j < kv_n ? &kv_v[j * w + hh * hd]
                                           : &v[(j - kv_n) * w + hh * hd];
                const float pj = p[j] / sum;
                for (std::uint32_t i = 0; i < hd; ++i) o[i] += pj * vj[i];
            }
        });
    }
    std::vector<float> o(nw);
    dense::linear(op, b.o.w, {}, att, n, o);
    // The gates' tanh has w distinct values: once per block, not per
    // element.
    std::vector<float> tg1(w), tg2(w);
    for (std::uint32_t i = 0; i < w; ++i) {
        tg1[i] = std::tanh(gate1[i]);
        tg2[i] = std::tanh(gate2[i]);
    }
    gated_add(x, tg1, o, n, w);

    dense::ln_modulate(x, n, w, eps_, zero.data(), scale2, h);
    std::vector<float> g(std::size_t{n} * ffn_), up(g.size());
    dense::linear(op, b.gate.w, {}, h, n, g);
    dense::linear(op, b.up.w, {}, h, n, up);
    dense::parallel(n, [&](std::size_t t) {
        const std::span<float> gt(&g[t * ffn_], ffn_);
        backend::silu_mul(gt, {&up[t * ffn_], ffn_}, gt);
    });
    dense::linear(op, b.down.w, {}, g, n, o);
    gated_add(x, tg2, o, n, w);
}

QwenImage21Dit::Prefix QwenImage21Dit::prefill(std::span<const float> text,
                                               std::uint32_t n_text,
                                               const backend::Ops& op) const {
    if (n_text == 0 || text.size() != std::size_t{n_text} * ctx_) {
        throw std::invalid_argument("qwen image 21: need n_text text rows");
    }
    // txt_in: zero-centered RMS norm, Linear, tanh GELU, Linear.
    std::vector<float> tn(text.begin(), text.end());
    rms_rows(tn.data(), n_text, ctx_, txt_norm_, eps_, 1.0f);
    std::vector<float> h(std::size_t{n_text} * width_),
        x(std::size_t{n_text} * width_);
    dense::linear(op, txt_in_.w, {}, tn, n_text, h);
    dense::gelu_tanh(h);
    dense::linear(op, txt_out_.w, {}, h, n_text, x);

    std::vector<std::int32_t> pos(std::size_t{n_text} * 3);
    std::vector<std::uint32_t> horizon(n_text);
    for (std::uint32_t i = 0; i < n_text; ++i) {
        pos[i * 3] = pos[i * 3 + 1] = pos[i * 3 + 2] =
            static_cast<std::int32_t>(i);
        horizon[i] = i + 1;
    }
    return run_prefix(std::move(x), n_text, pos, horizon, n_text, op);
}

QwenImage21Dit::Prefix QwenImage21Dit::run_prefix(
    std::vector<float> x, std::uint32_t n, std::span<const std::int32_t> pos,
    std::span<const std::uint32_t> horizon, std::uint32_t next,
    const backend::Ops& op) const {
    std::vector<float> mod, out_scale;
    modulation(0.0f, op, mod, out_scale);  // causal_condition: t = 0
    std::vector<float> c, s;
    rope(pos, n, c, s);
    Prefix p;
    p.n = n;
    p.next = next;
    p.k.resize(blocks_.size());
    p.v.resize(blocks_.size());
    std::vector<float> k, v;
    for (std::size_t l = 0; l < blocks_.size(); ++l) {
        block(blocks_[l], x, n, mod, c, s, {}, {}, 0, horizon, op, &k, &v);
        to_half(k, p.k[l]);
        to_half(v, p.v[l]);
    }
    return p;
}

QwenImage21Dit::Prefix QwenImage21Dit::prefill_edit(
    std::span<const float> text, std::uint32_t n_text,
    std::span<const std::uint32_t> pad_rows, std::span<const float> latents,
    std::span<const Grid> grids, const backend::Ops& op) const {
    std::size_t n_lat = 0, n_pads = 0;
    for (const Grid& g : grids) {
        if (g.h == 0 || g.w == 0 || g.h % 2 != 0 || g.w % 2 != 0) {
            throw std::invalid_argument(
                "qwen image 21: an image's latent grid needs even sides");
        }
        n_lat += std::size_t{g.h} * g.w;
        n_pads += std::size_t{g.h} * g.w / 4;
    }
    if (n_text == 0 || text.size() != std::size_t{n_text} * ctx_ ||
        pad_rows.size() != n_pads ||
        latents.size() != n_lat * in_ch_ ||
        !std::is_sorted(pad_rows.begin(), pad_rows.end()) ||
        (!pad_rows.empty() && pad_rows.back() >= n_text)) {
        throw std::invalid_argument(
            "qwen image 21: prefill_edit needs the text rows, w h / 4 pad "
            "rows per image and the images' latent tokens");
    }
    // txt_in on every text row (the pads' are dropped below), img_in on
    // the latents.
    std::vector<float> tn(text.begin(), text.end());
    rms_rows(tn.data(), n_text, ctx_, txt_norm_, eps_, 1.0f);
    std::vector<float> th(std::size_t{n_text} * width_), tx(th.size());
    dense::linear(op, txt_in_.w, {}, tn, n_text, th);
    dense::gelu_tanh(th);
    dense::linear(op, txt_out_.w, {}, th, n_text, tx);
    std::vector<float> lx(n_lat * width_);
    if (n_lat != 0) {
        dense::linear(op, img_in_.w, {}, latents,
                      static_cast<std::uint32_t>(n_lat), lx);
    }

    // The joint sequence: text rows, each image's run of pads replaced by
    // its block; positions and horizons as QwenImage21Rope and the
    // block-causal mask give them.
    const std::size_t n = n_text - n_pads + n_lat;
    std::vector<float> x(n * width_);
    std::vector<std::int32_t> pos(n * 3);
    std::vector<std::uint32_t> horizon(n);
    std::size_t at = 0, pad_at = 0, lat_at = 0, img = 0;
    std::int32_t position = 0;
    for (std::uint32_t r = 0; r < n_text;) {
        if (pad_at < pad_rows.size() && pad_rows[pad_at] == r) {
            const Grid g = grids[img++];
            const std::size_t m = std::size_t{g.h} * g.w;
            for (std::size_t i = 0; i < m / 4; ++i) {
                if (pad_rows[pad_at + i] != r + i) {
                    throw std::invalid_argument(
                        "qwen image 21: an image's pad rows are split");
                }
            }
            pad_at += m / 4;
            r += static_cast<std::uint32_t>(m / 4);
            const auto h0 = static_cast<std::int32_t>(g.h - g.h / 2);
            const auto w0 = static_cast<std::int32_t>(g.w - g.w / 2);
            for (std::uint32_t y = 0; y < g.h; ++y) {
                for (std::uint32_t xx = 0; xx < g.w; ++xx, ++at, ++lat_at) {
                    std::copy_n(&lx[lat_at * width_], width_,
                                &x[at * width_]);
                    pos[at * 3] = position;
                    pos[at * 3 + 1] = static_cast<std::int32_t>(y) - h0;
                    pos[at * 3 + 2] = static_cast<std::int32_t>(xx) - w0;
                    horizon[at] = static_cast<std::uint32_t>(
                        at - (std::size_t{y} * g.w + xx) + m);
                }
            }
            position += static_cast<std::int32_t>(std::max(g.h, g.w));
            continue;
        }
        std::copy_n(&tx[std::size_t{r} * width_], width_, &x[at * width_]);
        pos[at * 3] = pos[at * 3 + 1] = pos[at * 3 + 2] = position++;
        horizon[at] = static_cast<std::uint32_t>(at + 1);
        ++at;
        ++r;
    }
    return run_prefix(std::move(x), static_cast<std::uint32_t>(n), pos,
                      horizon, static_cast<std::uint32_t>(position), op);
}

void QwenImage21Dit::step(const Prefix& p, std::span<const float> latents,
                          std::uint32_t gh, std::uint32_t gw, float t,
                          const backend::Ops& op, std::span<float> out) const {
    const std::uint32_t n = gh * gw;
    if (n == 0 || latents.size() != std::size_t{n} * in_ch_ ||
        out.size() != std::size_t{n} * out_ch_ ||
        p.k.size() != blocks_.size() || p.v.size() != blocks_.size()) {
        throw std::invalid_argument(
            "qwen image 21: step needs gh * gw latents and a prefix");
    }
    std::vector<float> x(std::size_t{n} * width_);
    dense::linear(op, img_in_.w, {}, latents, n, x);
    std::vector<float> mod, out_scale;
    modulation(t, op, mod, out_scale);
    // The block freezes the frame axis at the prefix's end and centres
    // its grid: rows -(gh - gh / 2) .. gh / 2 - 1, columns likewise.
    std::vector<std::int32_t> pos(std::size_t{n} * 3);
    const auto h0 = static_cast<std::int32_t>(gh - gh / 2);
    const auto w0 = static_cast<std::int32_t>(gw - gw / 2);
    for (std::uint32_t r = 0; r < gh; ++r) {
        for (std::uint32_t cc = 0; cc < gw; ++cc) {
            const std::size_t i = std::size_t{r} * gw + cc;
            pos[i * 3] = static_cast<std::int32_t>(p.next);
            pos[i * 3 + 1] = static_cast<std::int32_t>(r) - h0;
            pos[i * 3 + 2] = static_cast<std::int32_t>(cc) - w0;
        }
    }
    std::vector<float> c, s;
    rope(pos, n, c, s);
    // One F32 scratch of prefix + target rows serves every layer: the
    // layer's binary16 prefix widens into the first p.n rows and the
    // block writes the target's rows after them. Freed on return.
    const std::size_t pre = std::size_t{p.n} * width_;
    const std::size_t rows = pre + std::size_t{n} * width_;
    std::vector<float> kv_k(rows), kv_v(rows);
    for (std::size_t l = 0; l < blocks_.size(); ++l) {
        if (p.k[l].size() != pre || p.v[l].size() != pre) {
            throw std::invalid_argument(
                "qwen image 21: a prefix layer has the wrong size");
        }
        widen(p.k[l], std::span<float>(kv_k).first(pre));
        widen(p.v[l], std::span<float>(kv_v).first(pre));
        block(blocks_[l], x, n, mod, c, s, kv_k, kv_v, p.n, {}, op,
              nullptr, nullptr);
    }
    // norm_out: LayerNorm scaled by (1 + scale), then proj_out.
    const std::vector<float> zero(width_, 0.0f);
    std::vector<float> h(x.size());
    dense::ln_modulate(x, n, width_, eps_, zero.data(), out_scale.data(), h);
    dense::linear(op, proj_out_.w, {}, h, n, out);
}

}  // namespace locus::image
