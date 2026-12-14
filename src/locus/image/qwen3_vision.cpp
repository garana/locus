#include "locus/image/qwen3_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/image/dense.hpp"
#include "locus/image/tensor_read.hpp"

namespace locus::image {

namespace {

constexpr const char* kKey = "qwen3vl.vision.";

/** torch.linspace(0, end, steps) in float32: the first half counts up
 *  from 0, the second half down from end, as torch's CPU kernel does. */
std::vector<float> linspace(float end, std::uint32_t steps) {
    std::vector<float> v(steps, 0.0f);
    if (steps < 2) return v;
    const float step = end / static_cast<float>(steps - 1);
    const std::uint32_t half = steps / 2;
    for (std::uint32_t i = 0; i < steps; ++i) {
        v[i] = i < half ? step * static_cast<float>(i)
                        : end - step * static_cast<float>(steps - i - 1);
    }
    return v;
}

}  // namespace

bool Qwen3Vision::present(const gguf::GgufFile& g) {
    return g.get_uint(std::string(kKey) + "block_count").has_value();
}

Qwen3Vision Qwen3Vision::load(const gguf::GgufFile& g) {
    Qwen3Vision v;
    auto u = [&](const char* k) -> std::uint32_t {
        const auto x = g.get_uint(std::string(kKey) + k);
        if (!x || *x == 0) {
            throw gguf::Error(std::string("qwen3 vision: missing ") + kKey +
                              k);
        }
        return static_cast<std::uint32_t>(*x);
    };
    const std::uint32_t layers = u("block_count");
    v.width_ = u("embedding_length");
    v.ffn_ = u("feed_forward_length");
    v.heads_ = u("attention.head_count");
    v.patch_ = u("patch_size");
    v.frames_ = u("temporal_patch_size");
    v.merge_ = u("spatial_merge_size");
    v.out_ = u("projection_dim");
    const std::uint32_t npos = u("position_count");
    v.grid_ = static_cast<std::uint32_t>(std::lround(std::sqrt(npos)));
    const gguf::Value* eps =
        g.find(std::string(kKey) + "attention.layer_norm_epsilon");
    if (eps == nullptr || eps->type != gguf::ValueType::kFloat32) {
        throw gguf::Error("qwen3 vision: missing layer_norm_epsilon");
    }
    v.eps_ = static_cast<float>(eps->f);
    const std::pair<const char*, float*> norms[] = {{"image_mean", v.mean_},
                                                    {"image_std", v.std_}};
    for (const auto& [key, dst] : norms) {
        const auto* a = g.get_array(std::string(kKey) + key);
        if (a == nullptr || a->size() != 3) {
            throw gguf::Error(std::string("qwen3 vision: missing ") + key);
        }
        for (int c = 0; c < 3; ++c) {
            dst[c] = static_cast<float>((*a)[c].f);
        }
    }
    // A tower cut before its first deepstack block has none (the
    // converter's empty array may be absent).
    const auto* ds = g.get_array(std::string(kKey) + "deepstack_layers");
    static const std::vector<gguf::Value> kNone;
    for (const auto& e : ds != nullptr ? *ds : kNone) {
        const std::int64_t i = e.type == gguf::ValueType::kInt32 ||
                                       e.type == gguf::ValueType::kInt64
                                   ? e.i
                                   : static_cast<std::int64_t>(e.u);
        // Increasing, so the features come out in the order the blocks
        // give them.
        if (i < 0 || i >= layers ||
            (!v.ds_layers_.empty() && i <= v.ds_layers_.back())) {
            throw gguf::Error("qwen3 vision: deepstack layers must increase "
                              "within the blocks");
        }
        v.ds_layers_.push_back(static_cast<std::uint32_t>(i));
    }
    const std::uint32_t hd = v.width_ / v.heads_;
    if (v.width_ % v.heads_ != 0 || hd % 4 != 0 || hd / 2 > 256 ||
        v.grid_ * v.grid_ != npos) {
        throw gguf::Error("qwen3 vision: inconsistent sizes");
    }
    // The reference's Qwen3VLVisionRotaryEmbedding(hd / 2) table:
    // 1 / 10000^(2j / (hd / 2)), in float32 as torch computes it.
    const float dim = static_cast<float>(hd / 2);
    for (std::uint32_t j = 0; j < hd / 4; ++j) {
        v.inv_freq_.push_back(
            1.0f / std::pow(10000.0f, static_cast<float>(2 * j) / dim));
    }

    const auto info = [&](const std::string& name) {
        return require_tensor(g, "qwen3 vision", name);
    };
    const auto f32 = [&](const std::string& name, std::size_t n) {
        const gguf::TensorInfo* ti = info(name);
        if (ti->type != gguf::TensorType::kF32 || ti->nelements() != n) {
            throw gguf::Error("qwen3 vision: " + name + " must be F32 with " +
                              std::to_string(n) + " values");
        }
        const auto bytes = g.tensor_data(*ti);
        return std::span<const float>(
            reinterpret_cast<const float*>(bytes.data()), n);
    };
    const auto mat = [&](const std::string& name, std::uint32_t rows,
                         std::uint32_t cols) {
        const gguf::TensorInfo* ti = info(name);
        if (ti->ne[0] != cols || ti->ne[1] != rows || ti->n_dims != 2) {
            throw gguf::Error("qwen3 vision: " + name + " is not " +
                              std::to_string(rows) + " x " +
                              std::to_string(cols));
        }
        return backend::Mat{ti->type, g.tensor_data(*ti).data(), rows, cols};
    };
    const auto linear = [&](const std::string& p, std::uint32_t rows,
                            std::uint32_t cols) {
        return Linear{mat(p + ".weight", rows, cols), f32(p + ".bias", rows)};
    };
    const auto norm = [&](const std::string& p, std::uint32_t n) {
        return Norm{f32(p + ".weight", n), f32(p + ".bias", n)};
    };

    const std::uint32_t w = v.width_;
    const gguf::TensorInfo* pw = info("v.patch_embed.proj.weight");
    if (pw->type != gguf::TensorType::kF32) {
        throw gguf::Error("qwen3 vision: the patch conv must be F32");
    }
    v.patch_mat_ = mat("v.patch_embed.proj.weight", w, v.patch_dim());
    v.patch_b_ = f32("v.patch_embed.proj.bias", w);
    v.pos_ = f32("v.pos_embed.weight", std::size_t{npos} * w);
    for (std::uint32_t i = 0; i < layers; ++i) {
        const std::string b = "v.blocks." + std::to_string(i) + ".";
        Block k;
        k.n1 = norm(b + "norm1", w);
        k.n2 = norm(b + "norm2", w);
        k.qkv = linear(b + "attn.qkv", 3 * w, w);
        k.proj = linear(b + "attn.proj", w, w);
        k.fc1 = linear(b + "mlp.linear_fc1", v.ffn_, w);
        k.fc2 = linear(b + "mlp.linear_fc2", w, v.ffn_);
        v.blocks_.push_back(k);
    }
    const std::uint32_t mw = w * v.merge_ * v.merge_;
    const auto merger = [&](const std::string& p, std::uint32_t norm_w) {
        return Merger{norm(p + ".norm", norm_w),
                      linear(p + ".linear_fc1", mw, mw),
                      linear(p + ".linear_fc2", v.out_, mw)};
    };
    for (std::size_t j = 0; j < v.ds_layers_.size(); ++j) {
        v.ds_mergers_.push_back(
            merger("v.deepstack_merger_list." + std::to_string(j), mw));
    }
    v.merger_ = merger("v.merger", w);
    return v;
}

std::vector<float> Qwen3Vision::patches(std::span<const std::uint8_t> rgb,
                                        std::uint32_t h,
                                        std::uint32_t w) const {
    const std::uint32_t unit = patch_ * merge_, p = patch_;
    if (h == 0 || w == 0 || h % unit != 0 || w % unit != 0 ||
        rgb.size() != std::size_t{h} * w * 3) {
        throw std::invalid_argument(
            "qwen3 vision: need h x w RGB, sides multiples of " +
            std::to_string(unit));
    }
    const std::uint32_t gh = h / p, gw = w / p;
    const std::size_t pp = std::size_t{p} * p;
    std::vector<float> out(std::size_t{gh} * gw * patch_dim());
    std::size_t n = 0;
    for (std::uint32_t by = 0; by < gh / merge_; ++by) {
        for (std::uint32_t bx = 0; bx < gw / merge_; ++bx) {
            for (std::uint32_t my = 0; my < merge_; ++my) {
                for (std::uint32_t mx = 0; mx < merge_; ++mx, ++n) {
                    const std::uint32_t py = by * merge_ + my;
                    const std::uint32_t px = bx * merge_ + mx;
                    float* dst = &out[n * patch_dim()];
                    for (std::uint32_t c = 0; c < 3; ++c) {
                        for (std::uint32_t i = 0; i < p; ++i) {
                            for (std::uint32_t j = 0; j < p; ++j) {
                                const std::size_t s =
                                    (std::size_t{py * p + i} * w + px * p +
                                     j) * 3 + c;
                                // The processor's rescale and normalize,
                                // in float32.
                                const float x =
                                    static_cast<float>(rgb[s]) / 255.0f;
                                const float y = (x - mean_[c]) / std_[c];
                                for (std::uint32_t f = 0; f < frames_; ++f) {
                                    dst[(c * frames_ + f) * pp + i * p + j] =
                                        y;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

void Qwen3Vision::rope(float* t, std::uint32_t y, std::uint32_t x) const {
    const std::uint32_t hd = width_ / heads_, half = hd / 2,
                        quarter = hd / 4;
    // rot_pos_emb: the first quarter of the pairs turns with the row,
    // the second with the column; pair i is (i, i + hd / 2), as
    // rotate_half.
    float cs[256], sn[256];
    for (std::uint32_t i = 0; i < half; ++i) {
        const float a = i < quarter
                            ? static_cast<float>(y) * inv_freq_[i]
                            : static_cast<float>(x) * inv_freq_[i - quarter];
        cs[i] = std::cos(a);
        sn[i] = std::sin(a);
    }
    for (std::uint32_t h = 0; h < heads_; ++h) {
        float* b = t + std::size_t{h} * hd;
        for (std::uint32_t i = 0; i < half; ++i) {
            const float lo = b[i], hi = b[i + half];
            b[i] = lo * cs[i] - hi * sn[i];
            b[i + half] = hi * cs[i] + lo * sn[i];
        }
    }
}

void Qwen3Vision::merge(const Merger& m, std::span<const float> rows,
                        std::uint32_t n, const backend::Ops& op,
                        std::vector<float>& out) const {
    const std::uint32_t mw = width_ * merge_ * merge_;
    std::vector<float> a(std::size_t{n} * mw);
    dense::linear(op, m.fc1.w, m.fc1.b, rows, n, a);
    dense::gelu(a);
    out.assign(std::size_t{n} * out_, 0.0f);
    dense::linear(op, m.fc2.w, m.fc2.b, a, n, out);
}

Qwen3Vision::Encoded Qwen3Vision::encode(std::span<const float> patches,
                                         std::uint32_t gh, std::uint32_t gw,
                                         const backend::Ops& op) const {
    if (gh == 0 || gw == 0 || gh % merge_ != 0 || gw % merge_ != 0 ||
        patches.size() != std::size_t{gh} * gw * patch_dim()) {
        throw std::invalid_argument("qwen3 vision: need gh x gw patches");
    }
    const std::uint32_t n = gh * gw, w = width_, hd = w / heads_;
    const std::uint32_t unit = merge_ * merge_, nt = n / unit,
                        mw = w * unit;
    std::vector<float> x(std::size_t{n} * w);
    dense::linear(op, patch_mat_, patch_b_, patches, n, x);

    // Each token's patch row and column, in merge order.
    std::vector<std::uint32_t> py(n), px(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::uint32_t g = t / unit, m = t % unit;
        py[t] = g / (gw / merge_) * merge_ + m / merge_;
        px[t] = g % (gw / merge_) * merge_ + m % merge_;
    }
    // fast_pos_embed_interpolate: the grid_ x grid_ learned positions,
    // bilinear at linspace(0, grid_ - 1, side) on each axis.
    {
        const float last = static_cast<float>(grid_ - 1);
        const auto hs = linspace(last, gh), ws = linspace(last, gw);
        dense::parallel(n, [&](std::size_t t) {
            const float hi = hs[py[t]], wi = ws[px[t]];
            const auto h0 = static_cast<std::uint32_t>(hi);
            const auto w0 = static_cast<std::uint32_t>(wi);
            const std::uint32_t h1 = std::min(h0 + 1, grid_ - 1);
            const std::uint32_t w1 = std::min(w0 + 1, grid_ - 1);
            const float dh = hi - static_cast<float>(h0);
            const float dw = wi - static_cast<float>(w0);
            const std::uint32_t idx[4] = {h0 * grid_ + w0, h0 * grid_ + w1,
                                          h1 * grid_ + w0, h1 * grid_ + w1};
            const float wt[4] = {(1 - dh) * (1 - dw), (1 - dh) * dw,
                                 dh * (1 - dw), dh * dw};
            float* dst = &x[t * w];
            for (std::uint32_t c = 0; c < w; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    s += pos_[std::size_t{idx[k]} * w + c] * wt[k];
                }
                dst[c] += s;
            }
        });
    }

    Encoded out;
    std::vector<float> h(std::size_t{n} * w), qkv(std::size_t{n} * 3 * w),
        q(h.size()), k(h.size()), v(h.size()), att(h.size()), o(h.size()),
        f(std::size_t{n} * ffn_);
    for (std::size_t li = 0; li < blocks_.size(); ++li) {
        const Block& b = blocks_[li];
        // x += proj(attention(rope(q), rope(k), v)) over LayerNorm(x)
        dense::layer_norm(x, n, w, b.n1.g, b.n1.b, eps_, h);
        dense::linear(op, b.qkv.w, b.qkv.b, h, n, qkv);
        dense::parallel(n, [&](std::size_t t) {
            const float* s = &qkv[t * 3 * w];
            std::memcpy(&q[t * w], s, w * sizeof(float));
            std::memcpy(&k[t * w], s + w, w * sizeof(float));
            std::memcpy(&v[t * w], s + 2 * w, w * sizeof(float));
            rope(&q[t * w], py[t], px[t]);
            rope(&k[t * w], py[t], px[t]);
        });
        dense::attention(op, q, n, k, v, n, heads_, hd, att);
        dense::linear(op, b.proj.w, b.proj.b, att, n, o);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        // x += fc2(gelu_tanh(fc1(h))) over LayerNorm(x)
        dense::layer_norm(x, n, w, b.n2.g, b.n2.b, eps_, h);
        dense::linear(op, b.fc1.w, b.fc1.b, h, n, f);
        dense::gelu_tanh(f);
        dense::linear(op, b.fc2.w, b.fc2.b, f, n, o);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += o[i];

        for (std::size_t j = 0; j < ds_layers_.size(); ++j) {
            if (ds_layers_[j] != li) continue;
            // j == out.deepstack.size(): the layers increase.
            // The post-shuffle norm: each 2 x 2 group (contiguous in
            // merge order) is one row, normalized over all of it.
            const Merger& m = ds_mergers_[j];
            std::vector<float> rows(std::size_t{nt} * mw);
            dense::layer_norm(x, nt, mw, m.norm.g, m.norm.b, eps_, rows);
            out.deepstack.emplace_back();
            merge(m, rows, nt, op, out.deepstack.back());
        }
    }
    // The final merger normalizes each patch, then joins the groups.
    dense::layer_norm(x, n, w, merger_.norm.g, merger_.norm.b, eps_, h);
    merge(merger_, h, nt, op, out.embeds);
    return out;
}

}  // namespace locus::image
