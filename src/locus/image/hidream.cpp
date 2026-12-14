#include "locus/image/hidream.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "locus/image/dense.hpp"
#include "locus/image/tensor_read.hpp"

namespace locus::image {

namespace {

constexpr const char* kName = "hidream";

std::uint32_t key_u32(const gguf::GgufFile& g, const char* k) {
    const auto v = g.get_uint(k);
    if (!v || *v == 0) {
        throw gguf::Error(std::string(kName) + ": missing " + k);
    }
    return static_cast<std::uint32_t>(*v);
}

}  // namespace

HiDreamO1 HiDreamO1::load(const gguf::GgufFile& g,
                          const model::TransformerModel& m) {
    HiDreamO1 h;
    h.patch_ = key_u32(g, "hidream.patch_size");
    h.channels_ = key_u32(g, "hidream.channels");
    h.freq_dim_ = key_u32(g, "hidream.freq_dim");
    h.tms_ = static_cast<tok::TokenId>(key_u32(g, "hidream.timestep_token"));
    const gguf::Value* ts = g.find("hidream.timestep_scale");
    if (ts == nullptr || ts->type != gguf::ValueType::kFloat32) {
        throw gguf::Error("hidream: missing hidream.timestep_scale");
    }
    h.t_scale_ = static_cast<float>(ts->f);
    h.n_embd_ = m.hparams().n_embd;
    if (h.freq_dim_ % 2 != 0) {
        throw gguf::Error("hidream: odd hidream.freq_dim");
    }

    // A Linear [rows, cols]: BF16, Q8_0 or F32; the bias F32, optional.
    const auto lin = [&](const std::string& name, std::uint32_t rows,
                         std::uint32_t cols, bool bias) {
        const gguf::TensorInfo* ti =
            require_tensor(g, kName, name + ".weight");
        if ((ti->type != gguf::TensorType::kBF16 &&
             ti->type != gguf::TensorType::kQ8_0 &&
             ti->type != gguf::TensorType::kF32) ||
            ti->n_dims != 2 || ti->ne[0] != cols || ti->ne[1] != rows) {
            throw gguf::Error("hidream: " + name + ".weight is not " +
                              std::to_string(rows) + " x " +
                              std::to_string(cols));
        }
        Linear l;
        l.w = backend::Mat{ti->type, g.tensor_data(*ti).data(), rows, cols};
        if (bias) {
            l.b = read_floats(g, kName, name + ".bias", rows);
        }
        return l;
    };
    const std::uint32_t pd = h.patch_dim();
    const gguf::TensorInfo* x1 = require_tensor(g, kName,
                                                "hidream.x_embed1.weight");
    if (x1->n_dims != 2) {
        throw gguf::Error("hidream: x_embed1 is not 2-D");
    }
    const auto bottleneck = static_cast<std::uint32_t>(x1->ne[1]);
    const std::uint32_t e = h.n_embd_;
    h.x1_ = lin("hidream.x_embed1", bottleneck, pd, false);
    h.x2_ = lin("hidream.x_embed2", e, bottleneck, true);
    h.t1_ = lin("hidream.t_embed1", e, h.freq_dim_, true);
    h.t2_ = lin("hidream.t_embed2", e, e, true);
    h.final_ = lin("hidream.final", pd, e, true);
    return h;
}

std::vector<tok::TokenId> HiDreamO1::prompt_ids(const tok::Tokenizer& tok,
                                                std::string_view text) const {
    const std::string head = "<|im_start|>user\n";
    const std::string all =
        head + std::string(text) +
        "<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>";
    const tok::TextRange user{head.size(), head.size() + text.size()};
    auto ids = tok.encode_literal(all, false, {&user, 1});
    if (ids.empty() || ids.back() != tms_) {
        throw std::runtime_error(
            "hidream: the tokenizer has no <|tms_token|>");
    }
    return ids;
}

void HiDreamO1::timestep_embed(const backend::Ops& op, float t,
                               std::span<float> out) const {
    // TimestepEmbedder.timestep_embedding in float32: freqs =
    // exp(-ln(10000) * i / half), args = (1000 t) * freqs.
    const std::uint32_t half = freq_dim_ / 2;
    std::vector<float> s(freq_dim_);
    const float arg_t = t * t_scale_;
    for (std::uint32_t i = 0; i < half; ++i) {
        const float f = std::exp(-std::log(10000.0f) *
                                 static_cast<float>(i) /
                                 static_cast<float>(half));
        const float a = arg_t * f;
        s[i] = std::cos(a);
        s[half + i] = std::sin(a);
    }
    std::vector<float> hid(n_embd_);
    dense::linear1(op, t1_.w, t1_.b, s, hid);
    for (float& v : hid) {
        v = v / (1.0f + std::exp(-v));  // SiLU
    }
    dense::linear1(op, t2_.w, t2_.b, hid, out);
}

void HiDreamO1::prefill(const model::TransformerModel& m,
                        std::span<const tok::TokenId> prompt,
                        kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                        model::TransformerModel::Workspace& ws) const {
    if (prompt.size() < 2 || prompt.back() != tms_) {
        throw std::invalid_argument(
            "hidream: the prompt must end with the timestep token");
    }
    if (seq.n_tokens != 0) {
        throw std::invalid_argument("hidream: prefill needs an empty seq");
    }
    const auto n = static_cast<std::uint32_t>(prompt.size() - 1);
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("hidream: the KV cache is full");
    }
    // Text positions are equal on t, h and w: plain RoPE, no positions.
    m.forward_batch(prompt.first(n), cache, seq, ws, {});
}

void HiDreamO1::predict(const model::TransformerModel& m,
                        kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                        model::TransformerModel::Workspace& ws,
                        std::uint32_t prompt_len, std::uint32_t gh,
                        std::uint32_t gw, std::span<const float> z, float t,
                        std::span<float> x0) const {
    const std::uint32_t at = prompt_len == 0 ? 0 : prompt_len - 1;
    denoise(m, cache, seq, ws, prompt_len, {at, at, at}, gh, gw, {}, z, {},
            t, x0);
}

void HiDreamO1::predict_edit(const model::TransformerModel& m,
                             kv::PagedKvCache& cache,
                             kv::PagedKvCache::Seq& seq,
                             model::TransformerModel::Workspace& ws,
                             const EditPrompt& p, std::uint32_t gh,
                             std::uint32_t gw, std::span<const Grid> refs,
                             std::span<const float> z,
                             std::span<const float> ref_patches, float t,
                             std::span<float> x0) const {
    if (p.ids.empty() || p.pos.size() != p.ids.size()) {
        throw std::invalid_argument("hidream: predict_edit needs a prompt");
    }
    denoise(m, cache, seq, ws, static_cast<std::uint32_t>(p.ids.size()),
            p.pos.back(), gh, gw, refs, z, ref_patches, t, x0);
}

void HiDreamO1::denoise(const model::TransformerModel& m,
                        kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                        model::TransformerModel::Workspace& ws,
                        std::uint32_t prompt_len, model::MropePos tms,
                        std::uint32_t gh, std::uint32_t gw,
                        std::span<const Grid> refs, std::span<const float> z,
                        std::span<const float> ref_patches, float t,
                        std::span<float> x0) const {
    const std::uint32_t n_img = gh * gw;
    std::uint32_t n_ref = 0;
    for (const Grid& g : refs) {
        if (g.h == 0 || g.w == 0) {
            throw std::invalid_argument("hidream: an empty reference grid");
        }
        n_ref += g.h * g.w;
    }
    const std::uint32_t pd = patch_dim();
    const std::uint32_t base = seq.n_tokens;
    if (prompt_len == 0 || base + 1 != prompt_len || n_img == 0 ||
        z.size() != std::size_t{n_img} * pd || x0.size() != z.size() ||
        ref_patches.size() != std::size_t{n_ref} * pd) {
        throw std::invalid_argument(
            "hidream: predict needs prefill()'s seq, gh * gw patches and "
            "the references' patches");
    }
    // The timestep token, the target's patches, the references'.
    const std::uint32_t n = 1 + n_img + n_ref;
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("hidream: the KV cache is full");
    }
    const backend::Ops op = m.ops();
    const std::uint32_t e = n_embd_;

    // Input embeddings: the timestep's, then each patch's
    // x_embed2(x_embed1(patch)).
    std::vector<float> emb(std::size_t{n} * e);
    timestep_embed(op, t, {emb.data(), e});
    std::vector<float> patches(std::size_t{n_img + n_ref} * pd);
    std::copy(z.begin(), z.end(), patches.begin());
    std::copy(ref_patches.begin(), ref_patches.end(),
              patches.begin() + static_cast<std::ptrdiff_t>(z.size()));
    std::vector<float> mid(std::size_t{n_img + n_ref} * x1_.w.rows);
    dense::linear(op, x1_.w, x1_.b, patches, n_img + n_ref, mid);
    dense::linear(op, x2_.w, x2_.b, mid, n_img + n_ref,
                  {emb.data() + e, std::size_t{n_img + n_ref} * e});

    std::vector<tok::TokenId> ids(n, tms_);
    std::vector<const float*> rows(n);
    std::vector<model::MropePos> pos(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        rows[i] = emb.data() + std::size_t{i} * e;
    }
    // get_rope_index_fix_point with skipped vision starts: the target
    // at the fixed base, each reference past the previous image's
    // largest position.
    pos[0] = tms;
    std::uint32_t at = 1, s = kImageBase, h = gh, w = gw;
    for (std::size_t k = 0; k <= refs.size(); ++k) {
        if (k > 0) {
            s += std::max(h, w);  // the previous image's max, plus one
            h = refs[k - 1].h;
            w = refs[k - 1].w;
        }
        for (std::uint32_t r = 0; r < h; ++r) {
            for (std::uint32_t c = 0; c < w; ++c) {
                pos[at++] = {s, s + r, s + c};
            }
        }
    }
    std::vector<float> hidden(std::size_t{n} * e);
    m.forward_batch(ids, cache, seq, ws, hidden, false, rows, pos, true,
                    model::ChunkAttend::kBidirectional);
    seq.n_tokens = base;  // drop the step's rows; the prefix stays

    dense::linear(op, final_.w, final_.b,
                  {hidden.data() + e, std::size_t{n_img} * e}, n_img, x0);
}

HiDreamO1::EditPrompt HiDreamO1::edit_prompt(
    const tok::Tokenizer& tok, std::string_view text,
    std::span<const Grid> cond) const {
    const auto one = [&](const char* s) {
        const auto v = tok.encode_literal(s, false, {});
        if (v.size() != 1) {
            throw std::runtime_error(std::string("hidream: the tokenizer "
                                                 "has no ") + s);
        }
        return v[0];
    };
    const tok::TokenId pad = one("<|image_pad|>");
    std::string all = "<|im_start|>user\n";
    for (const Grid& g : cond) {
        if (g.h == 0 || g.w == 0) {
            throw std::invalid_argument("hidream: an empty image grid");
        }
        all += "<|vision_start|>";
        for (std::uint32_t i = 0; i < g.h * g.w; ++i) all += "<|image_pad|>";
        all += "<|vision_end|>";
    }
    const tok::TextRange user{all.size(), all.size() + text.size()};
    all += std::string(text) +
           "<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>";
    EditPrompt p;
    p.ids = tok.encode_literal(all, false, {&user, 1});
    if (p.ids.empty() || p.ids.back() != tms_) {
        throw std::runtime_error(
            "hidream: the tokenizer has no <|tms_token|>");
    }
    // Text counts up; each image's pads sit at (s, s + r, s + c), the
    // text after it past their largest position.
    p.pos.resize(p.ids.size());
    std::uint32_t next = 0;
    std::size_t img = 0;
    for (std::size_t i = 0; i < p.ids.size();) {
        if (p.ids[i] != pad) {
            p.pos[i++] = {next, next, next};
            ++next;
            continue;
        }
        if (img == cond.size()) {
            throw std::runtime_error("hidream: more image pads than images");
        }
        const Grid g = cond[img++];
        for (std::uint32_t r = 0; r < g.h; ++r) {
            for (std::uint32_t c = 0; c < g.w; ++c, ++i) {
                if (i == p.ids.size() || p.ids[i] != pad) {
                    throw std::runtime_error("hidream: an image's pads "
                                             "were split");
                }
                p.pos[i] = {next, next + r, next + c};
                p.image_rows.push_back(static_cast<std::uint32_t>(i));
            }
        }
        next += std::max(g.h, g.w);
    }
    if (img != cond.size()) {
        throw std::runtime_error("hidream: fewer image pads than images");
    }
    return p;
}

void HiDreamO1::prefill_edit(const model::TransformerModel& m,
                             const EditPrompt& p,
                             std::span<const float> embeds,
                             std::span<const float> deepstack,
                             kv::PagedKvCache& cache,
                             kv::PagedKvCache::Seq& seq,
                             model::TransformerModel::Workspace& ws) const {
    const std::size_t per = p.image_rows.size() * n_embd_;
    if (p.ids.size() < 2 || p.ids.back() != tms_ ||
        p.pos.size() != p.ids.size() || embeds.size() != per ||
        (per == 0 ? !deepstack.empty() : deepstack.size() % per != 0)) {
        throw std::invalid_argument(
            "hidream: prefill_edit needs an edit prompt, its images' "
            "embeddings and whole deepstack blocks");
    }
    if (seq.n_tokens != 0) {
        throw std::invalid_argument("hidream: prefill needs an empty seq");
    }
    const auto n = static_cast<std::uint32_t>(p.ids.size() - 1);
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("hidream: the KV cache is full");
    }
    std::vector<const float*> rows(n, nullptr);
    for (std::size_t i = 0; i < p.image_rows.size(); ++i) {
        rows[p.image_rows[i]] = embeds.data() + i * n_embd_;
    }
    // A model cut to fewer layers than deepstack blocks takes the first.
    const std::size_t k =
        per == 0 ? 0
                 : std::min<std::size_t>(deepstack.size() / per,
                                         m.hparams().n_layers);
    ws.deepstack_rows = p.image_rows;
    ws.deepstack_add = deepstack.first(k * per);
    try {
        m.forward_batch(std::span(p.ids).first(n), cache, seq, ws, {},
                        false, rows, std::span(p.pos).first(n));
    } catch (...) {
        ws.deepstack_rows = {};
        ws.deepstack_add = {};
        throw;
    }
    ws.deepstack_rows = {};
    ws.deepstack_add = {};
}

}  // namespace locus::image
