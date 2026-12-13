#include "locus/image/hidream.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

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
    const std::uint32_t n_img = gh * gw;
    const std::uint32_t pd = patch_dim();
    const std::uint32_t base = seq.n_tokens;
    if (prompt_len == 0 || base + 1 != prompt_len || n_img == 0 ||
        z.size() != std::size_t{n_img} * pd || x0.size() != z.size()) {
        throw std::invalid_argument(
            "hidream: predict needs prefill()'s seq and gh * gw patches");
    }
    const std::uint32_t n = 1 + n_img;  // the timestep token, then patches
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("hidream: the KV cache is full");
    }
    const backend::Ops op = m.ops();
    const std::uint32_t e = n_embd_;

    // Input embeddings: the timestep's, then each patch's
    // x_embed2(x_embed1(patch)).
    std::vector<float> emb(std::size_t{n} * e);
    timestep_embed(op, t, {emb.data(), e});
    std::vector<float> mid(std::size_t{n_img} * x1_.w.rows);
    dense::linear(op, x1_.w, x1_.b, z, n_img, mid);
    dense::linear(op, x2_.w, x2_.b, mid, n_img,
                  {emb.data() + e, std::size_t{n_img} * e});

    std::vector<tok::TokenId> ids(n, tms_);
    std::vector<const float*> rows(n);
    std::vector<model::MropePos> pos(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        rows[i] = emb.data() + std::size_t{i} * e;
    }
    pos[0] = {base, base, base};
    for (std::uint32_t r = 0; r < gh; ++r) {
        for (std::uint32_t c = 0; c < gw; ++c) {
            pos[1 + r * gw + c] = {kImageBase, kImageBase + r,
                                   kImageBase + c};
        }
    }
    std::vector<float> hidden(std::size_t{n} * e);
    m.forward_batch(ids, cache, seq, ws, hidden, false, rows, pos, true,
                    model::ChunkAttend::kBidirectional);
    seq.n_tokens = base;  // drop the step's rows; the prefix stays

    dense::linear(op, final_.w, final_.b,
                  {hidden.data() + e, std::size_t{n_img} * e}, n_img, x0);
}

}  // namespace locus::image
