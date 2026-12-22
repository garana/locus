// The llama arch with attention.key_length (Mistral Small 3.1: head_dim
// 128, so q is 32 * 128 = 4096 wide against n_embd 5120): a tiny model
// with q narrower than, equal to and wider than n_embd runs the same
// logits through forward, forward_batch and forward_batch_decode as a
// plain reference forward written here.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"

namespace {

constexpr std::uint32_t kE = 24, kF = 32, kV = 20, kL = 2;
constexpr std::uint32_t kHeads = 2, kKvHeads = 1;
constexpr float kEps = 1e-5f, kBase = 10000.0f;

/** One test model: its weights (row-major, [rows][cols]) and GGUF. */
struct Tiny {
    std::uint32_t hd = 0;
    std::map<std::string, std::vector<float>> w;
    std::vector<std::byte> gguf;
};

/**
 * A 2-layer llama with small pseudo-random F32 weights.
 * @param key_length 0: no attention.key_length (head_dim kE / kHeads);
 *     else that head size, written as key and value length.
 */
Tiny make_tiny(std::uint32_t key_length) {
    Tiny m;
    m.hd = key_length != 0 ? key_length : kE / kHeads;
    const std::uint32_t qd = kHeads * m.hd, kvd = kKvHeads * m.hd;
    struct T {
        std::string name;
        std::uint64_t cols, rows;
    };
    std::vector<T> ts = {{"token_embd.weight", kE, kV},
                         {"output_norm.weight", kE, 1},
                         {"output.weight", kE, kV}};
    for (std::uint32_t l = 0; l < kL; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        ts.push_back({bp + "attn_norm.weight", kE, 1});
        ts.push_back({bp + "ffn_norm.weight", kE, 1});
        ts.push_back({bp + "attn_q.weight", kE, qd});
        ts.push_back({bp + "attn_k.weight", kE, kvd});
        ts.push_back({bp + "attn_v.weight", kE, kvd});
        ts.push_back({bp + "attn_output.weight", qd, kE});
        ts.push_back({bp + "ffn_gate.weight", kE, kF});
        ts.push_back({bp + "ffn_up.weight", kE, kF});
        ts.push_back({bp + "ffn_down.weight", kF, kE});
    }
    std::uint32_t seed = 7;
    for (const auto& t : ts) {
        std::vector<float> v(t.cols * t.rows);
        std::uint32_t s = seed++ * 2654435761u + 12345u;
        const bool norm = t.name.find("norm") != std::string::npos;
        for (auto& f : v) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>(s >> 8) /
                                static_cast<float>(1u << 24) -
                            0.5f;
            f = norm ? 1.0f + 0.2f * u : 0.6f * u;
        }
        m.w[t.name] = std::move(v);
    }

    GgufBuilder b;
    b.header(ts.size(), key_length != 0 ? 11 : 9)
        .kv_string("general.architecture", "llama")
        .kv_u32("llama.embedding_length", kE)
        .kv_u32("llama.block_count", kL)
        .kv_u32("llama.attention.head_count", kHeads)
        .kv_u32("llama.attention.head_count_kv", kKvHeads)
        .kv_u32("llama.feed_forward_length", kF)
        .kv_u32("llama.context_length", 64)
        .kv_f32("llama.rope.freq_base", kBase)
        .kv_f32("llama.attention.layer_norm_rms_epsilon", kEps);
    if (key_length != 0) {
        b.kv_u32("llama.attention.key_length", key_length)
            .kv_u32("llama.attention.value_length", key_length);
    }
    std::uint64_t offset = 0;
    for (const auto& t : ts) {
        std::vector<std::uint64_t> dims = {t.cols};
        if (t.rows != 1) dims.push_back(t.rows);
        b.tensor(t.name, dims, 0 /* F32 */, offset);
        offset = (offset + t.cols * t.rows * 4 + 31) & ~31ull;
    }
    b.pad();
    for (const auto& t : ts) {
        b.raw_bytes(std::as_bytes(std::span(m.w.at(t.name))));
        b.pad();
    }
    const auto out = b.bytes();
    m.gguf.assign(out.begin(), out.end());
    return m;
}

/** y = W x for W [rows][x.size()]. */
std::vector<float> mul(const std::vector<float>& w,
                       const std::vector<float>& x) {
    const std::size_t cols = x.size(), rows = w.size() / cols;
    std::vector<float> y(rows, 0.0f);
    for (std::size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            acc += double{w[r * cols + c]} * x[c];
        }
        y[r] = static_cast<float>(acc);
    }
    return y;
}

std::vector<float> rms(const std::vector<float>& x,
                       const std::vector<float>& g) {
    double ss = 0.0;
    for (const float v : x) ss += double{v} * v;
    const auto inv = static_cast<float>(
        1.0 / std::sqrt(ss / static_cast<double>(x.size()) + kEps));
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * g[i];
    return y;
}

/** Llama's RoPE on adjacent pairs, per head of hd. */
void rope(std::vector<float>& v, std::uint32_t hd, std::uint32_t pos) {
    for (std::size_t h = 0; h < v.size() / hd; ++h) {
        for (std::uint32_t i = 0; i < hd; i += 2) {
            const double th =
                pos * std::pow(double{kBase}, -double(i) / double(hd));
            float& a = v[h * hd + i];
            float& b = v[h * hd + i + 1];
            const float x0 = a, x1 = b;
            a = static_cast<float>(x0 * std::cos(th) - x1 * std::sin(th));
            b = static_cast<float>(x0 * std::sin(th) + x1 * std::cos(th));
        }
    }
}

/** The reference: every position's logits, token-major. */
std::vector<float> reference(const Tiny& m,
                             const std::vector<std::int32_t>& toks) {
    const std::uint32_t hd = m.hd;
    std::vector<std::vector<std::vector<float>>> ks(kL), vs(kL);
    std::vector<float> all;
    for (std::uint32_t pos = 0; pos < toks.size(); ++pos) {
        const auto& emb = m.w.at("token_embd.weight");
        std::vector<float> x(emb.begin() + toks[pos] * kE,
                             emb.begin() + (toks[pos] + 1) * kE);
        for (std::uint32_t l = 0; l < kL; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            const auto xn = rms(x, m.w.at(bp + "attn_norm.weight"));
            auto q = mul(m.w.at(bp + "attn_q.weight"), xn);
            auto k = mul(m.w.at(bp + "attn_k.weight"), xn);
            const auto v = mul(m.w.at(bp + "attn_v.weight"), xn);
            rope(q, hd, pos);
            rope(k, hd, pos);
            ks[l].push_back(k);
            vs[l].push_back(v);
            std::vector<float> att(kHeads * hd, 0.0f);
            for (std::uint32_t h = 0; h < kHeads; ++h) {
                const std::uint32_t g = h / (kHeads / kKvHeads);
                std::vector<double> sc(pos + 1);
                double mx = -1e30;
                for (std::uint32_t t = 0; t <= pos; ++t) {
                    double d = 0.0;
                    for (std::uint32_t i = 0; i < hd; ++i) {
                        d += double{q[h * hd + i]} * ks[l][t][g * hd + i];
                    }
                    sc[t] = d / std::sqrt(double(hd));
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (auto& s : sc) sum += (s = std::exp(s - mx));
                for (std::uint32_t t = 0; t <= pos; ++t) {
                    for (std::uint32_t i = 0; i < hd; ++i) {
                        att[h * hd + i] += static_cast<float>(
                            sc[t] / sum * vs[l][t][g * hd + i]);
                    }
                }
            }
            const auto o = mul(m.w.at(bp + "attn_output.weight"), att);
            for (std::uint32_t i = 0; i < kE; ++i) x[i] += o[i];
            const auto fn = rms(x, m.w.at(bp + "ffn_norm.weight"));
            const auto gt = mul(m.w.at(bp + "ffn_gate.weight"), fn);
            const auto up = mul(m.w.at(bp + "ffn_up.weight"), fn);
            std::vector<float> hdn(kF);
            for (std::uint32_t i = 0; i < kF; ++i) {
                hdn[i] = gt[i] / (1.0f + std::exp(-gt[i])) * up[i];
            }
            const auto d = mul(m.w.at(bp + "ffn_down.weight"), hdn);
            for (std::uint32_t i = 0; i < kE; ++i) x[i] += d[i];
        }
        const auto lg = mul(m.w.at("output.weight"),
                            rms(x, m.w.at("output_norm.weight")));
        all.insert(all.end(), lg.begin(), lg.end());
    }
    return all;
}

void require_close(std::span<const float> got, std::span<const float> want) {
    REQUIRE(got.size() == want.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, std::abs(got[i] - want[i]));
    }
    INFO("max abs diff " << worst);
    REQUIRE(worst < 1e-4f);
}

}  // namespace

TEST_CASE("llama with attention.key_length matches a reference forward",
          "[model][llama]") {
    // 0: head_dim 12, q as wide as n_embd; 8: q 16 against 24 (as
    // Mistral Small 3.1); 16: q 32 against 24.
    const std::uint32_t key_length = GENERATE(0u, 8u, 16u);
    INFO("key_length " << key_length);
    const Tiny m = make_tiny(key_length);
    auto g = locus::gguf::GgufFile::parse(m.gguf);
    auto model = locus::model::TransformerModel::load(g);
    REQUIRE(model.hparams().head_dim == m.hd);
    const std::vector<std::int32_t> toks = {3, 17, 0, 9, 12, 5};
    const auto n = static_cast<std::uint32_t>(toks.size());
    const auto want = reference(m, toks);

    SECTION("forward, one token at a time") {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> got, lg(kV);
        for (const auto t : toks) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(t, cache, seq, ws, lg);
            got.insert(got.end(), lg.begin(), lg.end());
        }
        require_close(got, want);
    }
    SECTION("forward_batch, the prompt in one chunk") {
        REQUIRE(model.supports_batch());
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<float> got(std::size_t{n} * kV);
        std::vector<locus::tok::TokenId> ids(toks.begin(), toks.end());
        model.forward_batch(ids, cache, seq, ws, got, true);
        require_close(got, want);
    }
    SECTION("forward_batch_decode, two sequences in step") {
        REQUIRE(model.supports_batch_decode());
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq a, b;
        locus::kv::PagedKvCache::Seq* seqs[] = {&a, &b};
        std::vector<float> got_a, got_b, lg(2 * kV);
        for (const auto t : toks) {
            REQUIRE(cache.ensure_capacity(a, 1));
            REQUIRE(cache.ensure_capacity(b, 1));
            const locus::tok::TokenId step[] = {t, t};
            model.forward_batch_decode(step, cache, seqs, ws, lg);
            got_a.insert(got_a.end(), lg.begin(), lg.begin() + kV);
            got_b.insert(got_b.end(), lg.begin() + kV, lg.end());
        }
        require_close(got_a, want);
        require_close(got_b, want);
    }
}
