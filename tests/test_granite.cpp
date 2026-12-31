// The granite arch (IBM Granite 3.x dense, i#1900): llama plus four
// scales from the GGUF. A tiny model with scales far from 1 runs the
// same logits through forward, forward_batch and forward_batch_decode as
// a plain reference forward written here, which applies each scale by
// hand: the embedding times embedding_scale, each attention and FFN
// output times residual_scale before its residual add, attention.scale
// as the score scale and the logits divided by logit_scale.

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
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"

namespace {

constexpr std::uint32_t kE = 24, kF = 32, kV = 20, kL = 2;
constexpr std::uint32_t kHeads = 4, kKvHeads = 2, kHd = kE / kHeads;
constexpr float kEps = 1e-5f, kBase = 10000.0f;

/** The four granite scales, far from 1 so a missed multiply shows. */
struct Scales {
    float embd = 12.0f;
    float residual = 0.22f;
    float attention = 0.0625f;  // 1 / 16, not 1 / sqrt(6)
    float logit = 8.0f;
};

/** One test model: its weights (row-major, [rows][cols]) and GGUF. */
struct Tiny {
    std::map<std::string, std::vector<float>> w;
    std::vector<std::byte> gguf;
};

/**
 * A 2-layer granite model with small pseudo-random F32 weights.
 * @param sc The scales written to the GGUF.
 * @param skip A granite key to leave out ("" for none).
 */
Tiny make_tiny(const Scales& sc, const std::string& skip = "") {
    Tiny m;
    constexpr std::uint32_t qd = kHeads * kHd, kvd = kKvHeads * kHd;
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
    std::uint32_t seed = 11;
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

    const std::vector<std::pair<std::string, float>> keys = {
        {"granite.embedding_scale", sc.embd},
        {"granite.residual_scale", sc.residual},
        {"granite.attention.scale", sc.attention},
        {"granite.logit_scale", sc.logit}};
    std::uint64_t n_kv = 9;
    for (const auto& k : keys) {
        n_kv += k.first != skip;
    }
    GgufBuilder b;
    b.header(ts.size(), n_kv)
        .kv_string("general.architecture", "granite")
        .kv_u32("granite.embedding_length", kE)
        .kv_u32("granite.block_count", kL)
        .kv_u32("granite.attention.head_count", kHeads)
        .kv_u32("granite.attention.head_count_kv", kKvHeads)
        .kv_u32("granite.feed_forward_length", kF)
        .kv_u32("granite.context_length", 64)
        .kv_f32("granite.rope.freq_base", kBase)
        .kv_f32("granite.attention.layer_norm_rms_epsilon", kEps);
    for (const auto& k : keys) {
        if (k.first != skip) {
            b.kv_f32(k.first, k.second);
        }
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

/** Llama's RoPE on adjacent pairs, per head of kHd. */
void rope(std::vector<float>& v, std::uint32_t pos) {
    for (std::size_t h = 0; h < v.size() / kHd; ++h) {
        for (std::uint32_t i = 0; i < kHd; i += 2) {
            const double th =
                pos * std::pow(double{kBase}, -double(i) / double(kHd));
            float& a = v[h * kHd + i];
            float& b = v[h * kHd + i + 1];
            const float x0 = a, x1 = b;
            a = static_cast<float>(x0 * std::cos(th) - x1 * std::sin(th));
            b = static_cast<float>(x0 * std::sin(th) + x1 * std::cos(th));
        }
    }
}

/** The reference: every position's logits, token-major. */
std::vector<float> reference(const Tiny& m, const Scales& sc,
                             const std::vector<std::int32_t>& toks) {
    std::vector<std::vector<std::vector<float>>> ks(kL), vs(kL);
    std::vector<float> all;
    for (std::uint32_t pos = 0; pos < toks.size(); ++pos) {
        const auto& emb = m.w.at("token_embd.weight");
        std::vector<float> x(emb.begin() + toks[pos] * kE,
                             emb.begin() + (toks[pos] + 1) * kE);
        for (float& v : x) v *= sc.embd;
        for (std::uint32_t l = 0; l < kL; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            const auto xn = rms(x, m.w.at(bp + "attn_norm.weight"));
            auto q = mul(m.w.at(bp + "attn_q.weight"), xn);
            auto k = mul(m.w.at(bp + "attn_k.weight"), xn);
            const auto v = mul(m.w.at(bp + "attn_v.weight"), xn);
            rope(q, pos);
            rope(k, pos);
            ks[l].push_back(k);
            vs[l].push_back(v);
            std::vector<float> att(kHeads * kHd, 0.0f);
            for (std::uint32_t h = 0; h < kHeads; ++h) {
                const std::uint32_t g = h / (kHeads / kKvHeads);
                std::vector<double> s(pos + 1);
                double mx = -1e30;
                for (std::uint32_t t = 0; t <= pos; ++t) {
                    double d = 0.0;
                    for (std::uint32_t i = 0; i < kHd; ++i) {
                        d += double{q[h * kHd + i]} * ks[l][t][g * kHd + i];
                    }
                    s[t] = d * sc.attention;
                    mx = std::max(mx, s[t]);
                }
                double sum = 0.0;
                for (auto& e : s) sum += (e = std::exp(e - mx));
                for (std::uint32_t t = 0; t <= pos; ++t) {
                    for (std::uint32_t i = 0; i < kHd; ++i) {
                        att[h * kHd + i] += static_cast<float>(
                            s[t] / sum * vs[l][t][g * kHd + i]);
                    }
                }
            }
            const auto o = mul(m.w.at(bp + "attn_output.weight"), att);
            for (std::uint32_t i = 0; i < kE; ++i) x[i] += sc.residual * o[i];
            const auto fn = rms(x, m.w.at(bp + "ffn_norm.weight"));
            const auto gt = mul(m.w.at(bp + "ffn_gate.weight"), fn);
            const auto up = mul(m.w.at(bp + "ffn_up.weight"), fn);
            std::vector<float> hdn(kF);
            for (std::uint32_t i = 0; i < kF; ++i) {
                hdn[i] = gt[i] / (1.0f + std::exp(-gt[i])) * up[i];
            }
            const auto d = mul(m.w.at(bp + "ffn_down.weight"), hdn);
            for (std::uint32_t i = 0; i < kE; ++i) x[i] += sc.residual * d[i];
        }
        auto lg = mul(m.w.at("output.weight"),
                      rms(x, m.w.at("output_norm.weight")));
        for (float& v : lg) v /= sc.logit;
        all.insert(all.end(), lg.begin(), lg.end());
    }
    return all;
}

void require_close(std::span<const float> got, std::span<const float> want,
                   float tol = 1e-4f) {
    REQUIRE(got.size() == want.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, std::abs(got[i] - want[i]));
    }
    INFO("max abs diff " << worst);
    REQUIRE(worst < tol);
}

/** Every position's logits from forward, one token at a time. */
std::vector<float> run_forward(const locus::model::TransformerModel& model,
                               const std::vector<std::int32_t>& toks) {
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> got, lg(kV);
    for (const auto t : toks) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, lg);
        got.insert(got.end(), lg.begin(), lg.end());
    }
    return got;
}

const std::vector<std::int32_t> kToks = {3, 17, 0, 9, 12, 5};

}  // namespace

TEST_CASE("granite loads its four scales", "[model][granite]") {
    const Scales sc;
    const Tiny m = make_tiny(sc);
    auto g = locus::gguf::GgufFile::parse(m.gguf);
    const auto model = locus::model::TransformerModel::load(g);
    const auto& hp = model.hparams();
    CHECK(hp.embd_scale == sc.embd);
    CHECK(hp.residual_scale == sc.residual);
    CHECK(hp.kq_scale == sc.attention);
    CHECK(hp.logit_scale == 1.0f / sc.logit);
    // The GPU full forwards apply neither the embedding nor the residual
    // scale, so they decline the model (it runs per op).
    REQUIRE(hp.gpu_scales_why_not() != nullptr);
    CHECK_FALSE(locus::backend::vulkan_hparams_supported(hp));
}

TEST_CASE("granite refuses a file without one of its scales",
          "[model][granite]") {
    const std::string key = GENERATE(
        std::string("granite.embedding_scale"),
        std::string("granite.residual_scale"),
        std::string("granite.attention.scale"),
        std::string("granite.logit_scale"));
    INFO(key);
    const Tiny m = make_tiny(Scales{}, key);
    auto g = locus::gguf::GgufFile::parse(m.gguf);
    REQUIRE_THROWS_AS(locus::model::TransformerModel::load(g),
                      locus::gguf::Error);
}

TEST_CASE("granite matches a reference forward with its scales",
          "[model][granite]") {
    const Scales sc;
    const Tiny m = make_tiny(sc);
    auto g = locus::gguf::GgufFile::parse(m.gguf);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(locus::backend::best_backend());
    const auto n = static_cast<std::uint32_t>(kToks.size());
    const auto want = reference(m, sc, kToks);

    SECTION("forward, one token at a time") {
        require_close(run_forward(model, kToks), want);
    }
    SECTION("forward_batch, the prompt in one chunk") {
        REQUIRE(model.supports_batch());
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<float> got(std::size_t{n} * kV);
        std::vector<locus::tok::TokenId> ids(kToks.begin(), kToks.end());
        model.forward_batch(ids, cache, seq, ws, got, true);
        require_close(got, want);
    }
    SECTION("forward_batch, the last position's logits only") {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<float> got(kV);
        std::vector<locus::tok::TokenId> ids(kToks.begin(), kToks.end());
        model.forward_batch(ids, cache, seq, ws, got, false);
        require_close(got, std::span(want).last(kV));
    }
    SECTION("forward_batch_decode, two sequences in step") {
        REQUIRE(model.supports_batch_decode());
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq a, b;
        locus::kv::PagedKvCache::Seq* seqs[] = {&a, &b};
        std::vector<float> got_a, got_b, lg(2 * kV);
        for (const auto t : kToks) {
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

// Each GPU backend that this host has: its full forward declines the
// model, and the per-op path (matvecs on the GPU) matches the reference.
TEST_CASE("granite runs per op on a GPU backend",
          "[model][granite][cuda][vulkan][metal]") {
    const std::string name = GENERATE(std::string("cuda"),
                                      std::string("vulkan"),
                                      std::string("metal"));
    INFO(name);
    const auto* be = locus::backend::find_backend(name);
    if (be == nullptr || !be->available) {
        SKIP("no usable " + name + " device");
    }
    const Scales sc;
    const Tiny m = make_tiny(sc);
    auto g = locus::gguf::GgufFile::parse(m.gguf);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*be);
    if (name == "cuda") {
        CHECK_FALSE(model.cuda_forward_on());
    } else if (name == "vulkan") {
        CHECK_FALSE(locus::backend::vulkan_forward_supported(model));
    } else {
        CHECK(model.metal_forward_why_not().find("granite") !=
              std::string::npos);
    }
    require_close(run_forward(model, kToks), reference(m, sc, kToks),
                  2e-3f);
}
