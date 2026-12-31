// i#1901: the gpt-oss arch on a tiny synthetic GGUF with the real tensor
// names and metadata keys (llama.cpp's converter), against a
// double-precision reference written from llama.cpp's
// llama_model_openai_moe graph: q / k / v / output biases, NEOX YaRN
// rope, attention sinks, sliding-window and global layers, the biased
// router with a softmax over its top k, and biased experts with the
// clamped SwiGLU. The experts run as F32 and as MXFP4.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/backend/mxfp4.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/arch.hpp"
#include "locus/model/transformer.hpp"

using locus::model::TransformerModel;

namespace {

/** Deterministic small pseudo-random values in [-0.5, 0.5]. */
std::vector<float> weights(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    std::uint32_t s = seed * 2654435761u + 12345u;
    for (auto& f : v) {
        s = s * 1664525u + 1013904223u;
        f = static_cast<float>(s >> 8) / static_cast<float>(1u << 24) -
            0.5f;
    }
    return v;
}

// Three layers: 0 and 2 slide (window 3), 1 is global. embd 64, 4 q /
// 2 kv heads of 8, 6 experts (top 3) of width 32, vocab 32. YaRN
// factor 4 from 16 positions. The widths are multiples of 32, so the
// experts can be MXFP4.
constexpr std::uint32_t kE = 64, kH = 4, kKv = 2, kHd = 8, kNe = 6;
constexpr std::uint32_t kUsed = 3, kFfe = 32, kV = 32, kL = 3;
constexpr std::uint32_t kWin = 3, kCtxOrig = 16;
constexpr float kEps = 1e-5f, kBase = 10000.0f, kFactor = 4.0f;

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> data;  // the values (MXFP4: decoded)
    std::uint32_t type = 0;   // GGUF type: 0 F32, 39 MXFP4
    std::vector<std::byte> raw;  // MXFP4 blocks
};

/** @returns n weights as MXFP4 blocks (random codes, E8M0 e0 or
 *  e0 + 1: largest values 12 x 2^(e0 - 128) or twice that) and, in
 *  vals, their values. */
std::vector<std::byte> mxfp4(std::size_t n, std::uint32_t seed, int e0,
                             std::vector<float>& vals) {
    using locus::backend::kMxfp4Values;
    using locus::backend::mxfp4_scale;
    std::vector<std::byte> out(n / 32 * locus::backend::kMxfp4BlockBytes);
    vals.assign(n, 0.0f);
    std::uint32_t s = seed * 2246822519u + 7u;
    auto next = [&] {
        s = s * 1664525u + 1013904223u;
        return s >> 24;
    };
    for (std::size_t b = 0; b < n / 32; ++b) {
        std::byte* blk = out.data() + b * locus::backend::kMxfp4BlockBytes;
        const auto e = static_cast<std::uint8_t>(e0 + (next() & 1));
        blk[0] = static_cast<std::byte>(e);
        const float d = mxfp4_scale(e);
        for (int i = 0; i < 16; ++i) {
            const std::uint32_t lo = next() & 15, hi = next() & 15;
            blk[1 + i] = static_cast<std::byte>(lo | hi << 4);
            vals[b * 32 + i] = d * kMxfp4Values[lo];
            vals[b * 32 + i + 16] = d * kMxfp4Values[hi];
        }
    }
    return out;
}

/** The model's tensors; norms near 1, gate and up projections wide
 *  enough that the SwiGLU clamps at 7 bite, sinks about +-2. */
std::vector<Tensor> make_tensors(bool mx) {
    std::vector<Tensor> ts;
    std::uint32_t seed = 1;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims,
                   float scale = 1.0f, float shift = 0.0f) {
        std::size_t n = 1;
        for (auto d : dims) n *= d;
        auto v = weights(n, seed++);
        for (auto& f : v) f = f * scale + shift;
        ts.push_back({std::move(name), std::move(dims), std::move(v), 0, {}});
    };
    // MXFP4: e0 puts the mean magnitude near the F32 one (codes average
    // 4.5 x 2^(e - 128)).
    auto add_exps = [&](std::string name, std::vector<std::uint64_t> dims,
                        float scale, int e0) {
        if (!mx) {
            add(std::move(name), std::move(dims), scale);
            return;
        }
        Tensor t{std::move(name), std::move(dims), {}, 39, {}};
        t.raw = mxfp4(t.dims[0] * t.dims[1] * t.dims[2], seed++, e0,
                      t.data);
        ts.push_back(std::move(t));
    };
    add("token_embd.weight", {kE, kV}, 2.0f);
    add("output.weight", {kE, kV});
    add("output_norm.weight", {kE}, 0.4f, 1.0f);
    for (std::uint32_t l = 0; l < kL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        add(b + "attn_norm.weight", {kE}, 0.4f, 1.0f);
        add(b + "attn_q.weight", {kE, kH * kHd});
        add(b + "attn_k.weight", {kE, kKv * kHd});
        add(b + "attn_v.weight", {kE, kKv * kHd});
        add(b + "attn_output.weight", {kH * kHd, kE});
        add(b + "attn_q.bias", {kH * kHd});
        add(b + "attn_k.bias", {kKv * kHd});
        add(b + "attn_v.bias", {kKv * kHd});
        add(b + "attn_output.bias", {kE});
        add(b + "attn_sinks.weight", {kH}, 4.0f);
        add(b + "post_attention_norm.weight", {kE}, 0.4f, 1.0f);
        add(b + "ffn_gate_inp.weight", {kE, kNe}, 2.0f);
        add(b + "ffn_gate_inp.bias", {kNe}, 2.0f);
        add_exps(b + "ffn_gate_exps.weight", {kE, kFfe, kNe}, 4.0f, 125);
        add_exps(b + "ffn_up_exps.weight", {kE, kFfe, kNe}, 4.0f, 125);
        add_exps(b + "ffn_down_exps.weight", {kFfe, kE, kNe}, 0.5f, 122);
        add(b + "ffn_gate_exps.bias", {kFfe, kNe}, 4.0f);
        add(b + "ffn_up_exps.bias", {kFfe, kNe}, 4.0f);
        add(b + "ffn_down_exps.bias", {kE, kNe});
    }
    return ts;
}

/** How the GGUF gives the sliding layers. */
enum class Pattern { kNone, kPeriod3, kArray };

std::vector<std::byte> build_image(const std::vector<Tensor>& ts,
                                   Pattern pat = Pattern::kNone) {
    const std::string p = "gpt-oss.";
    GgufBuilder g;
    g.header(ts.size(), pat == Pattern::kNone ? 18 : 19)
        .kv_string("general.architecture", "gpt-oss")
        .kv_u32(p + "embedding_length", kE)
        .kv_u32(p + "block_count", kL)
        .kv_u32(p + "attention.head_count", kH)
        .kv_u32(p + "attention.head_count_kv", kKv)
        .kv_u32(p + "context_length", 64)
        .kv_f32(p + "attention.layer_norm_rms_epsilon", kEps)
        .kv_f32(p + "rope.freq_base", kBase)
        .kv_u32(p + "expert_count", kNe)
        .kv_u32(p + "expert_used_count", kUsed)
        .kv_u32(p + "attention.key_length", kHd)
        .kv_u32(p + "attention.value_length", kHd)
        .kv_u32(p + "expert_feed_forward_length", kFfe)
        .kv_u32(p + "feed_forward_length", kFfe)
        .kv_u32(p + "attention.sliding_window", kWin)
        .kv_string(p + "rope.scaling.type", "yarn")
        .kv_f32(p + "rope.scaling.factor", kFactor)
        .kv_u32(p + "rope.scaling.original_context_length", kCtxOrig);
    if (pat == Pattern::kPeriod3) {
        g.kv_u32(p + "attention.sliding_window_pattern", 3);
    } else if (pat == Pattern::kArray) {
        // An array (GGUF type 9) of bools (7): only layer 1 slides.
        g.str(p + "attention.sliding_window_pattern").u32(9).u32(7).u64(kL);
        for (std::uint32_t l = 0; l < kL; ++l) g.u8(l == 1 ? 1 : 0);
    }
    auto bytes_of = [](const Tensor& t) {
        return t.type == 39 ? t.raw.size() : t.data.size() * 4;
    };
    std::uint64_t offset = 0;
    for (const auto& t : ts) {
        g.tensor(t.name, t.dims, t.type, offset);
        offset = (offset + bytes_of(t) + 31) & ~31ull;
    }
    g.pad();
    for (const auto& t : ts) {
        if (t.type == 39) {
            g.raw_bytes(t.raw);
        } else {
            for (float v : t.data) g.f32(v);
        }
        while (g.bytes().size() % 32 != 0) g.zeros(1);
    }
    auto span = g.bytes();
    return {span.begin(), span.end()};
}

/** The reference, in double: llama.cpp's graph written out. */
class Reference {
  public:
    explicit Reference(const std::vector<Tensor>& ts) {
        for (const auto& t : ts) w_[t.name] = &t.data;
    }

    /** @returns The logits after each of `toks`. */
    std::vector<std::vector<double>> run(const std::vector<int>& toks) {
        const std::size_t kvd = kKv * kHd;
        std::vector<std::vector<std::vector<double>>> kc(kL), vc(kL);
        std::vector<std::vector<double>> out;
        for (std::size_t pos = 0; pos < toks.size(); ++pos) {
            std::vector<double> x(kE);
            for (std::uint32_t i = 0; i < kE; ++i) {
                x[i] = at("token_embd.weight")[toks[pos] * kE + i];
            }
            for (std::uint32_t l = 0; l < kL; ++l) {
                const std::string b = "blk." + std::to_string(l) + ".";
                const bool swa = l % 2 == 0;
                auto h = rms(x, at(b + "attn_norm.weight"));
                auto q = mv(at(b + "attn_q.weight"), h, kE, kH * kHd);
                auto k = mv(at(b + "attn_k.weight"), h, kE, kvd);
                auto v = mv(at(b + "attn_v.weight"), h, kE, kvd);
                add(q, at(b + "attn_q.bias"));
                add(k, at(b + "attn_k.bias"));
                add(v, at(b + "attn_v.bias"));
                yarn(q, kH, pos);
                yarn(k, kKv, pos);
                kc[l].push_back(k);
                vc[l].push_back(v);
                const auto& sinks = at(b + "attn_sinks.weight");
                std::vector<double> o(kH * kHd, 0.0);
                for (std::uint32_t hh = 0; hh < kH; ++hh) {
                    const std::uint32_t kvh = hh / (kH / kKv);
                    std::vector<double> s;
                    std::vector<std::size_t> tv;
                    for (std::size_t t = 0; t <= pos; ++t) {
                        if (swa && pos - t >= kWin) continue;
                        double d = 0.0;
                        for (std::uint32_t i = 0; i < kHd; ++i) {
                            d += q[hh * kHd + i] * kc[l][t][kvh * kHd + i];
                        }
                        s.push_back(d / std::sqrt(double(kHd)));
                        tv.push_back(t);
                    }
                    double mx = sinks[hh];
                    for (double e : s) mx = std::max(mx, e);
                    double sum = std::exp(sinks[hh] - mx);
                    for (auto& e : s) sum += (e = std::exp(e - mx));
                    for (std::size_t j = 0; j < tv.size(); ++j) {
                        for (std::uint32_t i = 0; i < kHd; ++i) {
                            o[hh * kHd + i] +=
                                s[j] / sum * vc[l][tv[j]][kvh * kHd + i];
                        }
                    }
                }
                auto a = mv(at(b + "attn_output.weight"), o, kH * kHd, kE);
                add(a, at(b + "attn_output.bias"));
                for (std::uint32_t i = 0; i < kE; ++i) x[i] += a[i];

                h = rms(x, at(b + "post_attention_norm.weight"));
                auto logit = mv(at(b + "ffn_gate_inp.weight"), h, kE, kNe);
                add(logit, at(b + "ffn_gate_inp.bias"));
                std::vector<std::uint32_t> order(kNe);
                std::iota(order.begin(), order.end(), 0u);
                std::stable_sort(order.begin(), order.end(),
                                 [&](std::uint32_t p1, std::uint32_t p2) {
                                     return logit[p1] > logit[p2];
                                 });
                const double lmax = logit[order[0]];
                std::vector<double> wt(kUsed);
                double wsum = 0.0;
                for (std::uint32_t j = 0; j < kUsed; ++j) {
                    wsum += (wt[j] = std::exp(logit[order[j]] - lmax));
                }
                for (std::uint32_t j = 0; j < kUsed; ++j) {
                    const auto y = expert(b, order[j], h);
                    for (std::uint32_t i = 0; i < kE; ++i) {
                        x[i] += wt[j] / wsum * y[i];
                    }
                }
            }
            const auto h = rms(x, at("output_norm.weight"));
            out.push_back(mv(at("output.weight"), h, kE, kV));
        }
        return out;
    }

  private:
    const std::vector<float>& at(const std::string& n) { return *w_.at(n); }

    static void add(std::vector<double>& x, const std::vector<float>& b,
                    std::size_t off = 0) {
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += b[off + i];
    }
    static std::vector<double> rms(const std::vector<double>& x,
                                   const std::vector<float>& w) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double r = 1.0 / std::sqrt(ss / double(x.size()) + kEps);
        std::vector<double> y(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * r * w[i];
        return y;
    }
    /** ggml's YaRN NEOX rope: pair (i, i + hd / 2) turns by a mix of
     *  the interpolated and the extrapolated angle (ramp between the
     *  floored and ceiled correction dims), cos and sin times
     *  1 + 0.1 ln(factor). */
    static void yarn(std::vector<double>& x, std::uint32_t heads,
                     std::size_t pos) {
        auto corr = [](double beta) {
            return kHd * std::log(kCtxOrig / (beta * 2.0 * M_PI)) /
                   (2.0 * std::log(double(kBase)));
        };
        const double lo = std::max(0.0, std::floor(corr(32.0)));
        const double hi = std::min(kHd - 1.0, std::ceil(corr(1.0)));
        const double ms = 1.0 + 0.1 * std::log(double(kFactor));
        for (std::uint32_t h = 0; h < heads; ++h) {
            for (std::uint32_t i = 0; i < kHd / 2; ++i) {
                const double ext =
                    double(pos) * std::pow(double(kBase), -2.0 * i / kHd);
                const double interp = ext / kFactor;
                const double y = (i - lo) / std::max(0.001, hi - lo);
                const double ramp = 1.0 - std::min(1.0, std::max(0.0, y));
                const double th = interp * (1.0 - ramp) + ext * ramp;
                double& a = x[h * kHd + i];
                double& c = x[h * kHd + i + kHd / 2];
                const double a0 = a, c0 = c;
                a = (a0 * std::cos(th) - c0 * std::sin(th)) * ms;
                c = (a0 * std::sin(th) + c0 * std::cos(th)) * ms;
            }
        }
    }
    /** y = W x for a ggml [in, out] weight at `off` floats. */
    static std::vector<double> mv(const std::vector<float>& w,
                                  const std::vector<double>& x,
                                  std::uint32_t in, std::uint32_t out,
                                  std::size_t off = 0) {
        std::vector<double> y(out, 0.0);
        for (std::uint32_t o = 0; o < out; ++o) {
            for (std::uint32_t i = 0; i < in; ++i) {
                y[o] += double(w[off + std::size_t{o} * in + i]) * x[i];
            }
        }
        return y;
    }
    std::vector<double> expert(const std::string& b, std::uint32_t e,
                               const std::vector<double>& x) {
        auto g = mv(at(b + "ffn_gate_exps.weight"), x, kE, kFfe,
                    std::size_t{e} * kE * kFfe);
        auto u = mv(at(b + "ffn_up_exps.weight"), x, kE, kFfe,
                    std::size_t{e} * kE * kFfe);
        add(g, at(b + "ffn_gate_exps.bias"), std::size_t{e} * kFfe);
        add(u, at(b + "ffn_up_exps.bias"), std::size_t{e} * kFfe);
        for (std::uint32_t i = 0; i < kFfe; ++i) {
            const double gx = std::min(g[i], 7.0);
            const double uy = std::clamp(u[i], -7.0, 7.0);
            g[i] = gx / (1.0 + std::exp(-1.702 * gx)) * (uy + 1.0);
        }
        auto y = mv(at(b + "ffn_down_exps.weight"), g, kFfe, kE,
                    std::size_t{e} * kFfe * kE);
        add(y, at(b + "ffn_down_exps.bias"), std::size_t{e} * kE);
        return y;
    }

    std::unordered_map<std::string, const std::vector<float>*> w_;
};

/** @returns Each position's logits from `model` over `toks`. */
std::vector<std::vector<float>> run(const TransformerModel& model,
                                    const std::vector<int>& toks) {
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<std::vector<float>> out;
    std::vector<float> logits(model.hparams().n_vocab);
    for (int t : toks) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, logits);
        out.push_back(logits);
    }
    cache.release(seq);
    return out;
}

}  // namespace

TEST_CASE("gpt-oss loads its hparams and tensors", "[model][gpt-oss]") {
    const auto ts = make_tensors(false);
    auto img = build_image(ts);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    REQUIRE(hp.custom_layer);
    REQUIRE(hp.rope_neox);
    REQUIRE(hp.q8k_default);
    REQUIRE(hp.head_dim == kHd);
    REQUIRE(hp.n_ff_exp == kFfe);
    REQUIRE(hp.swa_window == kWin);
    // No pattern key: llama.cpp's period 2, the even layers slide.
    REQUIRE(hp.swa_layers == std::vector<bool>{true, false, true});
    REQUIRE(hp.yarn.freq_scale == 1.0f / kFactor);
    REQUIRE(hp.yarn.n_ctx_orig == kCtxOrig);
    REQUIRE(hp.yarn.mscale == Catch::Approx(1.0 + 0.1 * std::log(4.0)));
    REQUIRE(hp.kq_scale == Catch::Approx(1.0 / std::sqrt(double(kHd))));
    const auto& lay = model.layers()[1];
    REQUIRE(lay.attn_sinks.size() == kH);
    REQUIRE(lay.wo_bias.size() == kE);
    REQUIRE(lay.gate_inp_bias.size() == kNe);
    REQUIRE(lay.ffn_norm.size() == kE);
    REQUIRE(lay.down_exps_bias.rows == kNe);
    REQUIRE(lay.down_exps_bias.cols == kE);
    REQUIRE_FALSE(model.supports_batch());

    for (const auto& [pat, want] :
         {std::pair{Pattern::kPeriod3, std::vector<bool>{true, true, false}},
          std::pair{Pattern::kArray, std::vector<bool>{false, true, false}}}) {
        auto img2 = build_image(ts, pat);
        auto g2 = locus::gguf::GgufFile::parse(img2);
        REQUIRE(TransformerModel::load(g2).hparams().swa_layers == want);
    }
}

TEST_CASE("gpt-oss routing and SwiGLU match llama.cpp's", "[model][gpt-oss]") {
    locus::model::Hparams hp;
    hp.n_expert = 5;
    hp.n_expert_used = 3;
    const std::vector<float> logits = {0.5f, 2.0f, -1.0f, 2.0f, 1.0f};
    std::vector<std::uint32_t> idx;
    std::vector<float> wgt;
    locus::model::gpt_oss_route(hp, logits, idx, wgt);
    // The tie at 2.0 goes to the lower index.
    REQUIRE(idx == std::vector<std::uint32_t>{1, 3, 4});
    const double z = 2.0 + std::exp(-1.0);
    CHECK(wgt[0] == Catch::Approx(1.0 / z));
    CHECK(wgt[1] == Catch::Approx(1.0 / z));
    CHECK(wgt[2] == Catch::Approx(std::exp(-1.0) / z));

    std::vector<float> gate = {-2.0f, 0.0f, 1.0f, 9.0f, 3.0f};
    const std::vector<float> up = {1.0f, 5.0f, -9.0f, 0.5f, 8.0f};
    locus::model::gpt_oss_swiglu(gate, up);
    auto want = [](double g, double u) {
        g = std::min(g, 7.0);
        u = std::clamp(u, -7.0, 7.0);
        return g / (1.0 + std::exp(-1.702 * g)) * (u + 1.0);
    };
    for (std::size_t i = 0; i < gate.size(); ++i) {
        INFO("i " << i);
        CHECK(gate[i] == Catch::Approx(want(i == 0   ? -2.0
                                            : i == 1 ? 0.0
                                            : i == 2 ? 1.0
                                            : i == 3 ? 9.0
                                                     : 3.0,
                                            up[i]))
                             .margin(1e-6));
    }
    // gate clamps at 7 (9 -> 7); up clamps at -7 (so y + 1 = -6) and 7.
    CHECK(gate[3] == Catch::Approx(want(7.0, 0.5)));
}

// Ten positions: past the window of 3 on layers 0 and 2, every
// position's logits against the reference; the experts as F32 and as
// MXFP4. With f32 activations both legs are the reference within float
// rounding. The arch's default Q8_0 activations (llama.cpp's for MXFP4)
// round x to 8 bits per matvec; through three layers of this tiny
// model the MXFP4 leg then drifts by up to about 10% of the largest
// logit, so that mode is checked on the F32 leg only (F32 weights keep
// the f32 dot); the MXFP4 Q8_0 dot has its own tests.
TEST_CASE("gpt-oss matches the reference graph", "[model][gpt-oss]") {
    const std::vector<int> toks = {3, 17, 9, 30, 1, 22, 5, 14, 27, 8};
    for (const bool mx : {false, true}) {
        const auto ts = make_tensors(mx);
        const auto want = Reference(ts).run(toks);
        auto img = build_image(ts);
        auto g = locus::gguf::GgufFile::parse(img);
        auto model = TransformerModel::load(g);
        for (const bool q8 : {false, true}) {
            if (mx && q8) continue;
            INFO("MXFP4 experts " << mx << ", Q8_0 activations " << q8);
            model.use_q8k_activations(q8);
            const auto got = run(model, toks);
            for (std::size_t p = 0; p < toks.size(); ++p) {
                INFO("position " << p);
                double err = 0.0, ref = 0.0;
                for (std::uint32_t i = 0; i < kV; ++i) {
                    err = std::max(err, std::abs(got[p][i] - want[p][i]));
                    ref = std::max(ref, std::abs(want[p][i]));
                }
                CHECK(err <= 1e-4 * ref);
            }
        }
    }
}
