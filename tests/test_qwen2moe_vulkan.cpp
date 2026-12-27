// i#1877: qwen2moe's gated shared expert on Vulkan. A small synthetic
// qwen2moe GGUF (q/k/v biases, routed experts, and a shared expert
// scaled by sigmoid(gate_inp_shexp . x)) runs through the Vulkan
// one-token and batched forwards, against the CPU forward.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"
#include "gguf_builder.hpp"

using locus::model::TransformerModel;

namespace {

// Two MoE layers: embd 32, 4 q / 2 kv heads of 8, 8 experts (top 2)
// of width 16, a gated shared expert of width 24 (qwen2moe's shared
// width differs from the routed one), vocab 48.
constexpr std::uint32_t kE = 32, kH = 4, kKv = 2, kHd = kE / kH, kL = 2;
constexpr std::uint32_t kNe = 8, kUsed = 2, kFfe = 16, kFsh = 24;
constexpr std::uint32_t kV = 48;
// The bound on max |vulkan - cpu| over max |cpu| per position, as the
// synthetic kolibri1 Vulkan cases use.
constexpr double kTol = 1e-3;

/** @returns Vulkan's fallbacks off the GPU forwards so far (per-op
 *  matvecs, host-routed experts, a declined batched prefill). */
std::uint64_t vulkan_fallbacks() {
    std::uint64_t n = 0;
    locus::backend::for_each_fallback(
        [&](const locus::backend::Fallback& f) {
            if (f.from == "vulkan" &&
                (f.to == "per_op" || f.to == "host_route" ||
                 f.to == "per_token")) {
                n += f.n.load();
            }
        });
    return n;
}

/**
 * Draws values from rng by hand (the standard fixes mt19937's output,
 * not the distributions'), so every host builds the same model.
 * @param rng The generator.
 * @param n The count.
 * @param scale The width: values fall in [shift - scale / 2,
 *     shift + scale / 2).
 * @param shift The centre.
 * @returns n values.
 */
std::vector<float> draw(std::mt19937& rng, std::size_t n, float scale,
                        float shift) {
    std::vector<float> v(n);
    for (auto& f : v) {
        const double u = static_cast<double>(rng()) * 0x1p-32;  // [0, 1)
        f = static_cast<float>((u - 0.5) * scale + shift);
    }
    return v;
}

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::vector<float> data;
};

/** @returns The model's tensors (ggml dims, in [in, out] order); norms
 *  near 1, the shared gate's logits spread over about +-3 so its
 *  sigmoid is far from 1 on most tokens. */
std::vector<Tensor> make_tensors() {
    std::mt19937 rng(1877);
    std::vector<Tensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims,
                   float scale = 1.0f, float shift = 0.0f) {
        std::size_t n = 1;
        for (auto d : dims) {
            n *= d;
        }
        ts.push_back(
            {std::move(name), std::move(dims), draw(rng, n, scale, shift)});
    };
    const std::uint32_t q = kH * kHd, kvd = kKv * kHd;
    add("token_embd.weight", {kE, kV}, 2.0f);
    add("output_norm.weight", {kE}, 0.4f, 1.0f);
    add("output.weight", {kE, kV});
    for (std::uint32_t l = 0; l < kL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        add(b + "attn_norm.weight", {kE}, 0.4f, 1.0f);
        add(b + "attn_q.weight", {kE, q});
        add(b + "attn_k.weight", {kE, kvd});
        add(b + "attn_v.weight", {kE, kvd});
        add(b + "attn_q.bias", {q}, 0.5f);
        add(b + "attn_k.bias", {kvd}, 0.5f);
        add(b + "attn_v.bias", {kvd}, 0.5f);
        add(b + "attn_output.weight", {q, kE});
        add(b + "ffn_norm.weight", {kE}, 0.4f, 1.0f);
        add(b + "ffn_gate_inp.weight", {kE, kNe}, 2.0f);
        add(b + "ffn_gate_exps.weight", {kE, kFfe, kNe});
        add(b + "ffn_up_exps.weight", {kE, kFfe, kNe});
        add(b + "ffn_down_exps.weight", {kFfe, kE, kNe});
        add(b + "ffn_gate_shexp.weight", {kE, kFsh});
        add(b + "ffn_up_shexp.weight", {kE, kFsh});
        add(b + "ffn_down_shexp.weight", {kFsh, kE});
        add(b + "ffn_gate_inp_shexp.weight", {kE, 1}, 2.0f);
    }
    return ts;
}

/**
 * @param ts The tensors, stored as F32.
 * @returns The GGUF image, with qwen2moe's metadata keys.
 */
std::vector<std::byte> build_image(const std::vector<Tensor>& ts) {
    const std::string p = "qwen2moe.";
    GgufBuilder g;
    g.header(ts.size(), 10)
        .kv_string("general.architecture", "qwen2moe")
        .kv_u32(p + "embedding_length", kE)
        .kv_u32(p + "block_count", kL)
        .kv_u32(p + "attention.head_count", kH)
        .kv_u32(p + "attention.head_count_kv", kKv)
        .kv_u32(p + "feed_forward_length", kFsh)
        .kv_u32(p + "context_length", 64)
        .kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f)
        .kv_u32(p + "expert_count", kNe)
        .kv_u32(p + "expert_used_count", kUsed);
    std::uint64_t offset = 0;
    for (const auto& t : ts) {
        g.tensor(t.name, t.dims, 0 /* F32 */, offset);
        offset = (offset + t.data.size() * 4 + 31) & ~31ull;
    }
    g.pad();
    for (const auto& t : ts) {
        for (float v : t.data) {
            g.f32(v);
        }
        while (g.bytes().size() % 32 != 0) {
            g.zeros(1);
        }
    }
    auto span = g.bytes();
    return {span.begin(), span.end()};
}

/**
 * @param model The model, on its current backend.
 * @param toks The tokens, fed one forward() at a time.
 * @returns Each position's logits.
 */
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

/**
 * @param got The logits to check.
 * @param want The reference logits.
 * @returns max |got - want| over max |want|.
 */
double rel_err(std::span<const float> got, std::span<const float> want) {
    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        err = std::max(err, std::abs(double(got[i]) - double(want[i])));
        ref = std::max(ref, std::abs(double(want[i])));
    }
    return err / ref;
}

}  // namespace

// The one-token Vulkan forward over 16 positions, and the batched
// Vulkan prefill (vulkan_forward_batch) over the same prompt in chunks
// of 6 + 10 and 16, each position's logits against the CPU forward.
// Neither may fall back (no fallback counted, the batch call returns
// true), so the GPU's gated shared expert (silu_mul_sg) is what runs.
// A dropped gate, or one applied to the routed experts, moves the
// logits far past the bound.
TEST_CASE("qwen2moe's gated shared expert on Vulkan matches the CPU",
          "[model][moe][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    const std::vector<int> toks = {3,  17, 9,  30, 1,  22, 5,  14,
                                   27, 8,  11, 2,  19, 25, 6,  31};
    const auto ts = make_tensors();
    auto img = build_image(ts);
    auto g = locus::gguf::GgufFile::parse(img);  // keeps a view of img
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    REQUIRE(hp.n_ff_shexp == kFsh);
    REQUIRE(hp.n_ff_exp == kFfe);
    REQUIRE(hp.n_expert_shared == 1);
    for (const auto& lay : model.layers()) {
        REQUIRE(lay.is_moe());
        REQUIRE(lay.gate_inp_shexp.rows == 1);
        REQUIRE(lay.has_qkv_bias());
    }
    model.use_backend(locus::backend::best_backend());
    const auto want = run(model, toks);

    model.use_backend(*locus::backend::find_backend("vulkan"));
    REQUIRE(locus::backend::vulkan_forward_supported(model));
    REQUIRE(locus::backend::vulkan_moe_gpu_route(model));
    {
        INFO("one token at a time");
        const std::uint64_t fb0 = vulkan_fallbacks();
        const auto got = run(model, toks);
        // Every token took the whole-token GPU forward.
        REQUIRE(vulkan_fallbacks() == fb0);
        for (std::size_t p = 0; p < toks.size(); ++p) {
            INFO("position " << p);
            CHECK(rel_err(got[p], want[p]) <= kTol);
        }
    }
    const std::vector<std::vector<std::size_t>> plans = {{6, 10}, {16}};
    for (const std::vector<std::size_t>& chunks : plans) {
        INFO("batched, first chunk " << chunks[0]);
        auto cache = model.make_cache();
        locus::kv::PagedKvCache::Seq seq;
        const std::uint64_t fb0 = vulkan_fallbacks();
        std::size_t at = 0;
        for (const std::size_t nb : chunks) {
            const std::vector<locus::tok::TokenId> ids(
                toks.begin() + at, toks.begin() + at + nb);
            std::vector<float> logits(nb * kV);
            REQUIRE(cache.ensure_capacity(seq,
                                          static_cast<std::uint32_t>(nb)));
            REQUIRE(locus::backend::vulkan_forward_batch(model, ids, cache,
                                                         seq, logits, true));
            REQUIRE(seq.n_tokens == at + nb);
            for (std::size_t t = 0; t < nb; ++t) {
                INFO("position " << at + t);
                CHECK(rel_err(std::span<const float>(logits).subspan(
                                  t * kV, kV),
                              want[at + t]) <= kTol);
            }
            at += nb;
        }
        REQUIRE(vulkan_fallbacks() == fb0);
        cache.release(seq);
    }
}
