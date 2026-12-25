#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "qwen_tiny.hpp"

using locus::model::TransformerModel;
using Seq = locus::kv::PagedKvCache::Seq;

namespace {
std::string stories_path() {
    return std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
}
}  // namespace

// i#257: forward_batch takes input embeddings in place of some tokens
// (Janus image slots), and must equal one forward_layers per position
// with the same embedding, bit for bit, on every CPU backend.
TEST_CASE("forward_batch with input embeddings equals per-position forward",
          "[model][batch]") {
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    const std::uint32_t V = hp.n_vocab;
    const std::uint32_t E = hp.n_embd;

    // Positions 1 and 3 are embeddings; the others are tokens.
    const std::vector<locus::tok::TokenId> toks = {3, 0, 7, 0, 2};
    const auto m = static_cast<std::uint32_t>(toks.size());
    std::mt19937 rng(257);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<std::vector<float>> rows(2, std::vector<float>(E));
    for (auto& r : rows) {
        for (auto& v : r) v = dist(rng);
    }
    const std::vector<const float*> embd = {nullptr, rows[0].data(),
                                            nullptr, rows[1].data(),
                                            nullptr};

    for (const auto& be : locus::backend::backends()) {
        if (!be.available || !be.selectable || be.name == "vulkan") {
            continue;
        }
        DYNAMIC_SECTION("backend " << be.name) {
            model.use_backend(be);
            auto cR = model.make_cache(16);
            auto wR = model.make_workspace();
            Seq sR;
            std::vector<std::vector<float>> want(m, std::vector<float>(V));
            for (std::uint32_t i = 0; i < m; ++i) {
                REQUIRE(cR.ensure_capacity(sR, 1));
                const std::span<const float> e =
                    embd[i] != nullptr ? std::span<const float>(embd[i], E)
                                       : std::span<const float>();
                model.forward_layers(toks[i], e, 0, hp.n_layers, cR, sR, wR,
                                     want[i]);
            }

            auto cB = model.make_cache(16);
            auto wB = model.make_workspace();
            Seq sB;
            REQUIRE(cB.ensure_capacity(sB, m));
            std::vector<float> got(static_cast<std::size_t>(m) * V);
            model.forward_batch(toks, cB, sB, wB, got, /*all_logits=*/true,
                                embd);
            REQUIRE(sB.n_tokens == m);
            for (std::uint32_t i = 0; i < m; ++i) {
                INFO("position " << i);
                for (std::uint32_t r = 0; r < V; ++r) {
                    REQUIRE(got[static_cast<std::size_t>(i) * V + r] ==
                            want[i][r]);
                }
            }

            // Last-position prefill shape gives the same last logits.
            auto cP = model.make_cache(16);
            auto wP = model.make_workspace();
            Seq sP;
            REQUIRE(cP.ensure_capacity(sP, m));
            std::vector<float> last(V);
            model.forward_batch(toks, cP, sP, wP, last, false, embd);
            if (be.name == "metal") {
                // Metal's batched prefill takes a prompt chunk from 2
                // tokens: token-exact, not bit-exact, to the per-token
                // forward (matmul and matvec add in other orders).
                const auto& w = want[m - 1];
                REQUIRE(std::max_element(last.begin(), last.end()) -
                            last.begin() ==
                        std::max_element(w.begin(), w.end()) - w.begin());
                for (std::uint32_t r = 0; r < V; ++r) {
                    REQUIRE(std::abs(last[r] - w[r]) <=
                            1e-3f * std::max(1.0f, std::abs(w[r])));
                }
            } else {
                REQUIRE(last == want[m - 1]);
            }

            // Misuse: a wrong embd length; an out-of-vocab id without an
            // embedding (an id under an embedding is ignored).
            auto cX = model.make_cache(16);
            auto wX = model.make_workspace();
            Seq sX;
            REQUIRE(cX.ensure_capacity(sX, m));
            const std::vector<const float*> short_embd = {nullptr};
            REQUIRE_THROWS_AS(model.forward_batch(toks, cX, sX, wX, last,
                                                  false, short_embd),
                              std::invalid_argument);
            std::vector<locus::tok::TokenId> bad = toks;
            bad[1] = static_cast<locus::tok::TokenId>(V + 5);  // embedded
            REQUIRE_NOTHROW(
                model.forward_batch(bad, cX, sX, wX, last, false, embd));
            cX.release(sX);
            Seq sY;
            REQUIRE(cX.ensure_capacity(sY, m));
            bad[0] = static_cast<locus::tok::TokenId>(V + 5);  // a token
            REQUIRE_THROWS_AS(
                model.forward_batch(bad, cX, sY, wX, last, false, embd),
                std::invalid_argument);
            cX.release(sY);
            cR.release(sR);
            cB.release(sB);
            cP.release(sP);
        }
    }
}

// i#1404: a prompt chunk before its last takes empty logits and skips
// the head (the CPU forward and cuda_forward, i#1440) or computes it into
// a scratch row (the other GPU forwards). The cache must come out the
// same: the next chunk's logits
// equal those after a first chunk that wrote its logits (bit for bit on
// the CPU backends).
TEST_CASE("forward_batch with empty logits skips the head but not the "
          "chunk",
          "[model][batch]") {
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const std::uint32_t V = model.hparams().n_vocab;
    const std::vector<locus::tok::TokenId> first = {3, 9, 7, 1, 2};
    const std::vector<locus::tok::TokenId> second = {5, 4, 6};
    const auto n = static_cast<std::uint32_t>(first.size() + second.size());

    for (const auto& be : locus::backend::backends()) {
        if (!be.available || !be.selectable) {
            continue;
        }
        DYNAMIC_SECTION("backend " << be.name) {
            model.use_backend(be);
            const auto run = [&](bool head_first) {
                auto c = model.make_cache(16);
                auto w = model.make_workspace();
                Seq s;
                REQUIRE(c.ensure_capacity(s, n));
                std::vector<float> l(V, -1.0f);
                model.forward_batch(first, c, s, w,
                                    head_first ? std::span<float>(l)
                                               : std::span<float>());
                REQUIRE(s.n_tokens == first.size());
                if (!head_first) {
                    // Untouched: no head ran into the caller's buffer.
                    REQUIRE(l == std::vector<float>(V, -1.0f));
                }
                model.forward_batch(second, c, s, w, l);
                REQUIRE(s.n_tokens == n);
                c.release(s);
                return l;
            };
            const std::vector<float> want = run(true);
            const std::vector<float> got = run(false);
            if (be.ops.cpu && be.name != "metal") {
                REQUIRE(got == want);
            } else {
                for (std::uint32_t r = 0; r < V; ++r) {
                    REQUIRE(std::abs(got[r] - want[r]) <=
                            1e-4f * std::max(1.0f, std::abs(want[r])));
                }
            }
        }
    }
}

// i#1431: a prefill chunk's last layer runs attention, wo and the FFN
// only for the tokens whose output is read (none before the prompt's
// last chunk, the last token in it), but its K and V rows for all. Against
// a prefill that keeps every token (all_logits): the prompt's last logits
// agree within float order, and the next decoded token's logits are the
// same bits, as both caches hold the same rows. cuda_forward does the same
// (i#1446, i#1448).
TEST_CASE("a prefill chunk's last layer keeps every token's K and V rows",
          "[model][batch]") {
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const std::uint32_t V = model.hparams().n_vocab;
    const std::vector<locus::tok::TokenId> first = {3, 9, 7, 1, 2, 8, 4};
    const std::vector<locus::tok::TokenId> second = {5, 4, 6, 10, 11};
    const std::vector<locus::tok::TokenId> next = {12};
    const auto n =
        static_cast<std::uint32_t>(first.size() + second.size() + 1);

    for (const auto& be : locus::backend::backends()) {
        if (!be.available || !be.selectable ||
            (!be.ops.cpu && be.name != "cuda") || be.name == "metal") {
            continue;
        }
        DYNAMIC_SECTION("backend " << be.name) {
            model.use_backend(be);
            // keep_all: every chunk with all_logits (every token through
            // the last layer); else empty logits, then the last token's.
            const auto run = [&](bool keep_all, std::vector<float>& last) {
                auto c = model.make_cache(32);
                auto w = model.make_workspace();
                Seq s;
                REQUIRE(c.ensure_capacity(s, n));
                std::vector<float> all(first.size() * V);
                model.forward_batch(
                    first, c, s, w,
                    keep_all ? std::span<float>(all) : std::span<float>(),
                    keep_all);
                all.resize(second.size() * V);
                last.assign(V, 0.0f);
                if (keep_all) {
                    model.forward_batch(second, c, s, w, all, true);
                    std::copy_n(all.end() - V, V, last.begin());
                } else {
                    model.forward_batch(second, c, s, w, last);
                }
                std::vector<float> dec(V);
                model.forward_batch(next, c, s, w, dec);
                REQUIRE(s.n_tokens == n);
                c.release(s);
                return dec;
            };
            std::vector<float> last_all, last_skip;
            const std::vector<float> dec_all = run(true, last_all);
            const std::vector<float> dec_skip = run(false, last_skip);
            REQUIRE(dec_skip == dec_all);
            for (std::uint32_t r = 0; r < V; ++r) {
                REQUIRE(std::abs(last_skip[r] - last_all[r]) <=
                        1e-4f * std::max(1.0f, std::abs(last_all[r])));
            }
        }
    }
}

// i#257: on vulkan, a chunk with input embeddings runs as one GPU batch
// (vulkan_forward_batch with the embedding rows), not one GPU forward
// per position. It must track the CPU's per-position forward_layers
// (GPU rounding: cosine and argmax per position, not bit equality).
TEST_CASE("vulkan forward_batch with input embeddings tracks the CPU",
          "[model][batch][vulkan]") {
    const auto* vk = locus::backend::find_backend("vulkan");
    if (vk == nullptr || !vk->available) {
        SKIP("no usable Vulkan device");
    }
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    const std::uint32_t V = hp.n_vocab;
    const std::uint32_t E = hp.n_embd;
    const std::vector<locus::tok::TokenId> toks = {3, 0, 7, 0, 2, 9, 0, 4};
    const auto m = static_cast<std::uint32_t>(toks.size());
    std::mt19937 rng(257);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<std::vector<float>> rows(3, std::vector<float>(E));
    for (auto& r : rows) {
        for (auto& v : r) v = dist(rng);
    }
    const std::vector<const float*> embd = {
        nullptr, rows[0].data(), nullptr, rows[1].data(),
        nullptr, nullptr,        rows[2].data(), nullptr};

    // The reference: the CPU, one forward_layers per position.
    model.use_backend(locus::backend::best_backend());
    auto cR = model.make_cache(16);
    auto wR = model.make_workspace();
    Seq sR;
    std::vector<std::vector<float>> want(m, std::vector<float>(V));
    for (std::uint32_t i = 0; i < m; ++i) {
        REQUIRE(cR.ensure_capacity(sR, 1));
        const std::span<const float> e =
            embd[i] != nullptr ? std::span<const float>(embd[i], E)
                               : std::span<const float>();
        model.forward_layers(toks[i], e, 0, hp.n_layers, cR, sR, wR,
                             want[i]);
    }

    model.use_backend(*vk);
    auto cB = model.make_cache(16);
    auto wB = model.make_workspace();
    Seq sB;
    REQUIRE(cB.ensure_capacity(sB, m));
    std::vector<float> got(static_cast<std::size_t>(m) * V);
    model.forward_batch(toks, cB, sB, wB, got, /*all_logits=*/true, embd);
    REQUIRE(sB.n_tokens == m);
    for (std::uint32_t i = 0; i < m; ++i) {
        INFO("position " << i);
        const float* gr = &got[static_cast<std::size_t>(i) * V];
        double dot = 0.0, ng = 0.0, nw = 0.0;
        std::uint32_t ag = 0, aw = 0;
        for (std::uint32_t r = 0; r < V; ++r) {
            dot += double{gr[r]} * want[i][r];
            ng += double{gr[r]} * gr[r];
            nw += double{want[i][r]} * want[i][r];
            if (gr[r] > gr[ag]) ag = r;
            if (want[i][r] > want[i][aw]) aw = r;
        }
        REQUIRE(dot / std::sqrt(ng * nw) > 0.9999);
        REQUIRE(ag == aw);
    }
    // A wrong embd length is refused on this path too.
    auto cX = model.make_cache(16);
    auto wX = model.make_workspace();
    Seq sX;
    REQUIRE(cX.ensure_capacity(sX, m));
    std::vector<float> last(V);
    const std::vector<const float*> short_embd = {nullptr, rows[0].data()};
    REQUIRE_THROWS_AS(
        model.forward_batch(toks, cX, sX, wX, last, false, short_embd),
        std::invalid_argument);
    cR.release(sR);
    cB.release(sB);
    cX.release(sX);
}

// i#1476: qwen3vl on text runs qwen3's forward. A text token's t, h and
// w positions are equal, so Qwen3-VL's interleaved M-RoPE rotates every
// pair by its position (the reference keeps t on the pairs past the h /
// w slots): the same weights give qwen3's logits bit for bit, decode and
// batch. Its sections are read into the hparams.
TEST_CASE("qwen3vl text logits equal qwen3's", "[model][batch]") {
    const auto img3 = qwen_tiny::qwen3_lm();
    const auto imgv = qwen_tiny::qwen3_lm("qwen3vl");
    const auto g3 = locus::gguf::GgufFile::parse(img3);
    const auto gv = locus::gguf::GgufFile::parse(imgv);
    auto m3 = TransformerModel::load(g3);
    auto mv = TransformerModel::load(gv);
    REQUIRE(mv.hparams().rope_sections[0] == 6);
    REQUIRE(mv.hparams().rope_sections[1] == 5);
    REQUIRE(mv.hparams().rope_sections[2] == 5);
    const std::uint32_t V = m3.hparams().n_vocab;
    const std::vector<locus::tok::TokenId> toks = {3, 17, 9, 30, 1, 22};
    const auto n = static_cast<std::uint32_t>(toks.size());
    auto logits = [&](TransformerModel& m) {
        auto c = m.make_cache(16);
        auto w = m.make_workspace();
        Seq s;
        std::vector<float> out(std::size_t{n} * V);
        REQUIRE(c.ensure_capacity(s, n));
        m.forward_batch(toks, c, s, w, out, true);
        // One decode step after the batch.
        std::vector<float> next(V);
        REQUIRE(c.ensure_capacity(s, 1));
        m.forward(7, c, s, w, next);
        out.insert(out.end(), next.begin(), next.end());
        c.release(s);
        return out;
    };
    REQUIRE(logits(mv) == logits(m3));
}

// i#1106: dense qwen3 batches its projections in forward_batch, with the
// per-head q / k norms and q wider than the residual; a chunk equals one
// forward() per position (qwen3moe_attention per token) bit for bit.
TEST_CASE("qwen3 forward_batch equals per-position forward",
          "[model][batch]") {
    const auto img = qwen_tiny::qwen3_lm();
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    REQUIRE(model.hparams().head_dim * model.hparams().n_heads >
            model.hparams().n_embd);
    const std::uint32_t V = model.hparams().n_vocab;
    const std::vector<locus::tok::TokenId> toks = {3, 17, 9, 30, 1, 22, 5};
    const auto m = static_cast<std::uint32_t>(toks.size());
    auto cR = model.make_cache(16);
    auto wR = model.make_workspace();
    Seq sR;
    std::vector<std::vector<float>> want(m, std::vector<float>(V));
    for (std::uint32_t i = 0; i < m; ++i) {
        REQUIRE(cR.ensure_capacity(sR, 1));
        model.forward(toks[i], cR, sR, wR, want[i]);
    }
    // Two chunks, the second after cached positions, as a prefill runs.
    auto cB = model.make_cache(16);
    auto wB = model.make_workspace();
    Seq sB;
    std::vector<float> got(std::size_t{m} * V);
    REQUIRE(cB.ensure_capacity(sB, 3));
    model.forward_batch(std::span(toks).first(3), cB, sB, wB,
                        std::span(got).first(std::size_t{3} * V), true);
    REQUIRE(cB.ensure_capacity(sB, m - 3));
    model.forward_batch(std::span(toks).subspan(3), cB, sB, wB,
                        std::span(got).subspan(std::size_t{3} * V), true);
    for (std::uint32_t i = 0; i < m; ++i) {
        INFO("position " << i);
        REQUIRE(std::vector<float>(got.begin() + i * V,
                                   got.begin() + (i + 1) * V) == want[i]);
    }
    cR.release(sR);
    cB.release(sB);
}

// i#671: qwen2-family attention (q / k / v biases, NEOX rope, M-RoPE)
// batches its projections in forward_batch, as llama's does. Without
// M-RoPE positions a chunk equals one forward() per position bit for bit
// (forward() runs qwen2moe_attention per token); with them too, each
// position's (t, h, w) set in the workspace for its forward().
TEST_CASE("qwen2 forward_batch equals per-position forward",
          "[model][batch]") {
    for (const char* arch : {"qwen2", "qwen2vl"}) {
        DYNAMIC_SECTION(arch) {
            const auto img = qwen_tiny::lm(arch);
            const auto g = locus::gguf::GgufFile::parse(img);
            auto model = TransformerModel::load(g);
            const std::uint32_t V = model.hparams().n_vocab;
            const std::vector<locus::tok::TokenId> toks = {3, 17, 9, 30, 1,
                                                           22, 5};
            const auto m = static_cast<std::uint32_t>(toks.size());

            auto cR = model.make_cache(16);
            auto wR = model.make_workspace();
            Seq sR;
            std::vector<std::vector<float>> want(m, std::vector<float>(V));
            for (std::uint32_t i = 0; i < m; ++i) {
                REQUIRE(cR.ensure_capacity(sR, 1));
                model.forward(toks[i], cR, sR, wR, want[i]);
            }
            auto cB = model.make_cache(16);
            auto wB = model.make_workspace();
            Seq sB;
            REQUIRE(cB.ensure_capacity(sB, m));
            std::vector<float> got(std::size_t{m} * V);
            model.forward_batch(toks, cB, sB, wB, got, true);
            for (std::uint32_t i = 0; i < m; ++i) {
                INFO("position " << i);
                REQUIRE(std::vector<float>(got.begin() + i * V,
                                           got.begin() + (i + 1) * V) ==
                        want[i]);
            }
            cR.release(sR);
            cB.release(sB);
        }
    }
    SECTION("qwen2vl with M-RoPE positions") {
        const auto img = qwen_tiny::lm("qwen2vl");
        const auto g = locus::gguf::GgufFile::parse(img);
        auto model = TransformerModel::load(g);
        const std::uint32_t V = model.hparams().n_vocab;
        // Two text tokens, a 2 x 2 image span, two text tokens.
        const auto pos = locus::model::mrope_positions(2, 2, 2, 2);
        const std::vector<locus::tok::TokenId> toks(pos.size(), 7);
        const auto m = static_cast<std::uint32_t>(toks.size());
        auto cB = model.make_cache(16);
        auto wB = model.make_workspace();
        Seq sB;
        REQUIRE(cB.ensure_capacity(sB, m));
        std::vector<float> got(std::size_t{m} * V);
        model.forward_batch(toks, cB, sB, wB, got, true, {}, pos);
        // The per-token path (qwen2moe_attention through forward()), with
        // each position's (t, h, w) in the workspace, as forward_batch's
        // per-token branch sets it (i#676).
        auto cR = model.make_cache(16);
        auto wR = model.make_workspace();
        Seq sR;
        std::vector<float> want(V);
        for (std::uint32_t i = 0; i < m; ++i) {
            INFO("position " << i);
            REQUIRE(cR.ensure_capacity(sR, 1));
            wR.mrope_pos = pos[i].data();
            model.forward(toks[i], cR, sR, wR, want);
            wR.mrope_pos = nullptr;
            REQUIRE(std::vector<float>(got.begin() + i * V,
                                       got.begin() + (i + 1) * V) == want);
        }
        cB.release(sB);
        cR.release(sR);
    }
}

// i#1746: embed() runs the tokens before the last in batched chunks with
// no head, so a long input is no longer one full forward per token. The
// result matches the per-token path within a tolerance (not bit-equal,
// DESIGN.md 16) on each backend that embeds; Vulkan still refuses.
TEST_CASE("embed through batched chunks matches the per-token path",
          "[model][batch]") {
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    const std::uint32_t E = hp.n_embd;
    const std::uint32_t n = std::min<std::uint32_t>(512, hp.n_ctx);
    REQUIRE(n > model.prefill_chunk());  // more than one chunk
    std::mt19937 rng(1746);
    std::uniform_int_distribution<int> td(1, static_cast<int>(hp.n_vocab) - 1);
    std::vector<locus::tok::TokenId> toks(n);
    for (auto& t : toks) {
        t = static_cast<locus::tok::TokenId>(td(rng));
    }
    for (const auto& be : locus::backend::backends()) {
        if (!be.available || !be.selectable) {
            continue;
        }
        DYNAMIC_SECTION("backend " << be.name) {
            model.use_backend(be);
            auto c = model.make_cache();
            auto w = model.make_workspace();
            std::vector<float> got(E);
            if (be.name == "vulkan") {
                Seq s;
                CHECK_THROWS_AS(model.embed(toks, c, s, w, got),
                                std::invalid_argument);
                c.release(s);
                continue;
            }
            // The reference: one forward a token, as embed ran before.
            std::vector<float> want(E), logits(hp.n_vocab);
            {
                Seq s;
                REQUIRE(c.ensure_capacity(s, n));
                for (auto t : toks) {
                    model.forward(t, c, s, w, logits);
                }
                std::copy_n(w.xb.data(), E, want.data());
                c.release(s);
            }
            Seq s;
            REQUIRE(model.embed(toks, c, s, w, got));
            CHECK(s.n_tokens == n);
            c.release(s);
            double diff = 0.0, scale = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (std::uint32_t i = 0; i < E; ++i) {
                diff = std::max(diff,
                                std::fabs(static_cast<double>(got[i]) -
                                          want[i]));
                scale = std::max(scale,
                                 std::fabs(static_cast<double>(want[i])));
                dot += static_cast<double>(got[i]) * want[i];
                na += static_cast<double>(got[i]) * got[i];
                nb += static_cast<double>(want[i]) * want[i];
            }
            REQUIRE(scale > 0.0);
            const double rel = diff / scale;
            const double cosine = dot / std::sqrt(na * nb);
            // Metal's batched prefill stages its matmuls in half
            // precision (about 1e-3 off the per-token path).
            const double bound = be.name == "metal" ? 2e-3 : 1e-4;
            INFO("max |got - want| / max |want| = " << rel
                                                    << ", cosine "
                                                    << cosine);
            CHECK(rel <= bound);
            CHECK(cosine >= 1.0 - 1e-5);
            CHECK(c.free_blocks() == c.total_blocks());
        }
    }
}

// i#1746: alive returning false stops embed between chunks; the caller
// releases the seq and every block comes back.
TEST_CASE("embed stops when alive turns false", "[model][batch]") {
    if (!std::filesystem::exists(stories_path())) {
        SKIP("stories260K.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(stories_path());
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    const std::uint32_t n = std::min<std::uint32_t>(512, hp.n_ctx);
    const std::vector<locus::tok::TokenId> toks(n, 5);
    auto c = model.make_cache();
    auto w = model.make_workspace();
    std::vector<float> out(hp.n_embd, -7.0f);
    int polls = 0;
    Seq s;
    CHECK_FALSE(model.embed(toks, c, s, w, out, [&] { return ++polls < 2; }));
    CHECK(polls == 2);
    CHECK(s.n_tokens > 0);
    CHECK(s.n_tokens < n);
    CHECK(out[0] == -7.0f);  // not written
    c.release(s);
    CHECK(c.free_blocks() == c.total_blocks());
    // A live run on the same cache still gives a result.
    Seq s2;
    CHECK(model.embed(toks, c, s2, w, out, [] { return true; }));
    c.release(s2);
}

// i#1746 timing (hidden): a 2,000-token embedding on llama-3.2-1b Q8_0,
// the old per-token path (one forward() a token, each with the head)
// against embed()'s headless chunks, on the best CPU backend and on
// CUDA when usable. Prints the seconds of each.
TEST_CASE("embed timing: per-token against batched chunks",
          "[.][bench][model]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/llama-3.2-1b-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q8_0.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    constexpr std::uint32_t kTokens = 2000;
    std::mt19937 rng(17460);
    std::uniform_int_distribution<int> td(1000, 30000);
    std::vector<locus::tok::TokenId> toks(kTokens);
    for (auto& t : toks) {
        t = static_cast<locus::tok::TokenId>(td(rng));
    }
    const auto secs = [](auto t0) {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    };
    std::vector<const locus::backend::Backend*> bes = {
        &locus::backend::best_backend()};
    if (const auto* cuda = locus::backend::find_backend("cuda");
        cuda != nullptr && cuda->available) {
        bes.push_back(cuda);
    }
    for (const auto* be : bes) {
        model.use_backend(*be);
        auto c = model.make_cache();
        auto w = model.make_workspace();
        std::vector<float> logits(hp.n_vocab), out(hp.n_embd);
        Seq s1;
        REQUIRE(c.ensure_capacity(s1, kTokens));
        auto t0 = std::chrono::steady_clock::now();
        for (auto t : toks) {
            model.forward(t, c, s1, w, logits);
        }
        const double per_token = secs(t0);
        c.release(s1);
        Seq s2;
        REQUIRE(c.ensure_capacity(s2, kTokens));
        t0 = std::chrono::steady_clock::now();
        REQUIRE(model.embed(toks, c, s2, w, out));
        const double batched = secs(t0);
        c.release(s2);
        WARN(be->name << ": " << kTokens << " tokens, per-token "
                      << per_token << " s, batched " << batched << " s");
    }
}
