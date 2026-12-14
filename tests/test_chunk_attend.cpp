// forward_batch's layer taps and prefix-only chunks (i#1503), on the
// tiny qwen3 language model (2 layers).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "qwen_tiny.hpp"

using locus::model::ChunkAttend;
using locus::model::TransformerModel;
using Seq = locus::kv::PagedKvCache::Seq;
using Ids = std::vector<locus::tok::TokenId>;

// The tap after k layers is the residual stream forward_layers hands on
// after [0, k), token by token (the per-token path, as a pipeline stage
// runs it), within float rounding of the batched sums.
TEST_CASE("forward_batch taps give the residual after k layers",
          "[model][batch]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3");
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto m = TransformerModel::load(g);
    const std::uint32_t E = m.hparams().n_embd;
    REQUIRE(m.hparams().n_layers == 2);
    const Ids ids = {3, 17, 42, 9, 30};
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::vector<std::uint32_t> taps = {1, 2};

    auto cache = m.make_cache();
    auto ws = m.make_workspace();
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, n));
    std::vector<float> hidden(std::size_t{n} * E),
        tapped(taps.size() * std::size_t{n} * E);
    ws.taps = taps;
    ws.tap_out = tapped;
    m.forward_batch(ids, cache, seq, ws, hidden, false, {}, {}, true);
    ws.taps = {};
    ws.tap_out = {};
    cache.release(seq);

    for (std::size_t ti = 0; ti < taps.size(); ++ti) {
        auto c2 = m.make_cache();
        auto w2 = m.make_workspace();
        Seq s2;
        REQUIRE(c2.ensure_capacity(s2, n));
        double err = 0.0, norm = 0.0;
        for (std::uint32_t t = 0; t < n; ++t) {
            std::vector<float> out(taps[ti] == m.hparams().n_layers
                                       ? m.hparams().n_vocab
                                       : E);
            if (taps[ti] < m.hparams().n_layers) {
                m.forward_layers(ids[t], {}, 0, taps[ti], c2, s2, w2, out);
                ++s2.n_tokens;  // a non-final stage leaves the seq
                for (std::uint32_t i = 0; i < E; ++i) {
                    const double want = out[i];
                    const double got =
                        tapped[(ti * n + t) * std::size_t{E} + i];
                    err += (got - want) * (got - want);
                    norm += want * want;
                }
            }
        }
        c2.release(s2);
        if (norm > 0.0) {
            INFO("tap " << taps[ti]);
            CHECK(std::sqrt(err / norm) <= 1e-5);
        }
    }
    // The last tap (after every layer, the hidden state before the final
    // norm) is written too: no row left zero.
    const float* last = tapped.data() + std::size_t{n} * E;
    for (std::uint32_t t = 0; t < n; ++t) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < E; ++i) {
            ss += double{last[t * E + i]} * last[t * E + i];
        }
        CHECK(ss > 0.0);
    }

    // Misuse is refused: taps without hidden_only, a tap past n_layers.
    auto c3 = m.make_cache();
    auto w3 = m.make_workspace();
    Seq s3;
    REQUIRE(c3.ensure_capacity(s3, n));
    std::vector<float> one(m.hparams().n_vocab);
    w3.taps = taps;
    w3.tap_out = tapped;
    REQUIRE_THROWS_AS(m.forward_batch(ids, c3, s3, w3, one),
                      std::invalid_argument);
    const std::vector<std::uint32_t> past = {3};
    w3.taps = past;
    w3.tap_out = std::span<float>(tapped).first(std::size_t{n} * E);
    REQUIRE_THROWS_AS(
        m.forward_batch(ids, c3, s3, w3, hidden, false, {}, {}, true),
        std::invalid_argument);
    c3.release(s3);
}

// A prefix-only chunk: every token sees the rows before the chunk only,
// so a token's output does not depend on the chunk's other tokens (the
// first of three equals a chunk of one, bit for bit), and it differs
// from the causal chunk, where it also sees itself.
TEST_CASE("forward_batch prefix-only chunk sees the prefix only",
          "[model][batch]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3");
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto m = TransformerModel::load(g);
    const std::uint32_t E = m.hparams().n_embd;
    const Ids prefix = {3, 17, 42, 9};
    auto run = [&](const Ids& chunk, ChunkAttend how) {
        const auto n = static_cast<std::uint32_t>(chunk.size());
        auto cache = m.make_cache();
        auto ws = m.make_workspace();
        Seq seq;
        REQUIRE(cache.ensure_capacity(seq, 4 + n));
        m.forward_batch(prefix, cache, seq, ws, {});
        std::vector<float> h(std::size_t{n} * E);
        m.forward_batch(chunk, cache, seq, ws, h, false, {}, {}, true, how);
        cache.release(seq);
        return h;
    };
    const auto one = run({5}, ChunkAttend::kPrefix);
    const auto three = run({5, 5, 5}, ChunkAttend::kPrefix);
    CHECK(std::equal(one.begin(), one.end(), three.begin()));
    const auto causal = run({5}, ChunkAttend::kCausal);
    CHECK(!std::equal(one.begin(), one.end(), causal.begin()));
    // The same token at later positions differs only by its RoPE.
    CHECK(!std::equal(three.begin(), three.begin() + E,
                      three.begin() + 2 * E));

    // A prefix of fewer than 2 rows is refused.
    auto cache = m.make_cache();
    auto ws = m.make_workspace();
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 3));
    const Ids first = {3};
    m.forward_batch(first, cache, seq, ws, {});
    std::vector<float> h(E);
    const Ids pad = {5};
    REQUIRE_THROWS_AS(m.forward_batch(pad, cache, seq, ws, h, false, {}, {},
                                      true, ChunkAttend::kPrefix),
                      std::invalid_argument);
    cache.release(seq);
}

// i#1512: the deepstack adds block l to its rows after layer l. Layer 0
// runs the same with and without it, so the tap after 1 layer differs by
// exactly block 0 at the listed rows and not at all elsewhere; block 1
// (after layer 1) changes the last tap.
TEST_CASE("forward_batch deepstack adds its blocks after the first layers",
          "[model][batch]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3");
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto m = TransformerModel::load(g);
    const std::uint32_t E = m.hparams().n_embd;
    REQUIRE(m.hparams().n_layers == 2);
    REQUIRE(m.supports_bidirectional());
    const Ids ids = {3, 17, 42, 9, 30};
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::vector<std::uint32_t> taps = {1, 2}, rows = {1, 3};
    std::uint32_t state = 7;
    const auto add = qwen_tiny::lcg(state, 2 * rows.size() * E);

    const auto run = [&](bool deepstack) {
        auto cache = m.make_cache();
        auto ws = m.make_workspace();
        Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<float> hidden(std::size_t{n} * E),
            tapped(taps.size() * std::size_t{n} * E);
        ws.taps = taps;
        ws.tap_out = tapped;
        if (deepstack) {
            ws.deepstack_rows = rows;
            ws.deepstack_add = add;
        }
        m.forward_batch(ids, cache, seq, ws, hidden, false, {}, {}, true);
        cache.release(seq);
        return tapped;
    };
    const auto off = run(false), on = run(true);
    for (std::uint32_t t = 0; t < n; ++t) {
        const auto it = std::find(rows.begin(), rows.end(), t);
        for (std::uint32_t i = 0; i < E; ++i) {
            const std::size_t at = std::size_t{t} * E + i;
            const float want =
                it == rows.end()
                    ? off[at]
                    : off[at] + add[static_cast<std::size_t>(
                                        it - rows.begin()) * E + i];
            INFO("row " << t << " col " << i);
            REQUIRE(on[at] == want);
        }
    }
    const std::size_t last = std::size_t{n} * E;
    CHECK(!std::equal(off.begin() + last, off.end(), on.begin() + last));

    // Misuse is refused: a row past the chunk, rows out of order, more
    // blocks than layers, a partial block.
    const auto refuse = [&](std::span<const std::uint32_t> r,
                            std::span<const float> a) {
        auto cache = m.make_cache();
        auto ws = m.make_workspace();
        Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        ws.deepstack_rows = r;
        ws.deepstack_add = a;
        REQUIRE_THROWS_AS(m.forward_batch(ids, cache, seq, ws, {}),
                          std::invalid_argument);
        cache.release(seq);
    };
    const std::vector<std::uint32_t> past = {1, 5}, unsorted = {3, 1};
    const auto three = qwen_tiny::lcg(state, 3 * rows.size() * E);
    refuse(past, add);
    refuse(unsorted, add);
    refuse(rows, three);
    refuse(rows, std::span<const float>(add).first(add.size() - 1));
}
