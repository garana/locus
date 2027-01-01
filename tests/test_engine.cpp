#include <algorithm>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/engine/engine.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

using locus::engine::Engine;
using locus::engine::Request;
using locus::engine::Status;

namespace {

std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/stories260K.gguf";
}

/** Single-sequence reference generation via the raw model API. */
std::vector<locus::tok::TokenId> reference_generate(
    const locus::model::TransformerModel& model,
    const locus::tok::SpmTokenizer& tok,
    const std::vector<locus::tok::TokenId>& prompt,
    std::uint32_t max_new) {
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    for (auto id : prompt) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
    }
    std::vector<locus::tok::TokenId> out;
    for (std::uint32_t i = 0; i < max_new; ++i) {
        auto next = locus::model::argmax(logits);
        out.push_back(next);
        if (next == tok.eos_id()) {
            break;
        }
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    return out;
}

}  // namespace

TEST_CASE("concurrent streams match single-sequence output",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    const std::vector<std::string> prompts = {
        "Once upon a time", "The little dog", "One day, Tom",
        "Once upon a time"};
    std::vector<std::vector<locus::tok::TokenId>> want;
    for (const auto& p : prompts) {
        want.push_back(reference_generate(
            model, tok, tok.encode(p, true), 24));
    }

    Engine engine(model, tok.eos_id());
    std::vector<std::uint64_t> ids;
    for (const auto& p : prompts) {
        ids.push_back(engine.submit(tok.encode(p, true), 24));
    }
    engine.run_to_completion();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* r = engine.get(ids[i]);
        REQUIRE(r != nullptr);
        REQUIRE(r->status == Status::kDone);
        REQUIRE(r->generated == want[i]);
    }
    // Interleaved execution must leak nothing.
    REQUIRE(engine.free_blocks() == engine.total_blocks());
}

TEST_CASE("a request ends at a Config::stops id as at EOS",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const auto prompt = tok.encode("Once upon a time", true);
    const auto full = reference_generate(model, tok, prompt, 24);
    REQUIRE(full.size() > 9);
    // The first place of either stop id in the greedy reply: the reply
    // ends there, with it. The ids go in descending, so the engine must
    // sort them (i#1955: the EOG set).
    std::size_t j = 6;
    while (j < full.size() && full[j] == full[5]) ++j;
    REQUIRE(j < full.size());
    const std::vector<locus::tok::TokenId> stops = {
        std::max(full[j], full[5]), std::min(full[j], full[5])};
    std::size_t first = 0;
    while (full[first] != stops[0] && full[first] != stops[1]) ++first;
    const std::vector<locus::tok::TokenId> want(full.begin(),
                                                full.begin() + first + 1);
    // The plain step and the speculative verify both stop there.
    for (const bool spec : {false, true}) {
        INFO("speculative: " << spec);
        Engine::Config cfg;
        cfg.stops = stops;
        cfg.speculative = spec;
        Engine engine(model, tok.eos_id(), cfg);
        const auto id = engine.submit(prompt, 24);
        engine.run_to_completion();
        const auto* r = engine.get(id);
        REQUIRE(r != nullptr);
        CHECK(r->status == Status::kDone);
        CHECK(r->generated == want);
    }
}

TEST_CASE("batched prefill matches per-token prefill (engine)",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    REQUIRE(model.supports_batch());  // stories260K is dense llama
    const auto prompt =
        tok.encode("Once upon a time, there was", true);

    auto run = [&](bool batched) {
        Engine::Config cfg;
        cfg.batched_prefill = batched;
        Engine engine(model, tok.eos_id(), cfg);
        auto id = engine.submit(prompt, 24);
        engine.run_to_completion();
        return engine.get(id)->generated;
    };
    // R10: batched prefill is byte-identical, so identical tokens.
    REQUIRE(run(true) == run(false));
}

// i#1354: with an f16, q8 or q4 cache the batched prefill stores its
// rows through the codec and attends over them decoded, as the one-token
// path does, so the tokens are the same as per-token prefill's.
TEST_CASE("batched prefill matches per-token prefill on a quantized cache",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    REQUIRE(model.supports_batch());
    const auto prompt =
        tok.encode("Once upon a time, there was a little girl", true);
    for (const auto kv : {locus::kv::KvType::kF16, locus::kv::KvType::kQ8,
                          locus::kv::KvType::kQ4}) {
        CAPTURE(static_cast<int>(kv));
        // budget 0: the prompt in one chunk; 4: chunks of 4 tokens, so a
        // later chunk attends over rows earlier chunks stored.
        auto run = [&](bool batched, std::uint32_t budget) {
            Engine::Config cfg;
            cfg.batched_prefill = batched;
            cfg.kv_type = kv;
            cfg.prefill_budget = budget;
            Engine engine(model, tok.eos_id(), cfg);
            auto id = engine.submit(prompt, 24);
            engine.run_to_completion();
            return engine.get(id)->generated;
        };
        const auto want = run(false, 0);
        REQUIRE(run(true, 0) == want);
        REQUIRE(run(true, 4) == want);
    }
}

TEST_CASE("batched decode matches the per-sequence scheduler",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    REQUIRE(model.supports_batch());

    const std::vector<std::string> prompts = {
        "Once upon a time", "The little dog", "One day, Tom",
        "Once upon a time"};
    // An f32 cache, and f16 / q8 / q4 ones: on NEON the batched step
    // attends over their rows as stored (i#1369, i#1374).
    const auto kv = GENERATE(locus::kv::KvType::kF32,
                             locus::kv::KvType::kF16, locus::kv::KvType::kQ8,
                             locus::kv::KvType::kQ4);
    CAPTURE(static_cast<int>(kv));
    auto run = [&](bool batched, std::uint32_t n_blocks,
                   std::uint32_t headroom) {
        Engine::Config cfg;
        cfg.batched_decode = batched;
        cfg.n_blocks = n_blocks;
        cfg.decode_headroom = headroom;
        cfg.kv_type = kv;
        Engine engine(model, tok.eos_id(), cfg);
        std::vector<std::uint64_t> ids;
        for (const auto& p : prompts) {
            ids.push_back(engine.submit(tok.encode(p, true), 20));
        }
        engine.run_to_completion();
        std::vector<std::vector<locus::tok::TokenId>> outs;
        for (auto id : ids) {
            const auto* r = engine.get(id);
            REQUIRE(r->status == Status::kDone);
            outs.push_back(r->generated);
        }
        REQUIRE(engine.free_blocks() == engine.total_blocks());
        return outs;
    };
    // R10 4b: batched decode is byte-identical, so identical
    // tokens -- comfortable pool (pure batching) and a tight pool
    // that forces preemption + recompute in both schedulers.
    REQUIRE(run(true, 0, 16) == run(false, 0, 16));
    REQUIRE(run(true, 6, 1) == run(false, 6, 1));
}

TEST_CASE("preemption recomputes and still matches",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    auto p0 = tok.encode("Once upon a time", true);
    auto p1 = tok.encode("The little dog", true);
    auto want0 = reference_generate(model, tok, p0, 24);
    auto want1 = reference_generate(model, tok, p1, 24);

    // Pool sized so two growing sequences collide: each needs up
    // to ~2-3 blocks (prompt + 24 tokens, block_tokens 16); 4
    // blocks force the newer sequence to be preempted.
    Engine::Config cfg;
    cfg.n_blocks = 4;
    cfg.decode_headroom = 1;
    Engine engine(model, tok.eos_id(), cfg);
    auto id0 = engine.submit(p0, 24);
    auto id1 = engine.submit(p1, 24);
    engine.run_to_completion();

    REQUIRE(engine.get(id0)->status == Status::kDone);
    REQUIRE(engine.get(id1)->status == Status::kDone);
    REQUIRE(engine.get(id0)->generated == want0);
    REQUIRE(engine.get(id1)->generated == want1);
    REQUIRE(engine.free_blocks() == engine.total_blocks());
}

TEST_CASE("prefix cache reuses KV and stays byte-exact",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    // A prompt longer than one block (16 tokens) so a full block is
    // cacheable.
    auto prompt = tok.encode(
        "Once upon a time, there was a little girl named Lily who "
        "loved to explore the forest near her home every day.",
        true);
    REQUIRE(prompt.size() > 16);

    Engine baseline(model, tok.eos_id(), Engine::Config{});
    const auto id = baseline.submit(prompt, 20);
    baseline.run_to_completion();
    const auto want = baseline.get(id)->generated;

    Engine::Config cfg;
    cfg.prefix_cache = true;
    Engine engine(model, tok.eos_id(), cfg);
    // First run: cache is empty, nothing reused, output matches.
    const auto a = engine.submit(prompt, 20);
    engine.run_to_completion();
    REQUIRE(engine.get(a)->generated == want);
    REQUIRE(engine.prefix_reused_tokens() == 0);
    // Second run of the same prompt: adopts the cached prefix (>= 1
    // block) and produces byte-identical output.
    const auto b = engine.submit(prompt, 20);
    engine.run_to_completion();
    REQUIRE(engine.get(b)->generated == want);
    REQUIRE(engine.prefix_reused_tokens() >= 16);
    REQUIRE(engine.free_blocks() < engine.total_blocks());  // pinned
}

// i#285: the last step's token count, and the KV blocks in use by what
// holds them; with the free blocks they always sum to the pool.
TEST_CASE("engine reports step tokens and kv blocks by state",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const auto prompt = tok.encode(
        "Once upon a time, there was a little girl named Lily who "
        "loved to explore the forest near her home every day.",
        true);
    REQUIRE(prompt.size() > 16);  // at least one full, cacheable block

    Engine::Config cfg;
    cfg.prefix_cache = true;
    cfg.prefill_budget = 4;  // a few steps of prefill
    Engine engine(model, tok.eos_id(), cfg);
    const auto& m = engine.metrics();
    const auto sums = [&] {
        REQUIRE(m.kv_blocks_prefilling + m.kv_blocks_decoding +
                    m.kv_blocks_cached + engine.free_blocks() ==
                engine.total_blocks());
    };
    const auto id = engine.submit(prompt, 6);
    int prefill_steps = 0, decode_steps = 0;
    while (engine.step()) {
        sums();
        if (m.kv_blocks_prefilling > 0) {
            // Mid-prompt: the budget's 4 tokens, no decoding blocks.
            ++prefill_steps;
            REQUIRE(m.batch_tokens == 4);
            REQUIRE(m.kv_blocks_decoding == 0);
        } else if (m.kv_blocks_decoding > 0) {
            // The step that ends the prompt feeds its last chunk (and
            // may decode one token); every later step decodes one.
            ++decode_steps;
            if (decode_steps == 1) {
                REQUIRE(m.batch_tokens >= 1);
                REQUIRE(m.batch_tokens <= 5);
            } else {
                REQUIRE(m.batch_tokens == 1);
            }
        }
    }
    sums();
    REQUIRE(prefill_steps >= 4);  // over 16 prompt tokens, 4 a step
    REQUIRE(decode_steps >= 2);
    REQUIRE(engine.get(id)->status == Status::kDone);
    // Done: idle, so no step tokens; no sequence holds blocks; the
    // prefix cache keeps the prompt's full blocks.
    REQUIRE(m.batch_tokens == 0);
    REQUIRE(m.kv_blocks_prefilling == 0);
    REQUIRE(m.kv_blocks_decoding == 0);
    REQUIRE(m.kv_blocks_cached >= 1);
    REQUIRE(m.kv_blocks_cached ==
            engine.total_blocks() - engine.free_blocks());
}

// i#1220: each forward call records its tokens and wall time under its
// phase: a 40-token prompt as one prefill chunk (le="64", not le="32"),
// each later token as a one-request decode (le="1"); no verify.
TEST_CASE("engine records tokens and seconds per forward call by phase",
          "[engine][metrics]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    using EM = locus::engine::EngineMetrics;
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    std::string text;
    for (int i = 0; i < 8; ++i) {
        text += "Once upon a time, there was a little girl. ";
    }
    auto prompt = tok.encode(text, true);
    REQUIRE(prompt.size() > 40);
    prompt.resize(40);
    for (const bool batched : {true, false}) {
        CAPTURE(batched);
        Engine::Config cfg;
        cfg.batched_decode = batched;  // step_batched() or step()
        Engine engine(model, tok.eos_id(), cfg);
        const auto id = engine.submit(prompt, 4);
        engine.run_to_completion();
        REQUIRE(engine.get(id)->status == Status::kDone);
        const auto& m = engine.metrics();
        const auto tokens = [&](EM::Phase p) {
            return m.step_tokens[static_cast<std::size_t>(p)].snapshot();
        };
        const auto secs = [&](EM::Phase p) {
            return m.step_seconds[static_cast<std::size_t>(p)].snapshot();
        };
        // Bounds 1, 2, 4, ..., 2048: le="32" is index 5, le="64" 6.
        const auto pre = tokens(EM::Phase::kPrefill);
        REQUIRE(pre.count == 1);
        REQUIRE(pre.sum == 40);
        REQUIRE(pre.cumulative[5] == 0);
        REQUIRE(pre.cumulative[6] == 1);
        // The first token comes from the prompt's logits: 3 decodes.
        const auto dec = tokens(EM::Phase::kDecode);
        REQUIRE(dec.count == 3);
        REQUIRE(dec.sum == 3);
        REQUIRE(dec.cumulative[0] == 3);  // le="1"
        // The seconds count every call of their phase.
        REQUIRE(secs(EM::Phase::kPrefill).count == 1);
        REQUIRE(secs(EM::Phase::kDecode).count == 3);
        REQUIRE(secs(EM::Phase::kDecode).sum > 0);
        REQUIRE(tokens(EM::Phase::kVerify).count == 0);
    }
}

// i#617: a short prompt behind a long one goes first (the shortest
// remainder does), so it reaches its first token in one or two steps,
// not after the whole long prefill; while it decodes, the long prompt
// is fed on at most every other step.
TEST_CASE("a short prompt is not held back by a long prefill",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    std::vector<locus::tok::TokenId> long_prompt;
    while (long_prompt.size() < 160) {
        const auto t = tok.encode(
            "Once upon a time, there was a little girl named Lily who "
            "loved to explore the forest near her home every day. ",
            long_prompt.empty());
        long_prompt.insert(long_prompt.end(), t.begin(), t.end());
    }
    long_prompt.resize(160);
    const auto short_prompt = tok.encode("Tom had a ball.", true);
    REQUIRE(short_prompt.size() <= 8);

    for (const bool batched : {true, false}) {
        INFO("batched decode " << batched);
        Engine::Config cfg;
        cfg.prefill_budget = 16;
        cfg.batched_decode = batched;
        Engine engine(model, tok.eos_id(), cfg);
        const auto big = engine.submit(long_prompt, 4);
        const auto small = engine.submit(short_prompt, 8);
        int steps = 0, first_token_step = 0;
        std::uint32_t fed_before = 0;
        bool fed_last = false;
        while (engine.step()) {
            ++steps;
            const Request* b = engine.get(big);
            const Request* s = engine.get(small);
            if (first_token_step == 0 && !s->generated.empty()) {
                first_token_step = steps;
            }
            // Each step feeds the long prompt a whole chunk or nothing.
            // While the short request decodes and the long one is still
            // on its prompt, no two steps in a row feed it.
            const bool fed = b->n_fed != fed_before;
            if (b->n_fed <= long_prompt.size() && fed) {
                CHECK(b->n_fed - fed_before == 16);
            }
            const bool decoding =
                s->status == Status::kRunning && !s->generated.empty();
            if (decoding && b->n_fed < long_prompt.size()) {
                CHECK_FALSE((fed && fed_last));
            }
            fed_last = fed;
            fed_before = b->n_fed;
        }
        // Alone it would wait for 160 / 16 = 10 steps of the long one.
        CHECK(first_token_step >= 1);
        CHECK(first_token_step <= 2);
        CHECK(engine.get(big)->status == Status::kDone);
        CHECK(engine.get(small)->status == Status::kDone);
    }
}

// A short prompt arriving every step would take the budget before a
// long prompt whose chunk needs all of it; after prefill_max_wait (2)
// steps unfed, the long one goes first. The skipped steps of
// decode_share do not count, so its first chunk comes within about
// twice (2 + 1) steps.
TEST_CASE("a stream of short prompts does not starve a long one",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    std::vector<locus::tok::TokenId> long_prompt;
    while (long_prompt.size() < 64) {
        const auto t = tok.encode(
            "Once upon a time, there was a little girl named Lily who "
            "loved to explore the forest near her home every day. ",
            long_prompt.empty());
        long_prompt.insert(long_prompt.end(), t.begin(), t.end());
    }
    long_prompt.resize(64);
    // 15 tokens: with a budget of 16, it leaves 1, too few for the long
    // prompt's 16-token chunk.
    const std::vector<locus::tok::TokenId> short_prompt(
        long_prompt.begin(), long_prompt.begin() + 15);

    Engine::Config cfg;
    cfg.prefill_budget = 16;
    Engine engine(model, tok.eos_id(), cfg);
    const auto big = engine.submit(long_prompt, 2);
    engine.submit(short_prompt, 2);
    int steps = 0, first_chunk_step = 0;
    for (int i = 0; i < 40 && engine.step(); ++i) {
        ++steps;
        if (first_chunk_step == 0 && engine.get(big)->n_fed > 0) {
            first_chunk_step = steps;
        }
        engine.submit(short_prompt, 2);
    }
    CHECK(first_chunk_step >= 1);
    CHECK(first_chunk_step <= 2 * (2 + 1) + 1);
    engine.run_to_completion();
    CHECK(engine.get(big)->status == Status::kDone);
}

TEST_CASE("speculative decoding matches greedy output",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    // A repetitive prompt makes the greedy continuation echo earlier
    // n-grams, so prompt-lookup drafts get accepted (exercises the
    // accept path, not just the correction path). ngram=2 widens
    // matches on the toy vocab.
    auto prompt = tok.encode(
        "the cat sat on the mat the cat sat on the mat the cat sat "
        "on the mat the cat sat on the",
        true);

    Engine baseline(model, tok.eos_id(), Engine::Config{});
    const auto id = baseline.submit(prompt, 48);
    baseline.run_to_completion();
    const auto want = baseline.get(id)->generated;

    // Adaptive (the default) and fixed draft lengths.
    for (const bool adaptive : {true, false}) {
        CAPTURE(adaptive);
        Engine::Config cfg;
        cfg.speculative = true;
        cfg.spec_ngram = 2;
        cfg.spec_adaptive = adaptive;
        Engine engine(model, tok.eos_id(), cfg);
        const auto a = engine.submit(prompt, 48);
        engine.run_to_completion();
        // Greedy spec decode is byte-exact to plain greedy.
        REQUIRE(engine.get(a)->generated == want);
        REQUIRE(engine.spec_steps() > 0);  // verify ran
        // With fixed lengths the drafts, and so the accepts, depend
        // only on the model's greedy output. Adaptive lengths depend on
        // the measured forward times too: where a verify row costs
        // about a decode step (a slow CPU, this tiny model), one
        // rejected first verify is enough to stop drafting (i#482).
        if (!adaptive) {
            REQUIRE(engine.spec_accepted_tokens() > 0);  // and accepted
        }
        REQUIRE(engine.spec_drafted_tokens() >=
                engine.spec_accepted_tokens());
        std::uint64_t verifies = 0;
        for (const auto n : engine.spec_draft_counts()) {
            verifies += n;
        }
        REQUIRE(verifies == engine.spec_steps());
        // i#1220: one verify-phase observation a verify, of its drafts
        // plus the pending token (at least 2).
        const auto& vt = engine.metrics()
                             .step_tokens[static_cast<std::size_t>(
                                 locus::engine::EngineMetrics::Phase::
                                     kVerify)]
                             .snapshot();
        REQUIRE(vt.count == engine.spec_steps());
        REQUIRE(vt.cumulative[0] == 0);  // le="1": none
    }
}

// i#1749: the verify step argmaxes raw logits and records no logprobs,
// so a greedy request with a penalty or with logprobs takes the
// per-token path: the same tokens and one logprob entry per token as
// with speculative off. The gate is per request: a plain greedy request
// beside them still drafts.
TEST_CASE("speculative decoding skips requests with penalties or logprobs",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    // A repetitive prompt, so the n-gram drafter finds drafts.
    const auto prompt = tok.encode(
        "the cat sat on the mat the cat sat on the mat the cat sat "
        "on the mat the cat sat on the",
        true);
    locus::model::SamplingParams pen;  // greedy, with a penalty
    pen.frequency_penalty = 1.0f;
    const locus::engine::LogprobsOpt lp{true, 3};
    struct Case {
        const char* name;
        locus::model::SamplingParams sampling;
        locus::engine::LogprobsOpt logprobs;
    };
    const Case cases[] = {{"frequency penalty", pen, {}},
                          {"logprobs", {}, lp}};
    Engine::Config spec_cfg;
    spec_cfg.speculative = true;
    spec_cfg.spec_ngram = 2;
    spec_cfg.spec_adaptive = false;  // drafts depend on the output only
    for (const Case& c : cases) {
        INFO(c.name);
        Engine base(model, tok.eos_id(), Engine::Config{});
        const auto b = base.submit(prompt, 32, c.sampling, 0, nullptr,
                                   c.logprobs);
        base.run_to_completion();
        // The case and a plain greedy request in one speculative engine.
        Engine engine(model, tok.eos_id(), spec_cfg);
        const auto s = engine.submit(prompt, 32, c.sampling, 0, nullptr,
                                     c.logprobs);
        const auto plain = engine.submit(prompt, 32);
        engine.run_to_completion();
        const auto* rs = engine.get(s);
        REQUIRE(rs->status == Status::kDone);
        REQUIRE(rs->generated == base.get(b)->generated);
        REQUIRE(rs->logprobs.size() == base.get(b)->logprobs.size());
        if (c.logprobs.enabled) {
            REQUIRE(rs->logprobs.size() == rs->generated.size());
        }
        // It never took a verify step; the plain one did.
        CHECK(rs->spec.accepted + rs->spec.rejected == 0);
        const auto* rp = engine.get(plain);
        CHECK(rp->spec.accepted + rp->spec.rejected > 0);
        CHECK(engine.spec_steps() > 0);
    }
}

TEST_CASE("speculative decoding on the vulkan backend matches greedy",
          "[engine][e2e][vulkan]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    auto prompt = tok.encode(
        "the cat sat on the mat the cat sat on the mat the cat sat "
        "on the mat the cat sat on the",
        true);

    Engine baseline(model, tok.eos_id(), Engine::Config{});
    const auto id = baseline.submit(prompt, 48);
    baseline.run_to_completion();
    const auto want = baseline.get(id)->generated;

    // Vulkan opts out of batched decode but verifies drafts through
    // forward_batch (all logits): speculative decode must run there.
    Engine::Config cfg;
    cfg.speculative = true;
    cfg.spec_ngram = 2;
    Engine engine(model, tok.eos_id(), cfg);
    const auto a = engine.submit(prompt, 48);
    engine.run_to_completion();
    REQUIRE(engine.get(a)->generated == want);
    REQUIRE(engine.spec_steps() > 0);
    REQUIRE(engine.spec_accepted_tokens() > 0);
}

TEST_CASE("engine on the vulkan backend matches CPU output",
          "[engine][e2e][vulkan]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    auto p0 = tok.encode("Once upon a time", true);
    auto p1 = tok.encode("The little dog", true);
    // References on the default (CPU) backend.
    auto want0 = reference_generate(model, tok, p0, 20);
    auto want1 = reference_generate(model, tok, p1, 20);

    model.use_backend(
        *locus::backend::find_backend("vulkan"));
    Engine engine(model, tok.eos_id());
    auto id0 = engine.submit(p0, 20);
    auto id1 = engine.submit(p1, 20);
    engine.run_to_completion();

    REQUIRE(engine.get(id0)->status == Status::kDone);
    REQUIRE(engine.get(id1)->status == Status::kDone);
    REQUIRE(engine.get(id0)->generated == want0);
    REQUIRE(engine.get(id1)->generated == want1);
    REQUIRE(engine.free_blocks() == engine.total_blocks());
}

// i#431: concurrent requests on Vulkan decode together through the
// multi-sequence forward. Greedy tokens must match each request alone
// (the logits may differ in the last bits, #432, so greedy is the
// check).
TEST_CASE("vulkan batched decode matches each request alone",
          "[engine][e2e][vulkan]") {
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/llama-3.2-1b-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q8_0.gguf absent");
    }
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));
    const std::vector<std::vector<locus::tok::TokenId>> prompts{
        {128000, 791, 3925, 315, 279, 3363, 315, 22463, 12302},
        {128000, 40, 1093, 311, 4321, 922},
        {128000, 32, 4062, 14198, 39935, 35308, 927, 279},
        {128000, 791, 1888, 961, 315, 264, 1695, 6237, 374, 279}};
    constexpr std::uint32_t kGen = 24;
    std::vector<std::vector<locus::tok::TokenId>> alone;
    for (const auto& p : prompts) {
        Engine e(model, static_cast<locus::tok::TokenId>(-1), {});
        const auto id = e.submit(p, kGen);
        e.run_to_completion();
        alone.push_back(e.get(id)->generated);
    }
    Engine e(model, static_cast<locus::tok::TokenId>(-1), {});
    std::vector<std::uint64_t> ids;
    for (const auto& p : prompts) {
        ids.push_back(e.submit(p, kGen));
    }
    e.run_to_completion();
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        INFO("request " << i);
        REQUIRE(e.get(ids[i])->generated.size() == kGen);
        CHECK(e.get(ids[i])->generated == alone[i]);
    }
    locus::backend::vulkan_reset_state();
}

TEST_CASE("oversized request fails instead of wedging",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine::Config cfg;
    cfg.n_blocks = 1;  // 16 positions total
    cfg.decode_headroom = 0;
    Engine engine(model, tok.eos_id(), cfg);
    auto id = engine.submit(tok.encode("Once upon a time", true),
                            64);
    engine.run_to_completion();

    REQUIRE(engine.get(id)->status == Status::kFailed);
    REQUIRE(engine.free_blocks() == engine.total_blocks());
}

TEST_CASE("admit_error rejects prompts the pool can never hold",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine engine(model, tok.eos_id());  // default full-context pool
    const std::uint32_t n_ctx = model.hparams().n_ctx;

    // A short prompt is admissible.
    REQUIRE(engine.admit_error(1).empty());
    // A prompt at or beyond the context window is not.
    REQUIRE_FALSE(engine.admit_error(n_ctx).empty());
    REQUIRE_FALSE(engine.admit_error(n_ctx + 100).empty());

    // A tiny KV pool rejects a prompt that would not fit it even
    // though the prompt is within the context window.
    Engine::Config tiny;
    tiny.n_blocks = 1;
    Engine small(model, tok.eos_id(), tiny);
    REQUIRE_FALSE(small.admit_error(n_ctx - 1).empty());
}

// i#1741: "" encodes to no tokens on a tokenizer with no BOS. The
// server refuses it in admit_error; a direct submit of no tokens ends
// at once as kFailed on every scheduler (it used to sit in running_ for
// ever, or read generated[0] of an empty vector on the per-token path),
// and a normal request beside it still finishes.
TEST_CASE("an empty prompt fails at once on every scheduler", "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine probe(model, tok.eos_id());
    REQUIRE(probe.admit_error(0) == "prompt is empty");

    struct Mode {
        bool batched, speculative;
    };
    for (const Mode m : {Mode{true, false}, Mode{false, false},
                         Mode{false, true}}) {
        INFO("batched " << m.batched << " speculative " << m.speculative);
        Engine::Config cfg;
        cfg.batched_decode = m.batched;
        cfg.speculative = m.speculative;
        Engine engine(model, tok.eos_id(), cfg);
        const auto empty = engine.submit({}, 16);
        // Terminal before any step, and nothing left to run.
        REQUIRE(engine.get(empty)->status == Status::kFailed);
        REQUIRE(engine.get(empty)->error == "prompt is empty");
        REQUIRE_FALSE(engine.has_runnable_work());
        const auto ok = engine.submit(tok.encode("Once upon a time", true),
                                      8);
        engine.run_to_completion();
        REQUIRE(engine.get(ok)->status == Status::kDone);
        REQUIRE(engine.get(empty)->status == Status::kFailed);
        REQUIRE(engine.get(empty)->generated.empty());
        REQUIRE_FALSE(engine.has_runnable_work());
        REQUIRE(engine.free_blocks() == engine.total_blocks());
    }
}

TEST_CASE("un-admissible prompt parks the loop instead of wedging it",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine engine(model, tok.eos_id());
    const std::uint32_t n_ctx = model.hparams().n_ctx;

    // Bypass admit_error and hand the engine a prompt larger than the
    // whole context: it can never be admitted. Pre-fix, step() would
    // report "more work" forever and run_to_completion would spin
    // (the server's worker held its mutex the whole time -> wedge).
    std::vector<locus::tok::TokenId> huge(
        static_cast<std::size_t>(n_ctx) + 50, 1);
    const auto id = engine.submit(huge, 8);

    REQUIRE_FALSE(engine.has_runnable_work());
    engine.run_to_completion();  // must return, not hang
    REQUIRE(engine.get(id)->status == Status::kWaiting);

    // A well-sized request submitted alongside is still runnable.
    Engine ok(model, tok.eos_id());
    ok.submit(tok.encode("Once upon a time", true), 4);
    REQUIRE(ok.has_runnable_work());
}

// R2 (#59): a finished request must release its heavy scratch/input
// buffers -- r.logits (n_vocab floats) and r.prompt -- or a long-lived
// server retains them for every completed request and grows without
// bound. The client result (generated / logprobs) is retained.
TEST_CASE("finished requests reclaim their scratch buffers",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    Engine engine(model, tok.eos_id());
    const auto id =
        engine.submit(tok.encode("Once upon a time", true), 24);
    engine.run_to_completion();

    const auto* r = engine.get(id);
    REQUIRE(r->status == Status::kDone);
    REQUIRE_FALSE(r->generated.empty());       // result kept
    // Pre-fix: logits.capacity()==n_vocab, prompt still populated.
    REQUIRE(r->logits.capacity() == 0);        // n_vocab scratch freed
    REQUIRE(r->prompt.empty());                // prompt freed
}

// R2 follow-up: even the small terminal Request RECORD must not
// accumulate forever. release() drops it on consume, and a backstop
// cap evicts the oldest terminal records so an abandoned request
// (client never consumes) cannot grow requests_ without bound.
TEST_CASE("finished request records are evicted (cap + release)",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine::Config cfg;
    cfg.max_retained_terminal = 3;  // tiny cap for the test
    Engine engine(model, tok.eos_id(), cfg);

    // Submit + drain one at a time so finish order == submit order.
    std::vector<std::uint64_t> ids;
    for (int i = 0; i < 8; ++i) {
        ids.push_back(
            engine.submit(tok.encode("Once upon a time", true), 2));
        engine.run_to_completion();  // no release: "abandoned"
    }

    // Only the last `cap` terminal records survive; older ones are
    // evicted oldest-first by the backstop.
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const bool retained = i >= ids.size() - cfg.max_retained_terminal;
        if (retained) {
            REQUIRE(engine.get(ids[i]) != nullptr);
        } else {
            REQUIRE(engine.get(ids[i]) == nullptr);  // evicted
        }
    }

    // release() drops a retained terminal record on consume.
    const std::uint64_t last = ids.back();
    REQUIRE(engine.get(last) != nullptr);
    engine.release(last);
    REQUIRE(engine.get(last) == nullptr);
    // release() on an unknown id is a harmless no-op.
    engine.release(999999);
}

// Prompt caching (KV prefix reuse): the per-request accounting the API
// usage block reports. First request writes the block-aligned prefix
// to the cache (cached > 0, reused == 0); an identical second request
// adopts it (reused > 0, cached == 0).
TEST_CASE("prefix cache reports reused/cached token accounting",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    Engine::Config cfg;
    cfg.prefix_cache = true;
    Engine engine(model, tok.eos_id(), cfg);

    // 64 tokens spans several KV blocks whatever the block size, so a
    // cacheable block-aligned prefix exists. Token id 5 avoids BOS/EOS.
    const std::vector<locus::tok::TokenId> prompt(64, 5);

    const auto id1 = engine.submit(prompt, 2);
    engine.run_to_completion();
    const auto* r1 = engine.get(id1);
    REQUIRE(r1 != nullptr);
    REQUIRE(r1->status == Status::kDone);
    REQUIRE(r1->reused_prefix_tokens == 0);  // nothing cached yet
    REQUIRE(r1->cached_prefix_tokens > 0);   // wrote the prefix

    const auto id2 = engine.submit(prompt, 2);
    engine.run_to_completion();
    const auto* r2 = engine.get(id2);
    REQUIRE(r2 != nullptr);
    REQUIRE(r2->status == Status::kDone);
    REQUIRE(r2->reused_prefix_tokens > 0);   // adopted the cached prefix
    REQUIRE(r2->cached_prefix_tokens == 0);  // already fully cached
    // Reused can't exceed the prompt, and leaves >=1 token to reprefill.
    REQUIRE(r2->reused_prefix_tokens < prompt.size());
}

// i#1748: a request reuses only its own scope's cached prefixes: the same
// prompt under another scope reports 0 reused tokens, the same scope a
// hit. The shared scope 0 is one more scope.
TEST_CASE("the prefix cache serves each scope only its own prefixes",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    Engine::Config cfg;
    cfg.prefix_cache = true;
    Engine engine(model, tok.eos_id(), cfg);
    const std::vector<locus::tok::TokenId> prompt(64, 5);
    const auto run = [&](std::uint64_t scope) {
        const auto id =
            engine.submit(prompt, 2, {}, 0, nullptr, {}, scope);
        engine.run_to_completion();
        REQUIRE(engine.get(id)->status == Status::kDone);
        return engine.get(id)->reused_prefix_tokens;
    };
    CHECK(run(7) == 0);  // nothing cached yet
    CHECK(run(7) > 0);   // the same scope hits
    CHECK(run(8) == 0);  // another scope does not
    CHECK(run(0) == 0);  // nor the shared one
    CHECK(run(8) > 0);   // scope 8 now has its own entry
}

TEST_CASE("prefix cache adopts a long prompt without self-eviction",
          "[engine]") {
    // Regression: admission must adopt the cached prefix BEFORE it
    // sizes (and evicts for) the incoming prompt. A prompt long enough
    // that its pinned prefix leaves too few free blocks for its own
    // FULL length used to evict that prefix to admit itself, then find
    // nothing to adopt -- so the second identical request re-prefilled
    // from scratch instead of reusing.
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    std::string s;
    for (int i = 0; i < 40; ++i) {
        s += "the quick brown fox jumps over the lazy dog. ";
    }
    const auto prompt = tok.encode(s, true);

    Engine::Config cfg;
    cfg.prefix_cache = true;
    Engine engine(model, tok.eos_id(), cfg);
    CAPTURE(prompt.size(), engine.total_blocks());

    const auto id1 = engine.submit(prompt, 2);
    engine.run_to_completion();
    CAPTURE(static_cast<int>(engine.get(id1)->status),
            engine.free_blocks());
    REQUIRE(engine.get(id1)->status == Status::kDone);

    const auto id2 = engine.submit(prompt, 2);
    engine.run_to_completion();
    CAPTURE(static_cast<int>(engine.get(id2)->status),
            engine.get(id2)->reused_prefix_tokens,
            engine.free_blocks());
    REQUIRE(engine.get(id2)->status == Status::kDone);
    // The second identical request must ADOPT the cached prefix, not
    // evict it to admit itself. Pre-fix this was 0.
    REQUIRE(engine.get(id2)->reused_prefix_tokens > 0);
}

// Multi-server (i#3) increment 1: running the layer stack in slices
// via forward_layers -- [0,k) then [k,L) against one shared cache --
// must be byte-identical to a single forward(). This is the in-process
// proof of the pipeline-parallel hand-off before any networking: the
// hidden state handed between slices reconstructs the exact same logits
// and the exact same greedy continuation.
TEST_CASE("execute-slice: layer-range forward matches full forward",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    const std::uint32_t L = model.hparams().n_layers;
    const std::uint32_t E = model.hparams().n_embd;
    const std::uint32_t V = model.hparams().n_vocab;
    REQUIRE(L >= 2);
    const auto prompt =
        tok.encode("Once upon a time, there was a little", true);
    constexpr int kGen = 12;

    // Drives prefill + greedy generation, feeding each token through
    // `step`. Captures the next-token logits right after prefill (a
    // tight bitwise check) and the generated token sequence.
    auto drive = [&](auto&& step, std::vector<float>& first_logits,
                     std::vector<locus::tok::TokenId>& gen) {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(V);
        for (auto t : prompt) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            step(t, cache, seq, ws, logits);
        }
        first_logits.assign(logits.begin(), logits.end());
        for (int i = 0; i < kGen; ++i) {
            const auto n = locus::model::argmax(logits);
            gen.push_back(n);
            if (n == tok.eos_id()) {
                break;
            }
            REQUIRE(cache.ensure_capacity(seq, 1));
            step(n, cache, seq, ws, logits);
        }
    };

    // Reference: the real single-call forward().
    auto mono = [&](locus::tok::TokenId t, locus::kv::PagedKvCache& c,
                    locus::kv::PagedKvCache::Seq& s,
                    locus::model::TransformerModel::Workspace& w,
                    std::span<float> out) {
        model.forward(t, c, s, w, out);
    };
    std::vector<float> ref_logits;
    std::vector<locus::tok::TokenId> ref_gen;
    drive(mono, ref_logits, ref_gen);
    REQUIRE(ref_gen.size() >= 1);

    // Runs one token through the ordered stage boundaries `bounds`
    // (0 .. L), handing the residual stream between slices.
    auto sliced = [&](const std::vector<std::uint32_t>& bounds) {
        return [&, bounds](locus::tok::TokenId t,
                           locus::kv::PagedKvCache& c,
                           locus::kv::PagedKvCache::Seq& s,
                           locus::model::TransformerModel::Workspace& w,
                           std::span<float> out) {
            std::vector<float> hidden(E);
            std::vector<float> prev;
            for (std::size_t i = 0; i + 1 < bounds.size(); ++i) {
                const std::uint32_t a = bounds[i], b = bounds[i + 1];
                const bool firstS = i == 0;
                const bool lastS = i + 2 == bounds.size();
                std::span<const float> hin =
                    firstS ? std::span<const float>{}
                           : std::span<const float>(prev);
                std::span<float> ob =
                    lastS ? out : std::span<float>(hidden);
                model.forward_layers(firstS ? t : 0, hin, a, b, c, s,
                                     w, ob);
                if (!lastS) {
                    prev = hidden;  // hand off to the next slice
                }
            }
        };
    };

    // Every 2-way split point must reproduce the reference exactly.
    for (std::uint32_t k = 1; k < L; ++k) {
        std::vector<float> k_logits;
        std::vector<locus::tok::TokenId> k_gen;
        drive(sliced({0, k, L}), k_logits, k_gen);
        CAPTURE(k);
        REQUIRE(k_gen == ref_gen);
        REQUIRE(k_logits == ref_logits);  // bitwise-identical logits
    }

    // A 3-way split exercises a middle slice (hidden in AND out).
    if (L >= 3) {
        std::vector<float> m_logits;
        std::vector<locus::tok::TokenId> m_gen;
        drive(sliced({0, 1, L - 1, L}), m_logits, m_gen);
        REQUIRE(m_gen == ref_gen);
        REQUIRE(m_logits == ref_logits);
    }
}

// i#64: a lone request whose decode outgrows its admitted headroom must
// reclaim evictable (pinned-but-reusable) prefix-cache blocks to grow,
// rather than failing "kv pool too small" while reclaimable blocks
// exist. Pre-fix the growth path consulted only the raw free list and,
// with nothing to preempt, failed the request. Fail-before/pass-after:
// pre-fix the final request ends kFailed; post-fix it ends kDone with
// byte-identical output.
TEST_CASE("decode growth reclaims prefix-cache blocks before failing",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    // The lone request: 32 tokens == two full blocks (block_tokens 16),
    // so with decode_headroom 0 admission reserves exactly the prompt
    // and the first decode token already needs a fresh block. Token id
    // 5 avoids BOS/EOS and shares no prefix with the fillers below.
    const std::vector<locus::tok::TokenId> prompt(32, 5);
    const std::uint32_t max_new = 24;

    // Reference on a roomy, cache-free pool.
    Engine baseline(model, tok.eos_id(), Engine::Config{});
    const auto rid = baseline.submit(prompt, max_new);
    baseline.run_to_completion();
    REQUIRE(baseline.get(rid)->status == Status::kDone);
    const auto want = baseline.get(rid)->generated;

    Engine::Config cfg;
    cfg.prefix_cache = true;
    cfg.decode_headroom = 0;
    cfg.n_blocks = 6;  // 96 positions; the run needs >2 blocks to grow
    Engine engine(model, tok.eos_id(), cfg);

    // Pin blocks with distinct one-block prefixes: each filler is 16
    // tokens of a distinct id, run to completion, leaving its full
    // block pinned in the prefix cache (the tail frees). Distinct ids
    // mean the lone request shares no prefix and cannot adopt them.
    for (locus::tok::TokenId id = 6; id <= 9; ++id) {
        const std::vector<locus::tok::TokenId> filler(16, id);
        const auto fid = engine.submit(filler, 1);
        engine.run_to_completion();
        REQUIRE(engine.get(fid)->status == Status::kDone);
    }
    // The pool is now mostly pinned by reusable prefix blocks.
    CAPTURE(engine.free_blocks(), engine.total_blocks());
    REQUIRE(engine.free_blocks() < engine.total_blocks());

    // Admitted on headroom (prompt fits total_blocks), the lone request
    // then grows past it; with no peer to preempt it must evict the
    // pinned prefixes to make room instead of erroring.
    const auto id = engine.submit(prompt, max_new);
    engine.run_to_completion();
    const auto* r = engine.get(id);
    REQUIRE(r != nullptr);
    CAPTURE(static_cast<int>(r->status), r->error,
            engine.free_blocks());
    REQUIRE(r->status == Status::kDone);  // pre-fix: kFailed
    REQUIRE(r->generated == want);        // reclaim is byte-neutral
}

// i#1747: a waiting request that cannot fit even after emptying the
// prefix cache (running sequences hold the rest of the pool) leaves the
// cache alone. Before, each failed admission evicted every entry for no
// gain. A probe that starts with the cached prefix shows it survived.
TEST_CASE("a waiting request that cannot fit keeps the prefix cache",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    using Tokens = std::vector<locus::tok::TokenId>;
    Engine::Config cfg;
    cfg.prefix_cache = true;
    cfg.decode_headroom = 0;
    cfg.n_blocks = 8;  // 16 tokens a block
    Engine engine(model, tok.eos_id(), cfg);
    // P: two blocks, cached by a finished request (only the cache holds
    // them now).
    const Tokens p(32, 5);
    const auto a = engine.submit(p, 1);
    engine.run_to_completion();
    REQUIRE(engine.get(a)->status == Status::kDone);
    // R runs and holds 4 blocks after its first step (admission checks
    // room but reserves none; the prefill takes the blocks). Then W
    // needs 6 blocks, more than the 2 free plus the cache's 2, so W
    // waits. A few steps give W several failed admissions; then W is
    // cancelled, so nothing after it needs room (W's admission after R
    // ends would rightly evict P, the oldest entry).
    const auto r = engine.submit(Tokens(48, 6), 8);
    engine.step();
    REQUIRE(engine.get(r)->seq.blocks.size() == 4);
    REQUIRE(engine.free_blocks() == 2);  // P's 2 still cached
    const auto w = engine.submit(Tokens(96, 7), 1);
    for (int i = 0; i < 3; ++i) {
        engine.step();
    }
    CAPTURE(engine.get(r)->generated.size(), engine.free_blocks());
    REQUIRE(engine.get(r)->status == Status::kRunning);
    REQUIRE(engine.get(w)->status == Status::kWaiting);
    CHECK(engine.free_blocks() == 2);  // before the fix: 4 (P evicted)
    engine.cancel(w);
    engine.run_to_completion();
    REQUIRE(engine.get(r)->status == Status::kDone);
    // The probe shares P: it reuses P's 32 tokens (0 before the fix,
    // when W's first failed admission had evicted P).
    Tokens probe = p;
    probe.insert(probe.end(), 8, 8);
    const auto b = engine.submit(probe, 1);
    engine.run_to_completion();
    REQUIRE(engine.get(b)->status == Status::kDone);
    CHECK(engine.get(b)->reused_prefix_tokens == 32);
}

// i#1747: a running sequence that grows when the pool is full and the
// cache's blocks are all shared with running sequences (nothing to
// reclaim) preempts a victim instead of emptying the cache; the growth
// then succeeds and the cached prefix stays. Outputs stay byte-exact.
TEST_CASE("growth with nothing to reclaim preempts and keeps the prefix",
          "[engine][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    using Tokens = std::vector<locus::tok::TokenId>;
    const Tokens p(16, 5);  // one block
    Tokens r1p = p;         // R1 adopts P, so P's block is shared
    r1p.insert(r1p.end(), 32, 6);
    const Tokens r2p(48, 7);
    const std::uint32_t max_new = 24;
    // References on a roomy, cache-free pool.
    Engine base(model, tok.eos_id(), Engine::Config{});
    const auto b1 = base.submit(r1p, max_new);
    const auto b2 = base.submit(r2p, max_new);
    base.run_to_completion();
    Engine::Config cfg;
    cfg.prefix_cache = true;
    cfg.decode_headroom = 0;
    cfg.n_blocks = 8;
    Engine engine(model, tok.eos_id(), cfg);
    const auto a = engine.submit(p, 1);
    engine.run_to_completion();
    REQUIRE(engine.get(a)->status == Status::kDone);
    // R1 (3 blocks, P's adopted) and R2 (3 blocks) fill 6 of 7 free
    // blocks; both grow past the pool, R2 (the newest) is preempted.
    const auto id1 = engine.submit(r1p, max_new);
    const auto id2 = engine.submit(r2p, max_new);
    engine.run_to_completion();
    REQUIRE(engine.get(id1)->status == Status::kDone);
    REQUIRE(engine.get(id2)->status == Status::kDone);
    CHECK(engine.get(id1)->generated == base.get(b1)->generated);
    CHECK(engine.get(id2)->generated == base.get(b2)->generated);
    // P's entry survived: a probe sharing only P reuses its 16 tokens.
    Tokens probe = p;
    probe.insert(probe.end(), 8, 8);
    const auto pb = engine.submit(probe, 1);
    engine.run_to_completion();
    CHECK(engine.get(pb)->reused_prefix_tokens == 16);
}

// i#589: after a step() that throws (a lost GPU), fail_running() fails
// the running requests with the reason and frees their blocks; a
// waiting one stays queued and then runs normally.
TEST_CASE("engine fail_running fails running requests and frees KV",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const auto prompt = tok.encode("Once upon a time", true);

    Engine::Config cfg;
    cfg.max_running = 1;  // the second request waits
    Engine engine(model, tok.eos_id(), cfg);
    const auto a = engine.submit(prompt, 64);
    const auto b = engine.submit(prompt, 8);
    for (int i = 0; i < 16 && engine.get(a)->generated.empty(); ++i) {
        engine.step();
    }
    REQUIRE(engine.get(a)->status == Status::kRunning);
    REQUIRE(engine.get(b)->status == Status::kWaiting);

    REQUIRE(engine.fail_running("vulkan: wait idle") == 1);
    REQUIRE(engine.get(a)->status == Status::kFailed);
    REQUIRE(engine.get(a)->error == "vulkan: wait idle");
    REQUIRE(engine.free_blocks() == engine.total_blocks());

    engine.run_to_completion();
    REQUIRE(engine.get(b)->status == Status::kDone);
    REQUIRE(engine.get(b)->generated.size() == 8);
    REQUIRE(engine.fail_running("x") == 0);  // nothing running
}

// i#81: cancel() stops a RUNNING request early, frees its KV blocks,
// and marks it kCancelled -- the primitive the server uses when a
// client disconnects so an abandoned request does not run to
// max_tokens. A peer admitted afterwards still generates normally
// (cancel is byte-neutral to others), proving the pool was reclaimed.
TEST_CASE("engine cancel frees a running request and is byte-neutral",
          "[engine]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    const auto prompt = tok.encode("Once upon a time", true);
    const std::uint32_t max_new = 256;

    // Reference: what the prompt generates with 8 new tokens on a
    // clean engine, to compare a post-cancel peer against.
    Engine ref(model, tok.eos_id(), Engine::Config{});
    const auto rid = ref.submit(prompt, 8);
    ref.run_to_completion();
    const auto want = ref.get(rid)->generated;

    Engine engine(model, tok.eos_id(), Engine::Config{});
    const auto id = engine.submit(prompt, max_new);
    // Step until the request is running and has produced a token.
    for (int i = 0; i < 16 && engine.get(id)->generated.empty(); ++i) {
        engine.step();
    }
    REQUIRE(engine.get(id)->status == Status::kRunning);
    REQUIRE(engine.free_blocks() < engine.total_blocks());  // holds KV

    engine.cancel(id);
    REQUIRE(engine.get(id)->status == Status::kCancelled);
    REQUIRE(engine.get(id)->generated.size() < max_new);  // stopped early
    REQUIRE(engine.free_blocks() == engine.total_blocks());  // KV freed
    REQUIRE(engine.idle());  // nothing left to run

    // A fresh request now runs normally on the reclaimed pool.
    const auto pid = engine.submit(prompt, 8);
    engine.run_to_completion();
    REQUIRE(engine.get(pid)->status == Status::kDone);
    REQUIRE(engine.get(pid)->generated == want);

    // cancel() on a terminal or unknown id is a no-op.
    engine.cancel(id);
    engine.cancel(999999);
    REQUIRE(engine.get(id)->status == Status::kCancelled);
}
