#include "locus/server/engine_group.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/http/loop_connection.hpp"
#include "locus/model/transformer.hpp"
#include "locus/server/engine_loop.hpp"
#include "locus/server/gen_reply.hpp"
#include "locus/tok/tokenizer.hpp"

using locus::server::EngineGroup;
using locus::server::EngineLoop;

namespace {

std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/stories260K.gguf";
}

/** Greedy tokens of each prompt, one at a time on one engine. */
std::vector<std::vector<locus::tok::TokenId>> alone(
    const locus::model::TransformerModel& model, locus::tok::TokenId eos,
    const std::vector<std::vector<locus::tok::TokenId>>& prompts,
    std::uint32_t n) {
    EngineLoop loop(model, eos, {});
    std::vector<std::vector<locus::tok::TokenId>> out;
    for (const auto& p : prompts) {
        const std::uint64_t id = loop.submit(p, n);
        out.push_back(loop.wait_done(id).generated);
        loop.release(id);
    }
    return out;
}

/** Submits both prompts at once (one per engine), then waits. */
std::vector<std::vector<locus::tok::TokenId>> together(
    EngineGroup& group,
    const std::vector<std::vector<locus::tok::TokenId>>& prompts,
    std::uint32_t n, std::vector<std::size_t>& engines) {
    std::vector<std::uint64_t> ids;
    for (const auto& p : prompts) {
        ids.push_back(group.submit(p, n));
        engines.push_back(group.engine_of(ids.back()));
    }
    std::vector<std::vector<locus::tok::TokenId>> out;
    for (const std::uint64_t id : ids) {
        const auto v = group.wait_done(id);
        CHECK(v.status == locus::engine::Status::kDone);
        out.push_back(v.generated);
        group.release(id);
        group.release(id);  // idempotent, as a stream may do
    }
    return out;
}

}  // namespace

TEST_CASE("engine slots: CPU shares, or one device per engine",
          "[engine_group]") {
    const auto one = EngineGroup::plan(1, {});
    REQUIRE(one.size() == 1);
    CHECK(one[0].threads == 0);  // the process pool, as before
    CHECK(one[0].vulkan_device == -1);

    const auto three = EngineGroup::plan(3, {});
    REQUIRE(three.size() == 3);
    for (const auto& s : three) {
        CHECK(s.threads >= 1);
        CHECK(s.vulkan_device == -1);
    }

    const auto two = EngineGroup::plan(2, {1, 0});
    REQUIRE(two.size() == 2);
    CHECK(two[0].vulkan_device == 1);
    CHECK(two[1].vulkan_device == 0);
    CHECK(two[0].threads == 0);

    CHECK_THROWS_AS(EngineGroup::plan(2, {0}), std::invalid_argument);
}

TEST_CASE("two CPU engines give each request the tokens of one engine",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::vector<std::vector<locus::tok::TokenId>> prompts = {
        tok.encode("Once upon a time", true),
        tok.encode("The little dog", true)};
    const auto want = alone(model, tok.eos_id(), prompts, 12);

    EngineGroup group(model, tok.eos_id(), {}, EngineGroup::plan(2, {}));
    REQUIRE(group.size() == 2);
    std::vector<std::size_t> engines;
    const auto got = together(group, prompts, 12, engines);
    CHECK(got == want);
    // Least-loaded: the second request went to the other engine.
    CHECK(engines[0] != engines[1]);
    // Both released: the next request goes to engine 0 again.
    const std::uint64_t id = group.submit(prompts[0], 2);
    CHECK(group.engine_of(id) == 0);
    group.wait_done(id);
    group.release(id);
    // The pools are summed.
    const auto s = group.stats();
    CHECK(s.total_blocks > 0);
    CHECK(s.free_blocks <= s.total_blocks);
}

// i#989: follow and take reach the engine that holds the id, and one
// hook serves both engines' workers.
TEST_CASE("two CPU engines: a followed request on each is taken whole",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::vector<std::vector<locus::tok::TokenId>> prompts = {
        tok.encode("Once upon a time", true),
        tok.encode("The little dog", true)};
    const auto want = alone(model, tok.eos_id(), prompts, 12);

    EngineGroup group(model, tok.eos_id(), {}, EngineGroup::plan(2, {}));
    std::atomic<int> calls{0};
    // The hook gets group ids (i#1005): the ids submit returned.
    std::mutex seen_mu;
    std::set<std::uint64_t> seen;
    group.set_progress_hook([&](std::span<const std::uint64_t> got) {
        calls.fetch_add(1);
        std::lock_guard<std::mutex> lk(seen_mu);
        seen.insert(got.begin(), got.end());
    });
    std::vector<std::uint64_t> ids;
    for (const auto& p : prompts) {
        ids.push_back(group.submit(p, 12));
        group.follow(ids.back());
    }
    REQUIRE(group.engine_of(ids[0]) != group.engine_of(ids[1]));
    std::vector<EngineLoop::View> acc(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto v = group.wait_done(ids[i]);
        REQUIRE(v.status == locus::engine::Status::kDone);
        // The terminal step queued everything before wait_done saw it.
        while (group.take(ids[i], acc[i])) {
        }
        CHECK(acc[i].status == locus::engine::Status::kDone);
        CHECK(acc[i].generated == want[i]);
        group.release(ids[i]);
    }
    CHECK(calls.load() > 0);
    group.set_progress_hook({});
    CHECK(seen == std::set<std::uint64_t>(ids.begin(), ids.end()));
}

// i#1005: the pump looks only at the entries with news. One engine
// runs one request at a time (max_running 1), so of 40 buffered
// generations one makes progress per step and the rest wait; the
// pump's visits then grow with the tokens, not with tokens x entries
// (before, every wake visited every live entry: about 40 x 20 x 9).
TEST_CASE("the generation pump visits only the requests that changed",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    locus::engine::Engine::Config cfg;
    cfg.max_running = 1;
    const locus::tok::TokenId never = model.hparams().n_vocab;
    EngineGroup group(model, never, cfg, EngineGroup::plan(1, {}));
    constexpr int kN = 40;
    constexpr std::uint32_t kTokens = 8;
    std::atomic<int> done{0};
    std::vector<std::shared_ptr<locus::http::LoopReply>> replies;
    {
        locus::server::GenPump pump(group, std::chrono::milliseconds(0));
        const auto prompt = tok.encode("Once upon a time", true);
        for (int i = 0; i < kN; ++i) {
            auto r = std::make_shared<locus::http::LoopReply>(-1, 1 << 20,
                                                              10000);
            replies.push_back(r);
            locus::server::GenReply gr;
            gr.finish = [](const EngineLoop::View& v,
                           locus::http::ServerResponse& res) {
                res.set_content(std::to_string(v.generated.size()),
                                "text/plain");
            };
            locus::http::Deferred d{
                r, [&done](int, std::uint64_t) { done.fetch_add(1); }, {}};
            pump.add(group.submit(prompt, kTokens), std::move(gr),
                     std::move(d), locus::http::Response{});
        }
        const auto until =
            std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (done.load() < kN && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(done.load() == kN);
        const std::uint64_t visits = pump.visits();
        INFO("visits=" << visits);
        // Per request: its first look, about one per token, its end.
        CHECK(visits <= std::uint64_t{kN} * (kTokens + 4));
    }
}

// i#980 on the event loop: a stream whose step throws after its head
// is reported through Deferred::stream_failed (the server logs and
// counts it), then ended truncated; a buffered reply that throws is a
// 500 and no stream failure.
TEST_CASE("the generation pump reports a stream that fails mid-way",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    EngineGroup group(model, tok.eos_id(), {}, EngineGroup::plan(1, {}));
    std::atomic<int> failed{0}, done{0}, done_status{0};
    const auto prompt = tok.encode("Once upon a time", true);
    {
        locus::server::GenPump pump(group, std::chrono::milliseconds(0));
        for (const bool stream : {true, false}) {
            auto r = std::make_shared<locus::http::LoopReply>(-1, 1 << 20,
                                                              10000);
            locus::server::GenReply gr;
            gr.stream = stream;
            gr.step = [](const EngineLoop::View&, std::string&) -> bool {
                throw std::runtime_error("step bug");
            };
            gr.finish = [](const EngineLoop::View&,
                           locus::http::ServerResponse&) {
                throw std::runtime_error("finish bug");
            };
            locus::http::Deferred d{
                r,
                [&](int status, std::uint64_t) {
                    done_status = status;
                    done.fetch_add(1);
                },
                [&](const char*) { failed.fetch_add(1); }};
            const int before = done.load();
            pump.add(group.submit(prompt, 4), std::move(gr), std::move(d),
                     locus::http::Response{});
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (done.load() == before &&
                   std::chrono::steady_clock::now() < until) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            REQUIRE(done.load() == before + 1);
            CHECK(failed.load() == 1);  // the stream only
            if (!stream) {
                CHECK(done_status.load() == 500);
            }
        }
    }
}

namespace {

using Clock = std::chrono::steady_clock;

/** Waits up to `limit` for `ok`. @returns Whether it became true. */
template <typename F>
bool wait_for(F ok, std::chrono::seconds limit) {
    const auto until = Clock::now() + limit;
    while (!ok() && Clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return ok();
}

}  // namespace

// i#1752: the pump serves every engine's replies on one thread, and a
// cancel or release waited for the engine's step. Engine 0 steps slowly
// (400 ms, the seam holds the engine mutex as a long prefill chunk
// does); when a request there ends, the stream on engine 1 (a token
// every 20 ms) must keep moving. Before, its tokens stopped for about
// one slow step.
TEST_CASE("a request that ends on a slow engine does not stall another "
          "engine's stream",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const locus::tok::TokenId never = model.hparams().n_vocab;
    const auto prompt = tok.encode("Once upon a time", true);
    const bool leaves = GENERATE(false, true);
    INFO((leaves ? "the client leaves" : "a normal end"));

    EngineGroup group(model, never, {}, EngineGroup::plan(2, {}));
    group.set_step_delay_for_test(0, std::chrono::milliseconds(400));
    group.set_step_delay_for_test(1, std::chrono::milliseconds(20));
    // Engine 0 stays busy with a long request no reply follows.
    const std::uint64_t busy = group.submit(prompt, 1000);
    REQUIRE(group.engine_of(busy) == 0);

    std::vector<Clock::time_point> b_times;  // the pump thread's
    std::atomic<bool> b_done{false}, a_done{false};
    std::atomic<Clock::rep> a_end{0};
    {
        locus::server::GenPump pump(group, std::chrono::milliseconds(0));
        // The stream on engine 1: the time of each look with new tokens.
        auto rb = std::make_shared<locus::http::LoopReply>(-1, 1 << 20,
                                                           10000);
        locus::server::GenReply gb;
        gb.stream = true;
        std::size_t seen = 0;
        gb.step = [&](const EngineLoop::View& v, std::string& out) {
            if (v.generated.size() > seen) {
                seen = v.generated.size();
                b_times.push_back(Clock::now());
            }
            out = "x";
            return locus::engine::is_terminal(v.status);
        };
        // Own prompts: a shared opening would send them to one engine.
        const std::uint64_t b =
            group.submit(tok.encode("The little dog", true), 150);
        REQUIRE(group.engine_of(b) == 1);
        pump.add(b, std::move(gb),
                 locus::http::Deferred{
                     rb, [&](int, std::uint64_t) { b_done = true; }, {}},
                 locus::http::Response{});
        REQUIRE(wait_for([&] { return group.view(b).generated.size() > 5; },
                         std::chrono::seconds(30)));

        // The request that ends on engine 0: three tokens buffered, or a
        // stream whose step throws at its first token, which the pump
        // drops (cancel and release) as it does a client that left.
        auto ra = std::make_shared<locus::http::LoopReply>(-1, 1 << 20,
                                                           10000);
        locus::server::GenReply ga;
        ga.stream = leaves;
        ga.step = [](const EngineLoop::View&, std::string&) -> bool {
            throw std::runtime_error("the client left");
        };
        ga.finish = [](const EngineLoop::View&,
                       locus::http::ServerResponse& res) {
            res.set_content("done", "text/plain");
        };
        const std::uint64_t a = group.submit(
            tok.encode("One day a girl", true), leaves ? 1000 : 3);
        REQUIRE(group.engine_of(a) == 0);
        pump.add(a, std::move(ga),
                 locus::http::Deferred{ra,
                                       [&](int, std::uint64_t) {
                                           a_end = Clock::now()
                                                       .time_since_epoch()
                                                       .count();
                                           a_done = true;
                                       },
                                       {}},
                 locus::http::Response{});
        REQUIRE(wait_for([&] { return a_done.load(); },
                         std::chrono::seconds(30)));
        REQUIRE(wait_for([&] { return b_done.load(); },
                         std::chrono::seconds(30)));
    }
    // The largest gap between engine 1's tokens around A's end (the
    // stall, when there is one, comes just before A's done).
    const Clock::time_point end{Clock::duration(a_end.load())};
    const auto from = end - std::chrono::milliseconds(800);
    const auto to = end + std::chrono::milliseconds(800);
    Clock::duration gap{0};
    for (std::size_t i = 1; i < b_times.size(); ++i) {
        if (b_times[i] >= from && b_times[i - 1] <= to) {
            gap = std::max(gap, b_times[i] - b_times[i - 1]);
        }
    }
    const auto gap_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(gap).count();
    INFO("largest gap between engine 1 tokens around A's end: " << gap_ms
                                                                 << " ms");
    WARN("engine 1 token gap: " << gap_ms << " ms");
    CHECK(gap_ms < 150);
    group.post(busy, true, true);
}

// i#1752: post() applies a cancel and a release on the worker, before
// its next step: waiters see kCancelled, a release frees the request's
// KV and its load, an unknown id is a no-op.
TEST_CASE("posted cancels and releases reach the worker",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const locus::tok::TokenId never = model.hparams().n_vocab;
    const auto prompt = tok.encode("Once upon a time", true);
    EngineGroup group(model, never, {}, EngineGroup::plan(2, {}));
    const std::uint32_t total = group.stats().total_blocks;

    const std::uint64_t x = group.submit(prompt, 100000);
    group.follow(x);
    REQUIRE(wait_for([&] { return group.view(x).generated.size() > 2; },
                     std::chrono::seconds(30)));
    group.post(x, true, false);
    CHECK(group.wait_done(x).status == locus::engine::Status::kCancelled);
    EngineLoop::View acc;
    while (group.take(x, acc)) {
    }
    CHECK(acc.status == locus::engine::Status::kCancelled);
    group.post(x, false, true);
    // Gone once the worker applied the release (the cancel alone already
    // freed the KV, so free_blocks does not show the release); the load
    // hook ran under the engine mutex that view() takes.
    CHECK(wait_for([&] { return group.view(x).error ==
                                "unknown request id"; },
                   std::chrono::seconds(10)));
    CHECK(group.stats().free_blocks == total);
    group.post(x, false, true);           // twice, as a stream may
    group.post(123456789, true, true);    // unknown: nothing happens

    // A posted cancel-and-release takes y0 off engine 0's load, so a new
    // prompt (no prefix affinity) goes to engine 0, the least loaded.
    const std::uint64_t y0 = group.submit(prompt, 100000);
    // Its own prompt: the same opening would follow y0 to engine 0.
    const std::uint64_t y1 =
        group.submit(tok.encode("The little dog", true), 100000);
    REQUIRE(group.engine_of(y0) == 0);
    REQUIRE(group.engine_of(y1) == 1);
    group.post(y0, true, true);
    CHECK(wait_for([&] { return group.view(y0).error ==
                                "unknown request id"; },
                   std::chrono::seconds(10)));
    // Engine 0 is free again (y0 dropped; the hook ran under the engine
    // mutex that view() took), engine 1 holds y1.
    const std::uint64_t y2 =
        group.submit(tok.encode("A big red ball", true), 2);
    CHECK(group.engine_of(y2) == 0);
    group.post(y1, true, true);
    group.post(y2, true, true);
    CHECK(wait_for([&] { return group.stats().free_blocks == total; },
                   std::chrono::seconds(10)));
}

// i#1752 (pi): posted releases run before the step that admits, so on a
// pool that fits one request, the next one is admitted as soon as the
// first ends through the pump, with no "kv pool too small".
TEST_CASE("a posted release frees the pool for the request that waits",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const locus::tok::TokenId never = model.hparams().n_vocab;
    const auto prompt = tok.encode("Once upon a time", true);
    locus::engine::Engine::Config cfg;
    cfg.n_blocks = 3;  // 48 tokens: one request of 30 at a time
    EngineGroup group(model, never, cfg, EngineGroup::plan(1, {}));
    std::atomic<int> done{0};
    std::atomic<int> status{0};
    {
        locus::server::GenPump pump(group, std::chrono::milliseconds(0));
        for (int i = 0; i < 2; ++i) {
            auto r = std::make_shared<locus::http::LoopReply>(-1, 1 << 20,
                                                              10000);
            locus::server::GenReply gr;
            gr.finish = [&status](const EngineLoop::View& v,
                                  locus::http::ServerResponse& res) {
                // The pump's thread: no Catch2 macro here.
                if (v.status != locus::engine::Status::kDone) {
                    status = 1;
                }
                res.set_content(std::to_string(v.generated.size()),
                                "text/plain");
            };
            locus::http::Deferred d{
                r, [&done](int, std::uint64_t) { done.fetch_add(1); }, {}};
            pump.add(group.submit(prompt, 30), std::move(gr), std::move(d),
                     locus::http::Response{});
        }
        REQUIRE(wait_for([&] { return done.load() == 2; },
                         std::chrono::seconds(30)));
    }
    CHECK(status.load() == 0);
    CHECK(group.stats().free_blocks == group.stats().total_blocks);
}

// i#940: each engine has its own prefix cache, so a prompt goes to the
// engine that last served its first tokens (and reuses their KV there),
// unless that engine is busier than the least-loaded one by more than
// the slack (one request).
TEST_CASE("a prompt goes to the engine that holds its prefix",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    locus::engine::Engine::Config cfg;
    cfg.prefix_cache = true;
    // An EOS the model never emits: the long request runs until the
    // context ends it.
    const locus::tok::TokenId never = model.hparams().n_vocab;
    EngineGroup group(model, never, cfg, EngineGroup::plan(2, {}));
    std::vector<locus::tok::TokenId> shared;
    for (int i = 0; i < 40; ++i) {
        shared.push_back(1 + i % 200);
    }
    const auto with_tail = [&](locus::tok::TokenId t) {
        auto p = shared;
        p.push_back(t);
        return p;
    };
    std::vector<locus::tok::TokenId> other;
    for (int i = 0; i < 20; ++i) {
        other.push_back(300 + i);
    }

    // The prefix's first request: engine 0 (both idle), done, released.
    const std::uint64_t a = group.submit(with_tail(250), 2);
    REQUIRE(group.engine_of(a) == 0);
    group.wait_done(a);
    group.release(a);
    // Engine 0 takes one more request (another prefix), kept unreleased.
    const std::uint64_t x = group.submit(other, 4096);
    REQUIRE(group.engine_of(x) == 0);
    // By load the next would go to engine 1; its prefix sends it to 0,
    // one request over, and its first blocks come from the cache there.
    const std::uint64_t b = group.submit(with_tail(251), 2);
    CHECK(group.engine_of(b) == 0);
    CHECK(group.wait_done(b).reused_prefix_tokens > 0);
    // Engine 0 now holds two over engine 1: past the slack, so engine 1.
    const std::uint64_t c = group.submit(with_tail(252), 2);
    CHECK(group.engine_of(c) == 1);
    group.wait_done(c);
    for (const std::uint64_t id : {c, b}) {
        group.release(id);
    }
    group.cancel(x);
    group.wait_done(x);
    group.release(x);
}

// i#988: chat prompts share their template's first block, so routing by
// that block alone sends every conversation to the engine that took the
// last one. Two conversations with one 16-token preamble each go back to
// the engine that holds their own history (the longest matching prefix).
TEST_CASE("two conversations with one preamble keep their own engines",
          "[engine_group][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    locus::engine::Engine::Config cfg;
    cfg.prefix_cache = true;
    const locus::tok::TokenId never = model.hparams().n_vocab;
    EngineGroup group(model, never, cfg, EngineGroup::plan(2, {}));
    const auto run = [](int from, int n) {
        std::vector<locus::tok::TokenId> v;
        for (int i = 0; i < n; ++i) {
            v.push_back(from + i);
        }
        return v;
    };
    const auto cat = [](std::vector<std::vector<locus::tok::TokenId>> parts) {
        std::vector<locus::tok::TokenId> v;
        for (const auto& p : parts) {
            v.insert(v.end(), p.begin(), p.end());
        }
        return v;
    };
    const auto pre = run(1, 16);  // the shared preamble: one block
    const auto a1 = run(100, 16), a2 = run(120, 16);
    const auto b1 = run(200, 16), b2 = run(220, 16);
    const auto other = run(300, 20);
    const auto finish = [&](std::uint64_t id) {
        const auto v = group.wait_done(id);
        group.release(id);
        return v;
    };

    // Conversation A's first turn: engine 0 (both idle).
    const std::uint64_t ta1 = group.submit(cat({pre, a1, {50}}), 2);
    REQUIRE(group.engine_of(ta1) == 0);
    finish(ta1);
    // Engine 0 busy by two (the second follows the first's prefix), so
    // conversation B's first turn goes to engine 1.
    const std::uint64_t x1 = group.submit(other, 4096);
    const std::uint64_t x2 = group.submit(cat({other, {330}}), 4096);
    REQUIRE(group.engine_of(x1) == 0);
    REQUIRE(group.engine_of(x2) == 0);
    const std::uint64_t tb1 = group.submit(cat({pre, b1, {51}}), 2);
    REQUIRE(group.engine_of(tb1) == 1);
    finish(tb1);
    for (const std::uint64_t id : {x1, x2}) {
        group.cancel(id);
        finish(id);
    }

    // Both idle. The preamble's block last went to engine 1, but each
    // second turn goes to the engine of its own first turn, and reuses
    // the preamble and its first message from that engine's cache.
    const std::uint64_t ta2 = group.submit(cat({pre, a1, a2, {52}}), 2);
    CHECK(group.engine_of(ta2) == 0);
    CHECK(finish(ta2).reused_prefix_tokens >= 32);
    const std::uint64_t tb2 = group.submit(cat({pre, b1, b2, {53}}), 2);
    CHECK(group.engine_of(tb2) == 1);
    CHECK(finish(tb2).reused_prefix_tokens >= 32);
}

TEST_CASE("two Vulkan devices run one engine each with one device's tokens",
          "[engine_group][vulkan]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    if (!locus::backend::vulkan_backend_usable() ||
        locus::backend::vulkan_devices().size() < 2) {
        SKIP("needs two Vulkan devices");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::vector<std::vector<locus::tok::TokenId>> prompts = {
        tok.encode("Once upon a time", true),
        tok.encode("The little dog", true)};
    // The reference: prompt i alone on device i (the devices may round
    // differently, e.g. V3D and llvmpipe), each a one-engine group.
    const int before = locus::backend::vulkan_thread_device();
    std::vector<std::vector<locus::tok::TokenId>> want;
    for (int d = 0; d < 2; ++d) {
        EngineGroup one(model, tok.eos_id(), {}, EngineGroup::plan(1, {d}));
        const std::uint64_t id = one.submit(prompts[d], 12);
        want.push_back(one.wait_done(id).generated);
        one.release(id);
    }

    EngineGroup group(model, tok.eos_id(), {}, EngineGroup::plan(2, {0, 1}));
    CHECK(locus::backend::vulkan_thread_device() == before);  // restored
    std::vector<std::size_t> engines;
    const auto got = together(group, prompts, 12, engines);
    // Least-loaded on an idle group: prompt i on engine i, device i.
    REQUIRE(engines == std::vector<std::size_t>{0, 1});
    CHECK(got == want);
}
