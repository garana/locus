#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/message.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/pipeline/resolver.hpp"
#include "locus/pipeline/stage.hpp"
#include "locus/pipeline/stage_server.hpp"
#include "locus/tok/tokenizer.hpp"

using locus::pipeline::Message;
using locus::pipeline::MsgType;
using locus::pipeline::PipelineStage;
using locus::pipeline::ReadResult;

namespace {

std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/stories260K.gguf";
}

// Greedy single-process generation of `n_gen` tokens after `prompt`,
// the reference a multiplexed session must reproduce exactly.
std::vector<locus::tok::TokenId> mono_generate(
    const locus::model::TransformerModel& model,
    std::span<const locus::tok::TokenId> prompt,
    locus::tok::TokenId eos, int n_gen) {
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    for (auto t : prompt) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, logits);
    }
    std::vector<locus::tok::TokenId> gen;
    for (int i = 0; i < n_gen; ++i) {
        const auto n = locus::model::argmax(logits);
        gen.push_back(n);
        if (n == eos) {
            break;
        }
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(n, cache, seq, ws, logits);
    }
    return gen;
}

/**
 * Owns one client-side socket and closes it when it goes out of scope
 * (i#1863). A mux test runs serve_stage_mux on a std::jthread, which
 * joins in its destructor. When a REQUIRE fails, it throws; an open
 * client fd then keeps the server's session alive, and the join waits
 * forever, so the suite hangs with no output. Declared after the
 * jthread, an Fd is destroyed first: the fd closes, the server sees EOF
 * and returns, and the failure is reported. Converts to int, so it goes
 * straight into the socket calls.
 */
struct Fd {
    int fd = -1;

    Fd() = default;
    /** @param f The fd to own (may be negative: owns nothing). */
    explicit Fd(int f) : fd(f) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    Fd& operator=(Fd&& o) noexcept {
        if (this != &o) {
            close();
            fd = o.fd;
            o.fd = -1;
        }
        return *this;
    }
    ~Fd() { close(); }

    /** @returns The raw fd (-1 once closed). */
    operator int() const { return fd; }

    /** Closes the fd now, if it is open; a second call does nothing. */
    void close() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

/**
 * Lets a mux test stop its server (i#1865). An Fd guard covers a check
 * that fails once every session is open; when one fails before the last
 * session opens, the server waits for an accept that never comes. This
 * owns a wake pipe and the stop flag of StageReload. Declare it BEFORE
 * the jthread, so the pipe outlives the server thread on every path,
 * pass reload() to serve_stage_mux, and declare a StopOnUnwind after the
 * jthread.
 */
struct ServerStop {
    std::atomic<bool> stop{false};
    int fds[2] = {-1, -1};

    ServerStop() {
        REQUIRE(::pipe(fds) == 0);
        for (const int f : fds) {
            REQUIRE(::fcntl(f, F_SETFL, ::fcntl(f, F_GETFL) | O_NONBLOCK) ==
                    0);  // the server drains the read end until EAGAIN
        }
    }
    ServerStop(const ServerStop&) = delete;
    ServerStop& operator=(const ServerStop&) = delete;
    ~ServerStop() {
        for (const int f : fds) {
            if (f >= 0) {
                ::close(f);
            }
        }
    }

    /** @returns The reload hook that carries the stop request. */
    locus::pipeline::StageReload reload() {
        locus::pipeline::StageReload r;
        r.wake_fd = fds[0];
        r.stop = &stop;
        return r;
    }

    /** Sets the flag, then wakes the loop; a full pipe already wakes it. */
    void request() noexcept {
        stop.store(true, std::memory_order_release);
        const char b = 1;
        [[maybe_unused]] const ssize_t n = ::write(fds[1], &b, 1);
    }
};

/**
 * Stops the server when the case leaves its scope, on a pass (the
 * server has already returned, so the byte is never read) or a thrown
 * REQUIRE. Declared after the jthread, it runs before the join; it
 * closes nothing (ServerStop owns the pipe).
 */
struct StopOnUnwind {
    ServerStop& s;
    ~StopOnUnwind() { s.request(); }
};

// Drives one multiplexed session one token at a time: writes a kToken
// to the stage and reads the kLogits the stage returns on this session's
// own downstream fd. Position advances per call.
struct Client {
    Fd to_stage;    // write tokens here (into the stage)
    Fd from_stage;  // read logits here (session's downstream)
    std::uint64_t request_id = 0;
    std::uint32_t pos = 0;
    std::vector<float> logits;
    bool ok = true;

    void round_trip(locus::tok::TokenId t) {
        if (!ok) {
            return;
        }
        if (!locus::pipeline::write_message(
                to_stage, locus::pipeline::make_token(request_id, pos, t))) {
            ok = false;
            return;
        }
        Message lg;
        if (locus::pipeline::read_message(from_stage, lg) !=
                ReadResult::kOk ||
            lg.type != MsgType::kLogits) {
            ok = false;
            return;
        }
        logits = std::move(lg.data);
        ++pos;
    }
};

}  // namespace

// The event-loop server (serve_stage_mux) must serve two clients at once
// over a single stage/thread, interleaving their traffic, and give each
// the SAME tokens a single-process run would -- proving the per-session
// KV sequences do not cross-contaminate. One all-in-one stage ([0, L))
// takes kToken and returns kLogits, so each client's own downstream fd
// carries only that client's logits (no request_id demux needed).
TEST_CASE("serve_stage_mux serves two concurrent sessions in isolation",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 8;

    // Two distinct prompts, so a crosstalk bug shows as a wrong token
    // rather than two identical streams that happen to agree.
    const auto pa = tok.encode("Once upon a time, there was a little", true);
    const auto pb = tok.encode("The quick brown fox jumped over the", true);
    const auto ref_a = mono_generate(model, pa, eos, kGen);
    const auto ref_b = mono_generate(model, pb, eos, kGen);

    // Logits collector: the stage's downstream. Each accepted session
    // dials it, so it hands back one dedicated fd per client.
    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    // The stage's own listener, where clients send tokens.
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 2;  // stop after both sessions end

    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, allow,
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};

    // Bring up A fully (connect, then let the stage dial A's downstream)
    // before B, so the collector's two accepts pair deterministically
    // with the two clients.
    Client a;
    a.request_id = 101;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);

    Client b;
    b.request_id = 202;
    b.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(b.to_stage >= 0);
    b.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(b.from_stage >= 0);
    ::close(lc);

    // Feed both prompts interleaved, so both sessions are live at the
    // stage at the same time (the actual concurrency being tested).
    const std::size_t pmax = std::max(pa.size(), pb.size());
    for (std::size_t i = 0; i < pmax; ++i) {
        if (i < pa.size()) {
            a.round_trip(pa[i]);
        }
        if (i < pb.size()) {
            b.round_trip(pb[i]);
        }
    }

    // Generate interleaved, each client greedy over its own logits.
    std::vector<locus::tok::TokenId> gen_a, gen_b;
    bool a_done = false, b_done = false;
    for (int i = 0; i < kGen; ++i) {
        if (!a_done && a.ok) {
            const auto n = locus::model::argmax(a.logits);
            gen_a.push_back(n);
            if (n == eos) {
                a_done = true;
            } else {
                a.round_trip(n);
            }
        }
        if (!b_done && b.ok) {
            const auto n = locus::model::argmax(b.logits);
            gen_b.push_back(n);
            if (n == eos) {
                b_done = true;
            } else {
                b.round_trip(n);
            }
        }
    }

    a.to_stage.close();  // EOF ends session A
    b.to_stage.close();  // EOF ends session B
    server.join();
    a.from_stage.close();
    b.from_stage.close();

    REQUIRE(a.ok);
    REQUIRE(b.ok);
    REQUIRE(gen_a == ref_a);  // A's output untouched by B's traffic
    REQUIRE(gen_b == ref_b);  // and vice versa
    REQUIRE(sres.load() == 1);  // both sessions ended cleanly
}

// Issue 76: a SESSION_END frame ends a sequence but KEEPS the connection
// open; the next request_id reuses the SAME inbound fd with a fresh KV
// seq. The reused sequence must produce exactly what it would on a fresh
// connection -- proving the reset released the first sequence's KV and
// did not carry it into the second. A broken reset is silent cross-
// session KV corruption, which is the hazard the i#68 downstream pool
// would introduce without this receive-side seam.
TEST_CASE("serve_stage_mux reuses a connection after SESSION_END "
          "(KV-isolated)", "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 8;

    const auto pa = tok.encode("Once upon a time, there was a little", true);
    const auto pb = tok.encode("The quick brown fox jumped over the", true);
    const auto ref_a = mono_generate(model, pa, eos, kGen);
    const auto ref_b = mono_generate(model, pb, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;  // the one reused connection ends once (after B)
    // Isolate the RECEIVE-side reset (i#76): with downstream pooling off
    // (issue 68), reset_session closes A's downstream and dials a fresh
    // one for B, so each sequence is a fresh accept on the collector --
    // the behaviour this test was written against. The dial-side reuse
    // that pooling adds (same downstream fd serves both sequences) is
    // covered by the issue-68 tests below, which drain the SESSION_END
    // frame the stage sends on a pooled connection.
    conn.downstream_idle_max = 0;

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    // ONE upstream connection, reused for both sequences.
    Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(to_stage >= 0);

    // Runs a full sequence (prompt + greedy gen) over the shared
    // connection; each sequence's downstream is the stage's dial, so it is
    // a fresh accept on the collector. A reset connection dials its next
    // downstream on the next sequence's first frame (i#459), so the first
    // token goes out before the accept. The client borrows `to_stage` and
    // hands it back at the end; `from_out` gets the downstream fd.
    // @returns the generated tokens.
    auto run_seq = [&](std::uint64_t rid,
                       const std::vector<locus::tok::TokenId>& prompt,
                       Fd& from_out) {
        Client c;
        c.to_stage = std::move(to_stage);  // the shared, reused connection
        c.request_id = rid;
        REQUIRE(locus::pipeline::write_message(
            c.to_stage, locus::pipeline::make_token(rid, 0, prompt[0])));
        c.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 5000));
        REQUIRE(c.from_stage >= 0);
        Message first;
        REQUIRE(locus::pipeline::read_message(c.from_stage, first) ==
                ReadResult::kOk);
        REQUIRE(first.type == MsgType::kLogits);
        c.logits = std::move(first.data);
        c.pos = 1;
        for (std::size_t i = 1; i < prompt.size(); ++i) {
            c.round_trip(prompt[i]);
        }
        std::vector<locus::tok::TokenId> gen;
        for (int i = 0; i < kGen && c.ok; ++i) {
            const auto n = locus::model::argmax(c.logits);
            gen.push_back(n);
            if (n == eos) {
                break;
            }
            c.round_trip(n);
        }
        REQUIRE(c.ok);
        to_stage = std::move(c.to_stage);
        from_out = std::move(c.from_stage);
        return gen;
    };

    Fd a_from, b_from;
    const auto gen_a = run_seq(101, pa, a_from);
    REQUIRE(gen_a == ref_a);

    // End sequence A but keep the connection: the stage releases A's KV,
    // closes A's downstream, and dials a fresh one for the next.
    REQUIRE(locus::pipeline::write_message(
        to_stage, locus::pipeline::make_session_end(101)));
    // i#459: not before B sends anything. An eager redial here reached
    // whatever listened at that moment: across hosts, a driver that had
    // just exited, or the next driver before any of its sessions.
    REQUIRE(locus::pipeline::accept_one(lc, nullptr, 300) < 0);

    // Sequence B on the SAME connection, a new request_id.
    const auto gen_b = run_seq(202, pb, b_from);
    REQUIRE(gen_b == ref_b);  // fresh KV: B did not inherit A's cache

    to_stage.close();  // ends the reused connection -> server stops
    server.join();
    a_from.close();
    b_from.close();
    ::close(lc);
    REQUIRE(sres.load() == 1);  // the connection's final session ended clean
}

// ---- issue 68: dial-side downstream connection pool ----

// With the pool ON (the default), a SESSION_END that ends a sequence
// returns the stage's downstream fd to the idle pool and the next
// sequence on the SAME inbound connection REUSES it rather than dialing
// fresh. The reused sequence must stay KV-isolated and byte-identical to
// a fresh dial, and the collector must see exactly one downstream accept
// across both sequences (no second dial). On the wire the reuse shows as
// a SESSION_END frame -- echoing the forwarded request_id -- arriving on
// the same downstream fd between A's logits and B's.
TEST_CASE("serve_stage_mux reuses a pooled downstream (issue 68)",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 8;

    const auto pa = tok.encode("Once upon a time, there was a little", true);
    const auto pb = tok.encode("The quick brown fox jumped over the", true);
    const auto ref_a = mono_generate(model, pa, eos, kGen);
    const auto ref_b = mono_generate(model, pb, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;       // one inbound connection, reused for B
    conn.downstream_idle_max = 8;  // pooling ON (also the default)

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    // Client a owns both fds; b takes them over below.
    Client a;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);

    // The stage dials its downstream once, for sequence A. That one fd
    // carries A's logits, then the pool SESSION_END, then B's logits.
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 5000));
    REQUIRE(a.from_stage >= 0);
    locus::pipeline::set_recv_timeout(a.from_stage, 5000);

    a.request_id = 101;
    for (const auto t : pa) {
        a.round_trip(t);
    }
    std::vector<locus::tok::TokenId> gen_a;
    for (int i = 0; i < kGen && a.ok; ++i) {
        const auto n = locus::model::argmax(a.logits);
        gen_a.push_back(n);
        if (n == eos) {
            break;
        }
        a.round_trip(n);
    }
    REQUIRE(a.ok);
    REQUIRE(gen_a == ref_a);

    // End sequence A. The stage pools (does not close) its downstream and
    // reuses it for B, so a SESSION_END echoing A's request_id arrives on
    // the SAME downstream fd before any of B's logits.
    REQUIRE(locus::pipeline::write_message(
        a.to_stage, locus::pipeline::make_session_end(101)));
    Message se;
    REQUIRE(locus::pipeline::read_message(a.from_stage, se) ==
            ReadResult::kOk);
    REQUIRE(se.type == MsgType::kSessionEnd);
    REQUIRE(se.request_id == 101);  // the forwarded id, echoed back

    // No fresh dial happened: the collector gets no second accept.
    REQUIRE(locus::pipeline::accept_one(lc, nullptr, 500) < 0);

    // Sequence B over the reused downstream fd: byte-identical to a fresh
    // dial and KV-isolated from A (a leaked A seq would corrupt these).
    Client b;
    b.to_stage = std::move(a.to_stage);
    b.from_stage = std::move(a.from_stage);  // the SAME reused downstream
    b.request_id = 202;
    for (const auto t : pb) {
        b.round_trip(t);
    }
    std::vector<locus::tok::TokenId> gen_b;
    for (int i = 0; i < kGen && b.ok; ++i) {
        const auto n = locus::model::argmax(b.logits);
        gen_b.push_back(n);
        if (n == eos) {
            break;
        }
        b.round_trip(n);
    }
    REQUIRE(b.ok);
    REQUIRE(gen_b == ref_b);

    b.to_stage.close();  // ends the reused connection -> server stops
    server.join();
    b.from_stage.close();
    ::close(lc);
    REQUIRE(sres.load() == 1);
}

// A downstream pooled by one client and found DEAD when the next client
// checks it out (the peer closed while it sat idle) must degrade to a
// fresh dial, never a failure. Client 1 ends (its downstream is pooled);
// the collector then closes that downstream; client 2 dials, the stage's
// checkout probe sees the dead fd, discards it, and dials fresh, so the
// collector gets a SECOND accept and client 2 is served normally. This is
// the cross-client reuse path (free_session), and the "stale pooled fd
// always degrades to a fresh dial" invariant.
TEST_CASE("serve_stage_mux replaces a dead pooled downstream (issue 68)",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 6;

    const auto prompt = tok.encode("Once upon a time, there was a", true);
    const auto ref = mono_generate(model, prompt, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 2;       // two separate inbound connections
    conn.downstream_idle_max = 8;  // pooling ON

    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, allow,
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};

    // Runs one client to completion over its own inbound connection and
    // downstream accept; hands back both fds (left open) in `to_out` and
    // `from_out` so the caller can inspect/kill them. @returns the
    // generated tokens.
    auto run_client = [&](std::uint64_t rid, Fd& to_out, Fd& from_out) {
        Client c;
        c.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(c.to_stage >= 0);
        c.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 5000));
        REQUIRE(c.from_stage >= 0);
        locus::pipeline::set_recv_timeout(c.from_stage, 5000);
        c.request_id = rid;
        for (const auto t : prompt) {
            c.round_trip(t);
        }
        std::vector<locus::tok::TokenId> gen;
        for (int i = 0; i < kGen && c.ok; ++i) {
            const auto n = locus::model::argmax(c.logits);
            gen.push_back(n);
            if (n == eos) {
                break;
            }
            c.round_trip(n);
        }
        REQUIRE(c.ok);
        to_out = std::move(c.to_stage);
        from_out = std::move(c.from_stage);
        return gen;
    };

    // Client 1: run it, then end its inbound connection so its downstream
    // is pooled. free_session sends a SESSION_END on that downstream as it
    // pools it; reading that frame confirms the pool actually holds the fd
    // BEFORE we kill it (so client 2 is guaranteed to probe a dead entry,
    // not an empty pool).
    Fd c1_to, c1_from;
    const auto gen1 = run_client(101, c1_to, c1_from);
    REQUIRE(gen1 == ref);
    c1_to.close();  // clean EOF -> free_session pools the downstream
    Message se;
    REQUIRE(locus::pipeline::read_message(c1_from, se) == ReadResult::kOk);
    REQUIRE(se.type == MsgType::kSessionEnd);  // pooled, confirmed
    c1_from.close();  // the pooled peer dies while idle

    // Client 2: the stage checks the pooled fd out, probes it, finds it
    // dead, closes it, and dials fresh -- so a SECOND accept arrives and
    // the generation still matches the reference.
    Fd c2_to, c2_from;
    const auto gen2 = run_client(202, c2_to, c2_from);
    REQUIRE(gen2 == ref);  // fresh dial, correct output

    c2_to.close();
    server.join();
    c2_from.close();
    ::close(lc);
    REQUIRE(sres.load() == 1);  // both inbound connections ended clean
}

// Downstreams still parked in the idle pool when the server stops are
// closed at teardown (no fd leak). One client runs a sequence and
// disconnects, so its downstream is pooled; when the server returns, the
// collector sees that connection close (kEof) right after the SESSION_END
// the pool handshake sent -- proving the teardown path closes idle fds.
TEST_CASE("serve_stage_mux closes pooled downstreams at teardown (i#68)",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 6;

    const auto prompt = tok.encode("The quick brown fox jumped", true);
    const auto ref = mono_generate(model, prompt, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    conn.downstream_idle_max = 8;  // pooling ON

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Client c;
    c.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c.to_stage >= 0);
    c.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 5000));
    REQUIRE(c.from_stage >= 0);
    locus::pipeline::set_recv_timeout(c.from_stage, 5000);

    c.request_id = 303;
    for (const auto t : prompt) {
        c.round_trip(t);
    }
    std::vector<locus::tok::TokenId> gen;
    for (int i = 0; i < kGen && c.ok; ++i) {
        const auto n = locus::model::argmax(c.logits);
        gen.push_back(n);
        if (n == eos) {
            break;
        }
        c.round_trip(n);
    }
    REQUIRE(c.ok);
    REQUIRE(gen == ref);

    c.to_stage.close();  // clean EOF -> free_session pools the downstream
    server.join();       // serve_sessions reached -> teardown runs

    // On the pooled downstream: the SESSION_END from the pool handshake,
    // then a clean EOF as teardown closes the idle fd.
    Message se;
    REQUIRE(locus::pipeline::read_message(c.from_stage, se) ==
            ReadResult::kOk);
    REQUIRE(se.type == MsgType::kSessionEnd);
    REQUIRE(locus::pipeline::read_message(c.from_stage, se) ==
            ReadResult::kEof);  // teardown closed the pooled fd
    c.from_stage.close();
    ::close(lc);
    REQUIRE(sres.load() == 1);
}

// The multi-executor form (i#24 inc 3): two executors, two concurrent
// sessions. The loop pins each session to a different (least-loaded)
// executor, so they run on separate stages with separate KV caches. Each
// client must still get the SAME tokens a single-process run would --
// proving per-executor isolation and that session->executor routing
// (step and release) goes to the right lane.
TEST_CASE("serve_stage_mux spreads sessions across two executors",
          "[pipeline][mux][batch][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 8;

    const auto pa = tok.encode("Once upon a time, there was a little", true);
    const auto pb = tok.encode("The quick brown fox jumped over the", true);
    const auto ref_a = mono_generate(model, pa, eos, kGen);
    const auto ref_b = mono_generate(model, pb, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    // Two stages -> two executors. The two concurrent sessions should be
    // assigned one each (least-loaded: the second accept sees exec 0 at
    // load 1, so it picks exec 1).
    PipelineStage stage0(model, 0, L);
    PipelineStage stage1(model, 0, L);
    std::vector<PipelineStage*> stages{&stage0, &stage1};
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 2;

    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stages, ls, allow,
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};

    Client a;
    a.request_id = 101;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);

    Client b;
    b.request_id = 202;
    b.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(b.to_stage >= 0);
    b.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(b.from_stage >= 0);
    ::close(lc);

    const std::size_t pmax = std::max(pa.size(), pb.size());
    for (std::size_t i = 0; i < pmax; ++i) {
        if (i < pa.size()) {
            a.round_trip(pa[i]);
        }
        if (i < pb.size()) {
            b.round_trip(pb[i]);
        }
    }

    std::vector<locus::tok::TokenId> gen_a, gen_b;
    bool a_done = false, b_done = false;
    for (int i = 0; i < kGen; ++i) {
        if (!a_done && a.ok) {
            const auto n = locus::model::argmax(a.logits);
            gen_a.push_back(n);
            if (n == eos) {
                a_done = true;
            } else {
                a.round_trip(n);
            }
        }
        if (!b_done && b.ok) {
            const auto n = locus::model::argmax(b.logits);
            gen_b.push_back(n);
            if (n == eos) {
                b_done = true;
            } else {
                b.round_trip(n);
            }
        }
    }

    a.to_stage.close();
    b.to_stage.close();
    server.join();
    a.from_stage.close();
    b.from_stage.close();

    REQUIRE(a.ok);
    REQUIRE(b.ok);
    REQUIRE(gen_a == ref_a);
    REQUIRE(gen_b == ref_b);
    REQUIRE(sres.load() == 1);
}

// A frame split across two writes must be reassembled from the
// per-connection buffer, not dropped: this is the decode()-buffer path
// the blocking read_message never exercised. Write a token frame's bytes
// in two halves with a gap, and the stage must still answer.
TEST_CASE("serve_stage_mux reassembles a frame split across reads",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, {}, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(to_stage >= 0);
    Fd from_stage(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(from_stage >= 0);
    ::close(lc);

    // Encode one kToken frame and send it in two halves, with a pause so
    // the stage's recv() returns the first half alone and must buffer it.
    std::string frame;
    locus::pipeline::encode(locus::pipeline::make_token(7, 0, 1), frame);
    REQUIRE(frame.size() > 4);
    const std::size_t half = frame.size() / 2;
    REQUIRE(locus::pipeline::write_all(
        to_stage, std::span<const char>(frame.data(), half)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    REQUIRE(locus::pipeline::write_all(
        to_stage,
        std::span<const char>(frame.data() + half, frame.size() - half)));

    Message lg;
    REQUIRE(locus::pipeline::read_message(from_stage, lg) ==
            ReadResult::kOk);
    REQUIRE(lg.type == MsgType::kLogits);  // reassembled and answered

    to_stage.close();
    server.join();
    from_stage.close();
    REQUIRE(sres.load() == 1);
}

// The drop contract's clean-vs-truncated distinction (mirroring
// read_message): a peer that closes at a frame boundary ends the session
// cleanly (serve returns true), while a peer that closes mid-frame leaves
// a half-read buffer and ends unclean (serve returns false).
TEST_CASE("serve_stage_mux: EOF at a boundary is clean; mid-frame is not",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    auto run_once = [&](bool truncate) {
        int pc = 0;
        const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
        REQUIRE(lc >= 0);
        int ps = 0;
        const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
        REQUIRE(ls >= 0);

        PipelineStage stage(model, 0, L);
        locus::pipeline::StageConn conn;
        conn.serve_sessions = 1;
        std::atomic<int> sres{-1};
        std::jthread server([&] {
            sres = locus::pipeline::serve_stage_mux(
                       stage, ls, {}, {{"127.0.0.1", pc}}, conn)
                       ? 1
                       : 0;
        });

        Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(to_stage >= 0);
        Fd from_stage(locus::pipeline::accept_one(lc, nullptr));
        REQUIRE(from_stage >= 0);
        ::close(lc);

        std::string frame;
        locus::pipeline::encode(locus::pipeline::make_token(1, 0, 1),
                                frame);
        if (truncate) {
            // Send only the first few bytes, then close: a partial frame.
            REQUIRE(locus::pipeline::write_all(
                to_stage, std::span<const char>(frame.data(), 4)));
        } else {
            // Send one whole frame, read its reply, then close cleanly at
            // the boundary.
            REQUIRE(locus::pipeline::write_all(
                to_stage,
                std::span<const char>(frame.data(), frame.size())));
            Message lg;
            REQUIRE(locus::pipeline::read_message(from_stage, lg) ==
                    ReadResult::kOk);
        }
        to_stage.close();
        server.join();
        from_stage.close();
        return sres.load();
    };

    REQUIRE(run_once(/*truncate=*/false) == 1);  // clean boundary EOF
    REQUIRE(run_once(/*truncate=*/true) == 0);    // mid-frame truncation
}

// A peer that RSTs while idle -- no pending write for the stage to fail
// on -- must still be dropped promptly and counted unclean. The drop
// comes only from the unconditional recv() draining to -1/ECONNRESET,
// never from a flag. This is the shape where the two backends diverge
// most (epoll: error=1, readable=0; kqueue: readable=1, error=0), so the
// drop is reached by a different poller state on each while the outcome
// -- serve returns false -- is the same. Covers the read_error half of
// the clean predicate from the peer-RST direction, which the other
// cases do not.
TEST_CASE("serve_stage_mux drops an idle peer that resets the connection",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, {}, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(to_stage >= 0);
    // Abortive close: with SO_LINGER timeout 0, close() sends a RST
    // instead of a FIN, so the stage's input socket errors rather than
    // seeing a clean EOF.
    struct linger lg;
    lg.l_onoff = 1;
    lg.l_linger = 0;
    REQUIRE(::setsockopt(to_stage, SOL_SOCKET, SO_LINGER, &lg,
                         sizeof(lg)) == 0);
    // Let the stage accept and dial back, so the session is fully
    // established and idle before the reset (nothing is ever written to
    // it, so a failed write can never be what notices the drop).
    Fd from_stage(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(from_stage >= 0);
    ::close(lc);

    to_stage.close();  // RST to the stage's input fd
    server.join();
    from_stage.close();
    REQUIRE(sres.load() == 0);  // dropped, counted unclean
}

// A downstream that does not read for a while must not block the loop or
// lose frames: the stage parks the backlog in its per-session outbuf and
// drains it on write-readiness, in order. The collector's receive buffer
// is shrunk and left unread while the client sends a burst far larger
// than any kernel socket buffer, so flush_out is forced to hit EAGAIN
// and watch out_fd for write (the new path); then the collector drains
// and every frame must arrive, in position order, none lost.
TEST_CASE("serve_stage_mux parks a backlog for a slow downstream",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;
    const std::uint32_t V = model.hparams().n_vocab;

    // Burst enough bytes to dwarf any kernel send+recv buffering (~1.5 MB
    // target), so the stage cannot have delivered them all without
    // parking a backlog -- that is what forces the EAGAIN/out-watch path.
    const std::size_t frame_bytes = 28 + static_cast<std::size_t>(V) * 4;
    int n = static_cast<int>((1536u * 1024u) / frame_bytes) + 1;
    n = std::max(400, std::min(n, 1200));
    const std::uint32_t blocks =
        static_cast<std::uint32_t>(n) / 16 + 8;  // KV room for n positions

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    // Shrink the receive buffer (inherited by the accepted fd) so the TCP
    // window is small and the stage backpressures early.
    int rcv = 4096;
    ::setsockopt(lc, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L, blocks);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, {}, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(to_stage >= 0);
    Fd from_stage(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(from_stage >= 0);
    ::close(lc);

    // Send the whole burst WITHOUT reading any logits back, so the
    // downstream (from_stage) stays unread and the stage's sends fill the
    // tiny window and start parking in outbuf.
    for (int i = 0; i < n; ++i) {
        REQUIRE(locus::pipeline::write_message(
            to_stage,
            locus::pipeline::make_token(1, static_cast<std::uint32_t>(i),
                                        1)));
    }

    // Now drain. Every frame must arrive, as kLogits, in position order
    // 0..n-1 -- proving the parked backlog flushed completely and in
    // order. (The bytes could not have fit in kernel buffers, so the
    // park path necessarily ran.)
    for (int i = 0; i < n; ++i) {
        Message lg;
        REQUIRE(locus::pipeline::read_message(from_stage, lg) ==
                ReadResult::kOk);
        REQUIRE(lg.type == MsgType::kLogits);
        REQUIRE(lg.position == static_cast<std::uint32_t>(i));
    }

    to_stage.close();
    server.join();
    from_stage.close();
    REQUIRE(sres.load() == 1);  // ended cleanly after the backlog drained
}

// i#1710: send_pending (the flush path of serve_stage_mux) sends a
// 600 KB frame through a socket that takes a few KB per call by moving
// an offset, not by erasing the front after each send. A second frame
// appended while a tail is pending goes out after it. The bytes arrive
// in order, and the buffer is compacted only past half: the bytes moved
// stay under the bytes sent (erasing the front after each send moved
// tens of MB here).
TEST_CASE("send_pending flushes a large frame with few moves",
          "[pipeline][mux]") {
    int sv[2] = {-1, -1};
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    const int tx = sv[0];
    const int rx = sv[1];
    int small = 4096;
    ::setsockopt(tx, SOL_SOCKET, SO_SNDBUF, &small, sizeof(small));
    ::setsockopt(rx, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
    REQUIRE(::fcntl(tx, F_SETFL, ::fcntl(tx, F_GETFL, 0) | O_NONBLOCK) ==
            0);

    auto pattern = [](std::size_t n, std::size_t seed) {
        std::string s(n, '\0');
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = static_cast<char>((i * 131 + seed) % 251);
        }
        return s;
    };
    const std::string frame = pattern(600 * 1024, 7);
    const std::string frame2 = pattern(100 * 1024, 3);
    const std::string want = frame + frame2;

    std::string buf = frame;
    std::size_t off = 0;
    locus::pipeline::SendCounts counts;
    std::string got;
    int full = 0;  // calls that stopped on a full socket
    auto drain = [&] {
        char tmp[65536];
        for (;;) {
            const ssize_t n = ::recv(rx, tmp, sizeof(tmp), MSG_DONTWAIT);
            if (n <= 0) {
                return;
            }
            got.append(tmp, static_cast<std::size_t>(n));
        }
    };
    for (int guard = 0; guard < 1000000; ++guard) {
        const int r = locus::pipeline::send_pending(tx, buf, off, counts);
        REQUIRE(r >= 0);
        REQUIRE(off <= buf.size());
        drain();
        if (r == 0) {
            break;
        }
        ++full;
        if (full == 3) {
            buf += frame2;  // queued while a tail is pending
        }
    }
    drain();

    REQUIRE(full >= 8);  // many partial sends really happened
    REQUIRE(got.size() == want.size());
    REQUIRE(got == want);
    REQUIRE(counts.bytes == want.size());
    REQUIRE(buf.empty());
    REQUIRE(off == 0);
    REQUIRE(buf.capacity() > 0);  // cleared, capacity kept
    // Each move follows more than half a buffer of sends, so it copies
    // fewer bytes than were sent since the last one; the buffer at least
    // halves per move, which bounds their count by about log2 of its
    // size (here under 22).
    REQUIRE(counts.compactions >= 1);
    REQUIRE(counts.compactions <= 22);
    REQUIRE(counts.moved < counts.bytes);
    ::close(tx);
    ::close(rx);
}

// A client that sends its last frame then half-closes its send side
// (shutdown SHUT_WR) -- the "no more input, now give me the answer"
// pattern -- still gets its answer. The stage sees the frame and a
// recv()==0 EOF in the same batch, and because the drop is honored only
// AFTER the batch's frames are processed and flushed, the logits are
// delivered before the session is torn down. This pins the load-bearing
// loop ordering: hoisting the drop above the frame loop would break this
// while leaving every other test green (none half-close).
TEST_CASE("serve_stage_mux answers a client that half-closes after a frame",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, {}, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Fd to_stage(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(to_stage >= 0);
    Fd from_stage(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(from_stage >= 0);
    ::close(lc);

    // One token, then half-close the send side: the stage must still
    // answer before honoring the resulting EOF.
    REQUIRE(locus::pipeline::write_message(
        to_stage, locus::pipeline::make_token(1, 0, 1)));
    REQUIRE(::shutdown(to_stage, SHUT_WR) == 0);

    Message lg;
    REQUIRE(locus::pipeline::read_message(from_stage, lg) ==
            ReadResult::kOk);
    REQUIRE(lg.type == MsgType::kLogits);  // answered despite the EOF

    to_stage.close();
    server.join();
    from_stage.close();
    REQUIRE(sres.load() == 1);  // ended cleanly (EOF at a frame boundary)
}

// ---- issue 39: non-blocking, poll-driven downstream connect ----

namespace {
// A bound-then-closed port: a connect there is refused -- synchronously
// on some stacks, as an async error event on others, both of which the
// dial-failure path must handle.
int refused_port() {
    int p = 0;
    const int l = locus::pipeline::listen_on("127.0.0.1", 0, &p);
    REQUIRE(l >= 0);
    ::close(l);
    return p;
}
}  // namespace

// dial_start returns immediately with the handshake in flight; the fd
// becomes writable and connect_result reports success. Runs for IPv4 and
// IPv6 loopback, because dial_start must build the right sockaddr family
// from the numeric literal (the resolver hands back v6 literals).
TEST_CASE("dial_start connects v4 and v6 loopback (poll-driven)",
          "[net][connect]") {
    for (const char* host : {"127.0.0.1", "::1"}) {
        int port = 0;
        const int l = locus::pipeline::listen_on(host, 0, &port);
        if (l < 0) {
            continue;  // this family not available on the host
        }
        const int fd = locus::pipeline::dial_start(host, port);
        REQUIRE(fd >= 0);
        pollfd pfd{fd, POLLOUT, 0};
        REQUIRE(::poll(&pfd, 1, 2000) == 1);
        REQUIRE(locus::pipeline::connect_result(fd) == 0);
        ::close(fd);
        ::close(l);
    }
}

// A refused dial surfaces as a failure one way or the other: either
// dial_start returns -1 synchronously, or the fd goes writable/errored
// and connect_result returns non-zero. Never a silent success (the
// SO_ERROR read-once contract).
TEST_CASE("dial_start to a refused port reports failure (never success)",
          "[net][connect]") {
    const int port = refused_port();
    const int fd = locus::pipeline::dial_start("127.0.0.1", port);
    if (fd < 0) {
        SUCCEED("refused synchronously");
        return;
    }
    pollfd pfd{fd, POLLOUT, 0};
    ::poll(&pfd, 1, 2000);
    REQUIRE(locus::pipeline::connect_result(fd) != 0);
    ::close(fd);
}

// A refused pool entry is retried onto a live one WITHIN the dial, with
// no blocking sleep: the session connects to the second entry and
// produces output byte-identical to the single-process run. Proves the
// dial walks the pool past a dead entry.
TEST_CASE("serve_stage_mux dials across the pool past a refused entry",
          "[pipeline][mux][connect][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const locus::tok::TokenId eos = tok.eos_id();
    constexpr int kGen = 6;
    const auto prompt = tok.encode("Once upon a time", true);
    const auto ref = mono_generate(model, prompt, eos, kGen);

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    const int dead = refused_port();

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow,
                   {{"127.0.0.1", dead}, {"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });

    Client a;
    a.request_id = 7;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    // The stage dials `dead` (fails), then `pc` (this accept completes).
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);

    for (auto t : prompt) {
        a.round_trip(t);
    }
    std::vector<locus::tok::TokenId> gen;
    for (int i = 0; i < kGen && a.ok; ++i) {
        const auto n = locus::model::argmax(a.logits);
        gen.push_back(n);
        if (n == eos) {
            break;
        }
        a.round_trip(n);
    }
    a.to_stage.close();
    server.join();
    a.from_stage.close();

    REQUIRE(a.ok);
    REQUIRE(gen == ref);
    REQUIRE(sres.load() == 1);
}

// A session whose entire downstream pool is dead is DROPPED (per-session)
// and the server stays up and returns -- it is not fatal, and the failed
// dial does not busy-spin: a spin would never reach the drop, so
// serve_sessions == 1 would never trip and server.join() would hang. The
// join returning is the no-spin assertion.
TEST_CASE("serve_stage_mux drops a session with a dead downstream pool",
          "[pipeline][mux][connect][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    const int dead = refused_port();

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    conn.reconnect_attempts = 1;  // one sweep, then drop
    conn.reconnect_wait_ms = 10;

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow, {{"127.0.0.1", dead}}, conn)
                   ? 1
                   : 0;
    });

    Fd c(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c >= 0);
    // The stage accepts, dials the dead pool, exhausts it, drops. Server
    // must RETURN (not hang) with an unclean result.
    server.join();
    REQUIRE(sres.load() == 0);
    c.close();
}

// Issue 39: a non-numeric downstream with NO resolver can never be dialed
// (the async dial needs a numeric address). The stage must detect that at
// accept and drop the session promptly with a cause-specific message --
// NOT burn reconnect_attempts x reconnect_wait_ms first, and NOT hang.
TEST_CASE("serve_stage_mux drops a hostname downstream with no resolver",
          "[pipeline][mux][connect][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;  // conn.resolver stays nullptr
    conn.serve_sessions = 1;
    // Large retry budget so a hang here (treating it as transient) would
    // be obvious: the accept-time permanent-fail path must bypass it.
    conn.reconnect_attempts = 1000;
    conn.reconnect_wait_ms = 1000;

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, allow, {{"needs-a-resolver.invalid", 9}},
                   conn)
                   ? 1
                   : 0;
    });

    Fd c(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c >= 0);
    // Must return promptly (the big reconnect budget is never spent) with
    // an unclean result.
    server.join();
    REQUIRE(sres.load() == 0);
    c.close();
}

// Issue 39: a reload can replace the pool wholesale, and build_runtime
// accepts a config with no downstream directives, so pool_live can be
// empty at accept even though the initial pool was not. The accept path
// must drop the session rather than reach `% pool_live.size()`: on
// x86-64 that raises SIGFPE, and on arm64 (where UDIV by zero yields 0)
// it falls into try_dial with an empty pool and, with the default
// reconnect_attempts == 0, retries forever -- the server never returns.
// No signal is needed to drive this: the reload flag is a plain variable
// and apply() a callback (same harness as test_pipeline_stage's reload).
TEST_CASE("serve_stage_mux drops a session when a reload empties the pool",
          "[pipeline][mux][connect][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    // A resolver MUST be set for this to reach the guard: with no
    // resolver the no-numeric-entry check already catches an empty pool
    // (vacuously, since there is no numeric entry), so only the
    // resolver-configured path -- what the CLI always uses -- falls
    // through to the `% pool_live.size()`.
    locus::pipeline::Resolver resolver(
        locus::pipeline::Resolver::Options{},
        [](const std::string&) { return std::vector<std::string>{}; }, {},
        /*start_thread=*/false);
    conn.resolver = &resolver;

    // Reload already pending: the loop applies it (emptying the pool) on
    // the wakeup that the client's connect causes, before accepting.
    volatile std::sig_atomic_t flag = 1;
    locus::pipeline::StageReload reload;
    reload.flag = &flag;
    reload.apply = [](std::vector<locus::pipeline::Cidr>&,
                      std::vector<locus::pipeline::HostPort>& p,
                      locus::pipeline::StageConn&) { p.clear(); };

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, {},
                                                {{"127.0.0.1", pc}}, conn,
                                                reload)
                   ? 1
                   : 0;
    });

    Fd c(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c >= 0);
    server.join();  // must return promptly: dropped, not hung, not crashed
    c.close();
    ::close(lc);
    REQUIRE(sres.load() == 0);  // ended unclean (nothing to dial)
}

// Issue 76 regression: the SESSION_END reset path has its OWN
// round-robin modulo (cursor % pool_live.size()) and so needs the same
// empty-pool guard the accept path carries. A reload that empties the
// pool while a connection is live, then a SESSION_END on it, must DROP
// the session -- not divide by zero (SIGFPE on x86-64, silent reconnect-
// forever livelock on arm64). Deterministic: the reload's apply() signals
// `applied`, and the test sends SESSION_END only after the pool is
// confirmed emptied, so the reset is guaranteed to see an empty pool.
TEST_CASE("serve_stage_mux: SESSION_END with an emptied pool drops (no "
          "divide-by-zero)", "[pipeline][mux][connect][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    // A wake pipe so a mid-session reload is applied promptly. The read
    // end must be non-blocking: the loop drains it with while(read>0),
    // which blocks on a blocking fd (the real SIGHUP self-pipe is
    // non-blocking for the same reason).
    int wfds[2];
    REQUIRE(::pipe(wfds) == 0);
    ::fcntl(wfds[0], F_SETFL, ::fcntl(wfds[0], F_GETFL, 0) | O_NONBLOCK);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;

    std::atomic<bool> applied{false};
    volatile std::sig_atomic_t flag = 0;
    locus::pipeline::StageReload reload;
    reload.flag = &flag;
    reload.wake_fd = wfds[0];
    reload.apply = [&applied](std::vector<locus::pipeline::Cidr>&,
                              std::vector<locus::pipeline::HostPort>& p,
                              locus::pipeline::StageConn&) {
        p.clear();  // empty the pool
        applied.store(true);
    };

    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, {},
                                                {{"127.0.0.1", pc}}, conn,
                                                reload)
                   ? 1
                   : 0;
    });

    // Bring a session up on the (non-empty) pool and run one token.
    Client a;
    a.request_id = 101;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    a.round_trip(1);
    REQUIRE(a.ok);

    // Empty the pool via reload, and WAIT until it is applied, so the
    // SESSION_END below is guaranteed to reset against an empty pool.
    flag = 1;
    const char b = 1;
    REQUIRE(::write(wfds[1], &b, 1) == 1);
    for (int i = 0; i < 1000 && !applied.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(applied.load());

    // SESSION_END on the live connection: the reset hits the empty pool
    // and must drop, not hang/crash.
    REQUIRE(locus::pipeline::write_message(
        a.to_stage, locus::pipeline::make_session_end(101)));

    server.join();  // returns promptly iff the guard dropped the session
    a.to_stage.close();
    a.from_stage.close();
    ::close(lc);
    ::close(wfds[0]);
    ::close(wfds[1]);
    REQUIRE(sres.load() == 0);  // ended unclean: nothing left to dial
}

namespace {

/** A receive timeout, so a stalled stage fails the test, not hangs it. */
void recv_timeout(int fd, int ms) {
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    REQUIRE(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) ==
            0);
}

/** @returns A socket connected to 127.0.0.1:port from source address
 *  `src`, or -1 when the host cannot bind that source. */
int connect_from(const char* src, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    sockaddr_in a{};
    a.sin_family = AF_INET;
    ::inet_pton(AF_INET, src, &a.sin_addr);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    // A bounded connect: a SYN the kernel filter drops (Linux --allow)
    // would otherwise retry for about two minutes.
    timeval tv{2, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    a.sin_port = htons(static_cast<std::uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

}  // namespace

// i#1675: a refused peer (outside --allow) must not leave the loop
// blocked in accept(): a live session keeps getting its logits.
TEST_CASE("serve_stage_mux serves on after refusing a peer",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;
    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    // A second loopback source the allowlist leaves out; hosts that
    // cannot bind it (macOS without an lo0 alias) skip.
    const int probe = connect_from("127.0.0.2", pc);
    if (probe < 0) {
        ::close(lc);
        ::close(ls);
        SKIP("cannot bind 127.0.0.2 as a source address");
    }
    ::close(::accept(lc, nullptr, nullptr));
    ::close(probe);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    const auto allow = locus::pipeline::Cidr::parse("127.0.0.1/32");
    REQUIRE(allow.has_value());
    std::atomic<int> sres{-1};
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(
                   stage, ls, {*allow}, {{"127.0.0.1", pc}}, conn)
                   ? 1
                   : 0;
    });
    Client c;
    c.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c.to_stage >= 0);
    c.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(c.from_stage >= 0);
    recv_timeout(c.from_stage, 10000);
    c.round_trip(1);
    REQUIRE(c.ok);
    // The refused peer: the stage closes it at accept.
    // On Linux --allow is also a kernel filter on the listener, so the
    // SYN is dropped and the connect fails; elsewhere the stage accepts
    // it and closes it at once. Either way it is never served.
    Fd stranger(connect_from("127.0.0.2", ps));
    if (stranger >= 0) {
        recv_timeout(stranger, 10000);
        char b = 0;
        CHECK(::recv(stranger, &b, 1, 0) <= 0);
        stranger.close();
    }
    // The live session still gets its logits (the old loop sat in a
    // blocking accept() here until another peer connected).
    c.round_trip(2);
    CHECK(c.ok);
    c.to_stage.close();
    server.join();
    c.from_stage.close();
    ::close(lc);
    CHECK(sres.load() == 1);
}

// i#1675: connections past --max-pending (sessions that have not
// finished the key handshake) are closed at accept.
TEST_CASE("serve_stage_mux closes connections past max_pending",
          "[pipeline][mux]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.key = std::string(32, 'k');
    conn.max_pending = 2;
    conn.handshake_timeout_ms = 1500;
    conn.serve_sessions = 2;  // the two pending sessions time out
    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, {},
                                                {{"127.0.0.1", 1}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};
    // Two silent peers each get the stage's hello and are held.
    Fd held[2];
    for (Fd& fd : held) {
        fd = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(fd >= 0);
        recv_timeout(fd, 5000);
        char hello[24];
        REQUIRE(::recv(fd, hello, sizeof(hello), MSG_WAITALL) ==
                static_cast<ssize_t>(sizeof(hello)));
    }
    // The third is closed at once: no hello, an EOF or a reset.
    Fd third(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(third >= 0);
    recv_timeout(third, 1000);
    char b = 0;
    CHECK(::recv(third, &b, 1, 0) <= 0);
    third.close();
    server.join();  // both pending sessions hit the handshake timeout
    for (Fd& fd : held) {
        fd.close();
    }
    CHECK(sres.load() == 0);  // timed-out sessions end unclean
}

// i#1675: out of fds, accept() fails with EMFILE: the loop pauses the
// listener, keeps serving the live session, and accepts again once fds
// free up (it used to shut the stage down).
TEST_CASE("serve_stage_mux keeps serving when accept runs out of fds",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;
    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 2;
    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, {},
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};
    Client a;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    recv_timeout(a.from_stage, 10000);
    a.round_trip(1);
    REQUIRE(a.ok);
    // The next client's socket is made first; then no fd is left, so
    // the stage's accept() of it fails with EMFILE.
    Fd b_to(::socket(AF_INET, SOCK_STREAM, 0));
    REQUIRE(b_to >= 0);
    rlimit old{};
    REQUIRE(::getrlimit(RLIMIT_NOFILE, &old) == 0);
    const int top = ::dup(0);
    REQUIRE(top >= 0);
    ::close(top);
    rlimit low = old;
    low.rlim_cur = static_cast<rlim_t>(top);  // every fd below is taken
    REQUIRE(::setrlimit(RLIMIT_NOFILE, &low) == 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(static_cast<std::uint16_t>(ps));
    ::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
    const bool b_conn =
        ::connect(b_to, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0;
    // The stage's accept fails while the limit holds; the live session
    // is served meanwhile.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    a.round_trip(2);
    REQUIRE(::setrlimit(RLIMIT_NOFILE, &old) == 0);
    CHECK(a.ok);
    REQUIRE(b_conn);
    // fds free again: within the pause, the stage accepts b and dials
    // its downstream. (macOS may have reset b's pending connection; a
    // new client then shows the same.)
    pollfd pf{lc, POLLIN, 0};
    if (::poll(&pf, 1, 3000) != 1) {
        b_to = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(b_to >= 0);
    }
    Fd b_from(locus::pipeline::accept_one(lc, nullptr, 5000));
    CHECK(b_from >= 0);
    a.to_stage.close();
    b_to.close();
    server.join();
    a.from_stage.close();
    b_from.close();
    ::close(lc);
}

// i#557: on the any-host socket (IPv6 that also takes IPv4) an IPv4
// peer is a.b.c.d:port, as accept_one names it, not ::ffff:a.b.c.d.
TEST_CASE("peer_address unmaps an IPv4 peer of a dual-stack socket",
          "[pipeline][net]") {
    int port = 0;
    const int lfd = locus::pipeline::listen_on("", 0, &port);
    REQUIRE(lfd >= 0);
    const int c = locus::pipeline::connect_to("127.0.0.1", port);
    REQUIRE(c >= 0);
    std::string ip;
    const int a = locus::pipeline::accept_one(lfd, &ip);
    REQUIRE(a >= 0);
    const std::string peer = locus::pipeline::peer_address(a);
    CHECK(peer.rfind("127.0.0.1:", 0) == 0);
    CHECK(peer.find("ffff") == std::string::npos);
    CHECK(peer.rfind(ip + ":", 0) == 0);  // agrees with accept_one
    ::close(a);
    ::close(c);
    ::close(lfd);
}

// i#21: tcp_rtt reads the kernel's RTT of a connected TCP socket and
// peer_address names its peer; neither has an answer for a pipe.
TEST_CASE("tcp_rtt and peer_address on a loopback connection",
          "[pipeline][net]") {
    int port = 0;
    const int lfd = locus::pipeline::listen_on("127.0.0.1", 0, &port);
    REQUIRE(lfd >= 0);
    const int c = locus::pipeline::connect_to("127.0.0.1", port);
    REQUIRE(c >= 0);
    const int a = locus::pipeline::accept_one(lfd, nullptr);
    REQUIRE(a >= 0);
    REQUIRE(locus::pipeline::peer_address(c) ==
            "127.0.0.1:" + std::to_string(port));
    REQUIRE(locus::pipeline::peer_address(a).rfind("127.0.0.1:", 0) == 0);
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    // One exchange gives the kernel a sample; loopback RTT is small.
    REQUIRE(::write(c, "x", 1) == 1);
    char b = 0;
    REQUIRE(::read(a, &b, 1) == 1);
    const auto rtt = locus::pipeline::tcp_rtt(c);
    REQUIRE(rtt.has_value());
    REQUIRE(rtt->rtt_us < 1'000'000u);
#endif
    int p[2];
    REQUIRE(::pipe(p) == 0);
    REQUIRE_FALSE(locus::pipeline::tcp_rtt(p[0]).has_value());
    REQUIRE(locus::pipeline::peer_address(p[0]).empty());
    ::close(p[0]);
    ::close(p[1]);
    ::close(a);
    ::close(c);
    ::close(lfd);
}

// i#21: with on_peers set, serve_stage_mux reports each live session's
// upstream and downstream, with the addresses the other ends see.
TEST_CASE("serve_stage_mux reports its live peers", "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    using locus::pipeline::PeerInfo;
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    std::mutex mu;
    std::vector<PeerInfo> seen;  // the last report with a live session
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    conn.peer_report_ms = 20;
    conn.on_peers = [&](const std::vector<PeerInfo>& peers) {
        if (peers.size() == 2 && !peers[1].connecting) {
            std::lock_guard lk(mu);
            seen = peers;
        }
    };
    std::jthread server([&] {
        locus::pipeline::serve_stage_mux(stage, ls, allow,
                                         {{"127.0.0.1", pc}}, conn);
    });

    Client a;
    a.request_id = 7;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);
    // A few round trips keep the session live across several reports.
    for (const auto t : tok.encode("Once upon a time", true)) {
        a.round_trip(t);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    REQUIRE(a.ok);
    std::vector<PeerInfo> got;
    {
        std::lock_guard lk(mu);
        got = seen;
    }
    const std::string client_addr = [&] {  // the client's own end
        sockaddr_storage ss{};
        socklen_t len = sizeof(ss);
        ::getsockname(a.to_stage, reinterpret_cast<sockaddr*>(&ss), &len);
        const auto* in = reinterpret_cast<const sockaddr_in*>(&ss);
        return "127.0.0.1:" + std::to_string(ntohs(in->sin_port));
    }();
    a.to_stage.close();  // EOF ends the session, and serve_sessions = 1
    server.join();
    a.from_stage.close();

    REQUIRE(got.size() == 2);
    REQUIRE(got[0].role == PeerInfo::Role::kUpstream);
    REQUIRE(got[0].address == client_addr);
    REQUIRE(got[1].role == PeerInfo::Role::kDownstream);
    REQUIRE(got[1].address == "127.0.0.1:" + std::to_string(pc));
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    REQUIRE(got[0].rtt.has_value());
    REQUIRE(got[1].rtt.has_value());
#endif
}

namespace {

/** @returns The whole response to one `GET path` on 127.0.0.1:port,
 *  read until the server closes (the request asks it to). */
std::string http_get(int port, const std::string& path) {
    const int fd = locus::pipeline::connect_to("127.0.0.1", port);
    if (fd < 0) {
        return "";
    }
    const std::string req = "GET " + path +
                            " HTTP/1.1\r\nHost: stage\r\n"
                            "Connection: close\r\n\r\n";
    if (::send(fd, req.data(), req.size(), MSG_NOSIGNAL) !=
        static_cast<ssize_t>(req.size())) {
        ::close(fd);
        return "";
    }
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        out.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return out;
}

/** @returns The value of the first sample line that starts with
 *  `series` (name and labels), or "" if there is none. */
std::string sample_value(const std::string& text, const std::string& series) {
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t eol = text.find('\n', at);
        const std::string line = text.substr(
            at, eol == std::string::npos ? std::string::npos : eol - at);
        if (line.rfind(series + " ", 0) == 0) {
            return line.substr(series.size() + 1);
        }
        if (eol == std::string::npos) {
            break;
        }
        at = eol + 1;
    }
    return "";
}

}  // namespace

// i#22: with metrics_fd set, serve_stage_mux answers GET /metrics on its
// own loop while a session runs: the counters, the live peers with
// their RTT, and the fixed labels; another path is a 404.
TEST_CASE("serve_stage_mux serves /metrics while a session runs",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    int pm = 0;
    const int lm = locus::pipeline::listen_on("127.0.0.1", 0, &pm);
    REQUIRE(lm >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    conn.metrics_fd = lm;
    conn.metrics_labels = {{"layers", "0:" + std::to_string(L)}};
    std::jthread server([&] {
        locus::pipeline::serve_stage_mux(stage, ls, allow,
                                         {{"127.0.0.1", pc}}, conn);
    });

    // Before any session: the counters are zero.
    const std::string lab = "{layers=\"0:" + std::to_string(L) + "\"";
    const std::string idle = http_get(pm, "/metrics");
    REQUIRE(idle.rfind("HTTP/1.1 200", 0) == 0);
    REQUIRE(sample_value(idle, "locus_stage_sessions_accepted_total" + lab +
                                   "}") == "0");

    Client a;
    a.request_id = 9;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);
    const auto toks = tok.encode("Once upon a time", true);
    for (const auto t : toks) {
        a.round_trip(t);
    }
    REQUIRE(a.ok);

    const std::string live = http_get(pm, "/metrics");
    REQUIRE(live.rfind("HTTP/1.1 200", 0) == 0);
    REQUIRE(live.find("text/plain; version=0.0.4") != std::string::npos);
    REQUIRE(sample_value(live, "locus_stage_sessions_accepted_total" + lab +
                                   "}") == "1");
    REQUIRE(sample_value(live, "locus_stage_sessions_active" + lab + "}") ==
            "1");
    REQUIRE(sample_value(live, "locus_stage_tokens_total" + lab + "}") ==
            std::to_string(toks.size()));
    REQUIRE(sample_value(live, "locus_stage_downstream_dials_total" + lab +
                                   "}") == "1");
    REQUIRE(sample_value(live, "locus_stage_sessions_dropped_total" + lab +
                                   "}") == "0");
    REQUIRE(std::stoull(sample_value(
                live, "locus_stage_bytes_in_total" + lab + "}")) > 0);
    REQUIRE(std::stoull(sample_value(
                live, "locus_stage_bytes_out_total" + lab + "}")) > 0);
    const std::string down = lab + ",role=\"downstream\",peer=\"127.0.0.1:" +
                             std::to_string(pc) + "\"}";
    REQUIRE(sample_value(live, "locus_stage_peer_connections" + down) ==
            "1");
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    REQUIRE_FALSE(
        sample_value(live, "locus_stage_peer_rtt_seconds" + down).empty());
#endif
    REQUIRE(http_get(pm, "/other").rfind("HTTP/1.1 404", 0) == 0);

    a.to_stage.close();  // EOF ends the session, and serve_sessions = 1
    server.join();
    a.from_stage.close();
    ::close(lm);  // the caller's listener
}

// i#625 F15: the /metrics page lists every peer's address, so --allow
// covers its port too. The metrics socket listens dual-stack with only
// 127.0.0.0/8 allowed: a scrape from 127.0.0.1 gets the page, one from
// ::1 is closed unanswered.
TEST_CASE("serve_stage_mux applies --allow to the metrics port",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    int pm = 0;
    const int lm = locus::pipeline::listen_on("", 0, &pm);  // dual-stack
    REQUIRE(lm >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    conn.metrics_fd = lm;
    std::jthread server([&] {
        locus::pipeline::serve_stage_mux(stage, ls, allow,
                                         {{"127.0.0.1", pc}}, conn);
    });

    REQUIRE(http_get(pm, "/metrics").rfind("HTTP/1.1 200", 0) == 0);
    // i#851: where the kernel takes the filter (Linux, when the host
    // allows it on TCP), the refused peer's SYN is dropped and the
    // connect never completes; else the stage accepts and closes it.
    bool filtered = false;
#if defined(__linux__)
    {
        int probe_port = 0;
        const int probe = locus::pipeline::listen_on("127.0.0.1", 0,
                                                     &probe_port);
        REQUIRE(probe >= 0);
        filtered = locus::pipeline::attach_allow_filter(probe, allow);
        ::close(probe);
    }
#endif
    if (filtered) {
        CHECK(locus::pipeline::connect_to("::1", pm, 500) < 0);
    } else if (Fd v6(locus::pipeline::connect_to("::1", pm)); v6 >= 0) {
        const std::string req =
            "GET /metrics HTTP/1.1\r\nHost: stage\r\n"
            "Connection: close\r\n\r\n";
        ::send(v6, req.data(), req.size(), MSG_NOSIGNAL);
        char buf[256];
        REQUIRE(::recv(v6, buf, sizeof(buf), 0) <= 0);  // closed, no page
        v6.close();
    } else {  // a host without IPv6 loopback skips this half
        WARN("no IPv6 loopback: the refused half did not run");
    }

    // One session ends the server (serve_sessions = 1).
    Client a;
    a.request_id = 11;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);
    for (const auto t : tok.encode("Once", true)) {
        a.round_trip(t);
    }
    REQUIRE(a.ok);
    a.to_stage.close();
    server.join();
    a.from_stage.close();
    ::close(lm);
}

// i#849: with a key, the stage proves itself and checks its peers on
// both sides of the loop: a client that holds the key gets the same
// tokens as one process; a client with another key, one that floods in
// place of an answer, a downstream with another key, and a client that
// never answers each lose only their own session.
TEST_CASE("serve_stage_mux runs the key handshake on input and dial",
          "[pipeline][mux][e2e][handshake]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const auto prompt = tok.encode("Once upon a time", true);
    const auto ref = mono_generate(model, prompt, tok.eos_id(), 1);
    const std::string key = "0123456789abcdef0123456789abcdef";
    const std::string other = "fedcba9876543210fedcba9876543210";

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.key = key;
    conn.handshake_timeout_ms = 300;
    conn.reconnect_attempts = 1;  // a refused downstream drops at once
    conn.serve_sessions = 5;
    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, allow,
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};

    // 1. Both ends hold the key: frames flow, the tokens match.
    Client a;
    a.request_id = 1;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    REQUIRE(locus::pipeline::handshake_connect(a.to_stage, key, 2000));
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 2000));
    REQUIRE(a.from_stage >= 0);
    REQUIRE(locus::pipeline::handshake_accept(a.from_stage, key, 2000));
    for (const auto t : prompt) {
        a.round_trip(t);
    }
    REQUIRE(a.ok);
    REQUIRE(locus::model::argmax(a.logits) == ref.at(0));
    a.to_stage.close();
    a.from_stage.close();

    // Reads until EOF, for up to 3 s. @returns whether the stage closed
    // `fd`.
    const auto closed_by_stage = [](int fd) {
        pollfd p{fd, POLLIN, 0};
        char buf[64];
        for (;;) {
            if (::poll(&p, 1, 3000) <= 0) {
                return false;
            }
            if (::recv(fd, buf, sizeof(buf), 0) <= 0) {
                return true;
            }
        }
    };

    // 2. A client with another key: refused, and the stage never dials.
    Fd b(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(b >= 0);
    REQUIRE_FALSE(locus::pipeline::handshake_connect(b, other, 2000));
    REQUIRE(closed_by_stage(b));
    b.close();
    REQUIRE(locus::pipeline::accept_one(lc, nullptr, 200) < 0);  // no dial

    // 2b. A client that streams 1 MiB in place of an answer: the stage
    // reads only the answer's 56 bytes, refuses them, and never dials.
    Fd f(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(f >= 0);
    {
        std::jthread flood([fd = static_cast<int>(f)] {
            const std::string junk(1 << 20, 'j');
            std::size_t off = 0;
            while (off < junk.size()) {
                const ssize_t n = ::send(fd, junk.data() + off,
                                         junk.size() - off, MSG_NOSIGNAL);
                if (n <= 0) {
                    return;  // the stage closed the connection
                }
                off += static_cast<std::size_t>(n);
            }
        });
        REQUIRE(closed_by_stage(f));
        ::shutdown(f, SHUT_RDWR);  // ends a send still blocked
    }
    f.close();
    REQUIRE(locus::pipeline::accept_one(lc, nullptr, 200) < 0);

    // 3. A downstream with another key: the stage drops the session.
    Fd c(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(c >= 0);
    REQUIRE(locus::pipeline::handshake_connect(c, key, 2000));
    Fd cd(locus::pipeline::accept_one(lc, nullptr, 2000));
    REQUIRE(cd >= 0);
    REQUIRE_FALSE(locus::pipeline::handshake_accept(cd, other, 2000));
    cd.close();
    REQUIRE(closed_by_stage(c));
    c.close();

    // 4. A client that reads the hello and never answers: dropped after
    // handshake_timeout_ms.
    Fd d(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(d >= 0);
    REQUIRE(closed_by_stage(d));
    d.close();

    server.join();
    ::close(lc);
    REQUIRE(sres.load() == 0);  // sessions 2 to 5 ended unclean
}

// i#854: the mux refuses an input frame longer than one activation from
// its length prefix, and drops a session whose partial frame stalls past
// frame_timeout_ms; a connection idle between frames is left alone.
TEST_CASE("serve_stage_mux caps input frames and times out a stalled one",
          "[pipeline][mux][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    const std::uint32_t L = model.hparams().n_layers;
    const std::uint32_t n_embd = model.hparams().n_embd;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);
    PipelineStage stage(model, 0, L);
    const std::vector<locus::pipeline::Cidr> allow{
        *locus::pipeline::Cidr::parse("127.0.0.0/8")};
    locus::pipeline::StageConn conn;
    conn.frame_timeout_ms = 300;
    conn.serve_sessions = 3;
    std::atomic<int> sres{-1};
    ServerStop stopper;
    std::jthread server([&] {
        sres = locus::pipeline::serve_stage_mux(stage, ls, allow,
                                                {{"127.0.0.1", pc}}, conn,
                                                stopper.reload())
                   ? 1
                   : 0;
    });
    StopOnUnwind on_unwind{stopper};
    // Reads until EOF, for up to 3 s. @returns whether the stage closed
    // `fd`.
    const auto closed_by_stage = [](int fd) {
        pollfd p{fd, POLLIN, 0};
        char buf[64];
        for (;;) {
            if (::poll(&p, 1, 3000) <= 0) {
                return false;
            }
            if (::recv(fd, buf, sizeof(buf), 0) <= 0) {
                return true;
            }
        }
    };

    // 1. Idle between frames for longer than the frame timeout: kept.
    Client a;
    a.request_id = 1;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 2000));
    REQUIRE(a.from_stage >= 0);
    const auto ids = tok.encode("Once upon", true);
    a.round_trip(ids.at(0));
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    a.round_trip(ids.at(1));
    REQUIRE(a.ok);
    a.to_stage.close();
    a.from_stage.close();

    // 2. A frame header that claims n_embd + 1 floats: closed from the
    // prefix (the payload is never sent).
    {
        Fd b(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(b >= 0);
        Fd bd(locus::pipeline::accept_one(lc, nullptr, 2000));
        Message m;
        m.type = MsgType::kActivation;
        m.data.assign(n_embd + 1, 0.0f);
        std::string frame;
        locus::pipeline::encode(m, frame);
        REQUIRE(::send(b, frame.data(), 40, MSG_NOSIGNAL) == 40);
        CHECK(closed_by_stage(b));
        b.close();
        bd.close();  // no-op when the accept failed
    }

    // 3. Ten bytes of a frame, then nothing: dropped after the timeout.
    {
        Fd c(locus::pipeline::connect_to("127.0.0.1", ps));
        REQUIRE(c >= 0);
        Fd cd(locus::pipeline::accept_one(lc, nullptr, 2000));
        std::string frame;
        locus::pipeline::encode(locus::pipeline::make_token(3, 0, 1), frame);
        REQUIRE(::send(c, frame.data(), 10, MSG_NOSIGNAL) == 10);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(closed_by_stage(c));
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        CHECK(ms >= 250);  // not before the timeout
        c.close();
        cd.close();  // no-op when the accept failed
    }

    server.join();
    ::close(lc);
    REQUIRE(sres.load() == 0);  // sessions 2 and 3 ended unclean
}

// i#1863: a failed check in a mux test ends the case; it does not hang
// the suite. The client's fds are Fd guards declared after the server's
// jthread, so the throw closes them first, the server sees EOF and
// returns, and the jthread joins. Hidden, so it does not run by default:
// a manual check of the guard. `locus_tests "[i1863]"` must end with one
// failed assertion within seconds, not hang.
TEST_CASE("serve_stage_mux: a failed check returns and does not hang",
          "[.][i1863]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 1;
    std::jthread server([&] {
        locus::pipeline::serve_stage_mux(stage, ls, {}, {{"127.0.0.1", pc}},
                                         conn);
    });

    Client a;
    a.request_id = 1;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 2000));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);
    a.round_trip(1);
    REQUIRE(a.ok);  // the session is live

    REQUIRE(a.pos == 0);  // fails on purpose (pos is 1); a's fds are open
}

// i#1865: a failed check before the last expected session opens ends the
// case too. The server waits for two sessions and only one opens; a's Fd
// guards close a's fds, but the server would still wait for the second
// accept. The StopOnUnwind guard sets StageReload::stop and wakes the
// loop, which returns. Hidden: `locus_tests "[i1865]"` must end with one
// failed assertion within seconds, not hang.
TEST_CASE("serve_stage_mux: a failed check before every session opens "
          "returns",
          "[.][i1865]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto model = locus::model::TransformerModel::load(g);
    const std::uint32_t L = model.hparams().n_layers;

    int pc = 0;
    const int lc = locus::pipeline::listen_on("127.0.0.1", 0, &pc);
    REQUIRE(lc >= 0);
    int ps = 0;
    const int ls = locus::pipeline::listen_on("127.0.0.1", 0, &ps);
    REQUIRE(ls >= 0);

    PipelineStage stage(model, 0, L);
    locus::pipeline::StageConn conn;
    conn.serve_sessions = 2;  // the second never opens
    ServerStop stopper;
    std::jthread server([&] {
        locus::pipeline::serve_stage_mux(stage, ls, {}, {{"127.0.0.1", pc}},
                                         conn, stopper.reload());
    });
    StopOnUnwind on_unwind{stopper};

    Client a;
    a.request_id = 1;
    a.to_stage = Fd(locus::pipeline::connect_to("127.0.0.1", ps));
    REQUIRE(a.to_stage >= 0);
    a.from_stage = Fd(locus::pipeline::accept_one(lc, nullptr, 2000));
    REQUIRE(a.from_stage >= 0);
    ::close(lc);
    a.round_trip(1);
    REQUIRE(a.ok);  // the first session is live

    REQUIRE(a.pos == 0);  // fails on purpose (pos is 1), one session open
}
