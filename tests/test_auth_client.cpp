#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/auth/auth_client.hpp"
#include "locus/auth/token_cache.hpp"
#include "locus/sys/helper_connection.hpp"
#include "locus/sys/helper_message.hpp"
#include "locus/sys/helper_spawn.hpp"

using locus::auth::AuthClient;
using locus::auth::AuthConfig;
using locus::auth::ManualClock;
using locus::sys::decode_text;
using locus::sys::encode_text;
using locus::sys::HelperConnection;
using locus::sys::HelperDecode;
using locus::sys::HelperMessage;
using namespace std::chrono_literals;

namespace {

/** A scripted auth helper on the far end of a socketpair: counts
 * requests per credential, optionally delays or stays silent. */
class FakeHelper {
  public:
    /** @param setup Runs before the helper thread starts, so the
     *      scripted fields are set without a race (TSan, i#1678). */
    explicit FakeHelper(int fd,
                        const std::function<void(FakeHelper&)>& setup = {})
        : fd_(fd) {
        if (setup) setup(*this);
        th_ = std::jthread([this] { loop(); });
    }
    ~FakeHelper() {
        ::shutdown(fd_, SHUT_RDWR);  // unblock the reader
        if (th_.joinable()) {
            th_.join();
        }
        ::close(fd_);
    }
    int count(const std::string& cred) {
        std::lock_guard<std::mutex> lk(mu_);
        return counts_[cred];
    }
    std::chrono::milliseconds delay{0};
    std::set<std::string> silent;   // creds to never answer
    std::set<std::string> crash_on;  // creds that make it exit unanswered
    int close_after = 0;  // > 0: exit after this many answers
    std::atomic<int> events{0};     // fire-and-forget notifies seen

  private:
    void loop() {
        std::string buf, err;
        for (;;) {
            HelperMessage m;
            while (decode_text(buf, m, err) != HelperDecode::kComplete) {
                char c[512];
                const ssize_t n = ::read(fd_, c, sizeof c);
                if (n <= 0) {
                    return;
                }
                buf.append(c, static_cast<std::size_t>(n));
            }
            if (m.type == "request") {  // lifecycle event push
                events.fetch_add(1);
                continue;               // no reply
            }
            const std::string cred =
                m.get("credential") ? *m.get("credential") : "";
            {
                std::lock_guard<std::mutex> lk(mu_);
                counts_[cred]++;
            }
            if (silent.count(cred) != 0) {
                continue;  // force a client timeout
            }
            if (crash_on.count(cred) != 0) {
                ::shutdown(fd_, SHUT_RDWR);  // as a crashed helper
                return;
            }
            if (delay.count() > 0) {
                std::this_thread::sleep_for(delay);
            }
            HelperMessage r;
            r.req_id = m.req_id;
            r.type = "auth";
            if (cred == "bad") {
                r.set("ok", "0");
            } else {
                r.set("ok", "1");
                r.set("identity", "user-" + cred);
                r.set("not_after", "4000000000000000000");
            }
            std::string wire;
            if (encode_text(r, wire)) {
                // GCC flags an ignored write() (warn_unused_result).
                [[maybe_unused]] const ssize_t wn =
                    ::write(fd_, wire.data(), wire.size());
            }
            if (close_after > 0 && --close_after == 0) {
                ::shutdown(fd_, SHUT_RDWR);  // exits after its answers
                return;
            }
        }
    }

    int fd_;
    std::mutex mu_;
    std::map<std::string, int> counts_;
    std::jthread th_;
};

/** Builds an AuthClient with one socketpair-backed helper. */
struct Fixture {
    ManualClock clock;
    std::unique_ptr<AuthClient> client;
    std::unique_ptr<FakeHelper> helper;

    explicit Fixture(AuthConfig cfg = {}) {
        int fds[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        std::vector<std::unique_ptr<HelperConnection>> conns;
        conns.push_back(
            std::make_unique<HelperConnection>(fds[0], fds[0]));
        helper = std::make_unique<FakeHelper>(fds[1]);
        client = std::make_unique<AuthClient>(std::move(conns), clock,
                                              cfg);
    }
    ~Fixture() { client.reset(); helper.reset(); }  // client first
};

}  // namespace

TEST_CASE("auth resolves allow/deny and caches", "[auth]") {
    Fixture f;
    auto ok = f.client->resolve("alice");
    REQUIRE(ok.ok);
    REQUIRE(ok.identity == "user-alice");
    auto no = f.client->resolve("bad");
    REQUIRE_FALSE(no.ok);

    // Repeats are served from cache -- the helper is asked once each.
    f.client->resolve("alice");
    f.client->resolve("alice");
    f.client->resolve("bad");
    REQUIRE(f.helper->count("alice") == 1);
    REQUIRE(f.helper->count("bad") == 1);
}

// i#1679: cached() tells the acceptor if resolve() would do helper I/O.
// It never asks the helper itself, and an expired entry is a miss.
TEST_CASE("auth cached() is a lookup that never calls the helper",
          "[auth]") {
    AuthConfig cfg;
    cfg.positive_ttl_ns = 1'000'000'000;  // 1 s
    cfg.negative_ttl_ns = 1'000'000'000;
    Fixture f(cfg);
    CHECK_FALSE(f.client->cached("alice"));
    CHECK_FALSE(f.client->cached(""));
    CHECK(f.helper->count("alice") == 0);  // a miss asks nobody
    REQUIRE(f.client->resolve("alice").ok);
    REQUIRE_FALSE(f.client->resolve("bad").ok);
    CHECK(f.client->cached("alice"));  // an allow
    CHECK(f.client->cached("bad"));    // a deny: also no I/O
    CHECK_FALSE(f.client->cached("carol"));
    CHECK(f.helper->count("alice") == 1);
    // Past the TTL: a miss, so a revoked token goes back to the helper.
    f.clock.advance(2'000'000'000);
    CHECK_FALSE(f.client->cached("alice"));
    CHECK_FALSE(f.client->cached("bad"));
    REQUIRE(f.client->resolve("alice").ok);
    CHECK(f.helper->count("alice") == 2);
}

TEST_CASE("auth coalesces concurrent resolves of one credential",
          "[auth]") {
    Fixture f;
    f.helper->delay = 60ms;  // widen the in-flight window
    std::vector<std::jthread> ts;
    std::atomic<int> ok{0};
    for (int i = 0; i < 8; ++i) {
        ts.emplace_back([&] {
            if (f.client->resolve("carol").ok) {
                ok.fetch_add(1);
            }
        });
    }
    for (auto& t : ts) {
        t.join();
    }
    REQUIRE(ok.load() == 8);            // all 8 resolved
    REQUIRE(f.helper->count("carol") == 1);  // via ONE helper call
}

TEST_CASE("auth fails closed and does not cache a timeout", "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 80ms;
    Fixture f(cfg);
    f.helper->silent.insert("ghost");  // helper never answers
    auto r1 = f.client->resolve("ghost");
    REQUIRE_FALSE(r1.ok);  // fail closed
    auto r2 = f.client->resolve("ghost");
    REQUIRE_FALSE(r2.ok);
    // Not cached: each attempt re-queried the helper.
    REQUIRE(f.helper->count("ghost") == 2);
}

TEST_CASE("auth resolves through the reference helper binary",
          "[auth]") {
    // End to end: spawn the real locus-auth-helper with an allow-list
    // and resolve against it through AuthClient.
    ManualClock clock;
    std::string err;
    auto conn =
        locus::sys::spawn_helper({LOCUS_AUTH_HELPER_BIN, "sk-ok"},
                                  &err);
    REQUIRE(conn);
    std::vector<std::unique_ptr<HelperConnection>> conns;
    conns.push_back(std::move(conn));
    // The first request waits for the helper process to start, which
    // on a loaded machine can take longer than the 1 s default
    // (i#219). Timeouts are covered by "auth fails closed and does not
    // cache a timeout".
    AuthConfig cfg;
    cfg.request_timeout = 30s;
    AuthClient client(std::move(conns), clock, cfg);

    auto good = client.resolve("sk-ok");
    REQUIRE(good.ok);
    // i#625 F16: the identity names the token's place in the list, not
    // the token, so a log of identities holds no secret.
    REQUIRE(good.identity == "user:1");
    auto bad = client.resolve("sk-nope");
    REQUIRE_FALSE(bad.ok);
}

TEST_CASE("auth pushes fire-and-forget lifecycle events", "[auth]") {
    Fixture f;
    HelperMessage ev;
    ev.type = "request";
    ev.set("event", "create");
    ev.set("kind", "chat");
    f.client->report_event(std::move(ev));
    // Give the helper a moment to read it.
    for (int i = 0; i < 50 && f.helper->events.load() == 0; ++i) {
        std::this_thread::sleep_for(2ms);
    }
    REQUIRE(f.helper->events.load() == 1);
}

namespace {

/**
 * An AuthClient whose helpers are FakeHelpers on socketpairs, with a
 * respawn hook that makes a new one (i#1678). Every helper, first or
 * respawned, gets `setup`; `fail_respawn` makes the hook fail.
 */
struct RespawnFixture {
    ManualClock clock;
    std::function<void(FakeHelper&)> setup;
    std::atomic<bool> fail_respawn{false};
    std::atomic<int> spawns{0};
    std::mutex mu;  // guards helpers and logs
    std::vector<std::unique_ptr<FakeHelper>> helpers;
    std::vector<std::string> logs;
    std::unique_ptr<AuthClient> client;

    RespawnFixture(AuthConfig cfg, std::function<void(FakeHelper&)> s,
                   std::size_t n_conns = 1, bool with_respawn = true)
        : setup(std::move(s)) {
        std::vector<std::unique_ptr<HelperConnection>> conns;
        for (std::size_t i = 0; i < n_conns; ++i) {
            conns.push_back(make_conn());
        }
        AuthClient::Hooks h;
        if (with_respawn) {
            h.respawn = [this](std::string* err) {
                if (fail_respawn.load()) {
                    *err = "no such helper";
                    return std::unique_ptr<HelperConnection>();
                }
                spawns.fetch_add(1);
                return make_conn();
            };
        }
        h.log = [this](const std::string& line) {
            std::lock_guard<std::mutex> lk(mu);
            logs.push_back(line);
        };
        client = std::make_unique<AuthClient>(std::move(conns), clock, cfg,
                                              std::move(h));
    }
    ~RespawnFixture() {
        client.reset();  // the connections first, then the helpers
        helpers.clear();
    }

    std::unique_ptr<HelperConnection> make_conn() {
        int fds[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        auto conn = std::make_unique<HelperConnection>(fds[0], fds[0]);
        std::lock_guard<std::mutex> lk(mu);
        helpers.push_back(std::make_unique<FakeHelper>(fds[1], setup));
        return conn;
    }
    bool logged(const std::string& text) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& l : logs) {
            if (l.find(text) != std::string::npos) return true;
        }
        return false;
    }
    int count(const std::string& cred) {
        std::lock_guard<std::mutex> lk(mu);
        int n = 0;
        for (const auto& hp : helpers) n += hp->count(cred);
        return n;
    }
};

}  // namespace

// i#1678: a broken helper connection was never replaced, so one helper
// crash made every uncached key fail until a restart. Now the next
// request respawns it, and the break and the respawn are logged.
TEST_CASE("auth respawns a helper that exits after its first answer",
          "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 300ms;
    RespawnFixture f(cfg, [](FakeHelper& h) { h.close_after = 1; });
    REQUIRE(f.client->resolve("alice").ok);
    // The helper has exited; a request that reaches the old connection
    // before its reader sees the EOF is a 503-kind miss, so allow a
    // few tries.
    AuthClient::Result r;
    for (int i = 0; i < 10 && !r.ok; ++i) {
        r = f.client->resolve("bob");
        if (!r.ok) {
            CHECK(r.unavailable);
            std::this_thread::sleep_for(20ms);
        }
    }
    CHECK(r.ok);
    CHECK(r.identity == "user-bob");
    CHECK(f.spawns.load() == 1);
    CHECK(f.logged("auth helper 0 broke"));
    CHECK(f.logged("auth helper 0 respawned"));
}

// i#1678: a key that crashes the helper each time costs one respawn per
// backoff window, not one per request; the window's end allows the
// next.
TEST_CASE("auth makes one respawn per backoff window for a crashing key",
          "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 300ms;
    RespawnFixture f(cfg, [](FakeHelper& h) { h.crash_on.insert("boom"); });
    for (int i = 0; i < 10; ++i) {
        const auto r = f.client->resolve("boom");
        CHECK_FALSE(r.ok);
        CHECK(r.unavailable);  // no helper answered: a 503, not a 401
    }
    CHECK(f.spawns.load() == 1);  // the first break respawns at once
    f.clock.advance(cfg.respawn_backoff_ns);
    const auto ok = f.client->resolve("carol");
    CHECK(ok.ok);
    CHECK(f.spawns.load() == 2);
}

// i#1678 (review): good answers between the crashes of a bad key do not
// bring the backoff back to its start, so the waits keep doubling (100,
// 200, 400, 800 ms): over 1 s of rounds, 4 respawns, not one per round.
// After a full respawn_backoff_max with no respawn, an answer resets it.
TEST_CASE("auth keeps the backoff when good answers come between crashes",
          "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 300ms;
    RespawnFixture f(cfg, [](FakeHelper& h) { h.crash_on.insert("boom"); });
    for (int i = 0; i < 10; ++i) {
        f.clock.advance(cfg.respawn_backoff_ns);
        f.client->resolve("good" + std::to_string(i));
        CHECK(f.client->resolve("boom").unavailable);
    }
    // Respawns at 200 ms (the first break), 300, 500 and 900 ms.
    CHECK(f.spawns.load() == 4);
    // A respawn, then a full backoff_max of health: the next answer
    // resets the wait, so after a crash one base window allows a respawn.
    f.clock.advance(cfg.respawn_backoff_max_ns);
    CHECK(f.client->resolve("after1").ok);  // respawns (the window ended)
    CHECK(f.spawns.load() == 5);
    f.clock.advance(cfg.respawn_backoff_max_ns);
    CHECK(f.client->resolve("after2").ok);  // healthy 5 s: reset
    CHECK(f.client->resolve("boom").unavailable);
    CHECK(f.client->resolve("after3").ok);  // the first break: at once
    CHECK(f.spawns.load() == 6);
    CHECK(f.client->resolve("boom").unavailable);
    f.clock.advance(cfg.respawn_backoff_ns);
    CHECK(f.client->resolve("after4").ok);  // one base window later
    CHECK(f.spawns.load() == 7);
}

// i#1678: a respawn that fails is a 503-kind miss (not cached), logged,
// and not retried until its backoff ends.
TEST_CASE("auth waits out the backoff after a failed respawn", "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 300ms;
    RespawnFixture f(cfg, [](FakeHelper& h) { h.crash_on.insert("boom"); });
    f.fail_respawn.store(true);
    CHECK(f.client->resolve("boom").unavailable);  // the helper exits
    const auto r = f.client->resolve("dave");
    CHECK_FALSE(r.ok);
    CHECK(r.unavailable);
    CHECK(f.logged("auth helper 0 respawn failed (no such helper)"));
    f.fail_respawn.store(false);
    CHECK(f.client->resolve("dave").unavailable);  // inside the window
    CHECK(f.spawns.load() == 0);
    f.clock.advance(cfg.respawn_backoff_ns);
    const auto ok = f.client->resolve("dave");  // not cached as a deny
    CHECK(ok.ok);
    CHECK(f.spawns.load() == 1);
}

// i#1678: with no respawn hook, a broken connection is skipped while a
// healthy one exists (round robin used to hand every other request to
// the broken one).
TEST_CASE("auth skips a broken helper connection", "[auth]") {
    AuthConfig cfg;
    cfg.request_timeout = 300ms;
    RespawnFixture f(cfg, [](FakeHelper& h) { h.crash_on.insert("boom"); },
                     2, false);
    CHECK(f.client->resolve("boom").unavailable);  // breaks one of two
    for (const char* key : {"k1", "k2", "k3", "k4", "k5", "k6"}) {
        INFO(key);
        CHECK(f.client->resolve(key).ok);
    }
    CHECK(f.logged("broke"));
}

// i#1678: a credential past max_credential_bytes is a plain deny (a
// 401, not a 503) with no helper call.
TEST_CASE("auth denies an over-long credential without the helper",
          "[auth]") {
    RespawnFixture f(AuthConfig{}, {});
    const std::string big(9000, 'k');
    const auto r = f.client->resolve(big);
    CHECK_FALSE(r.ok);
    CHECK_FALSE(r.unavailable);
    CHECK(f.count(big) == 0);
    const std::string fits(8192, 'k');
    CHECK(f.client->resolve(fits).ok);
    CHECK(f.count(fits) == 1);
}

// i#1678: a write that times out before any byte of its frame went out
// fails only that request; the connection stays and answers the next.
TEST_CASE("a helper write timeout with nothing sent keeps the connection",
          "[auth]") {
    int fds[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    HelperConnection conn(fds[0], fds[0]);  // makes fds[0] non-blocking
    // Fill fds[0]'s send buffer to the last byte, so the next frame
    // cannot start.
    std::string block(4096, 'x');
    while (::write(fds[0], block.data(), block.size()) > 0) {
    }
    while (::write(fds[0], "x", 1) > 0) {
    }
    REQUIRE((errno == EAGAIN || errno == EWOULDBLOCK));
    HelperMessage req;
    req.type = "auth";
    req.set("credential", "erin");
    CHECK_FALSE(conn.request(req, 50ms).has_value());
    CHECK_FALSE(conn.broken());
    // Drain the filler (it holds no byte of the request), then a helper
    // answers the next request on the same connection.
    const int fl = ::fcntl(fds[1], F_GETFL, 0);
    REQUIRE(::fcntl(fds[1], F_SETFL, fl | O_NONBLOCK) == 0);
    char sink[4096];
    while (::read(fds[1], sink, sizeof sink) > 0) {
    }
    REQUIRE(::fcntl(fds[1], F_SETFL, fl) == 0);
    FakeHelper helper(fds[1]);
    const auto r = conn.request(req, 1000ms);
    REQUIRE(r.has_value());
    CHECK(*r->get("identity") == "user-erin");
}
