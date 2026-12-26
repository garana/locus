// i#1709: the handshake gate of the one-connection servers
// (locus-experts, locus-text-encoder) runs the key handshake off their
// serve thread, so a silent peer does not hold them.

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/handshake_gate.hpp"
#include "locus/pipeline/net.hpp"

namespace {

namespace lp = locus::pipeline;
using Clock = std::chrono::steady_clock;

const std::string kKey = "the gate's test key 0123456789abcdef";

long long ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               Clock::now() - t0)
        .count();
}

/** A listening socket on 127.0.0.1, closed at scope end. */
struct Listener {
    int fd = -1;
    int port = 0;
    Listener() {
        fd = lp::listen_on("127.0.0.1", 0, &port);
        REQUIRE(fd >= 0);
    }
    ~Listener() { ::close(fd); }
};

int dial(int port) {
    const int fd = lp::connect_to("127.0.0.1", port, 2000);
    REQUIRE(fd >= 0);
    return fd;
}

/**
 * Reads exactly n bytes within ms.
 * @returns The bytes, or fewer when the peer closed or time ran out.
 */
std::string read_n(int fd, std::size_t n, int ms) {
    std::string out;
    const auto deadline = Clock::now() + std::chrono::milliseconds(ms);
    while (out.size() < n) {
        const auto left = std::chrono::duration_cast<
                              std::chrono::milliseconds>(deadline -
                                                         Clock::now())
                              .count();
        if (left <= 0) break;
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, static_cast<int>(left)) <= 0) break;
        char buf[256];
        const ssize_t r = ::recv(fd, buf, std::min(sizeof(buf),
                                                   n - out.size()), 0);
        if (r <= 0) break;
        out.append(buf, static_cast<std::size_t>(r));
    }
    return out;
}

/** @returns Whether the peer closes fd within ms (bytes before the
 *  close, such as the hello, are skipped). */
bool closed_within(int fd, int ms) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(ms);
    for (;;) {
        const auto left = std::chrono::duration_cast<
                              std::chrono::milliseconds>(deadline -
                                                         Clock::now())
                              .count();
        if (left <= 0) return false;
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, static_cast<int>(left)) <= 0) return false;
        char buf[256];
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r == 0) return true;
        if (r < 0) return errno == ECONNRESET;
    }
}

/** @returns Whether fd has nothing to read for ms (not accepted yet, or
 *  waiting for its answer). */
bool quiet_for(int fd, int ms) {
    pollfd p{fd, POLLIN, 0};
    return ::poll(&p, 1, ms) == 0;
}

/** The handshake steps by hand, to stop between them. */
struct ManualClient {
    int fd;
    lp::HandshakeClient hc{kKey};
    explicit ManualClient(int port) : fd(dial(port)) {}
    ~ManualClient() { ::close(fd); }
    /** Reads the hello and sends nothing yet. */
    std::string read_hello() {
        const std::string hello = read_n(fd, lp::kHelloBytes, 2000);
        REQUIRE(hello.size() == lp::kHelloBytes);
        const auto answer = hc.on_hello(hello);
        REQUIRE(answer);
        return *answer;
    }
};

bool blocking(int fd) { return (::fcntl(fd, F_GETFL, 0) & O_NONBLOCK) == 0; }

lp::HandshakeGateConfig keyed(int timeout_ms = 1000) {
    lp::HandshakeGateConfig c;
    c.key = kKey;
    c.handshake_timeout_ms = timeout_ms;
    c.name = "test gate";
    return c;
}

}  // namespace

TEST_CASE("a silent peer does not hold the gate", "[pipeline][handshake]") {
    Listener l;
    lp::HandshakeGate gate(l.fd, keyed(1000));
    const auto t0 = Clock::now();
    const int silent = dial(l.port);
    const int good = dial(l.port);
    // A keyed client right after the silent one is handed on at once.
    REQUIRE(lp::handshake_connect(good, kKey, 2000));
    std::string peer;
    const int fd = gate.pop(&peer, 2000);
    REQUIRE(fd >= 0);
    CHECK(ms_since(t0) < 500);
    CHECK(peer == "127.0.0.1");
    CHECK(blocking(fd));
    // The popped fd is the keyed client's connection.
    REQUIRE(::send(good, "x", 1, 0) == 1);
    CHECK(read_n(fd, 1, 1000) == "x");
    // The silent one is closed at its deadline, not before.
    CHECK(closed_within(silent, 3000));
    const auto took = ms_since(t0);
    CHECK(took >= 900);
    CHECK(took < 2500);
    CHECK(gate.pop(nullptr, 50) == -1);  // nothing else was handed on
    ::close(fd);
    ::close(good);
    ::close(silent);
}

TEST_CASE("the gate refuses a wrong key and peers outside --allow",
          "[pipeline][handshake]") {
    Listener l;
    SECTION("a wrong key") {
        lp::HandshakeGate gate(l.fd, keyed(2000));
        const int c = dial(l.port);
        CHECK_FALSE(lp::handshake_connect(
            c, "another key 0123456789abcdef", 2000));
        CHECK(gate.pop(nullptr, 200) == -1);
        ::close(c);
    }
    SECTION("outside --allow") {
        auto cfg = keyed(2000);
        cfg.allow = {*lp::Cidr::parse("10.0.0.0/8")};
        lp::HandshakeGate gate(l.fd, cfg);
        const int c = dial(l.port);
        CHECK(closed_within(c, 2000));
        CHECK(gate.pop(nullptr, 100) == -1);
        ::close(c);
    }
}

TEST_CASE("with no key the gate hands fds on at accept",
          "[pipeline][handshake]") {
    Listener l;
    lp::HandshakeGateConfig cfg;
    cfg.name = "test gate";
    lp::HandshakeGate gate(l.fd, cfg);
    const int a = dial(l.port);
    const int b = dial(l.port);
    REQUIRE(::send(a, "a", 1, 0) == 1);
    REQUIRE(::send(b, "b", 1, 0) == 1);
    const int fa = gate.pop(nullptr, 2000);
    const int fb = gate.pop(nullptr, 2000);
    REQUIRE(fa >= 0);
    REQUIRE(fb >= 0);
    CHECK(blocking(fa));
    // In arrival order, and no hello was sent.
    CHECK(read_n(fa, 1, 1000) == "a");
    CHECK(read_n(fb, 1, 1000) == "b");
    CHECK(quiet_for(a, 100));
    for (const int fd : {a, b, fa, fb}) ::close(fd);
}

TEST_CASE("at most max_handshakes peers are in handshake at once",
          "[pipeline][handshake]") {
    Listener l;
    auto cfg = keyed(5000);
    cfg.max_handshakes = 16;
    lp::HandshakeGate gate(l.fd, cfg);
    std::vector<int> silent;
    for (int i = 0; i < 16; ++i) {
        silent.push_back(dial(l.port));
        // The hello shows the gate holds it in handshake.
        REQUIRE(read_n(silent.back(), lp::kHelloBytes, 2000).size() ==
                lp::kHelloBytes);
    }
    const auto t0 = Clock::now();
    const int extra = dial(l.port);
    CHECK(closed_within(extra, 2000));  // the 17th: closed at accept
    CHECK(ms_since(t0) < 1000);
    ::close(extra);
    // Shutdown with 16 silent peers in handshake: quick, and each is
    // closed.
    const auto t1 = Clock::now();
    gate.stop();
    CHECK(ms_since(t1) < 1000);
    for (const int fd : silent) {
        CHECK(closed_within(fd, 1000));
        ::close(fd);
    }
    CHECK(gate.pop(nullptr, 0) == -1);
}

TEST_CASE("the queue of authenticated fds is bounded",
          "[pipeline][handshake]") {
    Listener l;
    SECTION("a full queue leaves new peers in the backlog") {
        auto cfg = keyed(2000);
        cfg.max_queued = 2;
        lp::HandshakeGate gate(l.fd, cfg);
        const int a = dial(l.port);
        const int b = dial(l.port);
        REQUIRE(lp::handshake_connect(a, kKey, 2000));
        REQUIRE(lp::handshake_connect(b, kKey, 2000));
        const int c = dial(l.port);
        CHECK(quiet_for(c, 300));  // not accepted: no hello
        const int fa = gate.pop(nullptr, 1000);
        REQUIRE(fa >= 0);
        // A free slot: the gate accepts c and runs its handshake.
        CHECK(lp::handshake_connect(c, kKey, 2000));
        const int fb = gate.pop(nullptr, 1000);
        const int fc = gate.pop(nullptr, 1000);
        CHECK(fb >= 0);
        CHECK(fc >= 0);
        for (const int fd : {a, b, c, fa, fb, fc}) ::close(fd);
    }
    SECTION("a handshake that ends on a full queue is closed") {
        auto cfg = keyed(2000);
        cfg.max_queued = 1;
        lp::HandshakeGate gate(l.fd, cfg);
        ManualClient a(l.port);
        ManualClient b(l.port);
        const std::string answer_a = a.read_hello();
        const std::string answer_b = b.read_hello();
        REQUIRE(::send(a.fd, answer_a.data(), answer_a.size(), 0) ==
                static_cast<ssize_t>(answer_a.size()));
        CHECK(a.hc.on_proof(read_n(a.fd, lp::kProofBytes, 2000)));
        // a fills the queue: b's handshake ends with no room for it.
        REQUIRE(::send(b.fd, answer_b.data(), answer_b.size(), 0) ==
                static_cast<ssize_t>(answer_b.size()));
        CHECK(closed_within(b.fd, 2000));
        const int fa = gate.pop(nullptr, 1000);
        REQUIRE(fa >= 0);
        REQUIRE(::send(a.fd, "a", 1, 0) == 1);
        CHECK(read_n(fa, 1, 1000) == "a");
        CHECK(gate.pop(nullptr, 100) == -1);
        ::close(fa);
    }
}

TEST_CASE("the gate stops with silent and queued peers open",
          "[pipeline][handshake]") {
    Listener l;
    auto gate = std::make_unique<lp::HandshakeGate>(l.fd, keyed(5000));
    const int queued = dial(l.port);
    REQUIRE(lp::handshake_connect(queued, kKey, 2000));
    const int silent = dial(l.port);
    REQUIRE(read_n(silent, lp::kHelloBytes, 2000).size() ==
            lp::kHelloBytes);
    // queued is in the queue (or, if stop() wins the race, closed by
    // the hand-on): closed either way.
    const auto t0 = Clock::now();
    gate.reset();  // the destructor stops the gate
    CHECK(ms_since(t0) < 1000);  // well under the 5 s handshake deadline
    CHECK(closed_within(silent, 1000));
    CHECK(closed_within(queued, 1000));
    ::close(silent);
    ::close(queued);
}
