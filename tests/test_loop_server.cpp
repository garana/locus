#include <netinet/in.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/http/loop_server.hpp"
#include "locus/pipeline/net.hpp"

using locus::http::LoopServer;
using locus::http::Request;
using locus::http::RequestContext;
using locus::http::ServerConfig;
using locus::http::ServerResponse;
using locus::http::Sink;
using Clock = std::chrono::steady_clock;

namespace {

/** A connected client socket with a receive timeout, so a test fails
 *  instead of hanging. */
int dial(int port) {
    const int fd = locus::pipeline::connect_to("127.0.0.1", port, 2000);
    REQUIRE(fd >= 0);
    timeval tv{5, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    return fd;
}

void send_all(int fd, const std::string& s) {
    REQUIRE(::send(fd, s.data(), s.size(), MSG_NOSIGNAL) ==
            static_cast<ssize_t>(s.size()));
}

/** @returns What the server sends until it closes (or the timeout). */
std::string read_to_close(int fd) {
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

std::string get(const std::string& path, bool close = true) {
    return "GET " + path + " HTTP/1.1\r\nHost: x\r\n" +
           (close ? "Connection: close\r\n" : "") + "\r\n";
}

/** A LoopServer on an ephemeral port, stopped on scope exit. */
struct Running {
    LoopServer server;
    int port;
    Running(ServerConfig cfg, locus::http::Handler h,
            locus::http::HeadHandler head = {})
        : server((cfg.host = "127.0.0.1", cfg.port = 0, std::move(cfg)),
                 std::move(h), std::move(head)),
          port(server.start()) {
        REQUIRE(port > 0);
    }
};

/** The routes the tests use. */
void routes(const Request& req, ServerResponse& res,
            const RequestContext& ctx) {
    if (req.path == "/hello") {
        res.set_content("hello\n", "text/plain");
    } else if (req.path == "/stream") {
        res.set_chunked_content_provider("text/plain", [](Sink& sink) {
            sink.write("a");
            sink.write("bb");
        });
    } else if (req.path == "/throw") {
        throw std::runtime_error("boom");
    } else if (req.path == "/stream-throw") {
        res.set_chunked_content_provider("text/plain", [](Sink& sink) {
            sink.write("part");
            throw std::runtime_error("boom");
        });
    } else if (req.path == "/slow") {
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        res.set_content("slow\n", "text/plain");
    } else if (req.path == "/until-gone") {
        // A long handler that stops when its client leaves.
        const auto until = Clock::now() + std::chrono::seconds(5);
        while (ctx.client_alive() && Clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        res.status = 499;
        res.set_content(ctx.client_alive() ? "timeout\n" : "gone\n",
                        "text/plain");
    } else {
        res.status = 404;
        res.set_content("no\n", "text/plain");
    }
}

}  // namespace

TEST_CASE("loop server answers with keep-alive and pipelining",
          "[http][loop_server]") {
    Running r({}, routes);
    const int fd = dial(r.port);
    send_all(fd, get("/hello", false) + get("/nope"));
    const std::string got = read_to_close(fd);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(got.find("hello\n") != std::string::npos);
    CHECK(got.find("HTTP/1.1 404") != std::string::npos);
    CHECK(got.find("hello\n") < got.find("HTTP/1.1 404"));
}

TEST_CASE("loop server streams a chunked response", "[http][loop_server]") {
    Running r({}, routes);
    const int fd = dial(r.port);
    send_all(fd, get("/stream"));
    const std::string got = read_to_close(fd);
    ::close(fd);
    CHECK(got.find("Transfer-Encoding: chunked") != std::string::npos);
    CHECK(got.find("\r\n\r\n1\r\na\r\n2\r\nbb\r\n0\r\n\r\n") !=
          std::string::npos);
}

TEST_CASE("loop server turns a throw into a 500 or a truncated stream",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.metrics = std::make_shared<locus::http::HttpMetrics>(
        std::vector<std::string>{"/stream-throw"});
    const auto m = cfg.metrics;
    Running r(cfg, routes);
    int fd = dial(r.port);
    send_all(fd, get("/throw"));
    std::string got = read_to_close(fd);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 500", 0) == 0);
    // The head was out: the part, then a close with no terminating chunk.
    fd = dial(r.port);
    send_all(fd, get("/stream-throw"));
    got = read_to_close(fd);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(got.find("4\r\npart\r\n") != std::string::npos);
    CHECK(got.find("0\r\n\r\n") == std::string::npos);
    // i#980: counted (and logged) on its route, as on Server; the 500
    // before any head is not a stream failure.
    CHECK(m->at(m->route("/stream-throw")).stream_failures.load() == 1);
    CHECK(m->at(m->other()).stream_failures.load() == 0);
    // And the server lives.
    fd = dial(r.port);
    send_all(fd, get("/hello"));
    CHECK(read_to_close(fd).rfind("HTTP/1.1 200", 0) == 0);
    ::close(fd);
}

TEST_CASE("loop server runs the head stage before the handler",
          "[http][loop_server]") {
    std::atomic<int> handled{0};
    Running r(
        {},
        [&](const Request& req, ServerResponse& res,
            const RequestContext& ctx) {
            ++handled;
            res.set_content("id=" + ctx.identity + "\n", "text/plain");
            (void)req;
        },
        [](const Request& req, ServerResponse& res, RequestContext& ctx) {
            if (req.get_header_value("Authorization") != "Bearer k") {
                res.status = 401;
                res.set_content("denied\n", "text/plain");
                return true;
            }
            ctx.identity = "k";
            return false;
        });
    int fd = dial(r.port);
    send_all(fd, get("/x"));
    std::string got = read_to_close(fd);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 401", 0) == 0);
    CHECK(handled.load() == 0);
    fd = dial(r.port);
    send_all(fd, "GET /x HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
                 "Connection: close\r\n\r\n");
    got = read_to_close(fd);
    ::close(fd);
    CHECK(got.find("id=k\n") != std::string::npos);
    CHECK(handled.load() == 1);
}

TEST_CASE("loop server: idle clients and a busy pool block no fast path",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/hello";
    };
    Running r(cfg, routes);
    // Twenty connections that send nothing hold no thread.
    std::vector<int> idle;
    for (int i = 0; i < 20; ++i) idle.push_back(dial(r.port));
    // The one job thread is busy for 1.5 s.
    std::thread slow([&] {
        const int fd = dial(r.port);
        send_all(fd, get("/slow"));
        CHECK(read_to_close(fd).find("slow\n") != std::string::npos);
        ::close(fd);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto t0 = Clock::now();
    const int fd = dial(r.port);
    send_all(fd, get("/hello"));
    CHECK(read_to_close(fd).find("hello\n") != std::string::npos);
    ::close(fd);
    CHECK(Clock::now() - t0 < std::chrono::milliseconds(1000));
    slow.join();
    for (const int f : idle) ::close(f);
}

TEST_CASE("loop server answers a client that half-closed while it waits",
          "[http][loop_server]") {
    Running r({}, routes);
    const int fd = dial(r.port);
    send_all(fd, get("/until-gone"));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ::shutdown(fd, SHUT_WR);  // as a client that gives up its request
    const std::string got = read_to_close(fd);
    ::close(fd);
    // client_alive turned false, and the handler's answer still came.
    CHECK(got.rfind("HTTP/1.1 499", 0) == 0);
    CHECK(got.find("gone\n") != std::string::npos);
}

TEST_CASE("loop server caps the connections of one address",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_conns_per_ip = 2;
    Running r(cfg, routes);
    const int a = dial(r.port), b = dial(r.port);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int c = dial(r.port);
    // The third is closed at once: EOF, no response (nothing sent, as a
    // send could fail on the closed socket).
    CHECK(read_to_close(c).empty());
    ::close(c);
    send_all(a, get("/hello"));
    CHECK(read_to_close(a).find("hello\n") != std::string::npos);
    for (const int f : {a, b}) ::close(f);
}

namespace {

/** A head handler that wants "Authorization: Bearer <key>" and names
 *  the caller by its key; counts its calls; /slowhead waits first. */
struct KeyCheck {
    std::atomic<int> heads{0};
    locus::http::HeadHandler fn() {
        return [this](const Request& req, ServerResponse& res,
                      RequestContext& ctx) {
            ++heads;
            if (req.path == "/slowhead") {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
            const std::string auth = req.get_header_value("Authorization");
            if (!auth.starts_with("Bearer ")) {
                res.status = 401;
                res.set_content("denied\n", "text/plain");
                return true;
            }
            ctx.identity = auth.substr(7);
            return false;
        };
    }
};

/** Echoes the caller's identity and the body; /slow waits 600 ms. */
void echo_id(const Request& req, ServerResponse& res,
             const RequestContext& ctx) {
    if (req.path == "/slow") {
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
    }
    res.set_content("id=" + ctx.identity + " body=" + req.body + "\n",
                    "text/plain");
}

std::string post_head(const std::string& path, const std::string& key,
                      std::size_t length, const std::string& extra = "") {
    return "POST " + path + " HTTP/1.1\r\nHost: x\r\n" +
           (key.empty() ? "" : "Authorization: Bearer " + key + "\r\n") +
           "Content-Length: " + std::to_string(length) + "\r\n" + extra +
           "\r\n";
}

/** @returns What arrives until `want` is in it (or the receive
 *  timeout). */
std::string read_until(int fd, const std::string& want) {
    std::string got;
    char buf[4096];
    while (got.find(want) == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        got.append(buf, static_cast<std::size_t>(n));
    }
    return got;
}

}  // namespace

// i#1677 acceptance: a bad key is refused on its head, before its 8 MiB
// body is sent (the client sends none), and the 401 is counted.
TEST_CASE("loop server refuses a bad key before reading the body",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.metrics = std::make_shared<locus::http::HttpMetrics>(
        std::vector<std::string>{"/up"});
    const auto m = cfg.metrics;
    KeyCheck keys;
    Running r(cfg, echo_id, keys.fn());
    const int fd = dial(r.port);
    send_all(fd, post_head("/up", "", 8u << 20));
    const auto t0 = Clock::now();
    const std::string got = read_to_close(fd);  // our side's EOF ends it
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now() - t0)
                        .count();
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 401", 0) == 0);
    CHECK(got.find("denied\n") != std::string::npos);
    CHECK(ms < 2000);
    CHECK(keys.heads.load() == 1);
    const auto& route = m->at(m->route("/up"));
    CHECK(route.codes[401 - locus::http::HttpMetrics::kMinCode].load() == 1);
}

// i#1677: a client that sends its body with the head still reads the
// 401, not a reset from its unread bytes (lingering close).
TEST_CASE("loop server lingers so a rejected upload reads its 401",
          "[http][loop_server]") {
    KeyCheck keys;
    Running r({}, echo_id, keys.fn());
    for (int i = 0; i < 5; ++i) {
        const int fd = dial(r.port);
        send_all(fd, post_head("/up", "", 48 * 1024) +
                         std::string(48 * 1024, 'x'));
        const std::string got = read_to_close(fd);
        ::close(fd);
        CHECK(got.rfind("HTTP/1.1 401", 0) == 0);
    }
}

// i#1677: 100-continue comes after the head check accepts; the handler
// sees the identity the check set, and the check runs once.
TEST_CASE("loop server sends 100-continue after the head check",
          "[http][loop_server]") {
    KeyCheck keys;
    Running r({}, echo_id, keys.fn());
    const int fd = dial(r.port);
    send_all(fd, post_head("/up", "alice", 5,
                           "Expect: 100-continue\r\nConnection: close\r\n"));
    const std::string first = read_until(fd, "\r\n\r\n");
    CHECK(first == "HTTP/1.1 100 Continue\r\n\r\n");
    send_all(fd, "hello");
    const std::string got = read_to_close(fd);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(got.find("id=alice body=hello\n") != std::string::npos);
    CHECK(keys.heads.load() == 1);
}

// i#1677: a head check's context belongs to its own request; a pipelined
// next request (its body all in at once) is checked on its own.
TEST_CASE("loop server checks each pipelined request with its own key",
          "[http][loop_server]") {
    KeyCheck keys;
    Running r({}, echo_id, keys.fn());
    const int fd = dial(r.port);
    send_all(fd, post_head("/a", "alice", 5));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    send_all(fd, "11111" +
                     post_head("/b", "bob", 5, "Connection: close\r\n") +
                     "22222");
    const std::string got = read_to_close(fd);
    ::close(fd);
    const std::size_t a = got.find("id=alice body=11111\n");
    const std::size_t b = got.find("id=bob body=22222\n");
    CHECK(a != std::string::npos);
    CHECK(b != std::string::npos);
    CHECK(a < b);
    CHECK(keys.heads.load() == 2);
}

// i#1677: while the head check waits for a worker, the client's head
// deadline does not run: the wait is the server's.
TEST_CASE("loop server does not time out a head check queued behind work",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.head_deadline_ms = 200;
    KeyCheck keys;
    Running r(cfg, echo_id, keys.fn());
    const int busy = dial(r.port);
    send_all(busy, "GET /slow HTTP/1.1\r\nHost: x\r\n"
                   "Authorization: Bearer x\r\nConnection: close\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const int fd = dial(r.port);
    send_all(fd, post_head("/up", "carol", 5, "Connection: close\r\n"));
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    send_all(fd, "hello");  // past the head deadline, before the check
    const std::string got = read_to_close(fd);
    CHECK(got.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(got.find("id=carol body=hello\n") != std::string::npos);
    CHECK(read_to_close(busy).rfind("HTTP/1.1 200", 0) == 0);
    for (const int f : {fd, busy}) ::close(f);
}

// i#1677: a client that leaves while its head check runs frees its slot
// once the check answers (no crash, no leak).
TEST_CASE("loop server frees a connection whose client left during the check",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_connections = 1;
    KeyCheck keys;
    Running r(cfg, echo_id, keys.fn());
    int fd = dial(r.port);
    send_all(fd, post_head("/slowhead", "dave", 5));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ::close(fd);  // gone while the 300 ms check runs
    fd = dial(r.port);  // at the cap: waits for that slot
    send_all(fd, "GET /x HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer e\r\n"
                 "Connection: close\r\n\r\n");
    CHECK(read_to_close(fd).find("id=e body=\n") != std::string::npos);
    ::close(fd);
}

namespace {

/** A head handler that logs each call (path and start time): /throw*
 *  throws, /sleep* waits `nap` ms, and no Authorization gets a 401. */
struct HeadLog {
    int nap = 500;
    std::mutex mu;
    std::vector<std::string> paths;
    std::vector<Clock::time_point> starts;
    locus::http::HeadHandler fn() {
        return [this](const Request& req, ServerResponse& res,
                      RequestContext&) {
            {
                std::lock_guard<std::mutex> lk(mu);
                paths.push_back(req.path);
                starts.push_back(Clock::now());
            }
            if (req.path.starts_with("/throw")) {
                throw std::runtime_error("head boom");
            }
            if (req.path.starts_with("/sleep")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(nap));
            }
            if (req.get_header_value("Authorization").empty()) {
                res.status = 401;
                return true;
            }
            return false;
        };
    }
    std::vector<std::string> seen() {
        std::lock_guard<std::mutex> lk(mu);
        return paths;
    }
};

const std::string kGetX = "GET /x HTTP/1.1\r\nHost: x\r\n"
                          "Authorization: Bearer g\r\nConnection: close\r\n"
                          "\r\n";

long long ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               Clock::now() - t0)
        .count();
}

}  // namespace

// i#1811: queued head checks run in the order they came.
TEST_CASE("loop server runs queued head checks in arrival order",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    HeadLog log;
    Running r(cfg, echo_id, log.fn());
    const int busy = dial(r.port);
    send_all(busy, "GET /slow HTTP/1.1\r\nHost: x\r\n"
                   "Authorization: Bearer x\r\nConnection: close\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::vector<int> fds;
    for (int i = 1; i <= 4; ++i) {
        fds.push_back(dial(r.port));
        send_all(fds.back(), post_head("/k" + std::to_string(i), "", 100));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    for (const int fd : fds) {
        CHECK(read_to_close(fd).rfind("HTTP/1.1 401", 0) == 0);
        ::close(fd);
    }
    CHECK(read_to_close(busy).rfind("HTTP/1.1 200", 0) == 0);
    ::close(busy);
    const auto seen = log.seen();
    REQUIRE(seen.size() == 5);  // /slow's own check, then the four
    CHECK(seen == std::vector<std::string>{"/slow", "/k1", "/k2", "/k3",
                                           "/k4"});
}

// i#1811: slow head checks take at most half the workers, so a plain
// request is served while six of them wait on the helper.
TEST_CASE("loop server keeps workers free from slow head checks",
          "[http][loop_server]") {
    const int workers = GENERATE(2, 4);
    ServerConfig cfg;
    cfg.worker_threads = workers;
    HeadLog log;
    Running r(cfg, echo_id, log.fn());
    std::vector<int> fds;
    for (int i = 0; i < 6; ++i) {
        fds.push_back(dial(r.port));
        send_all(fds.back(), post_head("/sleep", "", 100));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const int fd = dial(r.port);
    const auto t0 = Clock::now();
    send_all(fd, kGetX);
    const std::string got = read_to_close(fd);
    const auto ms = ms_since(t0);
    ::close(fd);
    CHECK(got.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(ms < 400);
    for (const int f : fds) {
        CHECK(read_to_close(f).rfind("HTTP/1.1 401", 0) == 0);
        ::close(f);
    }
}

// i#1811: a check that ends wakes a worker for the next waiting check,
// with no other job to wake one.
TEST_CASE("loop server starts a waiting head check when one ends",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 4;  // two checks at once
    HeadLog log;
    log.nap = 300;
    Running r(cfg, echo_id, log.fn());
    std::vector<int> fds;
    for (int i = 0; i < 3; ++i) {
        fds.push_back(dial(r.port));
        send_all(fds.back(), post_head("/sleep", "", 100));
    }
    for (const int f : fds) {
        CHECK(read_to_close(f).rfind("HTTP/1.1 401", 0) == 0);
        ::close(f);
    }
    std::vector<Clock::time_point> starts;
    {
        std::lock_guard<std::mutex> lk(log.mu);
        starts = log.starts;
    }
    REQUIRE(starts.size() == 3);
    std::sort(starts.begin(), starts.end());
    const auto gap = std::chrono::duration_cast<std::chrono::milliseconds>(
                         starts[2] - starts[0])
                         .count();
    CHECK(gap >= 250);
    CHECK(gap < 600);
}

// i#1811: a head check that throws gives its slot back: with one slot
// (2 workers), the next check still runs.
TEST_CASE("loop server frees a head check slot after a throw",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 2;
    HeadLog log;
    Running r(cfg, echo_id, log.fn());
    for (const char* path : {"/throw", "/throw", "/after"}) {
        const int fd = dial(r.port);
        send_all(fd, post_head(path, "", 100));
        const std::string got = read_to_close(fd);
        ::close(fd);
        CHECK(got.rfind(std::string(path) == "/after" ? "HTTP/1.1 401"
                                                       : "HTTP/1.1 500",
                        0) == 0);
    }
    CHECK(log.seen().size() == 3);
}

// i#1811: with one worker, a waiting head check and a waiting handler
// job take turns.
TEST_CASE("loop server alternates head checks and jobs on one worker",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    HeadLog log;
    Running r(cfg, echo_id, log.fn());
    const int busy = dial(r.port);
    send_all(busy, "GET /slow HTTP/1.1\r\nHost: x\r\n"
                   "Authorization: Bearer x\r\nConnection: close\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const int a = dial(r.port);
    send_all(a, post_head("/a", "", 100));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const int g = dial(r.port);
    send_all(g, kGetX);  // a job: its head check runs inside serve()
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const int b = dial(r.port);
    send_all(b, post_head("/b", "", 100));
    CHECK(read_to_close(a).rfind("HTTP/1.1 401", 0) == 0);
    CHECK(read_to_close(g).rfind("HTTP/1.1 200", 0) == 0);
    CHECK(read_to_close(b).rfind("HTTP/1.1 401", 0) == 0);
    CHECK(read_to_close(busy).rfind("HTTP/1.1 200", 0) == 0);
    for (const int f : {a, g, b, busy}) ::close(f);
    CHECK(log.seen() ==
          std::vector<std::string>{"/slow", "/a", "/x", "/b"});
}

// i#1677: at max_connections the loop stops accepting (the client
// waits in the kernel backlog, no reply), and accepts again once a
// connection closes.
TEST_CASE("loop server stops accepting at max_connections",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_connections = 2;
    Running r(cfg, routes);
    const int a = dial(r.port), b = dial(r.port);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int c = dial(r.port);  // TCP connects: the backlog holds it
    send_all(c, get("/hello"));
    timeval quick{0, 300000};
    ::setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &quick, sizeof(quick));
    char buf[64];
    CHECK(::recv(c, buf, sizeof(buf), 0) < 0);  // not served: waits
    CHECK(r.server.listen_pauses() >= 1);
    ::close(a);  // a slot frees: c is accepted and served
    timeval slow{5, 0};
    ::setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &slow, sizeof(slow));
    CHECK(read_to_close(c).find("hello\n") != std::string::npos);
    for (const int f : {b, c}) ::close(f);
}

// i#1677: idle keep-alive connections do not fill the cap; at the cap
// the oldest idle one is closed for the new client.
TEST_CASE("loop server closes its oldest idle connection at the cap",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_connections = 1;
    Running r(cfg, routes);
    const int a = dial(r.port);
    send_all(a, get("/hello", false));  // keep-alive: a stays open
    std::string got;
    char buf[4096];
    while (got.find("hello\n") == std::string::npos) {
        const ssize_t n = ::recv(a, buf, sizeof(buf), 0);
        REQUIRE(n > 0);
        got.append(buf, static_cast<std::size_t>(n));
    }
    const int b = dial(r.port);
    send_all(b, get("/hello"));
    CHECK(read_to_close(b).find("hello\n") != std::string::npos);
    CHECK(read_to_close(a).empty());  // closed for b, with no response
    for (const int f : {a, b}) ::close(f);
}

// i#1677: the cap is reached while the only connection is busy; when its
// reply ends it turns idle, and the waiting client gets its slot at
// once, not after the idle timeout (a minute here).
TEST_CASE("loop server serves a waiting client when a busy one turns idle",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_connections = 1;
    cfg.idle_timeout_ms = 60000;
    const auto slow = [](const Request&, ServerResponse& res,
                         const RequestContext&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        res.set_content("hello\n", "text/plain");
    };
    Running r(cfg, slow);
    const int a = dial(r.port);
    send_all(a, get("/hello", false));  // keep-alive, busy for 300 ms
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int b = dial(r.port);  // at the cap: waits in the backlog
    send_all(b, get("/hello"));
    const auto t0 = Clock::now();
    char abuf[4096];
    std::string agot;
    while (agot.find("hello\n") == std::string::npos) {
        const ssize_t n = ::recv(a, abuf, sizeof(abuf), 0);
        REQUIRE(n > 0);
        agot.append(abuf, static_cast<std::size_t>(n));
    }
    INFO("a answered after " << std::chrono::duration_cast<
                                    std::chrono::milliseconds>(
                                    Clock::now() - t0)
                                    .count()
                             << " ms");
    CHECK(read_to_close(b).find("hello\n") != std::string::npos);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now() - t0)
                        .count();
    INFO("b waited " << ms << " ms");
    CHECK(ms < 3000);
    CHECK(r.server.listen_pauses() >= 1);
    for (const int f : {a, b}) ::close(f);
}

// i#1677: out of fds, accept() fails with EMFILE and the connection
// stays queued, so a level-triggered listen fd stays readable. The loop
// must stop watching it, not spin, and accept again after a close. The
// fd limit is lowered so that the third socket of two clients fits but
// the server's accept of the second one does not.
TEST_CASE("loop server does not spin when accept runs out of fds",
          "[http][loop_server]") {
    ServerConfig cfg;
    cfg.max_connections = 0;  // no cap: only the fd limit stops it
    Running r(cfg, routes);
    rlimit old{};
    REQUIRE(::getrlimit(RLIMIT_NOFILE, &old) == 0);
    // Both client sockets are made now (a connect by name may open more
    // fds), and connected by address after the limit drops.
    const int a = ::socket(AF_INET, SOCK_STREAM, 0);
    const int b = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(a >= 0);
    REQUIRE(b >= 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(static_cast<std::uint16_t>(r.port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval tv{5, 0};
    ::setsockopt(b, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    // Fill every free fd number below the highest open one, so the next
    // new fd is numbered highest + 1.
    int highest = 0;
    const int scan = static_cast<int>(
        std::min<rlim_t>(old.rlim_cur, static_cast<rlim_t>(65536)));
    for (int fd = 0; fd < scan; ++fd) {
        if (::fcntl(fd, F_GETFD) != -1) highest = fd;
    }
    std::vector<int> fill;
    for (;;) {
        const int d = ::dup(STDERR_FILENO);
        if (d < 0) break;
        if (d > highest) {
            ::close(d);
            break;
        }
        fill.push_back(d);
    }
    struct Restore {
        rlimit old;
        std::vector<int>& fill;
        ~Restore() {
            ::setrlimit(RLIMIT_NOFILE, &old);
            for (const int f : fill) ::close(f);
        }
    } restore{old, fill};
    rlimit low = old;
    // One fd left: the server side of a takes it; b's accept has none.
    low.rlim_cur = static_cast<rlim_t>(highest + 1 + 1);
    REQUIRE(::setrlimit(RLIMIT_NOFILE, &low) == 0);

    const auto* addr = reinterpret_cast<const sockaddr*>(&to);
    REQUIRE(::connect(a, addr, sizeof(to)) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE(::connect(b, addr, sizeof(to)) == 0);  // the backlog takes it
    send_all(b, get("/hello"));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto cpu_ms = [] {
        rusage u{};
        ::getrusage(RUSAGE_SELF, &u);
        return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000.0 +
               (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1000.0;
    };
    const double c0 = cpu_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double used = cpu_ms() - c0;
    INFO("CPU in 300 ms with an unaccepted client: " << used << " ms");
    CHECK(used < 60.0);
    CHECK(r.server.listen_pauses() >= 1);
    ::close(a);  // the server sees EOF and closes its side: an fd frees
    // Linux keeps b queued, so it is accepted now and served; macOS
    // resets a connection whose accept failed (and so never spins).
    errno = 0;
    const std::string got = read_to_close(b);
    const int err = errno;
    INFO("b got " << got.size() << " bytes, errno " << err);
    CHECK((got.find("hello\n") != std::string::npos || err == ECONNRESET));
    ::close(b);
    // Accepting again: a new client is served.
    ::setrlimit(RLIMIT_NOFILE, &old);
    const int c = dial(r.port);
    send_all(c, get("/hello"));
    CHECK(read_to_close(c).find("hello\n") != std::string::npos);
    ::close(c);
}

TEST_CASE("loop server stops with a stream producer blocked on its client",
          "[http][loop_server]") {
    std::atomic<bool> returned{false};
    ServerConfig cfg;
    Running r(cfg, [&](const Request&, ServerResponse& res,
                       const RequestContext&) {
        res.set_chunked_content_provider("text/plain", [&](Sink& sink) {
            const std::string big(64 * 1024, 'x');
            while (sink.write(big)) {
            }
            returned = true;
        });
    });
    const int fd = dial(r.port);  // never reads: the queue fills
    send_all(fd, get("/flood"));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto t0 = Clock::now();
    r.server.stop();
    CHECK(Clock::now() - t0 < std::chrono::seconds(3));
    CHECK(returned.load());
    ::close(fd);
}

// i#990: a reply names its connection (WakeList) and deadlines sit in a
// heap, so the I/O thread's work per chunk does not grow with the idle
// connections it holds. Before, each wake ran on_wake on every
// connection and each turn read every deadline: here about 200 visits a
// chunk instead of one or two.
TEST_CASE("loop server: a stream's chunks cost the same with idle clients",
          "[http][loop_server]") {
    constexpr int kChunks = 40;
    const auto slow = [](const Request& req, ServerResponse& res,
                         const RequestContext&) {
        if (req.path != "/slow") {
            res.set_content("hello\n", "text/plain");
            return;
        }
        res.set_chunked_content_provider("text/plain", [](Sink& sink) {
            for (int i = 0; i < kChunks; ++i) {
                sink.write("x");
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    };
    const auto visits_per_stream = [&](int idle) {
        ServerConfig cfg;
        cfg.idle_timeout_ms = 60000;
        cfg.max_connections = 0;  // 200 idle clients: past the default cap
        Running r(cfg, slow);
        std::vector<int> idle_fds;
        for (int i = 0; i < idle; ++i) {
            idle_fds.push_back(dial(r.port));
        }
        // Every idle client is accepted (it answers in order after them).
        int fd = dial(r.port);
        send_all(fd, get("/hello"));
        CHECK(read_to_close(fd).find("hello\n") != std::string::npos);
        ::close(fd);
        const std::uint64_t before = r.server.visits();
        fd = dial(r.port);
        send_all(fd, get("/slow"));
        const std::string got = read_to_close(fd);
        ::close(fd);
        const std::uint64_t used = r.server.visits() - before;
        CHECK(got.find("0\r\n\r\n") != std::string::npos);  // whole stream
        for (const int f : idle_fds) ::close(f);
        return used;
    };
    const std::uint64_t alone = visits_per_stream(0);
    const std::uint64_t crowded = visits_per_stream(200);
    INFO("alone=" << alone << " crowded=" << crowded);
    CHECK(alone <= 4 * kChunks);
    // The 200 idle clients add no work per chunk (their idle deadlines
    // are a minute away; the slack covers timing).
    CHECK(crowded <= alone + kChunks);
}

namespace {

/** @returns The server's end of the client socket c: the test process
 *  holds both, so it is the socket whose local address is c's peer and
 *  whose peer is c's local address (-1 if none). */
int server_end(int c) {
    sockaddr_storage cl{}, cp{};
    socklen_t n = sizeof(cl);
    ::getsockname(c, reinterpret_cast<sockaddr*>(&cl), &n);
    n = sizeof(cp);
    ::getpeername(c, reinterpret_cast<sockaddr*>(&cp), &n);
    for (int fd = 3; fd < 4096; ++fd) {
        if (fd == c) continue;
        sockaddr_storage l{}, p{};
        socklen_t ln = sizeof(l), pn = sizeof(p);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&l), &ln) != 0 ||
            ::getpeername(fd, reinterpret_cast<sockaddr*>(&p), &pn) != 0) {
            continue;
        }
        if (ln == n && pn == n && std::memcmp(&l, &cp, n) == 0 &&
            std::memcmp(&p, &cl, n) == 0) {
            return fd;
        }
    }
    return -1;
}

/** @returns fd's keepalive options: on, idle, interval, count. */
std::array<int, 4> keepalive_of(int fd) {
    std::array<int, 4> v{-1, -1, -1, -1};
    socklen_t n = sizeof(int);
    ::getsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &v[0], &n);
#if defined(TCP_KEEPIDLE)
    n = sizeof(int);
    ::getsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &v[1], &n);
#elif defined(TCP_KEEPALIVE)
    n = sizeof(int);
    ::getsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &v[1], &n);
#endif
    n = sizeof(int);
    ::getsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &v[2], &n);
    n = sizeof(int);
    ::getsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &v[3], &n);
    return v;
}

/** One keep-alive request on a new connection to port; @returns the
 *  client socket, still open, after the answer. */
int answered_client(int port) {
    const int c = dial(port);
    send_all(c, get("/hello", false));
    std::string got;
    char buf[512];
    while (got.find("hello\n") == std::string::npos) {
        const ssize_t k = ::recv(c, buf, sizeof(buf), 0);
        REQUIRE(k > 0);
        got.append(buf, static_cast<std::size_t>(k));
    }
    return c;
}

}  // namespace

/** @returns fd's TCP_USER_TIMEOUT in ms (i#1016); where the OS has no
 *  such option, the value the test expects, so the check is moot. */
int user_timeout_ms(int fd, int expect) {
#if defined(TCP_USER_TIMEOUT)
    (void)expect;
    unsigned int v = 1;
    socklen_t n = sizeof(v);
    ::getsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &v, &n);
    return static_cast<int>(v);
#else
    (void)fd;
    return expect;
#endif
}

// i#994: both HTTP servers turn TCP keepalive on for each client socket
// with the configured probes, so a client whose host died is found (a
// dead peer cannot be made on loopback: that end is checked by hand).
// i#1016: and bound unacknowledged data the same way (Linux), so a
// stream to a dead host is found as fast: 45 + 15 x 2 s.
TEST_CASE("the HTTP servers set TCP keepalive on client sockets",
          "[http][loop_server]") {
    constexpr int kBoundMs = (45 + 15 * 2) * 1000;
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.keepalive_idle_s = 45;
    cfg.keepalive_intvl_s = 15;
    cfg.keepalive_count = 2;
    {
        Running r(cfg, routes);
        const int c = answered_client(r.port);
        const int s = server_end(c);
        REQUIRE(s >= 0);
        CHECK(keepalive_of(s)[0] != 0);
        CHECK(keepalive_of(s)[1] == 45);
        CHECK(keepalive_of(s)[2] == 15);
        CHECK(keepalive_of(s)[3] == 2);
        CHECK(user_timeout_ms(s, kBoundMs) == kBoundMs);
        ::close(c);
    }
    {
        locus::http::Server server(cfg, routes);
        const int port = server.start();
        REQUIRE(port > 0);
        const int c = answered_client(port);
        const int s = server_end(c);
        REQUIRE(s >= 0);
        CHECK(keepalive_of(s)[0] != 0);
        CHECK(keepalive_of(s)[1] == 45);
        CHECK(keepalive_of(s)[2] == 15);
        CHECK(keepalive_of(s)[3] == 2);
        CHECK(user_timeout_ms(s, kBoundMs) == kBoundMs);
        ::close(c);
        server.stop();
    }
    // 0 turns it off.
    cfg.keepalive_idle_s = 0;
    Running r(cfg, routes);
    const int c = answered_client(r.port);
    const int s = server_end(c);
    REQUIRE(s >= 0);
    CHECK(keepalive_of(s)[0] == 0);
    CHECK(user_timeout_ms(s, 0) == 0);
    ::close(c);
}
