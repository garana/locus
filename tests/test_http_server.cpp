#include <csignal>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/http/server.hpp"
#include "locus/pipeline/net.hpp"

using locus::http::Request;
using locus::http::RequestContext;
using locus::http::Server;
using locus::http::ServerConfig;
using locus::http::ServerResponse;

namespace {

// Writing to a socket the server has closed raises SIGPIPE on Linux,
// which would kill the test runner; ignore it process-wide (once).
const int kIgnoreSigpipe = [] {
    std::signal(SIGPIPE, SIG_IGN);
    return 0;
}();

// Connects a blocking client to 127.0.0.1:port. Fails the test on error.
int client_connect(int port) {
    const int fd = locus::pipeline::connect_to("127.0.0.1", port, 2000);
    REQUIRE(fd >= 0);
    return fd;
}

void send_all(int fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n <= 0) {
            break;
        }
        off += static_cast<std::size_t>(n);
    }
}

/**
 * Reads from `fd` until the peer closes, or is quiet for `idle_ms` after
 * its first byte. Loopback responses arrive in a burst, so a short idle
 * gap marks the end of a complete response. The first byte can take
 * longer on a loaded host, so the wait for it is the longer of
 * `first_ms` and `idle_ms`. A test that expects no bytes still returns
 * at once when the server closes the connection.
 * @param fd the client socket.
 * @param idle_ms the quiet gap, after data, that ends the read.
 * @param first_ms the least wait for the first byte.
 * @returns the bytes read; empty when nothing came before the close or
 *   the first-byte wait.
 */
std::string drain(int fd, int idle_ms = 300, int first_ms = 5000) {
    locus::pipeline::set_recv_timeout(fd, std::max(idle_ms, first_ms));
    std::string out;
    char buf[8192];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
            if (out.empty()) {
                locus::pipeline::set_recv_timeout(fd, idle_ms);
            }
            out.append(buf, static_cast<std::size_t>(n));
            continue;
        }
        break;  // 0 == closed, <0 == recv timeout (quiet)
    }
    return out;
}

// Most tests do not care about the head stage, so they pass a 2-arg
// handler; the fixture wraps it into the real 3-arg Handler.
using SimpleHandler = std::function<void(const Request&, ServerResponse&)>;

// A server fixture: owns the Server and the port it bound.
struct Fixture {
    Server server;
    int port;
    explicit Fixture(SimpleHandler h, ServerConfig cfg = {})
        : server(with_defaults(cfg), wrap(std::move(h))), port(server.start()) {
        REQUIRE(port > 0);
    }
    // Full form for head-stage tests: a 3-arg Handler plus a HeadHandler.
    Fixture(locus::http::Handler h, locus::http::HeadHandler hh,
            ServerConfig cfg = {})
        : server(with_defaults(cfg), std::move(h), std::move(hh)),
          port(server.start()) {
        REQUIRE(port > 0);
    }
    static locus::http::Handler wrap(SimpleHandler h) {
        return [h = std::move(h)](const Request& req, ServerResponse& res,
                                  const locus::http::RequestContext&) {
            h(req, res);
        };
    }
    static ServerConfig with_defaults(ServerConfig cfg) {
        cfg.host = "127.0.0.1";
        cfg.port = 0;  // ephemeral
        return cfg;
    }
};

// An echo handler: 200, body "<METHOD> <path>".
void echo_handler(const Request& req, ServerResponse& res) {
    res.status = 200;
    res.set_content(req.method + " " + req.path, "text/plain");
}

}  // namespace

TEST_CASE("http server: a GET gets a 200 with the handler's body",
          "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "GET /hello HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("GET /hello") != std::string::npos);
    REQUIRE(r.find("Connection: keep-alive") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: two pipelined requests in one write are both "
          "answered without a second read (#11 persistent buffer)",
          "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    // Both requests in a SINGLE write; the client never writes again.
    send_all(c,
             "GET /a HTTP/1.1\r\nHost: h\r\n\r\n"
             "GET /b HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("GET /a") != std::string::npos);
    REQUIRE(r.find("GET /b") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: keep-alive serves sequential requests on one "
          "connection", "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "GET /one HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(drain(c).find("GET /one") != std::string::npos);
    send_all(c, "GET /two HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(drain(c).find("GET /two") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: Connection: close ends the connection after one",
          "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "GET /x HTTP/1.1\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("GET /x") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);
    // A 2nd request must get nothing: the server closed.
    send_all(c, "GET /y HTTP/1.1\r\n\r\n");
    REQUIRE(drain(c).empty());
    ::close(c);
}

TEST_CASE("http server: max_requests_per_conn closes after the cap",
          "[http_server]") {
    ServerConfig cfg;
    cfg.max_requests_per_conn = 1;
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    send_all(c, "GET /only HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("GET /only") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);  // last one
    ::close(c);
}

TEST_CASE("http server: a parse error answers the suggested status and "
          "closes", "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "GET / HTTP/2.0\r\nHost: h\r\n\r\n");  // bad version -> 505
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 505") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);
    // The API's flat JSON error envelope, as a route's errors (i#75).
    REQUIRE(r.find("Content-Type: application/json") != std::string::npos);
    const std::string want =
        "{\"error\":{\"message\":\"HTTP Version Not Supported\","
        "\"type\":\"server_error\"}}";
    REQUIRE(r.substr(r.size() - want.size()) == want);
    ::close(c);
}

TEST_CASE("http server: an oversized Content-Length is 413'd on the head "
          "(before the body is read)", "[http_server]") {
    ServerConfig cfg;
    cfg.limits.max_body_bytes = 8;
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    // Head only, promising 100 bytes we never send. A 413 must come back
    // anyway -- the cap fires on the head, so the server does not wait.
    send_all(c, "POST / HTTP/1.1\r\nContent-Length: 100\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 413") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);
    // A 4xx is the client's: invalid_request_error (i#75).
    REQUIRE(r.find("\"type\":\"invalid_request_error\"}}") !=
            std::string::npos);
    ::close(c);
}

TEST_CASE("http server: a HEAD omits the body but keeps the headers",
          "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "HEAD /h HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 200") != std::string::npos);
    REQUIRE(r.find("Content-Length: 7") != std::string::npos);  // "HEAD /h"
    REQUIRE(r.find("HEAD /h") == std::string::npos);  // body omitted
    ::close(c);
}

TEST_CASE("http server: a chunked stream decodes end to end",
          "[http_server]") {
    Fixture f([](const Request&, ServerResponse& res) {
        res.set_chunked_content_provider(
            "text/event-stream", [](locus::http::Sink& sink) {
                REQUIRE(sink.write("a"));
                REQUIRE(sink.write("bc"));
                sink.done();
            });
    });
    const int c = client_connect(f.port);
    send_all(c, "GET /s HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("Transfer-Encoding: chunked") != std::string::npos);
    REQUIRE(r.find("1\r\na\r\n") != std::string::npos);
    REQUIRE(r.find("2\r\nbc\r\n") != std::string::npos);
    REQUIRE(r.find("0\r\n\r\n") != std::string::npos);  // terminator
    ::close(c);
}

TEST_CASE("http server: a HEAD to a streaming handler sends headers but "
          "no chunks", "[http_server]") {
    std::atomic<bool> provider_ran{false};
    Fixture f([&](const Request&, ServerResponse& res) {
        res.set_chunked_content_provider(
            "text/event-stream", [&](locus::http::Sink& sink) {
                provider_ran.store(true);
                sink.write("should-not-be-sent");
            });
    });
    const int c = client_connect(f.port);
    send_all(c, "HEAD /s HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("Transfer-Encoding: chunked") != std::string::npos);
    REQUIRE(r.find("should-not-be-sent") == std::string::npos);  // no body
    REQUIRE_FALSE(provider_ran.load());  // provider skipped entirely
    ::close(c);
}

TEST_CASE("http server: an empty chunk write is a no-op (not a premature "
          "end-of-stream)", "[http_server]") {
    // encode_chunk("") is byte-identical to the terminator, so an empty
    // write must do nothing; the body after it must still arrive.
    Fixture f([](const Request&, ServerResponse& res) {
        res.set_chunked_content_provider(
            "text/plain", [](locus::http::Sink& sink) {
                REQUIRE(sink.write(""));   // no-op, must not terminate
                REQUIRE(sink.write("end"));
                sink.done();
            });
    });
    const int c = client_connect(f.port);
    send_all(c, "GET /s HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("3\r\nend\r\n") != std::string::npos);  // body survived
    // Exactly one terminator, and it is after the data, not before it.
    const std::size_t term = r.find("0\r\n\r\n");
    const std::size_t data = r.find("3\r\nend\r\n");
    REQUIRE(term != std::string::npos);
    REQUIRE(data < term);
    ::close(c);
}

TEST_CASE("http server: Expect: 100-continue gets an interim 100 before "
          "the body", "[http_server]") {
    Fixture f([](const Request& req, ServerResponse& res) {
        res.status = 200;
        res.set_content(req.body, "text/plain");
    });
    const int c = client_connect(f.port);
    // Send the head only; the server must answer 100 before we send body.
    send_all(c,
             "POST /p HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n"
             "Expect: 100-continue\r\n\r\n");
    const std::string interim = drain(c, 300);
    REQUIRE(interim.find("HTTP/1.1 100 Continue") != std::string::npos);
    // Now send the body; the final 200 echoes it.
    send_all(c, "hello");
    const std::string fin = drain(c);
    REQUIRE(fin.find("HTTP/1.1 200") != std::string::npos);
    REQUIRE(fin.find("hello") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: an idle keep-alive connection is closed on the "
          "idle timeout", "[http_server]") {
    ServerConfig cfg;
    cfg.idle_timeout_ms = 200;
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    // Send nothing. The server must drop the idle connection; drain
    // returns on the close (empty since the server sent nothing).
    const auto t0 = std::chrono::steady_clock::now();
    const std::string r = drain(c, 1500);
    const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    REQUIRE(r.empty());
    REQUIRE(dt < 1200);  // closed near the 200 ms idle bound, not hung
    ::close(c);
}

TEST_CASE("http server: a partial head trips the head deadline with 408",
          "[http_server]") {
    ServerConfig cfg;
    cfg.head_deadline_ms = 200;
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    send_all(c, "GET / HTTP/1.1\r\n");  // head never completes
    const std::string r = drain(c, 1500);
    REQUIRE(r.find("HTTP/1.1 408") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: a slow-but-steady body upload is NOT cut (rate-"
          "based; not a flat floor)", "[http_server]") {
    // The upload spans longer than head_deadline_ms (the base grace) but
    // sustains well above the minimum rate, so the token bucket keeps the
    // deadline ahead and the request completes. A flat deadline would
    // 408 this -- the regression the rate-based bound fixes.
    ServerConfig cfg;
    cfg.head_deadline_ms = 200;            // base grace
    cfg.min_ingest_bytes_per_sec = 4096;   // 4 KB/s floor
    Fixture f(
        [](const Request& req, ServerResponse& res) {
            res.status = 200;
            res.set_content(std::to_string(req.body.size()), "text/plain");
        },
        cfg);
    const int c = client_connect(f.port);
    send_all(c,
             "POST /up HTTP/1.1\r\nHost: h\r\nContent-Length: 8192\r\n\r\n");
    // 8 KB in 1 KB steps, 80 ms apart: ~640 ms total (> the 200 ms grace)
    // at ~12.5 KB/s (3x the floor).
    const std::string kb(1024, 'y');
    for (int i = 0; i < 8; ++i) {
        send_all(c, kb);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 200") != std::string::npos);
    REQUIRE(r.find("8192") != std::string::npos);  // whole body received
    ::close(c);
}

TEST_CASE("http server: a stalled body upload trips the body deadline",
          "[http_server]") {
    ServerConfig cfg;
    cfg.head_deadline_ms = 200;  // body grace
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    // Head promises a body, then the client sends nothing: no rate credit
    // is earned, so the body deadline (grace) trips with a 408.
    send_all(c, "POST /up HTTP/1.1\r\nHost: h\r\nContent-Length: 10\r\n\r\n");
    const std::string r = drain(c, 1500);
    REQUIRE(r.find("HTTP/1.1 408") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: a write blocked past the deadline drops the "
          "stream (#5)", "[http_server]") {
    std::atomic<bool> write_failed{false};
    std::atomic<int> written{0};
    ServerConfig cfg;
    cfg.write_deadline_ms = 200;
    Fixture f(
        [&](const Request&, ServerResponse& res) {
            res.set_chunked_content_provider(
                "application/octet-stream", [&](locus::http::Sink& sink) {
                    const std::string chunk(4096, 'x');
                    for (int i = 0; i < 4096; ++i) {
                        if (!sink.write(chunk)) {
                            write_failed.store(true);
                            return;  // deadline tripped: stop producing
                        }
                        written.fetch_add(1);
                    }
                });
        },
        cfg);
    const int c = client_connect(f.port);
    send_all(c, "GET /big HTTP/1.1\r\nHost: h\r\n\r\n");
    // The client never reads. The socket buffer fills, send() blocks, and
    // after the write deadline the stream is dropped.
    std::this_thread::sleep_for(std::chrono::milliseconds(900));
    REQUIRE(write_failed.load());
    REQUIRE(written.load() < 4096);  // stopped early, did not send it all
    ::close(c);
}

TEST_CASE("http server: stop() returns promptly and closes live "
          "connections", "[http_server]") {
    Fixture f(echo_handler);
    const int c = client_connect(f.port);
    send_all(c, "GET /one HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(drain(c).find("GET /one") != std::string::npos);
    const auto t0 = std::chrono::steady_clock::now();
    f.server.stop();  // idle keep-alive connection must unblock promptly
    const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    REQUIRE(dt < 1000);  // not waiting out the 5 s idle timeout
    REQUIRE(drain(c).empty());  // connection closed by shutdown
    ::close(c);
}

// ---- head-stage hook (inc 3b) ----

TEST_CASE("http server: a head handler reject sends its full response and "
          "closes", "[http_server]") {
    Fixture f(
        [](const Request&, ServerResponse& res, const RequestContext&) {
            res.set_content("HANDLER-RAN", "text/plain");  // must NOT run
        },
        [](const Request&, ServerResponse& res, RequestContext&) {
            res.status = 401;
            res.set_content(
                "{\"error\":{\"type\":\"authentication_error\"}}",
                "application/json");
            return true;  // reject
        });
    const int c = client_connect(f.port);
    send_all(c, "GET /x HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 401") != std::string::npos);
    REQUIRE(r.find("authentication_error") != std::string::npos);  // body kept
    REQUIRE(r.find("Connection: close") != std::string::npos);
    REQUIRE(r.find("HANDLER-RAN") == std::string::npos);  // handler skipped
    ::close(c);
}

TEST_CASE("http server: a head handler that proceeds has its res DISCARDED",
          "[http_server]") {
    // The proceed path must not let the head stage half-fill the response.
    Fixture f(
        [](const Request&, ServerResponse& res, const RequestContext&) {
            res.set_content("REAL", "text/plain");
        },
        [](const Request&, ServerResponse& res, RequestContext&) {
            res.set_header("X-Leak", "1");
            res.set_content("LEAK", "text/plain");
            return false;  // proceed -> res discarded
        });
    const int c = client_connect(f.port);
    send_all(c, "GET /x HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("REAL") != std::string::npos);
    REQUIRE(r.find("LEAK") == std::string::npos);
    REQUIRE(r.find("X-Leak") == std::string::npos);
    ::close(c);
}

TEST_CASE("http server: the head stage threads identity to the handler",
          "[http_server]") {
    Fixture f(
        [](const Request&, ServerResponse& res, const RequestContext& ctx) {
            res.set_content("id=" + ctx.identity, "text/plain");
        },
        [](const Request&, ServerResponse&, RequestContext& ctx) {
            ctx.identity = "alice";  // set at the head stage
            return false;            // proceed
        });
    const int c = client_connect(f.port);
    send_all(c, "GET /x HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(drain(c).find("id=alice") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: a head reject on a POST never reads the body",
          "[http_server]") {
    // Head promises a 1000-byte body we never send; the reject must come
    // back anyway (decided on the head), so a 401 does not cost an upload.
    Fixture f(
        [](const Request&, ServerResponse& res, const RequestContext&) {
            res.set_content("unreached", "text/plain");
        },
        [](const Request&, ServerResponse& res, RequestContext&) {
            res.status = 401;
            res.set_content("no", "text/plain");
            return true;
        });
    const int c = client_connect(f.port);
    send_all(c, "POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 1000\r\n\r\n");
    const std::string r = drain(c);
    REQUIRE(r.find("HTTP/1.1 401") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);
    ::close(c);
}

TEST_CASE("http server: wait() blocks until stop()", "[http_server]") {
    Fixture f(echo_handler);
    std::atomic<bool> returned{false};
    std::jthread waiter([&] {
        f.server.wait();
        returned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE_FALSE(returned.load());  // still blocked while serving
    f.server.stop();
    waiter.join();
    REQUIRE(returned.load());  // wait() returned once stopped
}

// i#81: peer_half_closed is the liveness probe behind
// RequestContext::client_alive. It must report a closed peer WITHOUT
// consuming any pending request bytes, so a long-running handler can
// abandon work for a client that has gone while never corrupting a
// pipelined next request.
TEST_CASE("peer_half_closed detects a closed peer without consuming",
          "[http]") {
    int sv[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

    // Both ends open, nothing pending: not readable -> connected.
    REQUIRE_FALSE(locus::http::peer_half_closed(sv[0]));

    // Pending inbound data (e.g. a pipelined request) is NOT a close,
    // and the peek must leave the byte in the socket buffer.
    REQUIRE(::send(sv[1], "x", 1, 0) == 1);
    REQUIRE_FALSE(locus::http::peer_half_closed(sv[0]));
    char b = 0;
    REQUIRE(::recv(sv[0], &b, 1, 0) == 1);  // still there to read
    REQUIRE(b == 'x');

    // Peer closes its end: orderly EOF -> reported closed.
    ::close(sv[1]);
    REQUIRE(locus::http::peer_half_closed(sv[0]));

    ::close(sv[0]);
}

// i#85: a fast-path route (e.g. /metrics, /health) must be served even
// when every worker is busy in a long request. With a single worker,
// one blocking request saturates the pool; pre-fix the fast GET waited
// in the kernel backlog until the slow one finished (the worker was the
// only acceptor). Post-fix the dedicated acceptor serves it inline.
TEST_CASE("http server: fast-path route answers while the pool is busy",
          "[http_server]") {
    std::atomic<bool> slow_started{false};
    std::atomic<bool> release{false};
    auto handler = [&](const Request& req, ServerResponse& res) {
        if (req.path == "/fast") {
            res.status = 200;
            res.set_content("fast", "text/plain");
            return;
        }
        // /slow occupies the lone worker until released, standing in for
        // a long generation that holds the pool.
        slow_started.store(true);
        while (!release.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        res.status = 200;
        res.set_content("slow", "text/plain");
    };
    ServerConfig cfg;
    cfg.worker_threads = 1;  // one worker: a single /slow saturates it
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    Fixture f(handler, cfg);

    // Occupy the worker with /slow on its own connection.
    std::jthread slow([&] {
        const int c = client_connect(f.port);
        send_all(c, "GET /slow HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
        drain(c, 3000);  // blocks in the handler until released
        ::close(c);
    });
    // Always release the slow handler and join, even if an assertion
    // below throws and aborts the case (otherwise the un-joined thread
    // would terminate the runner).
    struct Releaser {
        std::atomic<bool>& release;
        std::jthread& t;
        ~Releaser() {
            release.store(true);
            if (t.joinable()) {
                t.join();
            }
        }
    } releaser{release, slow};

    for (int i = 0; i < 2000 && !slow_started.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(slow_started.load());  // the pool is now fully busy

    // The fast-path GET must come back promptly, not after /slow ends.
    const int c = client_connect(f.port);
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 1000);
    ::close(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("fast") != std::string::npos);
}

// i#1676: the server searches each read for the head end from 3 bytes
// before the previous read's end. A head whose CRLFCRLF is split across
// two reads at each inner position still runs the head stage once, and
// the request (two of them, on one keep-alive connection) is served.
TEST_CASE("http server: a head end split across reads is found",
          "[http_server]") {
    std::atomic<int> heads{0};
    auto head = [&](const Request&, ServerResponse&,
                    locus::http::RequestContext&) {
        heads.fetch_add(1);
        return false;
    };
    auto handler = [](const Request& req, ServerResponse& res,
                      const locus::http::RequestContext&) {
        res.status = 200;
        res.set_content(req.body, "text/plain");
    };
    Fixture f(handler, head);
    const std::string req =
        "POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 2\r\n\r\nok";
    const std::size_t end = req.find("\r\n\r\n");
    const int c = client_connect(f.port);
    int sent = 0;
    for (std::size_t cut = end + 1; cut <= end + 3; ++cut) {
        CAPTURE(cut - end);
        send_all(c, req.substr(0, cut));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        send_all(c, req.substr(cut));
        ++sent;
        const std::string r = drain(c, 500);
        CHECK(r.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(r.find("\r\n\r\nok") != std::string::npos);
        CHECK(heads.load() == sent);
    }
    ::close(c);
}

// i#1679: a fast-path request whose head stage would block (an auth
// credential not in the cache: a helper round trip) goes to the pool
// when serve_inline says so, so the acceptor still serves the next
// fast-path request at once. The head handler sleeps 500 ms for the key
// "new", as a slow auth helper would. Without serve_inline the acceptor
// runs that sleep inline and the second request waits for it.
TEST_CASE("http server: serve_inline sends a blocking fast-path request "
          "to the pool", "[http_server]") {
    const bool gate = GENERATE(true, false);
    CAPTURE(gate);
    auto head = [](const Request& req, ServerResponse&,
                   locus::http::RequestContext&) {
        if (req.get_header_value("x-api-key") == "new") {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        return false;  // proceed
    };
    auto handler = [](const Request& req, ServerResponse& res,
                      const locus::http::RequestContext&) {
        res.status = 200;
        res.set_content(req.path, "text/plain");
    };
    ServerConfig cfg;
    cfg.worker_threads = 2;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && (t == "/metrics" || t == "/health");
    };
    if (gate) {
        cfg.serve_inline = [](const Request& req) {
            return req.get_header_value("x-api-key") != "new";
        };
    }
    Fixture f(handler, head, cfg);

    const int slow = client_connect(f.port);
    send_all(slow, "GET /metrics HTTP/1.1\r\nHost: h\r\nx-api-key: new\r\n"
                   "Connection: close\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t0 = std::chrono::steady_clock::now();
    const int c = client_connect(f.port);
    send_all(c, "GET /health HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 1500);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    ::close(c);
    const std::string rs = drain(slow, 1500);
    ::close(slow);
    INFO("/health answered in " << ms << " ms");
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(rs.find("HTTP/1.1 200 OK") != std::string::npos);
    // A fast-path reply closes the connection, so drain() ends on it.
    if (gate) {
        CHECK(ms < 150);
    } else {
        CHECK(ms >= 350);  // it waited for the inline 500 ms sleep
    }
}

// i#1679: a fast-path request that serve_inline keeps (a cached
// credential) is still served on the acceptor while every worker is
// busy, which is what the fast path is for.
TEST_CASE("http server: serve_inline keeps a cheap fast-path request on "
          "the acceptor", "[http_server]") {
    std::atomic<bool> slow_started{false};
    std::atomic<bool> release{false};
    auto handler = [&](const Request& req, ServerResponse& res) {
        if (req.path != "/slow") {
            res.status = 200;
            res.set_content("fast", "text/plain");
            return;
        }
        slow_started.store(true);
        while (!release.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        res.status = 200;
    };
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/metrics";
    };
    cfg.serve_inline = [](const Request& req) {
        return req.get_header_value("x-api-key") == "known";
    };
    Fixture f(handler, cfg);
    std::jthread slow([&] {
        const int c = client_connect(f.port);
        send_all(c, "GET /slow HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
        drain(c, 3000);
        ::close(c);
    });
    struct Releaser {
        std::atomic<bool>& release;
        std::jthread& t;
        ~Releaser() {
            release.store(true);
            if (t.joinable()) {
                t.join();
            }
        }
    } releaser{release, slow};
    for (int i = 0; i < 2000 && !slow_started.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(slow_started.load());

    const int c = client_connect(f.port);
    send_all(c, "GET /metrics HTTP/1.1\r\nHost: h\r\nx-api-key: known\r\n"
                "Connection: close\r\n\r\n");
    const std::string r = drain(c, 1000);
    ::close(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("fast") != std::string::npos);
}

// i#85 blocker: a fast-path connection must be served ONE request and
// closed, even on a keep-alive request. serve_connection is a keep-alive
// loop, so if the acceptor adopted the connection for more than one
// request, a later non-fast (inference) request on that same connection
// would run inline on the acceptor and stall ALL accept. Assert the
// acceptor response forces Connection: close and the socket is closed
// after one, so it can never be adopted for a second request.
TEST_CASE("http server: a fast-path connection serves one request and "
          "closes (no keep-alive escape)", "[http_server]") {
    ServerConfig cfg;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    Fixture f(echo_handler, cfg);
    const int c = client_connect(f.port);
    // Keep-alive request (NO Connection: close): the acceptor must still
    // answer once and close.
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\n\r\n");
    const std::string r1 = drain(c);
    REQUIRE(r1.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r1.find("Connection: close") != std::string::npos);
    // A second request on the SAME socket gets nothing: it was closed,
    // so the acceptor can never be carried into a later request.
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(drain(c).empty());
    ::close(c);
}

// i#88: classification must not serialize the acceptor. Before this, the
// sole acceptor classified each connection with a BLOCKING peek bounded
// by 100 ms, so N clients that connect and send nothing cost N x 100 ms
// serially and delayed even fast-path accepts. Classification is now
// event-driven: a connection is peeked only once it has data, so a
// silent client occupies a slot and costs no wall time.
//
// Asserted as a SLOPE as well as a bound: the fast-path latency must not
// grow with the number of silent connections. That is the invariant, and
// it does not depend on how many the test happens to open.
TEST_CASE("http server: silent connections do not stall the acceptor",
          "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    Fixture f(echo_handler, cfg);

    // Times one fast-path GET on a fresh connection, with `n_silent`
    // connections already open that have sent nothing at all.
    auto fast_ms_with_silent = [&](int n_silent) {
        std::vector<int> silent;
        for (int i = 0; i < n_silent; ++i) {
            silent.push_back(client_connect(f.port));
        }
        // Let the acceptor see them all before we time anything.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto t0 = std::chrono::steady_clock::now();
        const int c = client_connect(f.port);
        send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
        const std::string r = drain(c, 3000);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        ::close(c);
        for (const int s : silent) {
            ::close(s);
        }
        REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
        return ms;
    };

    const double few = fast_ms_with_silent(2);
    const double many = fast_ms_with_silent(10);

    // Pre-fix this was ~100 ms per silent connection, serially: ~200 ms
    // for 2 and ~1000 ms for 10. Post-fix both are ~1 ms. The bound is
    // generous (3x one classification window) so a loaded machine does
    // not flake it, while still being far below the ~1000 ms the old
    // blocking peek took for 10.
    REQUIRE(many < 300.0);
    // The slope is the real invariant: eight more silent connections
    // must not add anything like eight classification windows.
    REQUIRE(many - few < 100.0);
}

// i#88, the other half: event-driven classification must still classify
// a GENUINE fast-path request whose line arrives a round trip AFTER
// connect. This is why the fix is event-driven rather than a shorter
// peek window -- a non-blocking peek at accept time would see an empty
// socket, call it non-fast, and hand the scrape to the pool, which is
// the starvation the fast path exists to remove. Guard it so nobody
// "fixes" a future stall by shrinking the window to zero.
TEST_CASE("http server: fast path still matches when the request line "
          "arrives after connect", "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    std::atomic<bool> release{false};
    auto handler = [&](const Request& req, ServerResponse& res) {
        if (req.path == "/fast") {
            res.status = 200;
            res.set_content("fast", "text/plain");
            return;
        }
        while (!release.load()) {  // occupies the lone worker
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        res.status = 200;
        res.set_content("slow", "text/plain");
    };
    Fixture f(handler, cfg);

    // Saturate the single worker, so a misclassified /fast (handed to
    // the pool) would NOT come back and the test fails loudly.
    std::jthread slow([&] {
        const int c = client_connect(f.port);
        send_all(c, "GET /slow HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
        drain(c, 3000);
        ::close(c);
    });
    struct Releaser {
        std::atomic<bool>& release;
        std::jthread& t;
        ~Releaser() {
            release.store(true);
            if (t.joinable()) {
                t.join();
            }
        }
    } releaser{release, slow};
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // Connect, stay silent past a round trip, THEN send the request line.
    const int c = client_connect(f.port);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 2000);
    ::close(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("fast") != std::string::npos);
}

// i#625 F4: a fast-path request line followed by nothing used to be
// served on the acceptor, which then waited the whole head deadline for
// the rest of the head and accepted no one meanwhile.
TEST_CASE("http server: a fast-path head cut short does not stall the "
          "acceptor", "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 2;
    cfg.head_deadline_ms = 3000;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    Fixture f(echo_handler, cfg);
    std::vector<int> stalled;
    for (int i = 0; i < 2; ++i) {
        stalled.push_back(client_connect(f.port));
        send_all(stalled.back(), "GET /fast HTTP/1.1\r\n");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t0 = std::chrono::steady_clock::now();
    const int c = client_connect(f.port);
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 5000);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    ::close(c);
    for (const int s : stalled) {
        ::close(s);
    }
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    // Pre-fix: about 3000 ms (the head deadline) per stalled connection.
    // Now: at most the 100 ms classify window, plus margin.
    REQUIRE(ms < 1000.0);
}

// i#625 F21: with a per-address cap, one client address cannot hold
// every worker; a connection past the cap is closed at accept, and a
// closed one gives its slot back.
TEST_CASE("http server: a per-address cap closes connections past it",
          "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 4;
    cfg.max_conns_per_ip = 2;
    cfg.head_deadline_ms = 5000;
    Fixture f(echo_handler, cfg);
    const int a = client_connect(f.port);
    const int b = client_connect(f.port);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // The third, from the same address, is closed without a reply.
    const int c = client_connect(f.port);
    send_all(c, "GET /x HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    CHECK(drain(c, 2000).empty());
    ::close(c);
    // One of the two leaves: its slot comes back.
    ::close(a);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const int d = client_connect(f.port);
    send_all(d, "GET /y HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(d, 2000);
    ::close(d);
    ::close(b);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("GET /y") != std::string::npos);
}

// i#837: an inline fast-path response used only the per-wait write
// deadline, so a client that never reads a large one held the acceptor
// for that whole deadline (and longer, a few bytes at a time).
TEST_CASE("http server: a slow reader of a fast-path reply does not hold "
          "the acceptor", "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 2;
    cfg.write_deadline_ms = 5000;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && (t == "/big" || t == "/fast");
    };
    const std::string big(8 << 20, 'x');  // past any socket buffer
    Fixture f(
        [&](const Request& req, ServerResponse& res) {
            res.status = 200;
            res.set_content(req.path == "/big" ? big : "fast", "text/plain");
        },
        cfg);
    const int slow = client_connect(f.port);
    send_all(slow, "GET /big HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto t0 = std::chrono::steady_clock::now();
    const int c = client_connect(f.port);
    send_all(c, "GET /fast HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 8000);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    ::close(c);
    ::close(slow);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    // Before: about the 5 s write deadline. Now: the 1 s inline total.
    REQUIRE(ms < 3000.0);
}

// i#1065: the inline total started before the handler ran, so a
// fast-path reply that took over 1 s to build (a /metrics render on a
// host paging under load) was dropped before its first byte, and the
// client saw the connection close with no answer.
TEST_CASE("http server: a slow fast-path handler still gets its reply out",
          "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/slow-render";
    };
    Fixture f(
        [](const Request&, ServerResponse& res) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1200));
            res.status = 200;
            res.set_content("rendered", "text/plain");
        },
        cfg);
    const int c = client_connect(f.port);
    send_all(c, "GET /slow-render HTTP/1.1\r\nHost: h\r\n"
                "Connection: close\r\n\r\n");
    const std::string r = drain(c, 5000);
    ::close(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("rendered") != std::string::npos);
}

// The other half of F4: a fast-path head that arrives in two parts still
// takes the fast path (it waits as partial, then is served inline).
TEST_CASE("http server: a fast-path head in two parts is still fast",
          "[http_server]") {
    ServerConfig cfg;
    cfg.worker_threads = 1;
    cfg.fast_path = [](std::string_view m, std::string_view t) {
        return m == "GET" && t == "/fast";
    };
    std::atomic<bool> release{false};
    auto handler = [&](const Request& req, ServerResponse& res) {
        if (req.path == "/fast") {
            res.status = 200;
            res.set_content("fast", "text/plain");
            return;
        }
        while (!release.load()) {  // occupies the lone worker
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        res.status = 200;
        res.set_content("slow", "text/plain");
    };
    Fixture f(handler, cfg);
    std::jthread slow([&] {
        const int c = client_connect(f.port);
        send_all(c, "GET /slow HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
        drain(c, 3000);
        ::close(c);
    });
    struct Releaser {
        std::atomic<bool>& release;
        std::jthread& t;
        ~Releaser() {
            release.store(true);
            if (t.joinable()) {
                t.join();
            }
        }
    } releaser{release, slow};
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    const int c = client_connect(f.port);
    send_all(c, "GET /fast HTTP/1.1\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    send_all(c, "Host: h\r\nConnection: close\r\n\r\n");
    const std::string r = drain(c, 2000);
    ::close(c);
    REQUIRE(r.find("HTTP/1.1 200 OK") != std::string::npos);
    REQUIRE(r.find("fast") != std::string::npos);
}

namespace {

/** One request on a fresh connection; @returns the raw response. */
std::string one_request(int port, std::string_view req) {
    const int c = client_connect(port);
    send_all(c, req);
    std::string r = drain(c);
    ::close(c);
    return r;
}

}  // namespace

// i#243: an exception that escapes the handler, the streaming provider
// or the head stage used to end the worker thread with std::terminate,
// taking the whole process down. Each case checks the failed request's
// response, then that a NEW connection is still served.
TEST_CASE("http server: a throwing handler answers 500 and the server lives",
          "[http_server]") {
    Fixture f([](const Request& req, ServerResponse& res) {
        if (req.path == "/boom") throw std::runtime_error("handler bug");
        echo_handler(req, res);
    });
    const std::string r =
        one_request(f.port, "GET /boom HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(r.find("HTTP/1.1 500") != std::string::npos);
    REQUIRE(r.find("Connection: close") != std::string::npos);
    REQUIRE(one_request(f.port, "GET /ok HTTP/1.1\r\nHost: h\r\n\r\n")
                .find("GET /ok") != std::string::npos);
}

TEST_CASE("http server: a provider that throws mid-stream ends that stream "
          "only", "[http_server]") {
    ServerConfig cfg;
    cfg.metrics = std::make_shared<locus::http::HttpMetrics>(
        std::vector<std::string>{"/s"});
    const auto m = cfg.metrics;
    Fixture f(
        [](const Request& req, ServerResponse& res) {
            if (req.path != "/s") {
                echo_handler(req, res);
                return;
            }
            res.set_chunked_content_provider(
                "text/event-stream", [](locus::http::Sink& sink) {
                    sink.write("a");
                    throw std::runtime_error("provider bug");
                });
        },
        cfg);
    const std::string r =
        one_request(f.port, "GET /s HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(r.find("1\r\na\r\n") != std::string::npos);    // sent so far
    REQUIRE(r.find("0\r\n\r\n") == std::string::npos);     // no terminator
    // i#980: counted (and logged), since the 200 alone hides it.
    CHECK(m->at(m->route("/s")).stream_failures.load() == 1);
    CHECK(m->at(m->other()).stream_failures.load() == 0);
    REQUIRE(one_request(f.port, "GET /ok HTTP/1.1\r\nHost: h\r\n\r\n")
                .find("GET /ok") != std::string::npos);
}

TEST_CASE("http server: a throwing head stage answers 500 and the server "
          "lives", "[http_server]") {
    Fixture f(
        [](const Request& req, ServerResponse& res, const RequestContext&) {
            echo_handler(req, res);
        },
        [](const Request& head, ServerResponse&, RequestContext&) -> bool {
            if (head.path == "/boom") throw std::runtime_error("auth bug");
            return false;  // proceed
        });
    const std::string r =
        one_request(f.port, "GET /boom HTTP/1.1\r\nHost: h\r\n\r\n");
    REQUIRE(r.find("HTTP/1.1 500") != std::string::npos);
    REQUIRE(one_request(f.port, "GET /ok HTTP/1.1\r\nHost: h\r\n\r\n")
                .find("GET /ok") != std::string::npos);
}

// i#285: every answered request is counted by route and status, with
// its body sizes and time: a buffered response, a stream (payload bytes,
// no chunk framing), a handler's own error status, a head-stage reject,
// a prefix route, an unknown path and a parse error (both "other").
TEST_CASE("http server: metrics count each request by route and status",
          "[http_server][metrics]") {
    ServerConfig cfg;
    cfg.metrics = std::make_shared<locus::http::HttpMetrics>(
        std::vector<std::string>{"/ok", "/stream", "/denied", "/missing",
                                 "/v/", "/bad"});
    const auto m = cfg.metrics;
    Fixture f(
        [](const Request& req, ServerResponse& res, const RequestContext&) {
            if (req.path == "/stream") {
                res.set_chunked_content_provider(
                    "text/event-stream", [](locus::http::Sink& sink) {
                        sink.write("ab");
                        sink.write("cde");
                        sink.done();
                    });
                return;
            }
            if (req.path == "/missing") {
                res.status = 404;
                res.set_content("nf", "text/plain");
                return;
            }
            res.set_content("hello", "text/plain");
            // The writer owns framing: the server answers a 500 instead.
            if (req.path == "/bad") res.set_header("Content-Length", "5");
        },
        [](const Request& head, ServerResponse& res, RequestContext&) {
            if (head.path != "/denied") return false;
            res.status = 401;
            res.set_content("no", "text/plain");
            return true;
        },
        cfg);
    one_request(f.port, "POST /ok HTTP/1.1\r\nContent-Length: 4\r\n\r\nabcd");
    one_request(f.port, "GET /ok HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET /stream HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET /missing HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET /denied HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET /v/abc HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET /nowhere HTTP/1.1\r\nHost: h\r\n\r\n");
    one_request(f.port, "GET / HTTP/2.0\r\nHost: h\r\n\r\n");  // 505
    REQUIRE(one_request(f.port, "GET /bad HTTP/1.1\r\nHost: h\r\n\r\n")
                .find("HTTP/1.1 500") != std::string::npos);

    const auto code = [&](std::size_t route, int status) {
        return m->at(route).codes[static_cast<std::size_t>(
                                      status - locus::http::HttpMetrics::
                                                   kMinCode)]
            .load();
    };
    const std::size_t ok = m->route("/ok"), st = m->route("/stream"),
                      miss = m->route("/missing"), den = m->route("/denied"),
                      pre = m->route("/v/abc"), other = m->other();
    REQUIRE(pre == 4);
    REQUIRE(m->route("/v/") == other);  // a prefix needs a longer path
    REQUIRE(code(ok, 200) == 2);
    REQUIRE(code(st, 200) == 1);
    REQUIRE(code(miss, 404) == 1);
    REQUIRE(code(den, 401) == 1);
    REQUIRE(code(pre, 200) == 1);
    REQUIRE(code(other, 200) == 1);  // /nowhere: the handler answered
    REQUIRE(code(other, 505) == 1);  // the parse error
    const auto ok_req = m->at(ok).request_bytes.snapshot();
    REQUIRE(ok_req.count == 2);
    REQUIRE(ok_req.sum == 4.0);
    REQUIRE(m->at(ok).response_bytes.snapshot().sum == 10.0);  // 2 x hello
    REQUIRE(m->at(st).response_bytes.snapshot().sum == 5.0);   // ab + cde
    REQUIRE(m->at(miss).response_bytes.snapshot().sum == 2.0);
    REQUIRE(m->at(den).response_bytes.snapshot().sum == 2.0);
    REQUIRE(m->at(den).request_bytes.snapshot().sum == 0.0);
    REQUIRE(m->at(ok).seconds.snapshot().count == 2);
    REQUIRE(m->at(other).seconds.snapshot().count == 2);
    // What was sent, not what the handler set: a 500 and its JSON body.
    const std::size_t bad = m->route("/bad");
    REQUIRE(code(bad, 500) == 1);
    REQUIRE(code(bad, 200) == 0);
    REQUIRE(m->at(bad).response_bytes.snapshot().sum ==
            static_cast<double>(
                locus::http::status_error_body(500).size()));
    REQUIRE(m->in_flight.load() == 0);
}
