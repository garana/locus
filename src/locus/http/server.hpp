#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "locus/http/http.hpp"
#include "locus/http/metrics.hpp"
#include "locus/sys/net.hpp"

namespace locus::http {

/**
 * First-party HTTP/1.1 connection server (issue 23). It owns sockets;
 * the parser (http.hpp) owns bytes. Model (A): one thread per
 * connection, so a handler may block (the engine does) without
 * starving others. No routes live here: OpenAiServer installs them.
 *
 * Bounds, all explicit and chosen for this server:
 * a fixed worker pool whose size IS the concurrency cap (excess
 * connections wait unread in the kernel's accept backlog, so they hold
 * no userspace buffer), a per-connection request cap,
 * a head-receipt deadline, an idle-keep-alive timeout, and a per-write
 * deadline. There is deliberately NO whole-connection timeout: a long
 * streaming response is legitimate as long as each write makes progress
 * (see ServerConfig).
 *
 * Worst-case buffered request memory is worker_threads x
 * limits.max_body_bytes (only a serving worker holds a body; queued
 * connections sit in the kernel). Budget it against the same RAM the
 * KV-cache guard reasons about. Decoded images add to it: a request
 * decodes at most image::kRequestPixels (192 MB of RGB), and the
 * multi-image edit routes decode under the image lock, one at a time.
 *
 * The cost of the pool shape: these bounds stop STALLED clients, not
 * SLOW ones. A client that keeps making progress just above the minimum
 * rates (ingest and per-write) holds its worker for as long as it keeps
 * progressing, so the real bound on concurrent slow clients is
 * worker_threads itself -- worker_threads slow-but-legal connections can
 * occupy every worker and make others wait in the backlog. That is
 * inherent to model (A) and not removable with per-request bounds (an
 * event loop would change it).
 */

/**
 * Streaming output handed to a chunked response provider (SSE). One
 * write() per event; this class owns the chunk framing, the handler does
 * not. Backpressure is the return value: a slow or gone client trips the
 * write deadline and write() returns false, at which point the provider
 * must stop producing.
 */
class Sink {
 public:
    virtual ~Sink() = default;
    /** Sends `data` as one chunk. @returns false if the client tripped
     * the write deadline, closed, or the server is shutting down; the
     * provider must then return. */
    virtual bool write(std::string_view data) = 0;
    /** Sends the terminating chunk. Idempotent; the loop also calls it
     * once after the provider returns, so a handler need not. */
    virtual void done() = 0;
};

/** The provider a handler installs to stream a response body. */
using StreamProvider = std::function<void(Sink&)>;

/**
 * A response the handler fills: EITHER a buffered body (set_content) or a
 * chunked stream (set_chunked_content_provider), not both. The writer
 * owns framing; do not set Content-Length / Transfer-Encoding /
 * Connection here (doing so is a 500, like the parser's writer).
 */
struct ServerResponse {
    int status = 200;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    StreamProvider provider;  /**< set => stream instead of body. */

    /** Appends a header. */
    void set_header(std::string name, std::string value);
    /** Sets a buffered body and its Content-Type. */
    void set_content(std::string content, std::string content_type);
    /** Streams the body: emits `content_type`, then `provider` writes
     * chunks via the Sink. */
    void set_chunked_content_provider(std::string content_type,
                                      StreamProvider provider);
};

class LoopReply;

/** A request's answer handed to its handler (RequestContext::defer). */
struct Deferred {
    /** Answers the request, from any thread. */
    std::shared_ptr<LoopReply> reply;
    /** Call once, after the answer: records its status and body bytes
     *  in the server's metrics. */
    std::function<void(int status, std::uint64_t bytes)> done;
    /** Call when a stream fails after its head (before done): logs the
     *  cause and counts it in the route's stream failures, as the
     *  server does for a provider that throws (i#980). */
    std::function<void(const char* why)> stream_failed;
};

/**
 * Per-request state the head stage produces for the handler: whatever a
 * HeadHandler decides on the head that the Handler needs later (today,
 * the authenticated identity for the audit event). One per request.
 */
struct RequestContext {
    std::string identity;  /**< set by the head handler; read by Handler. */
    /**
     * Client-liveness probe the server installs before dispatch:
     * returns true while the peer is still connected, false once it
     * has half-closed. A long-running Handler can poll this to abandon
     * work for a client that has gone away. Empty for callers that do
     * not install one (treat as always-connected).
     *
     * Limitation: TCP gives the server no way to distinguish an
     * orderly half-close (a client that shut its write side but still
     * waits for the response) from an abandoned connection -- both
     * arrive as FIN. This probe reports BOTH as gone, so a client must
     * not half-close its request before reading the response or its
     * work may be cancelled. A handler acting on this should emit a
     * diagnosable status/body (not a default empty 200) in case the
     * detection was wrong.
     *
     * Deliberately NOT used by the streaming (SSE) response path: a
     * streamed handler has stronger evidence than this probe -- the Sink
     * write itself. A write that fails is proof the client is gone, so
     * the stream cancels on that and need not poll client_alive; and a
     * client that merely half-closed still has its read side open to
     * receive the stream, so cancelling it on a FIN would be wrong. The
     * consequence (a design choice, not an oversight): the same
     * half-close yields a 499 on a non-streaming request but a full
     * stream on a streaming one. Do not "fix" this by adding a liveness
     * check to the stream; the write-failure signal is the correct one
     * there.
     */
    std::function<bool()> client_alive;
    /**
     * Set by LoopServer (i#932), empty under Server and for HEAD: takes
     * the request's answer out of the server, which then writes nothing
     * when the handler returns (res is ignored). The caller answers
     * through the returned reply, later and from any thread, and calls
     * its done() once. Lets a handler that waits on other work return
     * its job thread.
     */
    std::function<Deferred()> defer;
};

/**
 * @returns true when the peer on `fd` has half-closed (orderly EOF) or
 * the socket is in error, detected WITHOUT consuming any pending
 * request bytes (0-timeout poll + MSG_PEEK). Pending inbound data or a
 * would-block both read as "still connected", so a pipelined next
 * request never trips it. Basis for RequestContext::client_alive.
 */
bool peer_half_closed(int fd);

/**
 * Runs once the request HEAD is buffered, BEFORE the body is read and
 * before any 100-continue -- so auth and policy decide on the head and a
 * rejected request (e.g. a 401) never buffers its body.
 *
 * Return true to REJECT: fill `res` with the full response (status AND
 * body, so an error keeps its JSON shape); the server writes it and
 * closes. Return false to PROCEED: `res` is DISCARDED (do NOT stage
 * response state here -- anything that must reach the response goes
 * through `ctx`), the body is read, and the Handler runs with the same
 * `ctx`. `req` is a head-only parse: its body is empty.
 */
using HeadHandler = std::function<bool(const Request& head,
                                       ServerResponse& res,
                                       RequestContext& ctx)>;

/** Fills `res` from `req` (and the head stage's `ctx`), on the
 * connection's worker thread. */
using Handler = std::function<void(const Request& req, ServerResponse& res,
                                   const RequestContext& ctx)>;

/** Server configuration; every bound is explicit (see the class note). */
struct ServerConfig {
    /** "" == every interface, IPv6 and IPv4 on one socket; "0.0.0.0"
     * binds IPv4 only. */
    std::string host;
    int port = 8080;                /**< 0 == OS-assigned ephemeral. */
    /** Worker threads; this IS the concurrency cap. 0 == auto
     * (max(8, ncpu - 1), capped). Worst-case buffered request memory is
     * this x limits.max_body_bytes -- budget it against host RAM. */
    int worker_threads = 0;
    /**
     * The workers a server starts for a worker_threads of `n`.
     * @returns n when n > 0; else the CPU threads - 1, clamped to 8..64.
     */
    static int resolve_workers(int n) {
        if (n > 0) return n;
        const unsigned hc = std::thread::hardware_concurrency();
        const int auto_n = static_cast<int>(hc > 1 ? hc - 1 : 1);
        return auto_n < 8 ? 8 : (auto_n > 64 ? 64 : auto_n);
    }
    /** Kernel accept backlog: connections beyond worker_threads wait
     * here, unread, holding no userspace buffer; beyond this the kernel
     * refuses the connection (no 503, no parse, no read). */
    int listen_backlog = 128;
    int max_requests_per_conn = 100;  /**< then close (keep-alive). */
    /** Flat wall deadline for receiving the request HEAD (first byte to
     * the blank line), as a deadline NOT an inter-byte timer (a client
     * dribbling 1 B / N s must still trip it). The head has no legitimate
     * size, so a flat bound is right here. It also serves as the body
     * phase's base grace (see min_ingest_bytes_per_sec). */
    int head_deadline_ms = 10000;
    /** Minimum sustained body upload rate. Once the head is in, the body
     * deadline is head_deadline_ms of grace plus credit earned at this
     * rate, clamped so a burst cannot bank time: a client holding above
     * this rate is never cut, one below it (a dribbler, a staller) trips.
     * A flat body deadline would instead impose max_body_bytes / deadline
     * as a FLOOR rate and fail a slow-but-honest upload. 0 disables the
     * body-rate check. Works for chunked too (no declared length needed).
     * A streaming RESPONSE is never bounded here -- that is the per-write
     * deadline's job. */
    int min_ingest_bytes_per_sec = 32 * 1024;
    int idle_timeout_ms = 5000;     /**< idle keep-alive connection. */
    int write_deadline_ms = 10000;  /**< a single BLOCKED write; not a
                                     *   produce-every-N timer (prefill
                                     *   may exceed it legitimately). */
    Limits limits;                  /**< parser caps. */
    std::vector<locus::sys::Cidr> allow;  /**< empty == allow all. */
    /** Open connections one peer address may hold at once; a new one
     * past it is closed at accept (i#625 F21). 0 (default) = no cap: a
     * router in front reaches an instance from one address. */
    std::size_t max_conns_per_ip = 0;
    /** Open connections LoopServer holds at once (i#1677); /health
     * shares the cap. At the cap it closes its oldest idle keep-alive
     * connection for a new one, or else stops accepting, so new clients
     * wait in the kernel backlog until a connection closes. -1 (default)
     * = 4 x the worker count + listen_backlog; 0 = no cap. http::Server
     * is bounded by its workers and handoff queue instead. */
    int max_connections = -1;
    /** TCP keepalive on each accepted socket (i#994;
     * sys::set_keepalive): probes after this many idle seconds,
     * then every keepalive_intvl_s, and the kernel fails the socket
     * after keepalive_count unanswered ones, so a client whose host
     * died is found in about a minute and its generation stops. 0 =
     * off. */
    int keepalive_idle_s = 30;
    int keepalive_intvl_s = 10;
    int keepalive_count = 3;
    /** Routes served on the fast-path acceptor thread rather than the
     * inference worker pool, so cheap control endpoints (/health,
     * /metrics) are not starved when every worker is busy in a long
     * generation. Matched on the request line, peeked without consuming;
     * a match is served inline only once the whole request (at most 16
     * KiB) is buffered, and one still arriving after 100 ms goes to the
     * pool, so a slow client never holds the acceptor; the reply has 1 s
     * in all to be written (a large one to a slow reader, such as
     * /metrics across a WAN, is cut). Each fast-path
     * connection is served exactly ONE request and closed, so a
     * keep-alive connection can never carry a later (inference) request
     * into the acceptor. Empty (default) = no fast path; every request
     * goes to the pool. The predicate must be cheap and must not block.
     * The route's head handler and handler run on the acceptor too, so
     * they must not block either: no helper I/O, no engine wait. */
    std::function<bool(std::string_view method, std::string_view target)>
        fast_path;
    /** Asked on the acceptor once a fast_path request is whole: false
     * sends it to the pool instead, for a request whose head handler
     * would block (an auth credential not in the cache). Empty = every
     * fast_path match is served inline. Must be cheap and not block. */
    std::function<bool(const Request& req)> serve_inline;
    /** Per-route request metrics, recorded for every answered request
     * (handler responses, head-stage rejects, parse and deadline
     * errors); null records nothing. */
    std::shared_ptr<HttpMetrics> metrics;
};

/**
 * Applies cfg's keepalive to an accepted client socket (i#994), and the
 * same bound on unacknowledged data (i#1016: idle + interval x count,
 * sys::set_user_timeout), so a client whose host died is found in
 * about that time whether its connection idles or streams.
 */
inline void apply_keepalive(int fd, const ServerConfig& cfg) {
    locus::sys::set_keepalive(fd, cfg.keepalive_idle_s,
                              cfg.keepalive_intvl_s, cfg.keepalive_count);
    const int bound_s =
        cfg.keepalive_idle_s > 0
            ? cfg.keepalive_idle_s +
                  cfg.keepalive_intvl_s * cfg.keepalive_count
            : 0;
    locus::sys::set_user_timeout(fd, bound_s * 1000);
}

/**
 * What a caller drives an HTTP server by, so it can pick the thread
 * server (Server) or the event-loop one (LoopServer, i#931) with the
 * same ServerConfig, Handler and HeadHandler.
 */
class Service {
 public:
    virtual ~Service() = default;
    /** Binds host:port and starts serving on background threads.
     * @returns the bound port (> 0), or -1 on bind/listen failure. */
    virtual int start() = 0;
    /** Stops serving and returns once every thread has exited. Safe to
     * call more than once, from any thread. */
    virtual void stop() = 0;
    /** Blocks until stop() is called (from any thread). Returns at once
     * if already stopping. */
    virtual void wait() = 0;
};

/**
 * Owns a listening socket and a background accept loop. Thread-safe to
 * stop() from any thread; the destructor stops. Not copyable.
 */
class Server : public Service {
 public:
    /** @param head_handler optional; runs on the head before the body
     * (auth/policy). Null = no head stage. */
    Server(ServerConfig cfg, Handler handler, HeadHandler head_handler = {});
    ~Server() override;
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    /** Binds host:port and starts accepting on a background thread.
     * @returns the bound port (> 0), or -1 on bind/listen failure. */
    int start() override;
    /** Stops accepting, wakes and drains every worker promptly (a self-
     * pipe watched by each poll), closes the listen socket, and returns
     * once all workers have exited. Safe to call more than once. */
    void stop() override;
    /** Blocks until stop() is called (from any thread). Lets a caller
     * turn the background accept loop into a serve-forever call. Returns
     * immediately if already stopping. */
    void wait() override;

 private:
    void worker_loop();
    /** Sole acceptor: accepts connections, and for a fast_path route
     * (peeked without consuming) serves it inline here so it never
     * waits on the inference workers; every other connection is pushed
     * to the handoff queue for the worker pool. */
    void acceptor_loop();
    /** Accepts one connection and either hands it straight to the pool
     * (no fast_path configured, or no room to classify) or adds it to
     * the classification poll set. Never blocks on the new peer. */
    void accept_one_conn();
    /** Classifies an unclassified connection the poll set has reported
     * readable (or a partial one due for its recheck): a whole buffered
     * fast_path request is served inline (one request, then closed); one
     * still arriving waits as partial; anything else goes to the pool. */
    void classify_ready(int fd);
    /** Hands every unclassified connection whose classification
     * deadline has passed to the pool, which is where a client that has
     * not sent a request line belongs (its head deadline rules there). */
    void expire_unclassified();
    /** Drops `fd` from the unclassified list. The readiness set is a
     * pollfd array rebuilt from that list each iteration, so there is
     * no persistent registration to unwind and no stale-registration or
     * recycled-fd-number hazard. */
    void unwatch_unclassified(int fd);
    /** Counts a new connection from `peer_ip` against
     * cfg_.max_conns_per_ip. @returns false when that peer is at the
     * cap (the caller closes the fd uncounted). */
    bool take_ip_slot(const std::string& peer_ip);
    /** Closes an accepted connection and gives its peer's slot back. */
    void close_conn(int fd, const std::string& peer_ip);
    /** Pushes one accepted connection onto the worker handoff queue and
     * wakes a worker. @returns false when the queue is at its cap, in
     * which case the caller must close `fd` (shed, never accumulate). */
    bool enqueue_handoff(int fd, const std::string& peer_ip);
    /** What the acceptor does with a connection it peeked. */
    enum class Classified {
        kServe,  /**< a fast_path request, all of it buffered: inline. */
        kPool,   /**< any other request, or an error: the pool. */
        kWait,   /**< maybe fast, not all here yet: peek again later. */
    };
    /**
     * Peeks (MSG_PEEK, never consumes) what `fd` has buffered and parses
     * it as a whole request. Only a fast_path request whose head AND
     * body are all buffered is served inline: serving one still in
     * transit would block the sole acceptor on the client's next bytes
     * (i#625 F4). No poll inside, as a blocking per-connection poll here
     * serialized the acceptor (i#88).
     * @returns kServe, kPool, or kWait (a request line not complete yet,
     *     or a fast one still arriving).
     */
    Classified peek_classify(int fd);
    /** @param single_request when true, serve at most ONE request and
     * close (forces keep-alive off). The acceptor uses it for fast-path
     * connections so an adopted keep-alive connection can never carry a
     * later inference request into the acceptor thread. */
    void serve_connection(int fd, const std::string& peer_ip,
                          bool single_request = false);
    /** serve_connection behind a catch-all, so no exception can end the
     * worker or acceptor thread (and so the process). */
    void serve_connection_guarded(int fd, const std::string& peer_ip,
                                  bool single_request);
    /** Runs the handler and writes its response (buffered or streamed),
     * then records it in cfg_.metrics (when set) from `start`, the time
     * the head was complete.
     * @returns true iff the connection may be kept alive for the next
     * request (write succeeded AND `keep`). */
    bool handle_request(int fd, const Request& req, const RequestContext& ctx,
                        bool keep, std::chrono::steady_clock::time_point start);
    /** Records one answered request in cfg_.metrics (when set). */
    void record(std::string_view path, int status, std::uint64_t req_bytes,
                std::uint64_t resp_bytes,
                std::chrono::steady_clock::time_point start);
    /** Serializes a buffered ServerResponse (status + headers + body) and
     * writes it; a HEAD omits the body. On a framing/unsafe header it
     * sends a 500 and returns false. When `sent` is not null it gets the
     * status and body size actually sent (the 500's on that path), for
     * the metrics. @returns true iff the write succeeded. */
    struct Sent {
        int status = 0;
        std::uint64_t body_bytes = 0;
    };
    bool write_buffered_response(int fd, const ServerResponse& res,
                                 bool head_request, bool keep,
                                 Sent* sent = nullptr);
    /** Writes a minimal status-only response (the reason as a text body).
     * @returns true iff the write succeeded. */
    bool write_status_response(int fd, bool head_request, int status,
                               bool keep);

    ServerConfig cfg_;
    Handler handler_;
    HeadHandler head_handler_;  /**< optional; null = no head stage. */
    int listen_fd_ = -1;
    int bound_port_ = -1;
    int wake_r_ = -1;         /**< self-pipe read end (shutdown signal). */
    int wake_w_ = -1;         /**< self-pipe write end. */
    std::vector<std::thread> workers_;
    std::thread acceptor_;            /**< sole acceptor + fast-path. */
    /** One accepted connection awaiting a pool worker: its fd and the
     * peer IP (carried so pooled connections see the real client for
     * any future peer-IP audit, not an empty string). */
    struct Pending {
        int fd;
        std::string peer_ip;
    };
    std::mutex handoff_mu_;           /**< guards handoff_. */
    std::condition_variable handoff_cv_; /**< acceptor -> workers. */
    std::deque<Pending> handoff_;     /**< accepted conns for the pool. */
    /**
     * One accepted connection not yet classified fast vs pool. The
     * acceptor watches it for readability alongside the listen and wake
     * fds and peeks it only once it HAS data, so a client that connects
     * and sends nothing costs the acceptor nothing but a slot (i#88).
     * `deadline` bounds that wait: past it the connection goes to the
     * pool, the same decision the old blocking peek made on timeout,
     * without holding the thread for it.
     */
    struct Unclassified {
        int fd;
        std::string peer_ip;
        std::chrono::steady_clock::time_point deadline;
        /** Peeked kWait: its buffered bytes keep it readable, so it is
         *  left out of the poll set and peeked again at `recheck`. */
        bool partial = false;
        std::chrono::steady_clock::time_point recheck{};
    };
    /** Acceptor-thread only (no lock): the acceptor is the sole owner,
     * and stop() drains this only after joining it. The readiness set
     * passed to poll() is rebuilt from this each iteration (listen fd,
     * wake fd, then these), so it holds no kernel-side registration. */
    std::vector<Unclassified> unclassified_;
    /** peek_classify's buffer (acceptor-only, like unclassified_). */
    std::vector<char> peek_buf_;
    std::atomic<bool> stopping_{false};
    std::mutex per_ip_mu_;  /**< guards per_ip_ (acceptor and workers). */
    /** Open connections per peer address, when max_conns_per_ip > 0. */
    std::unordered_map<std::string, std::size_t> per_ip_;
    std::atomic<bool> started_{false};
    std::mutex wait_mu_;              /**< guards the wait() handoff. */
    std::condition_variable wait_cv_; /**< signalled by stop(). */
};

}  // namespace locus::http
