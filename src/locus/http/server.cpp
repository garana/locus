#include "locus/http/server.hpp"

#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <optional>
#include <thread>

#include "locus/sys/net.hpp"
#include "locus/sys/thread_name.hpp"

namespace locus::http {

namespace {

// How long an accepted connection may sit unclassified before it is
// handed to the worker pool. This is a DEADLINE enforced by the
// acceptor's poll set, not a per-connection blocking wait: N clients
// that connect and send nothing cost one wait of this length in total,
// where the pre-i#88 blocking peek cost N x this, serially. Keeping the
// value (rather than shrinking it) is deliberate: over a real network a
// genuine fast-path request line arrives a round trip after connect, and
// a short bound would misclassify those scrapes as non-fast and return
// them to the pool, which is the starvation the fast path exists to
// remove.
constexpr int kClassifyDeadlineMs = 100;

// How often a connection whose fast-path request is still arriving is
// peeked again. Its buffered bytes keep it readable, so the poll set
// cannot wait for "more" on it.
constexpr int kRecheckMs = 5;

// The most a fast-path request may be (head and body): a peek of this
// many bytes that is not a whole request goes to the pool.
constexpr std::size_t kFastPeekBytes = 16 * 1024;

// The most an inline fast-path response may take to write in all; a
// client that reads it slower is dropped. /metrics, the largest, is
// usually under the socket send buffer and goes out at once.
constexpr int kInlineWriteMs = 1000;

// send() flag that suppresses SIGPIPE on a write to a closed peer, where
// the platform offers it (Linux). On macOS/BSD the same is achieved with
// SO_NOSIGPIPE on the socket (set in serve_connection), so 0 is correct.
#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

void make_nonblocking(int fd) {
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) {
        ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
}

char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}

std::string_view trim_ows(std::string_view s) {
    std::size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) {
        --e;
    }
    return s.substr(b, e - b);
}

// Set by the acceptor while it serves a fast-path request inline
// (i#837): a total deadline for every write of that response, so a
// client that reads a few bytes at a time cannot hold the sole acceptor
// while the response drains. Pool threads leave it unset: their writes
// keep only the per-wait deadline (a long stream is fine there).
thread_local bool inline_serving = false;
// The total's end, from the response's first write (i#1065): building
// the response is not the client's reading, so a slow /metrics render
// (a host paging under load) must not use it up before a byte is sent.
thread_local std::optional<std::chrono::steady_clock::time_point>
    inline_write_until;

/**
 * Writes all of `data`, bouncing on EAGAIN via poll(POLLOUT). The
 * deadline bounds a single BLOCKED write (one poll wait), NOT the total
 * time: a write that keeps making progress is never cut off, which is
 * what lets a long SSE stream and a slow prefill through. A write that
 * cannot make progress for `deadline_ms`, a shutdown, or a dead peer all
 * return false; on the acceptor's inline serve, so does running past
 * inline_write_until. @returns true iff every byte was sent.
 */
bool write_all_deadline(int fd, std::string_view data, int wake_r,
                        int deadline_ms,
                        const std::atomic<bool>& stopping) {
    std::size_t off = 0;
    while (off < data.size()) {
        if (stopping.load()) {
            return false;
        }
        if (inline_serving && !inline_write_until) {
            inline_write_until = std::chrono::steady_clock::now() +
                                 std::chrono::milliseconds(kInlineWriteMs);
        }
        if (inline_write_until) {
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    *inline_write_until - std::chrono::steady_clock::now())
                    .count();
            if (left <= 0) return false;  // the inline total ran out
            // A negative deadline_ms is poll's "forever": the total
            // still applies then.
            deadline_ms = deadline_ms < 0
                              ? static_cast<int>(left)
                              : std::min(deadline_ms, static_cast<int>(left));
        }
        const ssize_t n =
            ::send(fd, data.data() + off, data.size() - off, kSendFlags);
        if (n > 0) {
            off += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                pollfd pfds[2] = {{fd, POLLOUT, 0}, {wake_r, POLLIN, 0}};
                const int pr = ::poll(pfds, 2, deadline_ms);
                if (pr < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                if (pr == 0) {
                    return false;  // blocked past the deadline: drop
                }
                if ((pfds[1].revents & POLLIN) != 0) {
                    return false;  // shutdown
                }
                continue;  // writable: retry the send
            }
            return false;  // EPIPE / ECONNRESET / ...: peer gone
        }
        // n == 0 is not expected from send(); treat as no progress.
        return false;
    }
    return true;
}

// Scans the request head (bytes up to, not including, the blank line) for
// `Expect: 100-continue` (case-insensitive, OWS-tolerant). Used to decide
// whether to send an interim 100 before reading the body.
bool head_requests_continue(std::string_view head) {
    std::size_t p = head.find("\r\n");  // skip the request line
    if (p == std::string_view::npos) {
        return false;
    }
    p += 2;
    while (p < head.size()) {
        std::size_t e = head.find("\r\n", p);
        if (e == std::string_view::npos) {
            e = head.size();
        }
        const std::string_view line = head.substr(p, e - p);
        const std::size_t c = line.find(':');
        if (c != std::string_view::npos) {
            if (iequals(line.substr(0, c), "expect") &&
                iequals(trim_ows(line.substr(c + 1)), "100-continue")) {
                return true;
            }
        }
        p = (e == head.size()) ? e : e + 2;
    }
    return false;
}

long ms_until(std::chrono::steady_clock::time_point tp) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               tp - std::chrono::steady_clock::now())
        .count();
}

/** Streaming Sink backed by a connection fd: each write() is one chunk. */
class ServerSink : public Sink {
 public:
    ServerSink(int fd, int wake_r, int deadline_ms,
               const std::atomic<bool>& stopping)
        : fd_(fd),
          wake_r_(wake_r),
          deadline_ms_(deadline_ms),
          stopping_(stopping) {}

    bool write(std::string_view data) override {
        if (done_ || !ok_) {
            return false;
        }
        if (data.empty()) {
            return true;  // encode_chunk("") is "0\r\n\r\n" -- the
                          // terminator; an empty write must be a no-op,
                          // not an accidental end-of-stream.
        }
        if (stopping_.load()) {
            ok_ = false;
            return false;
        }
        if (!write_all_deadline(fd_, encode_chunk(data), wake_r_,
                                deadline_ms_, stopping_)) {
            ok_ = false;
            return false;
        }
        bytes_ += data.size();
        return true;
    }

    void done() override {
        if (done_) {
            return;
        }
        done_ = true;
        if (ok_ && !write_all_deadline(fd_, last_chunk(), wake_r_,
                                       deadline_ms_, stopping_)) {
            ok_ = false;
        }
    }

    bool ok() const { return ok_; }
    /** @returns The payload bytes written (without chunk framing). */
    std::uint64_t bytes() const { return bytes_; }

 private:
    int fd_;
    int wake_r_;
    int deadline_ms_;
    const std::atomic<bool>& stopping_;
    bool ok_ = true;
    bool done_ = false;
    std::uint64_t bytes_ = 0;
};

/** @returns The body size write_status_response sends for `status`. */
std::uint64_t status_body_bytes(int status, bool head_request) {
    return head_request ? 0 : status_error_body(status).size();
}

/** Counts one request in HttpMetrics::in_flight while it is open. */
class InFlight {
 public:
    explicit InFlight(HttpMetrics* m) : m_(m) {}
    ~InFlight() { stop(); }
    InFlight(const InFlight&) = delete;
    InFlight& operator=(const InFlight&) = delete;
    void start() {
        if (m_ != nullptr && !on_) {
            m_->in_flight.fetch_add(1, std::memory_order_relaxed);
            on_ = true;
        }
    }
    void stop() {
        if (on_) {
            m_->in_flight.fetch_sub(1, std::memory_order_relaxed);
            on_ = false;
        }
    }

 private:
    HttpMetrics* m_;
    bool on_ = false;
};

}  // namespace

void ServerResponse::set_header(std::string name, std::string value) {
    headers.emplace_back(std::move(name), std::move(value));
}

void ServerResponse::set_content(std::string content,
                                 std::string content_type) {
    body = std::move(content);
    set_header("Content-Type", std::move(content_type));
}

void ServerResponse::set_chunked_content_provider(std::string content_type,
                                                  StreamProvider p) {
    set_header("Content-Type", std::move(content_type));
    provider = std::move(p);
}

Server::Server(ServerConfig cfg, Handler handler, HeadHandler head_handler)
    : cfg_(std::move(cfg)),
      handler_(std::move(handler)),
      head_handler_(std::move(head_handler)) {}

Server::~Server() { stop(); }

int Server::start() {
    if (started_.exchange(true)) {
        return bound_port_;  // idempotent
    }
    int fds[2];
    if (::pipe(fds) != 0) {
        return -1;
    }
    wake_r_ = fds[0];
    wake_w_ = fds[1];
    make_nonblocking(wake_r_);
    make_nonblocking(wake_w_);

    listen_fd_ = locus::sys::listen_on(cfg_.host, cfg_.port, &bound_port_);
    if (listen_fd_ < 0) {
        return -1;
    }
    make_nonblocking(listen_fd_);
    // i#851: refused peers' SYNs are dropped in the kernel; the check at
    // accept stays as the second layer.
    if (!locus::sys::attach_allow_filter(listen_fd_, cfg_.allow)) {
        std::fprintf(stderr,
                     "http server: --allow is not in the kernel (filter "
                     "refused); it applies at accept\n");
    }
    // Re-issue listen() to set our backlog (listen_on uses a small fixed
    // one): connections beyond the worker pool queue here, and beyond the
    // backlog the kernel refuses them -- no userspace buffer, no 503.
    if (cfg_.listen_backlog > 0) {
        ::listen(listen_fd_, cfg_.listen_backlog);
    }

    // The auto size is capped: bodies cost n x max_body_bytes.
    const int n = ServerConfig::resolve_workers(cfg_.worker_threads);
    workers_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
    // Single acceptor: it owns accept(), serves fast-path routes inline,
    // and hands every other connection to the worker pool. Decoupling
    // accept from serve is what keeps control endpoints responsive while
    // all workers are busy in long generations.
    acceptor_ = std::thread([this] { acceptor_loop(); });
    return bound_port_;
}

void Server::wait() {
    std::unique_lock<std::mutex> lk(wait_mu_);
    wait_cv_.wait(lk, [this] { return stopping_.load(); });
}

void Server::stop() {
    if (stopping_.exchange(true)) {
        return;  // once
    }
    // Wake any wait() caller. Taking the lock here (even empty) closes the
    // check-then-block window in wait(): stopping_ is already set above, so
    // a waiter either sees it and skips blocking, or is blocked and gets
    // this notify.
    {
        std::lock_guard<std::mutex> lk(wait_mu_);
    }
    wait_cv_.notify_all();
    if (wake_w_ >= 0) {
        const char b = 1;
        ssize_t w = ::write(wake_w_, &b, 1);  // level-triggered wake-all
        (void)w;
    }
    // Close the check-then-block window on handoff_cv_ exactly as the
    // wait_cv_ guard above does. stopping_ is already set, but it is set
    // without handoff_mu_ held, so a worker between its wait predicate
    // check and actually blocking could miss a bare notify and hang
    // stop() at the join. Taking (then releasing) handoff_mu_ here means
    // such a worker is either still before the check (will see
    // stopping_) or already blocked (gets this notify).
    {
        std::lock_guard<std::mutex> lk(handoff_mu_);
    }
    handoff_cv_.notify_all();  // wake workers blocked on the handoff queue
    if (acceptor_.joinable()) {
        acceptor_.join();  // its poll(wake_r_) breaks on the pipe write
    }
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    // Close any connections the acceptor accepted but never classified.
    // No lock: the acceptor is the only writer and it has been joined
    // above, so nothing can touch unclassified_ now.
    for (const Unclassified& u : unclassified_) {
        close_conn(u.fd, u.peer_ip);
    }
    unclassified_.clear();
    // Close any connections the acceptor queued but no worker served.
    {
        std::lock_guard<std::mutex> lk(handoff_mu_);
        while (!handoff_.empty()) {
            close_conn(handoff_.front().fd, handoff_.front().peer_ip);
            handoff_.pop_front();
        }
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wake_r_ >= 0) {
        ::close(wake_r_);
        wake_r_ = -1;
    }
    if (wake_w_ >= 0) {
        ::close(wake_w_);
        wake_w_ = -1;
    }
}

void Server::worker_loop() {
    sys::set_thread_name("locus-http");
    // Consumers of the acceptor's handoff queue. A worker blocks here
    // for the whole lifetime of the connection it picks up (including a
    // full generation for an inference request); the single acceptor
    // keeps accepting and serving fast-path routes regardless, so the
    // pool being fully busy never starves /metrics or /health.
    for (;;) {
        Pending c;
        {
            std::unique_lock<std::mutex> lk(handoff_mu_);
            handoff_cv_.wait(lk, [this] {
                return stopping_.load() || !handoff_.empty();
            });
            if (stopping_.load()) {
                return;  // stop() closes any fds still queued
            }
            c = std::move(handoff_.front());
            handoff_.pop_front();
        }
        serve_connection_guarded(c.fd, c.peer_ip, false);
        close_conn(c.fd, c.peer_ip);
    }
}

void Server::serve_connection_guarded(int fd, const std::string& peer_ip,
                                      bool single_request) {
    // handle_request already turns a handler exception into a 500; this
    // catches the rest (an allocation failure while buffering, a throw
    // from writing that 500), so neither a worker nor the acceptor
    // thread can end the process (i#243). The caller closes fd.
    try {
        serve_connection(fd, peer_ip, single_request);
    } catch (...) {
    }
}

Server::Classified Server::peek_classify(int fd) {
    // Non-consuming peek from a fd that is readable (or was, for a
    // partial one). There is deliberately NO poll here: this used to wait
    // up to 100 ms per connection, which serialized the sole acceptor at
    // ~100 ms per silent client (i#88). Waiting is the poll set's job.
    // One buffer for every peek (acceptor-only): a partial connection is
    // peeked every 5 ms, and a fresh zeroed 16 KiB each time adds up.
    peek_buf_.resize(kFastPeekBytes);
    const ssize_t n = ::recv(fd, peek_buf_.data(), peek_buf_.size(),
                             MSG_PEEK | MSG_DONTWAIT);
    if (n <= 0) {
        return Classified::kPool;  // EOF or an error: the pool deals
    }
    const std::string_view buf(peek_buf_.data(), static_cast<std::size_t>(n));
    const bool full = buf.size() == kFastPeekBytes;
    // The request line first, so a non-fast request goes to the pool at
    // once, however much of it is still on its way.
    const auto eol = buf.find("\r\n");
    if (eol == std::string_view::npos) {
        return full ? Classified::kPool : Classified::kWait;
    }
    const std::string_view line(buf.data(), eol);
    const auto sp1 = line.find(' ');
    const auto sp2 = sp1 == std::string_view::npos
                         ? std::string_view::npos
                         : line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) {
        return Classified::kPool;  // garbled: the pool answers 400
    }
    std::string_view tgt = line.substr(sp1 + 1, sp2 - sp1 - 1);
    const auto q = tgt.find('?');  // match on the path, drop any query
    if (q != std::string_view::npos) {
        tgt = tgt.substr(0, q);
    }
    if (!cfg_.fast_path(line.substr(0, sp1), tgt)) {
        return Classified::kPool;
    }
    // A fast route: inline only once the whole request is buffered, so
    // serving it never waits on the client.
    ParseContext ctx;
    Request req;
    const ParseResult r = parse_request(buf, cfg_.limits, ctx, req);
    if (r.state == ParseState::kComplete) {
        if (cfg_.serve_inline && !cfg_.serve_inline(req)) {
            return Classified::kPool;  // its head stage would block here
        }
        return Classified::kServe;
    }
    if (r.state == ParseState::kError || full) {
        return Classified::kPool;
    }
    return Classified::kWait;
}

bool Server::enqueue_handoff(int fd, const std::string& peer_ip) {
    // Bound the queue so a flood of slow requests cannot grow userspace
    // fds without limit: before the accept/serve split, connections
    // beyond the pool waited UNREAD in the kernel backlog (no fd). Cap
    // the handoff at the same backlog; beyond it the caller closes,
    // shedding load rather than accumulating it.
    const std::size_t cap =
        cfg_.listen_backlog > 0
            ? static_cast<std::size_t>(cfg_.listen_backlog)
            : 128;
    {
        std::lock_guard<std::mutex> lk(handoff_mu_);
        if (handoff_.size() >= cap) {
            return false;
        }
        handoff_.push_back(Pending{fd, peer_ip});
    }
    handoff_cv_.notify_one();
    return true;
}

void Server::unwatch_unclassified(int fd) {
    unclassified_.erase(
        std::remove_if(unclassified_.begin(), unclassified_.end(),
                       [fd](const Unclassified& u) { return u.fd == fd; }),
        unclassified_.end());
}

void Server::accept_one_conn() {
    std::string peer_ip;
    const int fd = locus::sys::accept_one(listen_fd_, &peer_ip, 0);
    if (fd < 0) {
        return;  // transient
    }
    if (!locus::sys::ip_allowed(peer_ip, cfg_.allow)) {
        ::close(fd);
        return;
    }
    // i#625 F21: a peer at its cap is closed at once, so one address
    // cannot hold every worker (and the backlog) by itself.
    if (!take_ip_slot(peer_ip)) {
        ::close(fd);
        return;
    }
    // i#994, i#1016: a peer whose host died sends no FIN; keepalive
    // probes (or the unacknowledged-data bound) fail the socket, which
    // the liveness probe then reports.
    apply_keepalive(fd, cfg_);
    // Nothing to classify without a fast_path predicate: straight to the
    // pool, exactly as before the fast path existed.
    if (!cfg_.fast_path) {
        if (!enqueue_handoff(fd, peer_ip)) {
            close_conn(fd, peer_ip);
        }
        return;
    }
    // Cap the unclassified set for the same reason the handoff is capped:
    // an unbounded one would just move the fd-accumulation vector here.
    // Full means we stop classifying, not that we stop serving, so the
    // connection goes to the pool (its head deadline rules there).
    const std::size_t cap =
        cfg_.listen_backlog > 0
            ? static_cast<std::size_t>(cfg_.listen_backlog)
            : 128;
    if (unclassified_.size() >= cap) {
        if (!enqueue_handoff(fd, peer_ip)) {
            close_conn(fd, peer_ip);
        }
        return;
    }
    unclassified_.push_back(
        Unclassified{fd, peer_ip,
                     std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(kClassifyDeadlineMs)});
}

void Server::classify_ready(int fd) {
    const auto it =
        std::find_if(unclassified_.begin(), unclassified_.end(),
                     [fd](const Unclassified& u) { return u.fd == fd; });
    if (it == unclassified_.end()) {
        return;  // already classified this iteration
    }
    const Classified c = peek_classify(fd);
    if (c == Classified::kWait) {
        // Not all here yet: peek again shortly, until the deadline
        // (expire_unclassified then hands it to the pool).
        it->partial = true;
        it->recheck = std::chrono::steady_clock::now() +
                      std::chrono::milliseconds(kRecheckMs);
        return;
    }
    const std::string peer_ip = it->peer_ip;  // copy: unwatch erases it
    unwatch_unclassified(fd);
    // Fast path: serve a cheap control route inline so it is never queued
    // behind the inference pool. serve_connection still runs the full
    // head parse and head stage (so auth on /metrics is unchanged); only
    // the thread differs. single_request: serve exactly one request and
    // close, because serve_connection is a keep-alive loop and an adopted
    // connection could otherwise carry a LATER non-fast (inference)
    // request and run it inline, stalling accept.
    if (c == Classified::kServe) {
        // The response's writes share one total deadline (i#837): the
        // request is all here, so the only wait left is the client's
        // reading, and a slow reader must not hold the acceptor. It
        // starts at the first write (i#1065). A guard, so nothing can
        // leave a stale deadline behind for the next inline serve.
        struct InlineDeadline {
            InlineDeadline() { inline_serving = true; }
            ~InlineDeadline() {
                inline_serving = false;
                inline_write_until.reset();
            }
        };
        {
            const InlineDeadline deadline;
            serve_connection_guarded(fd, peer_ip, /*single_request=*/true);
        }
        close_conn(fd, peer_ip);
        return;
    }
    if (!enqueue_handoff(fd, peer_ip)) {
        close_conn(fd, peer_ip);
    }
}

void Server::expire_unclassified() {
    if (unclassified_.empty()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    // Collect first: unwatch_unclassified mutates unclassified_.
    std::vector<Pending> due;
    for (const Unclassified& u : unclassified_) {
        if (u.deadline <= now) {
            due.push_back(Pending{u.fd, u.peer_ip});
        }
    }
    for (const Pending& p : due) {
        unwatch_unclassified(p.fd);
        if (!enqueue_handoff(p.fd, p.peer_ip)) {
            close_conn(p.fd, p.peer_ip);
        }
    }
}

bool Server::take_ip_slot(const std::string& peer_ip) {
    if (cfg_.max_conns_per_ip == 0) {
        return true;
    }
    std::lock_guard lk(per_ip_mu_);
    const auto it = per_ip_.find(peer_ip);
    if (it == per_ip_.end()) {
        per_ip_.emplace(peer_ip, 1);
        return true;
    }
    if (it->second >= cfg_.max_conns_per_ip) {
        return false;
    }
    ++it->second;
    return true;
}

void Server::close_conn(int fd, const std::string& peer_ip) {
    ::close(fd);
    if (cfg_.max_conns_per_ip == 0) {
        return;
    }
    std::lock_guard lk(per_ip_mu_);
    const auto it = per_ip_.find(peer_ip);
    if (it != per_ip_.end() && --it->second == 0) {
        per_ip_.erase(it);
    }
}

void Server::acceptor_loop() {
    sys::set_thread_name("locus-accept");
    // ONE poll covers accepting, shutdown, and classification, so no
    // single peer can hold the acceptor: a connection is peeked only
    // once it HAS data, and one that never sends just occupies a slot
    // until its deadline (i#88). Before that, classification was a
    // blocking per-connection peek, so N silent clients serialized the
    // sole acceptor at ~100 ms each.
    //
    // The set is a pollfd array rebuilt per iteration rather than an
    // epoll/kqueue registration (sys::Poller). These fds are few
    // (capped at listen_backlog) and short-lived (registered on accept,
    // dropped on classification ~one round trip later), so a readiness
    // registration would never amortize, while it WOULD add a
    // remove-before-close invariant whose failure mode is a stale
    // registration on a recycled fd number. For a change whose purpose
    // is robustness on the accept path, no persistent registration is
    // the safer shape.
    std::vector<pollfd> pfds;
    while (!stopping_.load()) {
        pfds.clear();
        pfds.push_back(pollfd{listen_fd_, POLLIN, 0});
        pfds.push_back(pollfd{wake_r_, POLLIN, 0});
        for (const Unclassified& u : unclassified_) {
            if (!u.partial) {
                pfds.push_back(pollfd{u.fd, POLLIN, 0});
            }
        }
        // Sleep until something is ready, or until the nearest
        // classification deadline or partial recheck falls due.
        int timeout_ms = -1;
        if (!unclassified_.empty()) {
            auto nearest = unclassified_.front().deadline;
            for (const Unclassified& u : unclassified_) {
                nearest = std::min(nearest, u.deadline);
                if (u.partial) {
                    nearest = std::min(nearest, u.recheck);
                }
            }
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    nearest - std::chrono::steady_clock::now())
                    .count();
            timeout_ms = left <= 0 ? 0 : static_cast<int>(left);
        }
        const int pr = ::poll(pfds.data(), pfds.size(), timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if ((pfds[1].revents & POLLIN) != 0) {
            break;  // shutdown
        }
        // Classify the ready connections BEFORE accepting new ones, and
        // snapshot their fds first: classify_ready mutates
        // unclassified_, which pfds was built from.
        std::vector<int> ready;
        for (std::size_t i = 2; i < pfds.size(); ++i) {
            if (pfds[i].revents != 0) {
                ready.push_back(pfds[i].fd);
            }
        }
        const auto now = std::chrono::steady_clock::now();
        for (const Unclassified& u : unclassified_) {
            if (u.partial && u.recheck <= now) {
                ready.push_back(u.fd);
            }
        }
        for (const int fd : ready) {
            // A read error or EOF shows up as the peek failing, and a
            // failed peek means "not fast", so the pool takes the
            // connection and deals with the dead peer. That is what the
            // blocking version did on a peek error too.
            classify_ready(fd);
        }
        if ((pfds[0].revents & POLLIN) != 0) {
            accept_one_conn();
        }
        expire_unclassified();
    }
}

bool peer_half_closed(int fd) {
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, 0) <= 0) {
        return false;  // not readable and no error: treat as connected
    }
    if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) {
        return true;
    }
    if (p.revents & POLLIN) {
        char b;
        // Peek without consuming: a pipelined next request (n > 0) or a
        // transient would-block both mean still-connected; only an
        // orderly EOF (0) or a hard error is a closed peer.
        const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) {
            return true;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            return true;
        }
    }
    return false;
}

void Server::serve_connection(int fd, const std::string& peer_ip,
                              bool single_request) {
    (void)peer_ip;  // allowlist already enforced at accept
    make_nonblocking(fd);
#ifdef SO_NOSIGPIPE
    int on = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    using clock = std::chrono::steady_clock;
    std::string buf;
    ParseContext ctx;
    RequestContext req_ctx;      // head stage -> handler, per request
    int served = 0;
    bool req_in_flight = false;  // bytes of the current request have arrived
    bool head_seen = false;      // this request's head is fully buffered
    std::size_t head_scan = 0;   // buf searched for CRLFCRLF up to here
    bool continue_done = false;  // 100-continue decided for this request
    clock::time_point head_deadline;  // head phase (flat)
    clock::time_point body_start;     // when the head completed
    clock::time_point body_deadline;  // body phase (rate-credited)
    std::size_t body_bytes = 0;       // body bytes received this request
    InFlight in_flight(cfg_.metrics.get());
    // The path of the request whose head is buffered, for an error that
    // ends it before parse_request completes ("" = not known: "other").
    const auto head_path = [&]() -> std::string {
        Request h;
        return parse_head(buf, cfg_.limits, h).state == ParseState::kComplete
                   ? h.path
                   : std::string();
    };

    for (;;) {
        if (stopping_.load()) {
            return;
        }

        // The head completing is the head->body transition. Do it ONCE
        // per request, at the top so it runs for a bodyless request too
        // (a GET never reaches the kNeedMore path below): arm the body
        // deadline and run the optional head stage (auth/policy) before
        // the body is read and before any 100. A reject fills `res`
        // (status AND body) and closes; a parse_head error is left for
        // parse_request below to report identically.
        // The search resumes 3 bytes back, so an end split across reads
        // is found, and each byte is searched about once (i#1676).
        if (!head_seen &&
            buf.find("\r\n\r\n", head_scan > 3 ? head_scan - 3 : 0) ==
                std::string_view::npos) {
            head_scan = buf.size();
        } else if (!head_seen) {
            head_seen = true;
            body_start = clock::now();
            body_bytes = 0;
            body_deadline =
                body_start + std::chrono::milliseconds(cfg_.head_deadline_ms);
            in_flight.start();
            if (head_handler_) {
                Request head_req;
                if (parse_head(buf, cfg_.limits, head_req).state ==
                    ParseState::kComplete) {
                    ServerResponse hres;
                    bool reject = false;
                    try {
                        reject = head_handler_(head_req, hres, req_ctx);
                    } catch (...) {
                        // As in handle_request: 500 and close (i#243).
                        write_status_response(fd, head_req.is_head, 500,
                                              false);
                        record(head_req.path, 500, 0,
                               status_body_bytes(500, head_req.is_head),
                               body_start);
                        return;
                    }
                    if (reject) {
                        Sent sent;
                        write_buffered_response(fd, hres, head_req.is_head,
                                                false, &sent);
                        record(head_req.path, sent.status, 0,
                               sent.body_bytes, body_start);
                        return;  // reject on the head: no 100, close (#10/#1)
                    }
                }
            }
        }

        Request req;
        const ParseResult pr = parse_request(buf, cfg_.limits, ctx, req);
        if (pr.state == ParseState::kComplete) {
            buf.erase(0, pr.consumed);  // #11: consume EXACTLY the request
            ++served;
            const int cap =
                single_request ? 1 : cfg_.max_requests_per_conn;
            const bool last = served >= cap;
            const bool keep = req.keep_alive && !last && !stopping_.load();
            // Liveness probe for a long-running Handler: lets it abandon
            // work (and cancel the generation) if this peer disconnects
            // mid-request. Peeks fd without consuming request bytes.
            req_ctx.client_alive = [fd] { return !peer_half_closed(fd); };
            const bool ok = handle_request(fd, req, req_ctx, keep, body_start);
            in_flight.stop();
            // Reset per-request state before the next pipelined request.
            head_seen = false;
            head_scan = 0;  // buf now starts at the next request
            req_in_flight = false;
            continue_done = false;
            body_bytes = 0;
            req_ctx = RequestContext{};
            if (!ok || !keep) {
                return;  // write failed, or keep-alive declined: close
            }
            continue;  // parse the next (possibly pipelined) request
        }
        if (pr.state == ParseState::kError) {
            // A pre-parse error has no known method (the parser clears
            // `out`), so head_request is false -- we may send a body.
            write_status_response(fd, false, pr.suggested_status, false);
            record(head_path(), pr.suggested_status, 0,
                   status_body_bytes(pr.suggested_status, false),
                   head_seen ? body_start : clock::now());
            return;  // #1: any parse error closes, never keep-alive
        }

        // kNeedMore: the head is in (head_seen) and the body is pending.
        // Offer 100-continue once, if the client asked for it.
        if (head_seen && !continue_done) {
            continue_done = true;
            const std::size_t he = buf.find("\r\n\r\n");
            if (head_requests_continue(std::string_view(buf).substr(0, he))) {
                static constexpr std::string_view k100 =
                    "HTTP/1.1 100 Continue\r\n\r\n";
                if (!write_all_deadline(fd, k100, wake_r_,
                                        cfg_.write_deadline_ms, stopping_)) {
                    return;  // client gone
                }
            }
        }

        // Deadline for this wait, by phase. Idle: between requests. Head:
        // a flat bound (no legitimate size). Body: a rate-credited bound
        // (token bucket), so a slow-but-steady upload survives while a
        // staller or dribbler trips. All three surface as poll()==0 below.
        long rem;
        if (buf.empty()) {
            rem = cfg_.idle_timeout_ms;  // between requests
        } else if (!head_seen) {
            if (!req_in_flight) {
                req_in_flight = true;
                head_deadline = clock::now() +
                                std::chrono::milliseconds(cfg_.head_deadline_ms);
            }
            rem = ms_until(head_deadline);
        } else {
            rem = ms_until(body_deadline);
        }
        const int timeout_ms = rem < 0 ? 0 : static_cast<int>(rem);

        pollfd pfds[2] = {{fd, POLLIN, 0}, {wake_r_, POLLIN, 0}};
        const int prd = ::poll(pfds, 2, timeout_ms);
        if (prd < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        if (prd == 0) {
            if (buf.empty()) {
                return;  // idle keep-alive timeout: close silently
            }
            write_status_response(fd, false, 408, false);
            record(head_path(), 408, body_bytes, status_body_bytes(408, false),
                   head_seen ? body_start : head_deadline -
                       std::chrono::milliseconds(cfg_.head_deadline_ms));
            return;  // head or body receipt deadline tripped
        }
        if ((pfds[1].revents & POLLIN) != 0) {
            return;  // shutdown
        }
        if ((pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
            char tmp[16384];
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n == 0) {
                return;  // peer closed
            }
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK ||
                    errno == EINTR) {
                    continue;
                }
                return;  // read error
            }
            buf.append(tmp, static_cast<std::size_t>(n));
            // Body phase: a token bucket. The deadline is the base grace
            // plus credit earned from the CUMULATIVE body bytes, so the
            // ms conversion truncates at most once over the whole body
            // (not per read -- a stream of sub-millisecond-credit reads
            // would otherwise earn nothing). Clamp to now + grace so a
            // burst cannot bank time; a client sustaining the floor stays
            // pinned at the clamp, one below it falls behind and trips.
            if (head_seen && cfg_.min_ingest_bytes_per_sec > 0) {
                body_bytes += static_cast<std::size_t>(n);
                body_deadline =
                    body_start +
                    std::chrono::milliseconds(cfg_.head_deadline_ms) +
                    std::chrono::milliseconds(
                        static_cast<long long>(body_bytes) * 1000 /
                        cfg_.min_ingest_bytes_per_sec);
                const auto cap =
                    clock::now() +
                    std::chrono::milliseconds(cfg_.head_deadline_ms);
                if (body_deadline > cap) {
                    body_deadline = cap;
                }
            }
        }
    }
}

bool Server::write_buffered_response(int fd, const ServerResponse& res,
                                     bool head_request, bool keep,
                                     Sent* sent) {
    Response r;
    r.status = res.status;
    r.headers = res.headers;
    r.body = res.body;
    std::string out, werr;
    if (!write_response(r, head_request, keep, out, werr)) {
        // A framing/unsafe header from the handler: answer 500 and close.
        write_status_response(fd, head_request, 500, false);
        if (sent != nullptr) {
            *sent = {500, status_body_bytes(500, head_request)};
        }
        return false;
    }
    if (sent != nullptr) {
        *sent = {res.status, head_request ? 0 : res.body.size()};
    }
    return write_all_deadline(fd, out, wake_r_, cfg_.write_deadline_ms,
                              stopping_);
}

void Server::record(std::string_view path, int status,
                    std::uint64_t req_bytes, std::uint64_t resp_bytes,
                    std::chrono::steady_clock::time_point start) {
    HttpMetrics* m = cfg_.metrics.get();
    if (m == nullptr) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    m->record(m->route(path), status, req_bytes, resp_bytes,
              ns > 0 ? static_cast<std::uint64_t>(ns) : 0);
}

bool Server::handle_request(int fd, const Request& req,
                            const RequestContext& ctx, bool keep,
                            std::chrono::steady_clock::time_point start) {
    const std::uint64_t req_bytes = req.body.size();
    ServerResponse res;
    try {
        handler_(req, res, ctx);
    } catch (...) {
        // Last resort (i#243): an exception that escapes a handler must
        // not end the process. Answer 500 and close the connection.
        write_status_response(fd, req.is_head, 500, false);
        record(req.path, 500, req_bytes, status_body_bytes(500, req.is_head),
               start);
        return false;
    }

    if (res.provider) {
        Response head;
        head.status = res.status;
        head.headers = res.headers;
        std::string out, werr;
        if (!write_chunked_head(head, keep, out, werr)) {
            // Handler set a framing/unsafe header: answer 500 and close.
            write_status_response(fd, req.is_head, 500, false);
            record(req.path, 500, req_bytes,
                   status_body_bytes(500, req.is_head), start);
            return false;
        }
        if (!write_all_deadline(fd, out, wake_r_, cfg_.write_deadline_ms,
                                stopping_)) {
            record(req.path, res.status, req_bytes, 0, start);
            return false;
        }
        if (req.is_head) {
            // RFC 9110: a HEAD response carries the headers a GET would
            // (Transfer-Encoding included) but NO body -- do not run the
            // provider or write any chunk, or the client reads them as
            // the next response and the keep-alive stream desyncs.
            record(req.path, res.status, req_bytes, 0, start);
            return keep;
        }
        ServerSink sink(fd, wake_r_, cfg_.write_deadline_ms, stopping_);
        bool threw = false;
        // The head is already out, so no 500 is possible: close without
        // the terminating chunk, which the client sees as a truncated
        // stream (i#243). The 200 alone would hide the failure, so it is
        // logged and counted too (i#980).
        const auto failed = [&](const char* why) {
            threw = true;
            std::fprintf(stderr,
                         "locus-server: %s %s: the stream failed after its "
                         "head: %s\n",
                         req.method.c_str(), req.path.c_str(), why);
            if (HttpMetrics* m = cfg_.metrics.get()) {
                m->stream_failed(m->route(req.path));
            }
        };
        try {
            res.provider(sink);
        } catch (const std::exception& e) {
            failed(e.what());
        } catch (...) {
            failed("unknown exception");
        }
        if (!threw) {
            sink.done();  // terminating chunk (idempotent if the handler did)
        }
        record(req.path, res.status, req_bytes, sink.bytes(), start);
        return !threw && sink.ok() && keep;
    }

    Sent sent;
    const bool ok = write_buffered_response(fd, res, req.is_head, keep, &sent);
    record(req.path, sent.status, req_bytes, sent.body_bytes, start);
    return ok && keep;
}

bool Server::write_status_response(int fd, bool head_request, int status,
                                   bool keep) {
    Response r;
    r.status = status;
    r.set_content(status_error_body(status), "application/json");
    std::string out, werr;
    if (!write_response(r, head_request, keep, out, werr)) {
        return false;
    }
    return write_all_deadline(fd, out, wake_r_, cfg_.write_deadline_ms,
                              stopping_);
}

}  // namespace locus::http
