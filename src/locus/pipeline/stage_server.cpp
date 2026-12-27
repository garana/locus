#include "locus/pipeline/stage_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "locus/http/loop_connection.hpp"
#include "locus/http/metrics_text.hpp"
#include "locus/pipeline/message.hpp"
#include "locus/pipeline/resolver.hpp"
#include "locus/pipeline/stage_executor.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/poller.hpp"
#include "locus/sys/sha256.hpp"

namespace locus::pipeline {

namespace {

// @returns true if `host` is a numeric IPv4 or IPv6 literal (so it can be
// dialed without a name lookup). The async dial (issue 39) needs a numeric
// address: with a resolver a hostname is pre-resolved, but with no
// resolver a non-numeric entry can never be dialed on the mux path.
// (resolver.cpp has the same check, but in an unnamed namespace -- not
// reachable here, so it is two inet_pton calls either way.)
bool is_numeric_ip(const std::string& host) {
    in_addr a4;
    in6_addr a6;
    return ::inet_pton(AF_INET, host.c_str(), &a4) == 1 ||
           ::inet_pton(AF_INET6, host.c_str(), &a6) == 1;
}

// i#851: puts `allow` in the kernel on a listening socket, at start and
// on each reload; the check at accept stays. Logs when it cannot.
void kernel_allow(int fd, const std::vector<Cidr>& allow) {
    if (fd >= 0 && !attach_allow_filter(fd, allow)) {
        std::fprintf(stderr,
                     "serve_stage: --allow applies at accept only (the "
                     "kernel refused the filter)\n");
    }
}

// Accepts one allowed input connection on listen_fd, logging (and
// dropping) peers outside `allow`, and, when `key` is not empty
// (blocking mode only), peers that fail the handshake. @returns the
// fd, or -1 if accept fails.
int accept_allowed(int listen_fd, const std::vector<Cidr>& allow,
                   const std::string& key = {}, int hs_timeout_ms = 0) {
    for (;;) {
        std::string peer;
        const int fd = accept_one(listen_fd, &peer);
        if (fd < 0) {
            return -1;
        }
        if (!ip_allowed(peer, allow)) {
            std::fprintf(stderr,
                         "serve_stage: refused connection from %s "
                         "(not in --allow)\n",
                         peer.c_str());
            ::close(fd);
            continue;
        }
        if (!key.empty() && !handshake_accept(fd, key, hs_timeout_ms)) {
            std::fprintf(stderr,
                         "serve_stage: refused connection from %s "
                         "(failed the key handshake)\n",
                         peer.c_str());
            ::close(fd);
            continue;
        }
        return fd;
    }
}

// Connects to one live downstream from `pool`, round-robin starting at
// *cursor so successive sessions spread across the replicas. Each sweep
// tries every host once, in order, and uses the first that accepts (an
// established connection is the health check, so a dead replica is
// skipped). A sweep that finds none live counts as one failed attempt;
// per the reconnect policy it then waits reconnect_wait_ms and sweeps
// again (no backoff). On success *cursor is left just past the chosen
// host. @returns the fd, or -1 if it gives up (reconnect_attempts
// sweeps). Precondition: `pool` is non-empty (the `% n` below divides
// by pool.size()); serve_stage guarantees this before calling.
int connect_pool(const std::vector<HostPort>& pool, std::size_t* cursor,
                 const StageConn& conn) {
    const std::size_t n = pool.size();
    assert(n > 0 && "connect_pool requires a non-empty pool");
    for (int sweep = 1;; ++sweep) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t idx = (*cursor + k) % n;
            const HostPort& hp = pool[idx];
            // With a resolver, turn a hostname into a cached IP first so
            // the dial does not pay a getaddrinfo (its DNS round-trip)
            // each time. An empty result (unresolved or a primed-but-
            // not-yet-filled name) is treated like an unreachable
            // replica: skip it and sweep on. Without a resolver,
            // connect_to resolves the host itself, as before.
            std::string target = hp.host;
            if (conn.resolver != nullptr) {
                target = conn.resolver->resolve(hp.host);
                if (target.empty()) {
                    if (n > 1) {
                        std::fprintf(stderr,
                                     "serve_stage: downstream %s "
                                     "unresolved, trying next in pool\n",
                                     hp.host.c_str());
                    }
                    continue;
                }
            }
            const int fd =
                connect_to(target, hp.port, conn.connect_timeout_ms);
            if (fd >= 0 && !conn.key.empty() &&
                !handshake_connect(fd, conn.key,
                                   conn.handshake_timeout_ms)) {
                // A peer without the key is not a usable replica.
                std::fprintf(stderr,
                             "serve_stage: downstream %s:%d failed the key "
                             "handshake\n",
                             hp.host.c_str(), hp.port);
                ::close(fd);
                continue;
            }
            if (fd >= 0) {
                *cursor = (idx + 1) % n;  // next session starts here
                return fd;
            }
            if (n > 1) {
                std::fprintf(stderr,
                             "serve_stage: downstream %s:%d unreachable, "
                             "trying next in pool\n",
                             hp.host.c_str(), hp.port);
            }
        }
        if (conn.reconnect_attempts > 0 &&
            sweep >= conn.reconnect_attempts) {
            std::fprintf(stderr,
                         "serve_stage: no live downstream in a pool of "
                         "%zu after %d sweep(s)\n",
                         n, sweep);
            return -1;
        }
        std::fprintf(stderr,
                     "serve_stage: no live downstream, retrying in "
                     "%d ms\n",
                     conn.reconnect_wait_ms);
        std::this_thread::sleep_for(
            std::chrono::milliseconds(conn.reconnect_wait_ms));
    }
}

// Puts `fd` in non-blocking mode so the event loop can drain it with
// recv() without a slow or partial-frame peer stalling every other
// session. @returns false if the fcntl calls fail.
bool set_nonblocking(int fd) {
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0) {
        return false;
    }
    return ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
}

// Flags for send() on the downstream: MSG_NOSIGNAL on Linux so a write
// to a closed peer returns EPIPE instead of raising SIGPIPE. macOS has
// no MSG_NOSIGNAL but connect_to sets SO_NOSIGPIPE on the fd, so 0 is
// safe there.
#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

using Clock = std::chrono::steady_clock;

// One live session the mux loop multiplexes: an accepted upstream fd,
// the downstream fd dialed for it, this session's own KV sequence, a
// buffer holding the bytes of a not-yet-complete INPUT frame (so a frame
// split across reads is reassembled), and a buffer of OUTPUT bytes not
// yet accepted by the downstream (so a stalled downstream parks its
// backlog here instead of blocking the whole loop). `out_watched` is
// true while out_fd is registered for write-readiness -- only while
// outbuf has unsent bytes. The first `out_off` bytes of outbuf are
// already sent (send_pending); the unsent ones are outbuf.size() -
// out_off.
struct MuxSession {
    int in_fd = -1;
    int out_fd = -1;
    // issue 68 downstream pool: out_key is the resolved "ip:port" of
    // out_fd (the bucket this fd returns to on a clean session end);
    // last_request_id is the most recent request_id forwarded, echoed in
    // the SESSION_END sent when the fd is pooled (the receiver resets by
    // fd, but the id keeps the wire legible / future-proof).
    std::string out_key;
    std::uint64_t last_request_id = 0;
    kv::PagedKvCache::Seq seq;
    std::string inbuf;
    std::string outbuf;
    std::size_t out_off = 0;
    bool out_watched = false;
    // Async-step state (executor seam, i#24 increment 1). A session has
    // at most one step in flight on the executor at a time (the loop
    // submits the next frame only on the previous completion), which is
    // what keeps ordering free. Teardown is deferred so the executor is
    // never holding this session's seq when it is freed: on a drop the
    // session is marked `cancelled` and kept alive (fds open, entry in
    // the map) until its KV release completes.
    bool in_flight = false;   // a step is queued/running on the executor
    bool cancelled = false;   // dropped; being torn down
    bool resetting = false;   // SESSION_END: release KV, then REUSE the fd
    bool releasing = false;   // a release has been submitted
    bool eof = false;         // in_fd hit EOF/error; finish when idle
    bool read_error = false;  // that EOF was a socket error (unclean)
    bool clean_end = true;    // recorded cleanliness for the release
    // Which executor this session is pinned to (index into `executors`).
    // Fixed at accept for KV locality; its steps and release route here.
    std::size_t exec = 0;
    // Async downstream dial (issue 39). While `connecting`, the downstream
    // is a non-blocking connect(2) in progress: out_fd (>= 0) is registered
    // for kWrite and bounded by dial_deadline, OR out_fd == -1 meaning the
    // last sweep exhausted the pool and we wait until retry_at to start the
    // next sweep. No step is submitted while connecting. dial_cursor walks
    // the pool (seeded by the round-robin cursor), dial_tried counts
    // entries attempted in the current sweep, dial_sweeps counts full
    // passes against conn.reconnect_attempts.
    bool connecting = false;
    std::size_t dial_cursor = 0;
    std::size_t dial_tried = 0;
    int dial_sweeps = 0;
    Clock::time_point dial_deadline = Clock::time_point::max();
    Clock::time_point retry_at = Clock::time_point::max();
    // i#849 handshake, when the loop has a key. `key` is this session's
    // copy (the handshake objects view it; a reload may replace the
    // loop's). Input: hs_in sent its hello at accept; until `in_authed`
    // the first kAnswerBytes of inbuf are the answer, not a frame, and
    // hs_deadline bounds the wait. Downstream: `out_fresh` marks a new
    // dial (a pooled fd passed already); after its connect completes,
    // `out_hs` keeps `connecting` true while hs_out reads the hello into
    // hs_buf, sends the answer (`hs_answered`) and reads the proof, all
    // within dial_deadline.
    std::string key;
    // Appended to out_key for the idle pool: a downstream that passed the
    // handshake under one key is reused only by sessions with that key
    // (a reload may change it). Empty without a key.
    std::string pool_tag;
    std::optional<HandshakeServer> hs_in;
    bool in_authed = true;
    Clock::time_point hs_deadline = Clock::time_point::max();
    bool out_fresh = false;
    bool out_hs = false;
    bool hs_answered = false;
    std::optional<HandshakeClient> hs_out;
    std::string hs_buf;
    // i#854: when input bytes last arrived, and when the session last
    // stopped waiting on a step or a dial. With a partial frame in inbuf
    // and nothing in flight, the frame timeout counts from the later of
    // the two, so a frame begun during a long step is not dropped as the
    // step ends.
    Clock::time_point last_input = Clock::now();
    Clock::time_point idle_since = Clock::now();
};

// A pipe whose ends close on destruction. The executor's completion
// wake pipe is held in one of these, declared BEFORE the executor so it
// destructs AFTER it: the executor's destructor writes a wake byte per
// queued release while draining, so the write fd must still be open (and
// its number not yet reusable by another thread -- e.g. the Resolver's
// DNS thread opening sockets) until the executor is gone.
struct WakePipe {
    int r = -1;
    int w = -1;
    ~WakePipe() {
        if (r >= 0) ::close(r);
        if (w >= 0) ::close(w);
    }
};

/** i#22: serve_stage_mux's counters since the loop started. */
struct StageStats {
    std::uint64_t sessions_accepted = 0;
    std::uint64_t sessions_dropped = 0;   /**< ended on an error. */
    std::uint64_t steps = 0;              /**< frames sent downstream. */
    std::uint64_t bytes_in = 0;
    std::uint64_t bytes_out = 0;
    std::uint64_t downstream_dials = 0;   /**< connects started. */
    std::uint64_t downstream_reused = 0;  /**< pooled fds checked out. */
    std::uint64_t dial_failures = 0;      /**< one pool entry failed. */
    std::uint64_t dial_retry_waits = 0;   /**< a whole sweep failed. */
};

/** The live state the /metrics page shows next to the counters. */
struct StageGauges {
    std::size_t sessions_active = 0;
    std::size_t downstream_idle = 0;  /**< pooled for reuse. */
    std::vector<PeerInfo> peers;
};

/**
 * Renders the stage's Prometheus text. Peers are grouped by role and
 * address, since several sessions may share one downstream: the gauge
 * counts their connections and the RTT is the largest of them.
 */
std::string render_stage_metrics(
    const StageStats& st, const StageGauges& g,
    const std::vector<std::pair<std::string, std::string>>& labels) {
    using http::MetricsText;
    MetricsText m(labels);
    m.counter("locus_stage_sessions_accepted_total",
              "Upstream connections accepted.", st.sessions_accepted);
    m.counter("locus_stage_sessions_dropped_total",
              "Sessions ended by an error (peer, frame or downstream).",
              st.sessions_dropped);
    m.gauge("locus_stage_sessions_active", "Sessions being served.",
            g.sessions_active);
    m.counter("locus_stage_tokens_total",
              "Frames run through the stage and sent downstream (one "
              "token each).",
              st.steps);
    m.counter("locus_stage_bytes_in_total", "Bytes read from upstreams.",
              st.bytes_in);
    m.counter("locus_stage_bytes_out_total", "Bytes sent downstream.",
              st.bytes_out);
    m.counter("locus_stage_downstream_dials_total",
              "Downstream connects started.", st.downstream_dials);
    m.counter("locus_stage_downstream_reused_total",
              "Pooled downstream connections reused.",
              st.downstream_reused);
    m.counter("locus_stage_downstream_connect_failures_total",
              "Downstream connects that failed or timed out.",
              st.dial_failures);
    m.counter("locus_stage_downstream_retry_waits_total",
              "Waits after every downstream in the pool failed.",
              st.dial_retry_waits);
    m.gauge("locus_stage_downstream_idle",
            "Downstream connections pooled for reuse.", g.downstream_idle);

    struct Peer {
        std::uint64_t conns = 0;
        std::optional<double> rtt_s;
    };
    std::map<std::pair<std::string, std::string>, Peer> by_peer;
    std::uint64_t connecting = 0;
    for (const PeerInfo& p : g.peers) {
        if (p.connecting) {
            ++connecting;
            continue;
        }
        const char* role =
            p.role == PeerInfo::Role::kUpstream ? "upstream" : "downstream";
        Peer& e = by_peer[{role, p.address}];
        ++e.conns;
        if (p.rtt) {
            const double s = p.rtt->rtt_us / 1e6;
            e.rtt_s = e.rtt_s ? std::max(*e.rtt_s, s) : s;
        }
    }
    m.gauge("locus_stage_downstream_connecting",
            "Downstream connects in progress.", connecting);
    m.family("locus_stage_peer_connections",
             "Open connections per peer.", "gauge");
    for (const auto& [key, e] : by_peer) {
        m.value("locus_stage_peer_connections",
                MetricsText::label("role", key.first) + "," +
                    MetricsText::label("peer", key.second),
                e.conns);
    }
    m.family("locus_stage_peer_rtt_seconds",
             "The kernel's smoothed TCP RTT per peer (the largest over "
             "its connections).",
             "gauge");
    for (const auto& [key, e] : by_peer) {
        if (e.rtt_s) {
            m.value("locus_stage_peer_rtt_seconds",
                    MetricsText::label("role", key.first) + "," +
                        MetricsText::label("peer", key.second),
                    *e.rtt_s);
        }
    }
    return m.text();
}

}  // namespace

int send_pending(int fd, std::string& buf, std::size_t& off,
                 SendCounts& counts) {
    while (off < buf.size()) {
        const ssize_t n =
            ::send(fd, buf.data() + off, buf.size() - off, kSendFlags);
        if (n > 0) {
            counts.bytes += static_cast<std::uint64_t>(n);
            off += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            // Past half: move the tail (shorter than what was sent
            // since the last move) to the front, once.
            if (off > buf.size() / 2) {
                counts.moved += buf.size() - off;
                ++counts.compactions;
                buf.erase(0, off);
                off = 0;
            }
            return 1;
        }
        return -1;
    }
    buf.clear();  // keeps the capacity for the next frame
    off = 0;
    return 0;
}

bool serve_stage(PipelineStage& stage, int listen_fd,
                 const std::vector<Cidr>& allow,
                 const std::vector<HostPort>& downstreams,
                 const StageConn& conn, const StageReload& reload) {
    if (downstreams.empty()) {
        std::fprintf(stderr, "serve_stage: empty downstream pool\n");
        ::close(listen_fd);
        return false;
    }
    // Live, mutable copies so a hot reload (SIGHUP) can refresh the
    // allowlist, pool and policy between sessions without disturbing the
    // caller's originals.
    std::vector<Cidr> allow_live = allow;
    std::vector<HostPort> pool_live = downstreams;
    StageConn conn_live = conn;

    int served = 0;
    bool all_clean = true;   // any session ended abnormally?
    std::size_t cursor = 0;  // round-robin position in the pool

    // Event loop: watch the listener (and the reload wake pipe, if any)
    // for readiness rather than blocking in accept(), the foundation of
    // the multi-worker serving model (DESIGN.md i#24).
    sys::Poller poller;
    poller.add(listen_fd);
    if (reload.wake_fd >= 0) {
        poller.add(reload.wake_fd);
    }
    std::vector<sys::Poller::Event> events;
    kernel_allow(listen_fd, allow_live);

    for (;;) {
        // Wait for the next peer. A SIGHUP handler sets reload.flag and
        // writes reload.wake_fd; the poll returns and the reload is
        // applied before this session starts. Because the written byte
        // stays readable (level-triggered), a SIGHUP delivered in the
        // check-then-wait window is still pending and wakes the poll, so
        // an idle stage reloads promptly -- no lost-wakeup race. A reload
        // that arrives mid-session lands here, at the next boundary.
        for (;;) {
            if (reload.flag != nullptr && *reload.flag != 0 &&
                reload.apply) {
                *reload.flag = 0;  // clear first: a signal during apply
                                   // re-fires and is caught next loop
                reload.apply(allow_live, pool_live, conn_live);
                kernel_allow(listen_fd, allow_live);
            }
            const int pr = poller.wait(events, -1);
            if (pr < 0) {
                ::close(listen_fd);
                return false;  // poll error
            }
            bool listen_ready = false;
            for (const auto& ev : events) {
                if (ev.fd == reload.wake_fd) {
                    char buf[64];  // drain the (non-blocking) wake pipe
                    while (::read(reload.wake_fd, buf, sizeof(buf)) > 0) {
                    }
                    if (reload.stop != nullptr &&
                        reload.stop->load(std::memory_order_acquire)) {
                        ::close(listen_fd);
                        return false;  // stopped by request (i#1865)
                    }
                } else if (ev.fd == listen_fd) {
                    listen_ready = true;
                }
            }
            // Apply a reload the wakeup signaled before accepting, so the
            // new session uses the fresh config.
            if (reload.flag != nullptr && *reload.flag != 0 &&
                reload.apply) {
                continue;
            }
            if (listen_ready) {
                break;  // a peer is pending, accept will not block
            }
            // Woke only for a reload with no peer: loop to re-wait.
        }

        // Automatic reconnect: each session re-accepts a fresh input
        // and re-dials the downstream, so a dropped peer (detected by
        // keepalive, or a clean EOF) is recovered by serving the next
        // connection rather than exiting. Per the terminal-kTimeout
        // contract, a session that ends always tears its fds down (in
        // stage.run) and we re-accept -- never re-read a dead fd.
        const int in_fd = accept_allowed(listen_fd, allow_live,
                                         conn_live.key,
                                         conn_live.handshake_timeout_ms);
        if (in_fd < 0) {
            ::close(listen_fd);
            return false;  // accept failed (listener broken)
        }
        set_keepalive(in_fd, conn_live.keepalive_idle_s,
                      conn_live.keepalive_intvl_s,
                      conn_live.keepalive_count);
        if (conn_live.recv_timeout_ms > 0) {
            set_recv_timeout(in_fd, conn_live.recv_timeout_ms);
        }

        const int out_fd = connect_pool(pool_live, &cursor, conn_live);
        if (out_fd < 0) {
            ::close(in_fd);
            ::close(listen_fd);
            return false;  // no live downstream within the budget
        }
        set_keepalive(out_fd, conn_live.keepalive_idle_s,
                      conn_live.keepalive_intvl_s,
                      conn_live.keepalive_count);

        stage.reset();  // fresh KV state for this session's sequence
        if (!stage.run(in_fd, out_fd)) {  // closes in_fd and out_fd
            all_clean = false;
            std::fprintf(stderr,
                         "serve_stage: session ended abnormally; "
                         "re-accepting\n");
        }
        ++served;
        if (conn_live.serve_sessions > 0 &&
            served >= conn_live.serve_sessions) {
            ::close(listen_fd);
            return all_clean;  // false if any session ended abnormally
        }
    }
}

bool serve_stage(PipelineStage& stage, int listen_fd,
                 const std::vector<Cidr>& allow,
                 const std::string& downstream_host,
                 int downstream_port, const StageConn& conn) {
    return serve_stage(stage, listen_fd, allow,
                       {{downstream_host, downstream_port}}, conn);
}

bool serve_stage_mux(PipelineStage& stage, int listen_fd,
                     const std::vector<Cidr>& allow,
                     const std::vector<HostPort>& downstreams,
                     const StageConn& conn, const StageReload& reload,
                     std::size_t max_batch) {
    std::vector<PipelineStage*> one{&stage};
    return serve_stage_mux(one, listen_fd, allow, downstreams, conn,
                           reload, max_batch);
}

namespace {

/**
 * serve_stage_mux's loop (i#1032): its state as members and each of its
 * steps as a member function, where they were one function's locals
 * and lambdas. The members keep the locals' names and order: `sessions`
 * before `exec_wake` before `executors`, so the executors, destroyed
 * first, drain their queued releases while the seqs and the wake pipe
 * still exist. One object serves one serve_stage_mux call, on its
 * thread.
 */
class MuxServer {
  public:
    MuxServer(const StageConn& conn, const StageReload& reload,
              int listen_fd, const std::vector<Cidr>& allow,
              const std::vector<HostPort>& downstreams)
        : reload(reload),
          listen_fd(listen_fd),
          allow_live(allow),
          pool_live(downstreams),
          conn_live(conn),
          metrics_fd(conn.metrics_fd),
          metrics_path(conn.metrics_path),
          metrics_labels(conn.metrics_labels) {}
    MuxServer(const MuxServer&) = delete;
    MuxServer& operator=(const MuxServer&) = delete;

    /**
     * Watches the listener, the reload wake and the executors' wake pipe,
     * and starts one executor per stage.
     * @returns false, with listen_fd closed, when the pipe cannot be made
     *     or the listener cannot be made non-blocking.
     */
    bool start(const std::vector<PipelineStage*>& stages,
               std::size_t max_batch) {
        // Non-blocking (i#1675): an accept after a refused peer, or of a
        // connection reset in the backlog, returns EAGAIN instead of
        // blocking the loop until another peer connects.
        if (!set_nonblocking(listen_fd)) {
            ::close(listen_fd);
            return false;
        }
        poller.add(listen_fd);
        if (reload.wake_fd >= 0) {
            poller.add(reload.wake_fd);
        }
        {
            int fds[2];
            if (::pipe(fds) != 0) {
                ::close(listen_fd);
                return false;
            }
            exec_wake.r = fds[0];
            exec_wake.w = fds[1];
        }
        set_nonblocking(exec_wake.r);
        set_nonblocking(exec_wake.w);
        poller.add(exec_wake.r);
        executors.reserve(stages.size());
        // K executors: each gets a share of the cores of its own (i#45),
        // so their loops do not serialize on one pool and a lone request
        // still fans out. The shares split the performance cores where the
        // CPU has tiers (a matvec share on an efficiency core holds back
        // the whole loop, as mt_fanout notes), else all cores; the first
        // `cores % K` executors take one more. One executor keeps the
        // process-wide pool.
        const std::size_t k = stages.size();
        for (std::size_t i = 0; i < k; ++i) {
            executors.push_back(std::make_unique<StageExecutor>(
                *stages[i], exec_wake.w, max_batch,
                sys::ThreadPool::share_threads(i, k)));
        }
        exec_load.assign(stages.size(), 0);
        in_floats = stages[0]->input_floats();
        if (conn_live.on_peers && conn_live.peer_report_ms > 0) {
            next_report = Clock::now();
        }
        if (metrics_fd >= 0) {
            set_nonblocking(metrics_fd);
            poller.add(metrics_fd);
        }
        kernel_allow(listen_fd, allow_live);  // --allow covers metrics too
        kernel_allow(metrics_fd, allow_live);
        return true;
    }

  private:
    // i#854: when a session's partial frame times out, or max() when it
    // has none: frames are pumped whenever no step is in flight and the
    // dial is done, so bytes left in inbuf then are part of one frame.
    Clock::time_point frame_deadline(const MuxSession& s) const {
        if (conn_live.frame_timeout_ms <= 0 || s.cancelled ||
            !s.in_authed || s.in_flight || s.connecting || s.resetting ||
            s.inbuf.empty()) {
            return Clock::time_point::max();
        }
        return std::max(s.last_input, s.idle_since) +
               std::chrono::milliseconds(conn_live.frame_timeout_ms);
    }

    // Pushes as much of `s.outbuf` to the downstream as it will take
    // without blocking, keeping frame order. Starts watching out_fd for
    // write-readiness when bytes remain and stops once drained.
    // @returns 0 fully flushed, 1 partial (bytes still pending), -1 the
    //     downstream errored and the session must be dropped.
    int flush_out(MuxSession& s) {
        SendCounts sent;
        const int r = send_pending(s.out_fd, s.outbuf, s.out_off, sent);
        stats.bytes_out += sent.bytes;
        if (r < 0) {
            return -1;  // EPIPE / ECONNRESET etc: downstream is gone
        }
        if (r == 1) {
            if (!s.out_watched) {
                poller.add(s.out_fd, sys::Poller::Dir::kWrite);
                s.out_watched = true;
            }
            return 1;  // backpressured; resume on the writable event
        }
        if (s.out_watched) {
            poller.remove(s.out_fd);  // nothing left to send
            s.out_watched = false;
        }
        return 0;
    }

    // issue 68: hand a session's downstream fd to the idle pool for reuse
    // (keyed by its resolved ip:port) instead of closing it -- but ONLY
    // when the stream is clean. Pooling must be on, the dial complete
    // (not mid-connect), the inbound end clean, AND a best-effort
    // SESSION_END must drain the write side COMPLETELY: a short write or
    // a dead peer leaves a partial/desynced frame that would poison the
    // next user (the probe cannot catch a mid-frame-but-alive socket), so
    // that case closes. out_index is erased before the fd is pooled-or-
    // closed (fd numbers recycle), and out_fd is cleared after any
    // push_back. Loop-thread-only, like the pool itself.
    void release_downstream(MuxSession& s) {
        if (s.out_fd < 0) {
            return;  // dropped mid-dial: no downstream to release
        }
        if (s.out_watched) {
            poller.remove(s.out_fd);
            s.out_watched = false;
        }
        bool pooled = false;
        if (conn_live.downstream_idle_max > 0 && !s.connecting &&
            s.clean_end) {
            // SESSION_END echoes the last forwarded request_id (the
            // receiver resets by fd; the id keeps the wire legible).
            // flush_out: 0 = fully drained (poolable), 1 = backpressured
            // (re-watched, partial), -1 = peer gone.
            encode(make_session_end(s.last_request_id), s.outbuf);
            const int fr = flush_out(s);
            if (s.out_watched) {  // fr == 1 re-added the write watch; undo
                poller.remove(s.out_fd);
                s.out_watched = false;
            }
            out_index.erase(s.out_fd);
            std::vector<int>& bucket = pool_idle[s.out_key + s.pool_tag];
            if (fr == 0 && static_cast<int>(bucket.size()) <
                               conn_live.downstream_idle_max) {
                bucket.push_back(s.out_fd);  // clean + frame-aligned
                pooled = true;
            }
        } else {
            out_index.erase(s.out_fd);
        }
        if (!pooled) {
            ::close(s.out_fd);  // off / unclean / short write / gone / cap
        }
        s.out_fd = -1;
    }

    // Frees a torn-down session once its KV release has completed on the
    // executor (so the executor is no longer touching its seq): drop its
    // fds and map entries and count it. Called only from a release
    // completion.
    void free_session(int fd) {
        auto it = sessions.find(fd);
        if (it == sessions.end()) {
            return;
        }
        MuxSession& s = *it->second;
        poller.remove(s.in_fd);
        // issue 68: pool the downstream fd for a future (cross-client)
        // session instead of closing it, when the stream is clean; this
        // also handles the out_watch removal and out_index erase.
        release_downstream(s);
        ::close(s.in_fd);
        if (!s.clean_end) {
            all_clean = false;
        }
        --exec_load[s.exec];  // this executor has one fewer live session
        ++completed;
        sessions.erase(it);
    }

    // Begins tearing a session down (EOF, error, decode/step/write
    // failure). Never frees it here -- the executor may hold its seq.
    // Stops watching its fds, records cleanliness, and routes the KV
    // release through the executor; if a step is in flight the release is
    // deferred to that step's completion (the no-release-under-a-running-
    // step rule). free_session runs when the release completes.
    void begin_drop(MuxSession& s, bool clean) {
        if (s.cancelled) {
            return;  // already tearing down
        }
        s.cancelled = true;
        s.clean_end = clean;
        if (!clean) {
            ++stats.sessions_dropped;
        }
        poller.remove(s.in_fd);
        if (s.out_watched) {
            poller.remove(s.out_fd);
            s.out_watched = false;
        }
        if (!s.in_flight && !s.releasing) {
            executors[s.exec]->submit_release(s.in_fd, &s.seq);
            s.releasing = true;
        }
    }

    // Issue 76: a SESSION_END frame ended the sequence but the peer is
    // keeping the connection open to reuse it. Release this session's KV
    // seq (so the next sequence starts clean) but KEEP in_fd; on the
    // release completion reset_session re-initializes the slot for the
    // next request_id. Only reached from pump, which decodes a frame only
    // when !in_flight, so no step holds the seq and the release submits
    // now. The session stays pinned to its executor (the FIFO release
    // rule holds; exec_load is unchanged -- the session is still live).
    void begin_reset(MuxSession& s) {
        if (s.cancelled || s.resetting) {
            return;
        }
        s.resetting = true;
        poller.remove(s.in_fd);  // pause input until the slot is reset
        if (s.out_watched) {
            poller.remove(s.out_fd);
            s.out_watched = false;
        }
        if (!s.in_flight && !s.releasing) {
            executors[s.exec]->submit_release(s.in_fd, &s.seq);
            s.releasing = true;
        }
    }

    // Issue 39: drive this session's NON-BLOCKING downstream dial. Tries
    // pool entries from s.dial_cursor within the current sweep, advancing
    // past each that fails synchronously, until one connect is in progress
    // (out_fd registered for kWrite, bounded by dial_deadline) -- or the
    // sweep is exhausted, when it either waits (retry_at) before the next
    // sweep or, once dial_sweeps hits reconnect_attempts, drops the session
    // (per-session, NEVER fatal to the loop). The caller must have closed
    // and deregistered any previous out_fd before calling.
    void try_dial(MuxSession& s) {
        const std::size_t n = pool_live.size();
        for (;;) {
            if (s.dial_tried >= n) {
                ++s.dial_sweeps;
                if (conn_live.reconnect_attempts > 0 &&
                    s.dial_sweeps >= conn_live.reconnect_attempts) {
                    std::fprintf(stderr,
                                 "serve_stage_mux: session dropped: "
                                 "downstream pool exhausted after %d "
                                 "sweeps\n",
                                 s.dial_sweeps);
                    s.connecting = false;
                    s.out_fd = -1;
                    begin_drop(s, false);
                    return;
                }
                // Wait reconnect_wait_ms before the next sweep WITHOUT a
                // blocking sleep: the deadline is folded into poller.wait.
                ++stats.dial_retry_waits;
                s.dial_tried = 0;
                s.out_fd = -1;
                s.connecting = true;
                s.dial_deadline = Clock::time_point::max();
                s.retry_at =
                    Clock::now() +
                    std::chrono::milliseconds(conn_live.reconnect_wait_ms);
                return;
            }
            const HostPort& hp = pool_live[s.dial_cursor];
            // Resolve a hostname to a cached IP (as connect_pool does) so
            // the dial gets a numeric address and issues no blocking DNS.
            // With no resolver, pass the host through: it dials only if
            // already numeric, else dial_start returns -1 and this entry is
            // treated as failed. (The mux path thus wants a resolver or
            // numeric pool entries; the CLI always sets one.)
            const std::string ip =
                conn_live.resolver != nullptr
                    ? conn_live.resolver->resolve(hp.host)
                    : hp.host;
            const std::string key = ip + ":" + std::to_string(hp.port);
            // issue 68: before dialing fresh, reuse an idle downstream
            // pooled for this RESOLVED address. Probe each candidate with
            // a non-blocking MSG_PEEK: a peer that closed while the fd sat
            // idle shows readable (recv 0) or errors, and >0 would mean
            // unexpected inbound bytes on a frame-aligned link -- any of
            // those is stale, so close it and try the next. EAGAIN means
            // alive; we adopt it as an in-progress connect (register for
            // write) so the normal connect-success path finishes it, which
            // keeps reuse and fresh-dial on one completion path. A stale
            // entry degrades to a fresh dial, never a failure. The probe
            // cannot see a FIN-less dead peer (we never read out_fd); TCP
            // keepalive, re-applied here, is that failure detector.
            //
            // DEPENDS on the issue 39 phase dispatch: the completion
            // handler keys on s.connecting, NOT on ev.writable. A pooled
            // fd that died between the probe and this adoption arrives
            // error=1/writable=0 on epoll; keying on connecting still
            // dispatches it, connect_result returns the errno, and
            // fail_dial redials -- so "stale pooled fd -> fresh dial" holds
            // by construction, and SO_ERROR is a second liveness check for
            // an RST that lands in the probe->writable window. If that
            // dispatch is ever changed back to keying on ev.writable, a
            // reused-but-dead fd would never resolve and the loop would
            // spin: pooling breaks silently. Keep the phase dispatch.
            if (!ip.empty() && conn_live.downstream_idle_max > 0) {
                auto pit = pool_idle.find(key + s.pool_tag);
                if (pit != pool_idle.end()) {
                    while (!pit->second.empty()) {
                        const int pfd = pit->second.back();
                        pit->second.pop_back();
                        char probe = 0;
                        const ssize_t pk = ::recv(
                            pfd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                        if (pk < 0 &&
                            (errno == EAGAIN || errno == EWOULDBLOCK)) {
                            set_keepalive(pfd, conn_live.keepalive_idle_s,
                                          conn_live.keepalive_intvl_s,
                                          conn_live.keepalive_count);
                            s.out_fd = pfd;
                            s.out_key = key;
                            s.out_fresh = false;  // handshake done already
                            s.connecting = true;
                            poller.add(pfd, sys::Poller::Dir::kWrite);
                            s.out_watched = true;
                            out_index[pfd] = s.in_fd;
                            s.dial_deadline =
                                conn_live.connect_timeout_ms > 0
                                    ? Clock::now() +
                                          std::chrono::milliseconds(
                                              conn_live.connect_timeout_ms)
                                    : Clock::time_point::max();
                            s.retry_at = Clock::time_point::max();
                            ++stats.downstream_reused;
                            return;
                        }
                        ::close(pfd);  // FIN / unexpected data / error
                    }
                }
            }
            ++s.dial_tried;
            const int fd = ip.empty() ? -1 : dial_start(ip, hp.port);
            s.dial_cursor = (s.dial_cursor + 1) % n;
            if (fd >= 0) {
                set_keepalive(fd, conn_live.keepalive_idle_s,
                              conn_live.keepalive_intvl_s,
                              conn_live.keepalive_count);
                s.out_fd = fd;
                s.out_key = key;
                s.out_fresh = true;
                s.connecting = true;
                poller.add(fd, sys::Poller::Dir::kWrite);
                s.out_watched = true;
                out_index[fd] = s.in_fd;
                s.dial_deadline =
                    conn_live.connect_timeout_ms > 0
                        ? Clock::now() +
                              std::chrono::milliseconds(
                                  conn_live.connect_timeout_ms)
                        : Clock::time_point::max();
                s.retry_at = Clock::time_point::max();
                ++stats.downstream_dials;
                return;
            }
            // Synchronous failure (refused / unparseable / a hostname with
            // no resolver): advance to the next entry in this sweep.
            ++stats.dial_failures;
        }
    }

    // The current dial failed -- synchronously (dial_start == -1, handled
    // inside try_dial) OR asynchronously: an error/hangup event on out_fd,
    // or dial_deadline elapsing with no event at all (a blackholed address
    // emits none). Close and deregister the in-progress fd, then continue
    // the sweep. One path for every failure shape (issue 39 Gap 2).
    void fail_dial(MuxSession& s) {
        ++stats.dial_failures;
        s.out_hs = false;  // i#849: the next entry starts a new handshake
        s.hs_answered = false;
        s.hs_out.reset();
        s.hs_buf.clear();
        if (s.out_fd >= 0) {
            if (s.out_watched) {
                poller.remove(s.out_fd);
                s.out_watched = false;
            }
            out_index.erase(s.out_fd);  // before close: fd numbers recycle
            ::close(s.out_fd);
            s.out_fd = -1;
        }
        try_dial(s);
    }

    // Submits this session's next buffered frame to the executor if it
    // is idle -- one step in flight per session, which keeps ordering
    // free. A malformed frame tears the session down.
    void pump(MuxSession& s) {
        // Gate on `connecting`: a step's output goes to the downstream, so
        // there is nothing to compute until the dial completes. Buffered
        // input waits in inbuf and is pumped on connect (issue 39).
        if (s.connecting || s.in_flight || s.cancelled || !s.in_authed) {
            return;
        }
        // i#459: a reset connection dials its next downstream only once
        // the next sequence sends something (reset_session no longer
        // dials), so the dial meets the peer that sequence talks to.
        if (s.out_fd < 0) {
            if (!s.inbuf.empty()) {
                try_dial(s);
            }
            return;
        }
        Message in;
        std::string err;
        // i#854: a frame longer than one activation is refused from its
        // length prefix, before the rest of it is buffered.
        const Decode d = decode(s.inbuf, in, err, in_floats);
        if (d == Decode::kIncomplete) {
            return;
        }
        if (d == Decode::kError) {
            std::fprintf(stderr,
                         "serve_stage_mux: session dropped: "
                         "malformed frame: %s\n",
                         err.c_str());
            begin_drop(s, false);
            return;
        }
        if (in.type == MsgType::kSessionEnd) {
            // End of this sequence on a kept-open connection: reset the
            // slot for the next request_id rather than compute anything.
            begin_reset(s);
            return;
        }
        // issue 68: remember the id we forwarded so the SESSION_END we
        // later send when pooling this downstream echoes it (the receiver
        // resets by fd; the id keeps the wire legible). Read before the
        // move.
        s.last_request_id = in.request_id;
        executors[s.exec]->submit_step(s.in_fd, &s.seq, std::move(in));
        s.in_flight = true;
    }

    // After recv or a step completion: if the peer is gone and the
    // session is idle (no step in flight, no complete frame left -- pump
    // would have taken it), tear it down. Clean iff it closed at a frame
    // boundary (nothing half-read) and the socket did not error.
    void maybe_finish(MuxSession& s) {
        // Also gate on `connecting`, for the same reason pump() does: a
        // frame read while the dial is still in flight stays in inbuf
        // (pump is a no-op), so in_flight is false, and finishing here
        // would drop the session and discard that frame -- breaking the
        // "a client that half-closes still gets its answer" rule below.
        // Deferring cannot hang: dial_deadline / retry_at /
        // reconnect_attempts bound the dial, and try_dial drops the
        // session once the pool is exhausted. The connect-success branch
        // re-runs pump() then maybe_finish() in that order, so a frame
        // buffered mid-dial is delivered first and the EOF honored after.
        if (s.eof && !s.in_flight && !s.cancelled && !s.connecting) {
            // A peer that left before the handshake ended is unclean.
            begin_drop(s,
                       s.in_authed && !s.read_error && s.inbuf.empty());
        }
    }

    // The downstream is ready for frames (connected, and through the
    // handshake when there is a key): stop watching it and run the input
    // buffered while the dial was in flight.
    void dial_done(MuxSession& s) {
        s.connecting = false;
        s.idle_since = Clock::now();  // the frame clock starts
        s.dial_deadline = Clock::time_point::max();
        if (s.out_watched) {
            poller.remove(s.out_fd);  // nothing to flush yet
            s.out_watched = false;
        }
        pump(s);          // process any input buffered mid-dial
        maybe_finish(s);  // or finish if the peer already left
    }

    // i#849: the input's handshake answer is complete in inbuf. Sends the
    // proof and lets frames through, then starts the downstream dial; a
    // wrong answer drops the session. @returns false when it dropped.
    bool check_answer(MuxSession& s) {
        const auto proof = s.hs_in->on_answer(
            std::string_view(s.inbuf).substr(0, kAnswerBytes));
        if (!proof ||
            ::send(s.in_fd, proof->data(), proof->size(), kSendFlags) !=
                static_cast<ssize_t>(proof->size())) {
            std::fprintf(stderr,
                         "serve_stage_mux: refused connection from %s "
                         "(failed the key handshake)\n",
                         peer_address(s.in_fd).c_str());
            begin_drop(s, false);
            return false;
        }
        s.inbuf.erase(0, kAnswerBytes);
        s.in_authed = true;
        s.hs_in.reset();
        s.hs_deadline = Clock::time_point::max();
        try_dial(s);  // as an accept without a key does
        return true;
    }

    // Issue 76: re-initialize a session slot after its KV release, on a
    // SESSION_END (not a drop), so the SAME connection serves the next
    // request_id. Keeps in_fd and the executor pin; closes the downstream
    // (the next sequence re-dials -- pooling it is the dial side, i#68)
    // and clears all per-sequence state to the fresh-session defaults.
    // Not counted as completed and leaves exec_load untouched: the
    // session is continuing, not finishing. Runs only from a release
    // completion, so the executor is done with the old seq.
    void reset_session(MuxSession& s) {
        // issue 68: pool the downstream fd for this connection's NEXT
        // sequence instead of closing it. release_downstream stops
        // watching it, erases out_index, sends SESSION_END and either
        // pools or closes it, and sets out_fd = -1. (begin_reset already
        // cleared out_watched; pump dials for the next sequence on its
        // first bytes, and that dial may check this very fd back out of
        // the pool: same-connection reuse.)
        release_downstream(s);
        s.outbuf.clear();
        s.out_off = 0;
        s.seq = kv::PagedKvCache::Seq{};  // old blocks freed by the release
        s.in_flight = false;
        s.releasing = false;
        s.resetting = false;
        s.cancelled = false;
        s.eof = false;
        s.read_error = false;
        s.clean_end = true;
        s.connecting = false;
        s.dial_tried = 0;
        s.dial_sweeps = 0;
        s.dial_deadline = Clock::time_point::max();
        s.retry_at = Clock::time_point::max();
        poller.add(s.in_fd);  // resume reading the next sequence
        // Same empty-pool hazard the accept path guards (see there): a
        // reload can empty pool_live after this connection was accepted,
        // and the `% pool_live.size()` below is a divide by zero -- SIGFPE
        // on x86-64, a silent reconnect-forever livelock on arm64. With no
        // downstream to dial, drop the session rather than reach it. The
        // seq was just reset above, so begin_drop releases an empty seq.
        if (pool_live.empty()) {
            std::fprintf(stderr, "serve_stage_mux: session dropped: no "
                                 "downstream configured\n");
            begin_drop(s, false);
            return;
        }
        s.dial_cursor = cursor;  // round-robin seed, as at accept
        cursor = (cursor + 1) % pool_live.size();
        // i#459: no dial here. pump dials once the next sequence sends
        // its first bytes; dialing now would reach whatever listens at
        // that moment (for a last stage, a driver that has just exited
        // or the next one, before any of its sessions exists), and on a
        // pooled fd it would reuse a peer that may already be gone.
        // decode() already consumed the SESSION_END frame (message.cpp
        // erases it on kComplete), so this pump sees only the NEXT
        // sequence's buffered bytes -- not SESSION_END again, which would
        // cycle release/reset forever.
        pump(s);      // dial for any already-buffered next-sequence bytes
    }

    // i#21: the live peers, read on this thread when a report (or a
    // /metrics request, i#22) is due.
    std::vector<PeerInfo> collect_peers() const {
        std::vector<PeerInfo> peers;
        for (const auto& [ifd, sp] : sessions) {
            const MuxSession& s = *sp;
            if (s.cancelled) {
                continue;
            }
            peers.push_back({PeerInfo::Role::kUpstream, peer_address(ifd),
                             false, tcp_rtt(ifd)});
            if (s.connecting) {
                peers.push_back(
                    {PeerInfo::Role::kDownstream, "", true, std::nullopt});
            } else if (s.out_fd >= 0) {
                peers.push_back({PeerInfo::Role::kDownstream,
                                 peer_address(s.out_fd), false,
                                 tcp_rtt(s.out_fd)});
            }
        }
        return peers;
    }
    void report_peers() { conn_live.on_peers(collect_peers()); }

    // i#22: GET /metrics, a LoopConnection's handler: it reads the loop's
    // own state, so it needs no locks.
    void metrics_handler(const http::Request& req, http::Response& res) {
        if (req.path != metrics_path) {
            res.status = 404;
            res.set_content("not found\n", "text/plain");
            return;
        }
        if (req.method != "GET" && !req.is_head) {
            res.status = 405;
            res.set_header("Allow", "GET, HEAD");
            res.set_content("method not allowed\n", "text/plain");
            return;
        }
        StageGauges g;
        for (const auto& [gfd, gsp] : sessions) {
            (void)gfd;
            g.sessions_active += gsp->cancelled ? 0 : 1;
        }
        for (const auto& [key, bucket] : pool_idle) {
            (void)key;
            g.downstream_idle += bucket.size();
        }
        g.peers = collect_peers();
        res.set_content(render_stage_metrics(stats, g, metrics_labels),
                        "text/plain; version=0.0.4");
    }
    // Applies a LoopConnection's Next to its fd's registration.
    void metrics_next(int fd, http::LoopConnection::Next n) {
        switch (n) {
            case http::LoopConnection::Next::kRead:
            case http::LoopConnection::Next::kIdle:  // async replies only
                poller.modify(fd, sys::Poller::Dir::kRead);
                break;
            case http::LoopConnection::Next::kWrite:
                poller.modify(fd, sys::Poller::Dir::kWrite);
                break;
            case http::LoopConnection::Next::kClose:
                poller.remove(fd);
                ::close(fd);
                metrics_conns.erase(fd);
                break;
        }
    }
    // Accepts every pending scraper (the listener is non-blocking). The
    // page lists every peer's address, so --allow covers this port too.
    void metrics_accept() {
        for (;;) {
            std::string peer;
            const int fd = accept_one(metrics_fd, &peer);
            if (fd < 0) {
                return;  // EAGAIN, or an aborted connect: try next wake
            }
            if (!ip_allowed(peer, allow_live)) {
                std::fprintf(stderr,
                             "serve_stage: refused metrics connection from "
                             "%s (not in --allow)\n",
                             peer.c_str());
                ::close(fd);
                continue;
            }
            if (metrics_conns.size() >= kMaxMetricsConns ||
                !set_nonblocking(fd)) {
                ::close(fd);
                continue;
            }
            metrics_conns.emplace(
                fd, std::make_unique<http::LoopConnection>(
                        fd, http::LoopConfig{},
                        [this](const http::Request& req,
                               http::Response& res) {
                            metrics_handler(req, res);
                        }));
            poller.add(fd);
        }
    }
  public:
    /**
     * Serves until serve_sessions sessions have ended, the listener
     * breaks or the poll fails, then shuts down.
     * @returns Whether every session ended cleanly; false too on a broken
     *     listener or a poll error.
     */
    bool run() {
        for (;;) {
            const int pr = poller.wait(events, wait_timeout());
            if (pr < 0) {
                result = false;
                break;  // poll error
            }
            if (next_report != Clock::time_point::max() &&
                Clock::now() >= next_report) {
                report_peers();
                next_report = Clock::now() + std::chrono::milliseconds(
                                                 conn_live.peer_report_ms);
            }

            bool listen_ready = false;
            bool metrics_ready = false;
            for (const auto& ev : events) {
                on_event(ev, listen_ready, metrics_ready);
            }
            fire_timers();
            metrics_timeouts();
            resume_listener();
            if (metrics_ready) {
                metrics_accept();
            }

            // Stop once enough sessions have ended (freed, i.e. their KV
            // released). Checked after the whole batch so a drop reached
            // from any event -- input, downstream flush, or a completion
            // -- counts.
            if (conn_live.serve_sessions > 0 &&
                completed >= conn_live.serve_sessions) {
                result = all_clean;
                break;
            }
            if (stop_requested) {
                result = false;
                break;  // StageReload::stop (i#1865): live sessions drop
            }

            apply_reload();
            if (listen_ready) {
                const Accept a = accept_session();
                if (a == Accept::kBroken) {
                    result = false;
                    break;  // listener broken
                }
                if (a == Accept::kDone) {
                    result = all_clean;
                    break;
                }
            }
        }
        shutdown();
        return result;
    }

  private:
    // Wait only until the nearest pending dial timer fires (a connect
    // timeout for an in-progress dial, or a between-sweeps retry), so
    // those bound without a blocking sleep; -1 (forever) when none are
    // pending. Issue 39. A due peer report (i#21) bounds it too.
    int wait_timeout() const {
        Clock::time_point earliest =
            std::min(next_report, listen_paused_until);
        for (const auto& [efd, esp] : sessions) {
            (void)efd;
            const MuxSession& s = *esp;
            if (!s.in_authed && !s.cancelled) {
                earliest = std::min(earliest, s.hs_deadline);
            }
            earliest = std::min(earliest, frame_deadline(s));
            if (!s.connecting || s.cancelled) {
                continue;
            }
            const Clock::time_point d =
                s.out_fd >= 0 ? s.dial_deadline : s.retry_at;
            if (d < earliest) {
                earliest = d;
            }
        }
        for (const auto& [mfd, mc] : metrics_conns) {
            (void)mfd;
            earliest = std::min(earliest, mc->deadline());
        }
        int timeout = -1;
        if (earliest != Clock::time_point::max()) {
            const Clock::time_point now = Clock::now();
            if (earliest <= now) {
                timeout = 0;  // due now; never pass -1 for a fired timer
            } else {
                // Round UP (duration_cast truncates, which would wake a
                // tick early every iteration until the timer fires).
                const auto ms =
                    std::chrono::ceil<std::chrono::milliseconds>(earliest -
                                                                 now)
                        .count();
                timeout = ms > std::numeric_limits<int>::max()
                              ? std::numeric_limits<int>::max()
                              : static_cast<int>(ms);
            }
        }
        return timeout;
    }

    // One poller event: the reload wake, executor completions, a
    // listener (flagged, then served after the batch), a scraper, a
    // downstream fd or a session's input.
    void on_event(const sys::Poller::Event& ev, bool& listen_ready,
                  bool& metrics_ready) {
        if (reload.wake_fd >= 0 && ev.fd == reload.wake_fd) {
            char buf[64];  // drain the (non-blocking) wake pipe
            while (::read(reload.wake_fd, buf, sizeof(buf)) > 0) {
            }
            if (reload.stop != nullptr &&
                reload.stop->load(std::memory_order_acquire)) {
                stop_requested = true;  // run() returns after the batch
            }
            return;
        }
        if (ev.fd == exec_wake.r) {
            on_completions();
            return;
        }
        if (ev.fd == listen_fd) {
            listen_ready = true;  // accept after the session fds
            return;
        }
        if (metrics_fd >= 0 && ev.fd == metrics_fd) {
            metrics_ready = true;  // after the batch, as listen_ready
            return;
        }
        if (const auto mit = metrics_conns.find(ev.fd);
            mit != metrics_conns.end()) {
            metrics_next(ev.fd, mit->second->on_event(ev));
            return;
        }
        // An event on a downstream (out) fd.
        if (const auto oit = out_index.find(ev.fd); oit != out_index.end()) {
            const auto sit = sessions.find(oit->second);
            if (sit != sessions.end()) {
                on_downstream(*sit->second);
            }
            return;
        }
        // A session input fd. A missing entry means already gone.
        auto it = sessions.find(ev.fd);
        if (it == sessions.end()) {
            return;
        }
        MuxSession& s = *it->second;
        if (s.cancelled) {
            return;  // torn down; ignore a late event
        }
        on_input(s);
    }

    // The executor finished one or more jobs. Drain the wake pipe and ALL
    // completions (level-triggered: one wake may cover several), then act
    // on each.
    void on_completions() {
        // Read THEN drain -- the order is deliberate, not
        // interchangeable. A completion that lands after the
        // drain keeps its wake byte in the pipe, so the next poll
        // wakes and drains again (at worst a spurious wake). The
        // reverse (drain then read) is a lost-wakeup: a
        // completion arriving between them writes a byte that the
        // read then swallows, leaving its result in done_ with
        // nothing left to wake on.
        char buf[64];
        while (::read(exec_wake.r, buf, sizeof(buf)) > 0) {
        }
        comps.clear();
        for (auto& ex : executors) {
            ex->drain(comps);  // one wake may cover any executor
        }
        for (auto& c : comps) {
            auto cit = sessions.find(c.session);
            if (cit == sessions.end()) {
                continue;  // already freed (should not happen)
            }
            if (c.is_release) {
                // resetting AND not cancelled: a drop that raced a
                // reset must win (free, not resurrect). Unreachable
                // today -- begin_reset unwatches the fds and
                // early-returns on cancelled, so nothing drops a
                // resetting session -- but the guard removes the
                // class rather than relying on that.
                if (cit->second->resetting && !cit->second->cancelled) {
                    reset_session(*cit->second);  // reuse the fd
                } else {
                    free_session(c.session);  // erases the session
                }
                continue;
            }
            MuxSession& s = *cit->second;
            s.in_flight = false;
            s.idle_since = Clock::now();  // the frame clock starts
            if (s.cancelled) {
                // Dropped mid-step: the step is done with the seq,
                // so release it now and discard the output.
                if (!s.releasing) {
                    executors[s.exec]->submit_release(s.in_fd, &s.seq);
                    s.releasing = true;
                }
                continue;
            }
            if (!c.ok) {
                std::fprintf(stderr,
                             "serve_stage_mux: session dropped: "
                             "%s\n",
                             c.err.c_str());
                begin_drop(s, false);
                continue;
            }
            // Send the output downstream, then submit the next
            // buffered frame (or finish if the peer already left).
            ++stats.steps;
            encode(c.out, s.outbuf);
            if (flush_out(s) < 0) {
                std::fprintf(stderr,
                             "serve_stage_mux: session dropped: "
                             "downstream write failed\n");
                begin_drop(s, false);
                continue;
            }
            pump(s);
            maybe_finish(s);
        }
    }

    // An event on session s's downstream fd: its dial's handshake, the
    // dial resolving, or a parked flush resuming.
    void on_downstream(MuxSession& s) {
        if (s.connecting && s.out_hs) {
            // i#849: the dial's handshake. Read no more than the
            // field needs; the downstream sends nothing after it.
            const std::size_t want =
                s.hs_answered ? kProofBytes : kHelloBytes;
            bool gone = false;
            while (s.hs_buf.size() < want) {
                char buf[kHelloBytes + kProofBytes];
                const ssize_t n =
                    ::recv(s.out_fd, buf, want - s.hs_buf.size(), 0);
                if (n > 0) {
                    s.hs_buf.append(buf, static_cast<std::size_t>(n));
                    continue;
                }
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                gone = !(n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
                break;
            }
            if (s.hs_buf.size() < want) {
                if (gone) {
                    fail_dial(s);  // closed or errored mid-way
                }
                return;  // the rest arrives later
            }
            if (!s.hs_answered) {
                const auto answer = s.hs_out->on_hello(s.hs_buf);
                if (!answer ||
                    ::send(s.out_fd, answer->data(), answer->size(),
                           kSendFlags) !=
                        static_cast<ssize_t>(answer->size())) {
                    std::fprintf(stderr,
                                 "serve_stage_mux: downstream %s "
                                 "sent no valid handshake\n",
                                 s.out_key.c_str());
                    fail_dial(s);
                    return;
                }
                s.hs_answered = true;
                s.hs_buf.clear();
                return;  // wait for the proof
            }
            if (!s.hs_out->on_proof(s.hs_buf)) {
                std::fprintf(stderr,
                             "serve_stage_mux: downstream %s does "
                             "not hold the key\n",
                             s.out_key.c_str());
                fail_dial(s);
                return;
            }
            s.out_hs = false;
            s.hs_answered = false;
            s.hs_out.reset();
            s.hs_buf.clear();
            dial_done(s);
            return;
        }
        if (s.connecting) {
            // The dial resolved. Dispatch on the PHASE, never on
            // ev.writable: the Poller suppresses writable when
            // error is set (sys/poller.cpp; tested at
            // test_poller.cpp "never reports a refused connect as
            // writable"), so a FAILED non-blocking connect lands as
            // writable=false / error=true. Keying on writable would
            // never fire on failure, the errored fd would stay
            // registered, and -- level-triggered -- the loop would
            // spin at 100% CPU. Any event here means "dial done";
            // read SO_ERROR exactly once.
            const int cerr = connect_result(s.out_fd);
            if (cerr == 0 && !s.key.empty() && s.out_fresh) {
                // i#849: connected; now wait for the hello. The
                // handshake gets its own deadline.
                poller.modify(s.out_fd, sys::Poller::Dir::kRead);
                s.out_hs = true;
                s.hs_out.emplace(s.key);
                s.dial_deadline =
                    Clock::now() +
                    std::chrono::milliseconds(conn_live.handshake_timeout_ms);
            } else if (cerr == 0) {
                dial_done(s);
            } else {
                fail_dial(s);  // try the next pool entry
            }
            return;
        }
        // Not connecting: a parked flush resumes on writability.
        if (flush_out(s) < 0) {
            std::fprintf(stderr,
                         "serve_stage_mux: session dropped: "
                         "downstream write failed\n");
            begin_drop(s, false);
        }
    }

    // Input on session s's upstream fd.
    void on_input(MuxSession& s) {
        // Drain every available byte into the frame buffer. read()==0
        // (clean EOF) or -1 with a non-retriable errno is the only
        // portable "peer gone" signal (sys::Poller contract); the
        // flags are hints and buffered bytes are processed first.
        for (;;) {
            char buf[4096];
            // i#849: before the answer checks out, read no more than
            // the answer (a peer without the key gets no buffer); a
            // client sends nothing past it until it has the proof.
            const std::size_t want =
                s.in_authed ? sizeof(buf)
                            : std::min(sizeof(buf),
                                       kAnswerBytes - s.inbuf.size());
            if (want == 0) {
                break;  // the answer is in: check it first
            }
            const ssize_t n = ::recv(s.in_fd, buf, want, 0);
            if (n > 0) {
                stats.bytes_in += static_cast<std::uint64_t>(n);
                s.inbuf.append(buf, static_cast<std::size_t>(n));
                s.last_input = Clock::now();
                continue;
            }
            if (n == 0) {
                s.eof = true;  // clean EOF
                break;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;  // drained all that was ready
            }
            s.eof = true;
            s.read_error = true;  // e.g. ECONNRESET
            break;
        }
        if (s.eof) {
            // Nothing more to read; stop the level-triggered EOF from
            // re-firing while a step is still in flight.
            poller.remove(s.in_fd);
        }
        if (!s.in_authed && s.inbuf.size() >= kAnswerBytes &&
            !check_answer(s)) {
            return;
        }
        // Submit the next frame if idle, then (once idle with the
        // peer gone) tear down. The drop is honored only AFTER the
        // buffered frame is submitted, so a client that sends its last
        // frame and half-closes still gets its answer.
        pump(s);
        maybe_finish(s);
    }

    // Fire elapsed dial timers (also runs on a pure-timeout wake). A
    // connecting session whose dial_deadline passed is a blackholed
    // address that emitted no event -> treat as a failed entry; one
    // whose retry_at passed is due for its next sweep. fail_dial /
    // try_dial may begin_drop, which does NOT erase from `sessions`
    // (teardown defers to the release completion), so iterating is
    // safe. Issue 39.
    void fire_timers() {
        const Clock::time_point now = Clock::now();
        for (auto& [tfd, tsp] : sessions) {
            (void)tfd;
            MuxSession& s = *tsp;
            if (!s.in_authed && !s.cancelled && now >= s.hs_deadline) {
                std::fprintf(stderr,
                             "serve_stage_mux: session dropped: no "
                             "handshake answer within %d ms\n",
                             conn_live.handshake_timeout_ms);
                begin_drop(s, false);
                continue;
            }
            if (now >= frame_deadline(s)) {
                std::fprintf(stderr,
                             "serve_stage_mux: session dropped: a "
                             "frame stalled for %d ms\n",
                             conn_live.frame_timeout_ms);
                begin_drop(s, false);
                continue;
            }
            if (!s.connecting || s.cancelled) {
                continue;
            }
            if (s.out_fd >= 0) {
                if (s.dial_deadline != Clock::time_point::max() &&
                    now >= s.dial_deadline) {
                    fail_dial(s);  // connect timed out (no event came)
                }
            } else if (s.retry_at != Clock::time_point::max() &&
                       now >= s.retry_at) {
                s.retry_at = Clock::time_point::max();
                try_dial(s);  // start the next sweep
            }
        }
    }

    // i#22: time out stalled scrapers (collected first: a close erases
    // from the map). New ones are accepted after this.
    void metrics_timeouts() {
        if (metrics_conns.empty()) {
            return;
        }
        const Clock::time_point now = Clock::now();
        std::vector<int> due;
        for (const auto& [mfd, mc] : metrics_conns) {
            if (mc->deadline() <= now) {
                due.push_back(mfd);
            }
        }
        for (const int mfd : due) {
            metrics_next(mfd, metrics_conns.at(mfd)->on_timeout());
        }
    }

    // Apply a pending reload before accepting, so a new session uses the
    // fresh allowlist/pool/policy. Running sessions keep theirs.
    void apply_reload() {
        if (reload.flag == nullptr || *reload.flag == 0 || !reload.apply) {
            return;
        }
        *reload.flag = 0;
        const std::string old_key = conn_live.key;
        reload.apply(allow_live, pool_live, conn_live);
        kernel_allow(listen_fd, allow_live);
        kernel_allow(metrics_fd, allow_live);
        if (conn_live.key != old_key) {
            // The idle downstreams passed under the old key; new
            // sessions would never take them (pool_tag), so close
            // them now rather than hold them.
            for (auto& [pkey, bucket] : pool_idle) {
                (void)pkey;
                for (const int pfd : bucket) {
                    ::close(pfd);
                }
            }
            pool_idle.clear();
        }
    }

    /** What an accept leaves the loop to do. */
    enum class Accept {
        kOk,      // serving on
        kDone,    // the drop at accept met serve_sessions
        kBroken,  // the listener broke
    };

    // Drops a session at accept, for a cause that no dial can fix (no
    // downstream, or none dialable). Count it like any ended session so
    // serve_sessions still bounds the loop, and stop here if met (the
    // normal check at the top of the loop would otherwise not run until
    // the next wakeup).
    Accept drop_at_accept(int in_fd, const char* why) {
        std::fprintf(stderr, "serve_stage_mux: session dropped: %s\n", why);
        ::close(in_fd);
        all_clean = false;
        ++stats.sessions_dropped;
        ++completed;
        if (conn_live.serve_sessions > 0 &&
            completed >= conn_live.serve_sessions) {
            return Accept::kDone;
        }
        return Accept::kOk;
    }

    /** Stops watching the listener for kAcceptPauseMs (i#1675): out of
     *  fds, the pending connection stays in the backlog and a
     *  level-triggered poll would report it at once again. */
    void pause_listener() {
        if (listen_watched) {
            poller.remove(listen_fd);
            listen_watched = false;
        }
        listen_paused_until =
            Clock::now() + std::chrono::milliseconds(sys::kAcceptPauseMs);
    }

    /** Watches the listener again once its pause is over. */
    void resume_listener() {
        if (!listen_watched && Clock::now() >= listen_paused_until) {
            poller.add(listen_fd);
            listen_watched = true;
            listen_paused_until = Clock::time_point::max();
        }
    }

    /** @returns Why a new connection is closed at accept, or nullptr:
     *  max_sessions live, or max_pending before the key handshake. */
    const char* over_cap() const {
        if (conn_live.max_sessions > 0 &&
            sessions.size() >=
                static_cast<std::size_t>(conn_live.max_sessions)) {
            return "--max-sessions";
        }
        if (conn_live.key.empty() || conn_live.max_pending <= 0) {
            return nullptr;
        }
        std::size_t pending = 0;
        for (const auto& [fd, s] : sessions) {
            (void)fd;
            pending += !s->in_authed && !s->cancelled ? 1 : 0;
        }
        return pending >= static_cast<std::size_t>(conn_live.max_pending)
                   ? "--max-pending"
                   : nullptr;
    }

    // Accepts what the backlog holds, up to kAcceptBurst connections per
    // wakeup (the listener is non-blocking and level-triggered, so a
    // longer backlog fires again). A failed accept() stops the loop only
    // when the listener itself is broken (i#1675).
    Accept accept_session() {
        constexpr int kAcceptBurst = 16;
        for (int i = 0; i < kAcceptBurst; ++i) {
            std::string peer;
            const int in_fd = accept_one(listen_fd, &peer);
            if (in_fd < 0) {
                const int err = errno;
                if (err == EAGAIN || err == EWOULDBLOCK) {
                    return Accept::kOk;  // the backlog is empty
                }
                if (err == EBADF || err == EINVAL || err == ENOTSOCK ||
                    err == EFAULT) {
                    return Accept::kBroken;
                }
                if (sys::accept_out_of_room(err)) {
                    std::fprintf(stderr,
                                 "serve_stage_mux: accept: %s; not "
                                 "accepting for %d ms\n",
                                 std::strerror(err), sys::kAcceptPauseMs);
                    pause_listener();
                    return Accept::kOk;
                }
                // ECONNABORTED (a peer reset before accept), EPROTO,
                // EPERM (a firewall rule), and the network errors Linux
                // passes on from the pending connection: that one is
                // gone, the next may be fine.
                continue;
            }
            if (!ip_allowed(peer, allow_live)) {
                std::fprintf(stderr,
                             "serve_stage: refused connection from %s "
                             "(not in --allow)\n",
                             peer.c_str());
                ::close(in_fd);
                continue;
            }
            if (const char* cap = over_cap(); cap != nullptr) {
                // Logged at the 1st, 2nd, 4th, 8th... refusal, so a
                // flood does not flood the log.
                ++cap_refused;
                if ((cap_refused & (cap_refused - 1)) == 0) {
                    std::fprintf(stderr,
                                 "serve_stage_mux: closed a connection from "
                                 "%s at %s (%llu so far)\n",
                                 peer.c_str(), cap,
                                 static_cast<unsigned long long>(
                                     cap_refused));
                }
                ::close(in_fd);
                continue;
            }
            const Accept a = start_session(in_fd);
            if (a != Accept::kOk) {
                return a;
            }
        }
        return Accept::kOk;
    }

    // A new session on an accepted, allowed connection. Each session
    // dials its own downstream and gets its own KV sequence.
    Accept start_session(int in_fd) {
        ++stats.sessions_accepted;
        set_keepalive(in_fd, conn_live.keepalive_idle_s,
                      conn_live.keepalive_intvl_s, conn_live.keepalive_count);
        // in_fd non-blocking so recv() drains without blocking. The
        // downstream dial is non-blocking and poll-driven (issue 39):
        // the loop never stalls on connect(2), so a slow or unreachable
        // downstream no longer delays accepting or serving others.
        if (!set_nonblocking(in_fd)) {
            // This connection only, not the listener: counted as an
            // ended session, so serve_sessions still bounds the loop.
            return drop_at_accept(in_fd, "cannot make it non-blocking");
        }
        // A SIGHUP can replace pool_live wholesale, and build_runtime
        // accepts a config with no downstream directives, so the pool
        // can be empty here even though the initial one was not. Drop
        // the session (there is nothing to dial) rather than fall into
        // the `% pool_live.size()` below. That modulo is not merely a
        // divide by zero: on x86-64 it raises SIGFPE and the stage
        // dies, but on arm64 (UDIV by zero yields 0) it silently gives
        // 0, falls into try_dial with an empty pool, and with the
        // default reconnect_attempts == 0 retries forever -- the
        // server livelocks and never returns. Same permanent-misconfig-
        // at-accept shape as the no-resolver case; per-session, not
        // fatal (a later reload may restore the pool). Reachable ONLY
        // with a resolver set: without one, the no-numeric-entry check
        // below already catches an empty pool vacuously, so only the
        // resolver-configured path (what the CLI always uses) reaches
        // the modulo -- which is why its test must install a resolver.
        if (pool_live.empty()) {
            return drop_at_accept(in_fd, "no downstream configured");
        }
        // Permanent misconfiguration, caught once at accept rather
        // than rediscovered each sweep: with no resolver the dial
        // needs numeric pool entries (issue 39). If none is numeric
        // the session can never connect, so drop it now with a cause-
        // specific message instead of burning reconnect_attempts x
        // reconnect_wait_ms and reporting it as a generic timeout.
        // Per-session, not fatal: a reload may add a resolver.
        if (conn_live.resolver == nullptr) {
            bool any_numeric = false;
            for (const auto& hp : pool_live) {
                if (is_numeric_ip(hp.host)) {
                    any_numeric = true;
                    break;
                }
            }
            if (!any_numeric) {
                return drop_at_accept(in_fd,
                                      "no downstream is a numeric address "
                                      "and no resolver is configured");
            }
        }
        auto s = std::make_unique<MuxSession>();
        s->in_fd = in_fd;
        // Pin to the least-loaded executor (fewest live sessions;
        // ties to the lowest index) so load spreads across the CPU
        // lanes and the session's KV stays in that executor's cache.
        // This pin is fixed for the session's life, and that is a
        // CORRECTNESS requirement, not only a locality one: the
        // no-release-under-a-running-step rule holds because a seq's
        // release is FIFO-ordered behind its step in the SAME
        // executor's single queue. Migrating a live session to
        // another executor would let a release on one executor run
        // concurrently with an in-flight step on another for the same
        // seq -- the use-after-free that rule exists to prevent. So
        // do not rebalance a live session, however tempting for load.
        std::size_t best = 0;
        for (std::size_t i = 1; i < exec_load.size(); ++i) {
            if (exec_load[i] < exec_load[best]) {
                best = i;
            }
        }
        s->exec = best;
        ++exec_load[best];
        // Seed the round-robin dial start (load-balance across the
        // pool), then start the non-blocking dial. The session is in
        // the map first so a pool-exhausted drop during the initial
        // dial resolves through the normal release path.
        s->dial_cursor = cursor;
        cursor = (cursor + 1) % pool_live.size();
        // i#849: with a key, greet the peer and dial only once it
        // answers (check_answer), so a stranger never makes this
        // stage dial. A fresh socket takes the 24 bytes at once.
        s->key = conn_live.key;
        bool greeted = true;
        if (!s->key.empty()) {
            // A one-way tag of the key, never the key (a log may
            // print the pool's names).
            s->pool_tag =
                "|key:" + sys::to_hex(sys::sha256(s->key)).substr(0, 16);
            s->hs_in.emplace(s->key);
            s->in_authed = false;
            s->hs_deadline =
                Clock::now() +
                std::chrono::milliseconds(conn_live.handshake_timeout_ms);
            const std::string& hello = s->hs_in->hello();
            greeted =
                ::send(in_fd, hello.data(), hello.size(), kSendFlags) ==
                static_cast<ssize_t>(hello.size());
        }
        poller.add(in_fd);  // watch upstream for input immediately
        auto emplaced = sessions.emplace(in_fd, std::move(s));
        MuxSession& ns = *emplaced.first->second;
        if (!greeted) {
            begin_drop(ns, false);  // the peer is already gone
        } else if (ns.in_authed) {
            try_dial(ns);  // registers out_fd (connecting)
        }
        return Accept::kOk;
    }

    // The loop is done: close the scrapers, route every live session's KV
    // release through its executor, close the idle downstreams and the
    // listener.
    void shutdown() {
        for (const auto& [mfd, mc] : metrics_conns) {
            (void)mc;
            ::close(mfd);  // the listener itself is the caller's
        }
        metrics_conns.clear();
        if (metrics_fd >= 0) {
            poller.remove(metrics_fd);
        }

        // Shutdown. The executor still owns every live seq, so route each
        // remaining session's KV release through it (FIFO after any
        // in-flight step) rather than touching the stage here. Close the
        // fds now but leave the MuxSession objects alive: the executor's
        // destructor -- which runs when this MuxServer is destroyed,
        // BEFORE `sessions`, since it is declared after it -- drains
        // those queued releases, resetting the seqs; then `sessions`
        // frees the objects.
        for (auto& [fd, sp] : sessions) {
            (void)fd;
            if (!sp->releasing) {
                executors[sp->exec]->submit_release(sp->in_fd, &sp->seq);
                sp->releasing = true;
            }
            ::close(sp->in_fd);
            ::close(sp->out_fd);
        }
        // issue 68: close every downstream still parked in the idle pool.
        // These have no live session, so there is no KV to release; just
        // close the sockets (the peer sees EOF and tears down its side).
        // Note the lifetime this implies: with conn.serve_sessions set
        // (the test path), a pooled connection is closed HERE, when the
        // loop exits, rather than when the pool would otherwise evict it
        // -- so a pooled fd outlives the session that pooled it but not
        // the serve loop.
        for (auto& [key, bucket] : pool_idle) {
            (void)key;
            for (const int pfd : bucket) {
                ::close(pfd);
            }
        }
        ::close(listen_fd);
        // exec_wake closes itself (WakePipe dtor), AFTER the executor's
        // destructor has drained its release backlog -- so its write fd
        // stays valid (and its number unreusable) throughout that drain.
    }

    // The caller's arguments (they outlive this object).
    const StageReload& reload;
    const int listen_fd;

    // Live, mutable copies so a hot reload (SIGHUP) can refresh the
    // allowlist, pool and policy for future accepts without disturbing
    // the caller's originals or any session already running.
    std::vector<Cidr> allow_live;
    std::vector<HostPort> pool_live;
    StageConn conn_live;

    std::size_t cursor = 0;  // round-robin position in the pool
    int completed = 0;       // sessions that have ended
    bool all_clean = true;   // any session ended abnormally?

    sys::Poller poller;
    // Keyed by input fd (the fd the poller reports). unique_ptr so a
    // session's address -- and the seq* the executor holds across an
    // in-flight step -- stays stable as the map rehashes. Declared
    // BEFORE the executor so it is destroyed AFTER it (reverse order),
    // keeping seqs alive while the executor's destructor drains any
    // queued releases.
    std::unordered_map<int, std::unique_ptr<MuxSession>> sessions;
    // Reverse index out_fd -> in_fd for write-readiness events.
    std::unordered_map<int, int> out_index;
    // issue 68: idle downstream connections available for reuse, keyed by
    // resolved "ip:port". free_session/reset_session return a clean, fully
    // flushed, SESSION_END-terminated fd here (up to
    // conn.downstream_idle_max per key) instead of closing it; try_dial
    // checks one out, liveness-probes it, and reuses it before dialing.
    // Touched only on the loop thread (the executors never see it).
    //
    // Operator note on executor distribution: reusing a pooled connection
    // keeps the DOWNSTREAM stage's executor pin. The downstream treats a
    // reused fd as the same session (issue 76: SESSION_END resets its KV
    // but keeps the fd pinned to its original executor), so which
    // downstream executor serves a connection is fixed when that
    // connection is FIRST dialed and then rides every later reuse. Pool
    // history, not least-loaded-at-accept, therefore shapes the
    // downstream's executor load: a heavily reused connection concentrates
    // on its first-assigned executor. Not a correctness issue (each
    // session's KV is still isolated), but it can present as one
    // downstream executor running hot with no apparent cause.
    std::unordered_map<std::string, std::vector<int>> pool_idle;

    // Self-pipe carrying the executor's completion wakeups into the
    // poller (same shape as the SIGHUP wake). Non-blocking write end, per
    // the StageExecutor contract.
    // Declared before the executor so its fds outlive the executor's
    // destructor (see WakePipe); closed automatically, never in a member
    // function.
    WakePipe exec_wake;
    // One executor per stage, each a continuous-batching worker on its
    // own stage (own KV cache + workspace). They share this one wake
    // pipe (any completion wakes the loop, which drains them all). Owns
    // ALL stage mutation; the loop never calls step()/reset() itself.
    // Declared AFTER exec_wake so they destruct BEFORE it -- an
    // executor's destructor drains its release backlog and writes wake
    // bytes, which needs the pipe fd still open (and declared after
    // `sessions`, so the seqs it touches then are still alive).
    std::vector<std::unique_ptr<StageExecutor>> executors;
    // Live session count per executor, for least-loaded assignment.
    std::vector<std::size_t> exec_load;
    // i#854: the most floats an input frame may carry (every executor
    // runs the same layers of the same model).
    std::uint32_t in_floats = 0;

    // i#22: counters for GET /metrics. Only this loop thread touches them.
    StageStats stats;
    // i#21: when the next peer report is due (max(): none).
    Clock::time_point next_report = Clock::time_point::max();
    /** The poller watches listen_fd (false while paused, i#1675). */
    bool listen_watched = true;
    /** When a paused listener is watched again (max: not paused). */
    Clock::time_point listen_paused_until = Clock::time_point::max();
    /** Connections closed at accept by a session cap. */
    std::uint64_t cap_refused = 0;
    /** A wake found StageReload::stop set (i#1865). */
    bool stop_requested = false;

    // i#22: GET /metrics on conn.metrics_fd. Each accepted scraper is a
    // LoopConnection on this poller. Capped so a flood of scrapers cannot
    // grow the map without bound (the excess is closed at accept).
    static constexpr std::size_t kMaxMetricsConns = 16;
    const int metrics_fd;
    const std::string metrics_path;
    const std::vector<std::pair<std::string, std::string>> metrics_labels;
    std::unordered_map<int, std::unique_ptr<http::LoopConnection>>
        metrics_conns;

    bool result = true;
    std::vector<sys::Poller::Event> events;
    std::vector<StageExecutor::Completion> comps;
};

}  // namespace

bool serve_stage_mux(const std::vector<PipelineStage*>& stages,
                     int listen_fd, const std::vector<Cidr>& allow,
                     const std::vector<HostPort>& downstreams,
                     const StageConn& conn, const StageReload& reload,
                     std::size_t max_batch) {
    if (stages.empty()) {
        std::fprintf(stderr, "serve_stage_mux: no executors\n");
        ::close(listen_fd);
        return false;
    }
    if (downstreams.empty()) {
        std::fprintf(stderr, "serve_stage_mux: empty downstream pool\n");
        ::close(listen_fd);
        return false;
    }
    MuxServer mux(conn, reload, listen_fd, allow, downstreams);
    if (!mux.start(stages, max_batch)) {
        return false;
    }
    return mux.run();
}

}  // namespace locus::pipeline
