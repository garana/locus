#include "locus/http/loop_connection.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <utility>

namespace locus::http {

namespace {

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;  // SO_NOSIGPIPE, set on the fd, covers it
#endif

/** Bytes read per event: input is answered as it arrives, so a
 *  pipelined flood costs one read's worth, not a whole request cap. */
constexpr std::size_t kReadBudget = 64 * 1024;

/** @returns The most unanswered input a connection holds: one request
 *  at its caps, with room for chunk framing (which can outweigh the
 *  decoded body), plus the start of the next request. */
std::size_t input_cap(const Limits& l) {
    return l.max_request_line + l.max_header_bytes +
           2 * l.max_body_bytes + l.max_trailer_bytes + 64 * 1024;
}

}  // namespace

namespace {
/** Writes one wake byte to fd (EAGAIN: the pipe is full, so a wake is
 *  already pending). */
void wake_byte(int fd) {
    const char b = 1;
    while (::write(fd, &b, 1) < 0 && errno == EINTR) {
    }
}
}  // namespace

void WakeList::push(std::uint64_t id) {
    bool first;
    {
        std::lock_guard<std::mutex> lk(mu_);
        first = ids_.empty();
        ids_.push_back(id);
    }
    // A later push finds the list non-empty: the byte for this one wakes
    // the loop, whose take() gets them all.
    if (first && wake_fd_ >= 0) {
        wake_byte(wake_fd_);
    }
}

std::vector<std::uint64_t> WakeList::take() {
    std::vector<std::uint64_t> ids;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ids.swap(ids_);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

LoopReply::LoopReply(int wake_fd, std::size_t max_buffer,
                     int write_deadline_ms,
                     std::shared_ptr<WakeList> wake_list,
                     std::uint64_t wake_id)
    : wake_fd_(wake_fd),
      wake_list_(std::move(wake_list)),
      wake_id_(wake_id),
      max_buffer_(max_buffer == 0 ? 1 : max_buffer),
      write_deadline_ms_(write_deadline_ms) {}

void LoopReply::wake() const {
    if (wake_list_) {
        wake_list_->push(wake_id_);
    } else if (wake_fd_ >= 0) {
        wake_byte(wake_fd_);
    }
}

void LoopReply::send(Response res) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (cancelled_ || state_ != State::kPending) return;
        res_ = std::move(res);
        state_ = State::kBuffered;
    }
    wake();
}

void LoopReply::proceed(std::shared_ptr<RequestContext> ctx) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (cancelled_ || state_ != State::kPending) return;
        ctx_ = std::move(ctx);
        state_ = State::kProceed;
    }
    wake();
}

bool LoopReply::begin_stream(Response head) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (cancelled_ || state_ != State::kPending) return false;
        res_ = std::move(head);
        res_.body.clear();
        state_ = State::kStreaming;
    }
    wake();
    return true;
}

bool LoopReply::write(std::string_view data) {
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (cancelled_ || state_ != State::kStreaming) return false;
        // An empty chunk would read as the stream's end.
        if (data.empty()) return true;
        const auto until = std::chrono::steady_clock::now() +
                           std::chrono::milliseconds(write_deadline_ms_);
        if (!cv_.wait_until(lk, until, [this] {
                return cancelled_ || chunks_.size() < max_buffer_;
            })) {
            cancelled_ = true;  // the client stopped reading
            lk.unlock();
            wake();  // the loop closes the connection
            return false;
        }
        if (cancelled_) return false;
        chunks_ += encode_chunk(data);
    }
    wake();
    return true;
}

void LoopReply::end() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Cancelled: the loop may have dropped the connection and
        // closed (or reused) wake_fd, so write nothing to it.
        if (cancelled_ || state_ != State::kStreaming) return;
        state_ = State::kEnded;
    }
    wake();
}

void LoopReply::fail() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (cancelled_) return;  // wake_fd may be gone (see end())
        if (state_ == State::kPending) {
            Response r;
            r.status = 500;
            r.set_content(status_error_body(500), "application/json");
            res_ = std::move(r);
            state_ = State::kBuffered;
        } else if (state_ == State::kStreaming) {
            state_ = State::kFailed;
        } else {
            return;  // answered already
        }
    }
    wake();
}

bool LoopReply::cancelled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cancelled_;
}

bool LoopReply::has_room() const {
    std::lock_guard<std::mutex> lk(mu_);
    return chunks_.size() < max_buffer_;
}

bool LoopReply::client_gone() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cancelled_ || peer_closed_;
}

void LoopReply::cancel() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        cancelled_ = true;
        if (notify_) notify_();
    }
    cv_.notify_all();
}

void LoopReply::set_notify(std::function<void()> f) {
    std::lock_guard<std::mutex> lk(mu_);
    notify_ = std::move(f);
}

LoopConnection::LoopConnection(int fd, LoopConfig cfg, LoopHandler handler)
    : fd_(fd), cfg_(std::move(cfg)), handler_(std::move(handler)) {
#ifdef SO_NOSIGPIPE
    // As http::Server does: set wherever it exists (macOS defines both
    // it and MSG_NOSIGNAL), so a send without the flag is covered too.
    const int one = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    request_start_ = last_progress_ = Clock::now();
}

LoopConnection::LoopConnection(int fd, LoopConfig cfg,
                               AsyncLoopHandler handler)
    : LoopConnection(fd, std::move(cfg), LoopHandler{}) {
    async_ = std::move(handler);
}

LoopConnection::~LoopConnection() {
    if (pending_) pending_->cancel();
    // A head stage still out: its late answer then does nothing (the
    // loop finds no connection for its wake id either).
    if (head_reply_) head_reply_->cancel();
}

bool LoopConnection::fill() {
    const bool was_empty = in_.empty();
    const std::size_t cap = input_cap(cfg_.limits);
    std::size_t got = 0;
    char buf[16 * 1024];
    while (got < kReadBudget && in_.size() < cap) {
        const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
        if (n > 0) {
            in_.append(buf, static_cast<std::size_t>(n));
            got += static_cast<std::size_t>(n);
            last_progress_ = Clock::now();
            if (was_empty && got == static_cast<std::size_t>(n)) {
                request_start_ = last_progress_;  // a request began
            }
            track_input(last_progress_);
            continue;
        }
        if (n == 0) return false;  // EOF: the peer will send no more
        if (errno == EINTR) continue;
        return errno == EAGAIN || errno == EWOULDBLOCK;
    }
    return true;  // the rest waits for the next readable event
}

void LoopConnection::track_input(Clock::time_point now) {
    using std::chrono::milliseconds;
    if (head_end_ == std::string::npos) {
        // Resume 3 bytes back: the blank line may straddle two reads.
        const std::size_t from = head_scan_ > 3 ? head_scan_ - 3 : 0;
        const std::size_t at = in_.find("\r\n\r\n", from);
        head_scan_ = in_.size();
        if (at == std::string::npos) return;
        head_end_ = at + 4;
        body_start_ = now;
    }
    // http::Server's token bucket: credit from the cumulative body bytes
    // (one truncation over the body, not one per read), never past now +
    // the grace, so a burst banks no time.
    const milliseconds grace(cfg_.head_deadline_ms);
    body_deadline_ = body_start_ + grace;
    if (cfg_.min_ingest_bytes_per_sec > 0) {
        const auto body = static_cast<long long>(in_.size() - head_end_);
        body_deadline_ +=
            milliseconds(body * 1000 / cfg_.min_ingest_bytes_per_sec);
        if (body_deadline_ > now + grace) body_deadline_ = now + grace;
    }
}

void LoopConnection::restart_tracking() {
    head_end_ = std::string::npos;
    head_scan_ = 0;
    head_done_ = false;  // the next request runs its own head stage
    head_ctx_.reset();
    head_expect_ = false;
    if (!in_.empty()) track_input(Clock::now());  // a pipelined request
}

void LoopConnection::queue_status(int status, bool head_request) {
    Response r;
    r.status = status;
    r.set_content(status_error_body(status), "application/json");
    std::string err;
    write_response(r, head_request, false, out_, err);
    close_after_ = true;
}

void LoopConnection::answer() {
    if (in_.empty() || close_after_ || pending_ || head_reply_) return;
    Request req;
    const ParseResult pr = parse_request(in_, cfg_.limits, ctx_, req);
    if (pr.state == ParseState::kNeedMore) {
        // Full and still incomplete: no more input can finish it, and
        // waiting would spin on a socket that stays readable.
        if (in_.size() >= input_cap(cfg_.limits)) {
            in_.clear();
            restart_tracking();
            queue_status(413, false);
            return;
        }
        // The head is in and the body is still to come: check the head
        // before reading the body (i#1677).
        start_head_stage();
        return;
    }
    if (pr.state == ParseState::kError) {
        in_.clear();
        restart_tracking();
        queue_status(pr.suggested_status, false);
        return;
    }
    in_.erase(0, pr.consumed);
    // This request's head-stage context goes with it; the next request
    // runs its own head stage (restart_tracking clears the flag).
    std::shared_ptr<RequestContext> head_ctx = std::move(head_ctx_);
    restart_tracking();
    ++served_;
    // A peer that half-closed still gets every request it sent before
    // its EOF; next() closes once none is left.
    const bool keep =
        req.keep_alive && served_ < cfg_.max_requests_per_conn;
    if (async_) {
        auto reply = std::make_shared<LoopReply>(
            cfg_.wake_fd, cfg_.max_stream_buffer, cfg_.write_deadline_ms,
            cfg_.wake_list, cfg_.wake_id);
        pending_ = reply;
        pending_keep_ = keep;
        pending_head_ = req.is_head;
        try {
            // Moved: the pool's job takes it with no copy (i#1677).
            async_(std::move(req), reply, std::move(head_ctx));
        } catch (...) {
            bool answered;
            {
                std::lock_guard<std::mutex> lk(reply->mu_);
                answered = reply->state_ != LoopReply::State::kPending;
                reply->cancelled_ = reply->cancelled_ || !answered;
            }
            if (!answered) {
                pending_.reset();
                queue_status(500, pending_head_);
                return;
            }
        }
        take_reply();  // the handler may have answered already
        return;
    }
    Response res;
    try {
        handler_(req, res);
    } catch (...) {
        queue_status(500, req.is_head);
        return;
    }
    std::string err;
    if (!write_response(res, req.is_head, keep, out_, err)) {
        out_.clear();  // an unsafe header: nothing of it was written
        queue_status(500, req.is_head);
        return;
    }
    if (!keep) close_after_ = true;
    request_start_ = Clock::now();  // a pipelined next request starts now
    restart_tracking();             // and its body clock, from now
}

void LoopConnection::take_reply() {
    if (!pending_ || !out_.empty()) return;
    LoopReply& r = *pending_;
    bool done = false;
    bool taken = false;
    {
        std::lock_guard<std::mutex> lk(r.mu_);
        if (r.cancelled_) {
            abort_ = true;  // the producer gave up on a slow client
            return;
        }
        std::string err;
        switch (r.state_) {
            case LoopReply::State::kPending:
                return;
            case LoopReply::State::kProceed:  // a head-stage answer here
                queue_status(500, pending_head_);
                done = true;
                break;
            case LoopReply::State::kBuffered:
                if (!write_response(r.res_, pending_head_, pending_keep_,
                                    out_, err)) {
                    out_.clear();  // an unsafe header: nothing written
                    queue_status(500, pending_head_);
                }
                done = true;
                break;
            case LoopReply::State::kStreaming:
            case LoopReply::State::kEnded:
            case LoopReply::State::kFailed:
                if (!r.head_taken_) {
                    if (!write_chunked_head(r.res_, pending_keep_, out_,
                                            err)) {
                        out_.clear();
                        r.cancelled_ = true;
                        taken = true;  // wake the producer: it stops
                        queue_status(500, pending_head_);
                        done = true;
                        break;
                    }
                    r.head_taken_ = true;
                }
                // A HEAD request gets the head alone.
                if (!pending_head_) out_ += r.chunks_;
                if (!r.chunks_.empty()) {
                    r.chunks_.clear();
                    taken = true;
                }
                if (r.state_ == LoopReply::State::kEnded) {
                    if (!pending_head_) out_ += last_chunk();
                    done = true;
                } else if (r.state_ == LoopReply::State::kFailed) {
                    // No terminating chunk: the client sees a truncated
                    // transfer once the connection closes.
                    close_after_ = true;
                    done = true;
                }
                break;
        }
    }
    if (taken) {
        {
            std::lock_guard<std::mutex> lk(r.mu_);
            if (r.notify_) r.notify_();  // room again (i#1005)
        }
        r.cv_.notify_all();
    }
    if (done) {
        if (!pending_keep_) close_after_ = true;
        pending_.reset();
        request_start_ = Clock::now();  // a pipelined next request
        // Its body clock starts now too, not when the request before it
        // was taken: the wait for that reply was the server's.
        restart_tracking();
    }
}

namespace {

/** Bytes a lingering close reads and drops before it closes anyway. */
constexpr std::size_t kLingerBytes = 64 * 1024;
/** How long a lingering close waits for the client's EOF. */
constexpr auto kLingerTime = std::chrono::seconds(1);

/** @returns Whether `v` is "100-continue", ignoring case and blanks. */
bool is_100_continue(std::string_view v) {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) {
        v.remove_prefix(1);
    }
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) {
        v.remove_suffix(1);
    }
    constexpr std::string_view want = "100-continue";
    if (v.size() != want.size()) return false;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const char c = v[i] >= 'A' && v[i] <= 'Z'
                           ? static_cast<char>(v[i] - 'A' + 'a')
                           : v[i];
        if (c != want[i]) return false;
    }
    return true;
}

}  // namespace

bool LoopConnection::start_head_stage() {
    if (!head_stage_ || !async_ || head_done_ || head_reply_ ||
        head_end_ == std::string::npos) {
        return false;
    }
    Request head;
    const ParseResult pr =
        parse_head(std::string_view(in_).substr(0, head_end_), cfg_.limits,
                   head);
    if (pr.state != ParseState::kComplete) {
        return false;  // parse_request reports a bad head the same way
    }
    head_expect_ = head.minor_version == 1 &&
                   is_100_continue(head.get_header_value("expect"));
    auto reply = std::make_shared<LoopReply>(
        cfg_.wake_fd, cfg_.max_stream_buffer, cfg_.write_deadline_ms,
        cfg_.wake_list, cfg_.wake_id);
    head_reply_ = reply;
    pending_head_ = head.is_head;
    try {
        head_stage_(std::move(head), reply);
    } catch (...) {
        reply->cancel();
        head_reply_.reset();
        in_.clear();
        restart_tracking();
        queue_status(500, false);
    }
    return true;
}

void LoopConnection::take_head_reply() {
    if (!head_reply_) return;
    LoopReply& r = *head_reply_;
    std::unique_lock<std::mutex> lk(r.mu_);
    if (r.cancelled_) {
        abort_ = true;
        return;
    }
    if (r.state_ == LoopReply::State::kPending) return;
    if (r.state_ == LoopReply::State::kProceed) {
        head_ctx_ = std::move(r.ctx_);
        lk.unlock();
        head_reply_.reset();
        head_done_ = true;
        // The body clock starts now: the wait for the check was the
        // server's (i#1677).
        const auto now = Clock::now();
        body_start_ = now;
        track_input(now);
        // 100-continue only while no body byte has come: a client that
        // did not wait gets no stray 100 before its reply.
        if (head_expect_ && in_.size() == head_end_) {
            out_ += "HTTP/1.1 100 Continue\r\n\r\n";
        }
        return;
    }
    // A reject (send), or a failure: write it, then a lingering close,
    // so the client reads it and not a reset from its unread body.
    std::string err;
    const bool ok = r.state_ == LoopReply::State::kBuffered &&
                    write_response(r.res_, pending_head_, false, out_, err);
    lk.unlock();
    head_reply_.reset();
    in_.clear();
    restart_tracking();
    if (!ok) {
        out_.clear();
        queue_status(500, false);
    }
    close_after_ = true;
    linger_ = true;
    linger_until_ = Clock::now() + kLingerTime;
}

bool LoopConnection::drain_linger() {
    char buf[16 * 1024];
    while (linger_bytes_ < kLingerBytes) {
        const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
        if (n > 0) {
            linger_bytes_ += static_cast<std::size_t>(n);
            continue;
        }
        if (n == 0) return false;  // the client's EOF: close now
        if (errno == EINTR) continue;
        return errno == EAGAIN || errno == EWOULDBLOCK;
    }
    return false;  // the cap: close anyway
}

bool LoopConnection::flush() {
    while (out_off_ < out_.size()) {
        const ssize_t n = ::send(fd_, out_.data() + out_off_,
                                 out_.size() - out_off_, kSendFlags);
        if (n > 0) {
            out_off_ += static_cast<std::size_t>(n);
            last_progress_ = Clock::now();
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
        return false;  // EPIPE, ECONNRESET: the peer is gone
    }
    out_.clear();
    out_off_ = 0;
    return true;
}

bool LoopConnection::pump() {
    for (;;) {
        if (!out_.empty() && !flush()) return false;
        if (!out_.empty()) return true;  // the socket is full: wait
        if (head_reply_) {
            take_head_reply();
            if (head_reply_) return true;  // the head stage is still out
            continue;
        }
        if (pending_) {
            take_reply();
            if (abort_ || out_.empty()) return true;  // nothing new yet
            continue;
        }
        if (close_after_) return true;
        // Answer what is buffered, one response in flight at a time,
        // and write each at once: the socket is usually writable.
        answer();
        if (out_.empty() && !pending_) return true;  // nothing complete
    }
}

bool LoopConnection::idle_keepalive(Clock::time_point& since) const {
    if (served_ == 0 || pending_ || head_reply_ || linger_ ||
        !in_.empty() || !out_.empty() || close_after_ || peer_gone_ ||
        abort_) {
        return false;
    }
    since = last_progress_;
    return true;
}

LoopConnection::Next LoopConnection::next() const {
    if (abort_) return Next::kClose;
    if (!out_.empty()) return Next::kWrite;
    // Lingering: read and drop until EOF, the cap or the timer.
    if (linger_) return peer_gone_ ? Next::kClose : Next::kRead;
    // The head stage's answer comes by on_wake(); the body is not read
    // until it accepts (i#1677).
    if (head_reply_) return Next::kIdle;
    // The reply comes by on_wake(); after EOF the socket stays readable,
    // so watch nothing until then.
    if (pending_) return peer_gone_ ? Next::kIdle : Next::kRead;
    if (close_after_ || peer_gone_) return Next::kClose;
    return Next::kRead;
}

LoopConnection::Next LoopConnection::on_event(const sys::Poller::Event& ev) {
    if (ev.error) return Next::kClose;
    if (linger_) {
        // After a reject: drop what comes, never parse it (i#1677).
        if (ev.readable && out_.empty() && !drain_linger()) {
            return Next::kClose;
        }
        if (!pump()) return Next::kClose;
        shut_after_reject();
        return next();
    }
    if (ev.readable && !peer_gone_ && (out_.empty() || pending_)) {
        if (!fill()) peer_gone_ = true;
    }
    if (pending_) {
        // Input at the cap can no longer be read, and a level-triggered
        // readable socket would spin: close that client.
        if (in_.size() >= input_cap(cfg_.limits)) {
            return Next::kClose;  // the destructor cancels the reply
        }
        // EOF while the answer is pending: the client has left (as
        // http::Server's probe reads it), so a long producer stops; the
        // answer it gives (a 499, say) is still written, then the
        // connection closes.
        if (peer_gone_) {
            std::lock_guard<std::mutex> lk(pending_->mu_);
            pending_->peer_closed_ = true;
            if (pending_->notify_) pending_->notify_();
        }
    }
    if (!pump()) return Next::kClose;
    return next();
}

LoopConnection::Next LoopConnection::on_wake() {
    if (!pump()) return Next::kClose;
    shut_after_reject();
    return next();
}

void LoopConnection::shut_after_reject() {
    // The reject is on the wire: end our side, so the client sees EOF
    // after it, and keep reading to drop its body (lingering close).
    if (linger_ && out_.empty() && !linger_shut_) {
        ::shutdown(fd_, SHUT_WR);
        linger_shut_ = true;
    }
}

LoopConnection::Clock::time_point LoopConnection::deadline() const {
    using std::chrono::milliseconds;
    if (!out_.empty()) {
        return last_progress_ + milliseconds(cfg_.write_deadline_ms);
    }
    if (linger_) return linger_until_;  // then close, read or not
    if (head_reply_) {
        // The head check runs on the server's pool: its wait is not the
        // client's, so no deadline until it answers (i#1677).
        return Clock::now() + std::chrono::hours(1);
    }
    if (pending_) {
        // The handler takes the time it takes; a stalled write is the
        // only bound, and it starts once there are bytes to write.
        return Clock::now() + std::chrono::hours(1);
    }
    if (in_.empty()) {  // idle: before the first request or between two
        return last_progress_ + milliseconds(cfg_.idle_timeout_ms);
    }
    if (head_end_ == std::string::npos) {
        return request_start_ + milliseconds(cfg_.head_deadline_ms);
    }
    return body_deadline_;  // credited as the body arrives (i#1677)
}

LoopConnection::Next LoopConnection::on_timeout() {
    if (Clock::now() < deadline()) return next();  // not due yet
    if (!out_.empty()) return Next::kClose;        // a stalled write
    if (in_.empty()) return Next::kClose;          // idle: no response
    // A request that began did not finish in time.
    in_.clear();
    restart_tracking();
    queue_status(408, false);
    if (!flush()) return Next::kClose;
    return next();
}

}  // namespace locus::http
