#include "locus/pipeline/handshake_gate.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>

namespace locus::pipeline {

namespace {

using Clock = std::chrono::steady_clock;

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

/** Accept failures in a row that end the gate, as the tools did. */
constexpr int kMaxAcceptFailures = 100;
/** The pause after a failed accept, ms. */
constexpr int kAcceptBackoffMs = 100;

bool set_nonblocking(int fd, bool on) {
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0) return false;
    const int want = on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK);
    return want == fl || ::fcntl(fd, F_SETFL, want) == 0;
}

/** @returns Whether all of `data` went out in one send (a fresh
 *  socket's buffer holds the handshake's few bytes). */
bool send_all_now(int fd, const std::string& data) {
    return ::send(fd, data.data(), data.size(), kSendFlags) ==
           static_cast<ssize_t>(data.size());
}

/** ms from now until t, rounded up, so a poll does not wake early and
 *  spin. */
int ms_until(Clock::time_point t, Clock::time_point now) {
    if (t <= now) return 0;
    const auto us =
        std::chrono::duration_cast<std::chrono::microseconds>(t - now)
            .count();
    return static_cast<int>(std::min<long long>((us + 999) / 1000,
                                                60 * 60 * 1000));
}

}  // namespace

/** A connection in the middle of its handshake. */
struct HandshakeGate::Pending {
    int fd = -1;
    std::string peer;
    HandshakeServer hs;  // views cfg_.key, which outlives it
    std::string answer;
    Clock::time_point deadline;
    bool done = false;
};

HandshakeGate::HandshakeGate(int listen_fd, HandshakeGateConfig config)
    : listen_fd_(listen_fd), cfg_(std::move(config)) {
    if (::pipe(wake_) != 0) {
        throw std::runtime_error("handshake gate: pipe() failed");
    }
    for (const int fd : wake_) {
        set_nonblocking(fd, true);
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    // Only the gate's thread accepts, after poll says a peer is there;
    // non-blocking, a peer that left in between cannot block it.
    set_nonblocking(listen_fd_, true);
    thread_ = std::thread([this] { run(); });
}

HandshakeGate::~HandshakeGate() {
    stop();
    for (const int fd : wake_) {
        if (fd >= 0) ::close(fd);
    }
}

void HandshakeGate::wake() {
    const char b = 1;
    // A full pipe already holds a wake-up: a failed write is fine.
    [[maybe_unused]] const auto n = ::write(wake_[1], &b, 1);
}

void HandshakeGate::stop() {
    {
        const std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
    }
    wake();
    if (thread_.joinable()) thread_.join();
    {
        const std::lock_guard<std::mutex> lk(mu_);
        for (const auto& [fd, peer] : queue_) ::close(fd);
        queue_.clear();
    }
    cv_.notify_all();
}

bool HandshakeGate::failed() const {
    const std::lock_guard<std::mutex> lk(mu_);
    return failed_;
}

int HandshakeGate::pop(std::string* peer, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto ready = [&] {
        return !queue_.empty() || stopping_ || failed_;
    };
    if (timeout_ms < 0) {
        cv_.wait(lk, ready);
    } else if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                             ready)) {
        return -1;
    }
    if (queue_.empty() || stopping_) return -1;
    const bool was_full = queue_.size() >= cfg_.max_queued;
    auto [fd, who] = std::move(queue_.front());
    queue_.pop_front();
    lk.unlock();
    if (was_full) wake();  // the gate may accept again
    if (peer != nullptr) *peer = std::move(who);
    return fd;
}

void HandshakeGate::hand_on(int fd, std::string peer) {
    if (!set_nonblocking(fd, false)) {
        ::close(fd);
        return;
    }
    {
        const std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) {
            ::close(fd);
            return;
        }
        if (queue_.size() < cfg_.max_queued) {
            queue_.emplace_back(fd, std::move(peer));
            cv_.notify_one();
            return;
        }
    }
    std::fprintf(stderr, "%s: refused %s (the queue is full)\n",
                 cfg_.name.c_str(), peer.c_str());
    ::close(fd);
}

void HandshakeGate::run() {
    std::vector<Pending> pending;
    std::vector<pollfd> pfds;
    int failures = 0;
    Clock::time_point retry_at{};
    const auto refuse = [&](Pending& p) {
        std::fprintf(stderr, "%s: refused %s (failed the key handshake)\n",
                     cfg_.name.c_str(), p.peer.c_str());
        ::close(p.fd);
        p.done = true;
    };

    // One accept: the allow check, then the hand-on (no key) or the
    // hello. @returns false when accept keeps failing.
    const auto accept_ready = [&](Clock::time_point now) {
        std::string peer;
        const int fd = sys::accept_one(listen_fd_, &peer);
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK ||
                errno == ECONNABORTED) {
                failures = 0;  // not a lasting failure: the run ends
                return true;   // the peer left, or a spurious wake
            }
            // A lasting failure (out of fds, say) would spin: back off,
            // and give up after 100 in a row.
            retry_at = now + std::chrono::milliseconds(kAcceptBackoffMs);
            return ++failures < kMaxAcceptFailures;
        }
        failures = 0;
        if (!sys::ip_allowed(peer, cfg_.allow)) {
            std::fprintf(stderr, "%s: refused %s\n", cfg_.name.c_str(),
                         peer.c_str());
            ::close(fd);
            return true;
        }
        if (cfg_.key.empty()) {
            hand_on(fd, std::move(peer));
            return true;
        }
        if (pending.size() >= cfg_.max_handshakes) {
            std::fprintf(stderr,
                         "%s: refused %s (too many handshakes at once)\n",
                         cfg_.name.c_str(), peer.c_str());
            ::close(fd);
            return true;
        }
        try {
            Pending p{fd, std::move(peer), HandshakeServer(cfg_.key), {},
                      now + std::chrono::milliseconds(
                                cfg_.handshake_timeout_ms),
                      false};
            if (!set_nonblocking(fd, true) ||
                !send_all_now(fd, p.hs.hello())) {
                refuse(p);
                return true;
            }
            pending.push_back(std::move(p));
        } catch (const std::exception&) {
            ::close(fd);  // no nonce (the OS's random source failed)
        }
        return true;
    };

    // The peer's answer, read no further than its kAnswerBytes; on the
    // whole answer, the proof back and the hand-on.
    const auto step = [&](Pending& p) {
        char buf[kAnswerBytes];
        const ssize_t n =
            ::recv(p.fd, buf, kAnswerBytes - p.answer.size(), 0);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK ||
                      errno == EINTR)) {
            return;
        }
        if (n <= 0) {
            refuse(p);  // the peer left, or a socket error
            return;
        }
        p.answer.append(buf, static_cast<std::size_t>(n));
        if (p.answer.size() < kAnswerBytes) return;
        const std::optional<std::string> proof = p.hs.on_answer(p.answer);
        if (!proof || !send_all_now(p.fd, *proof)) {
            refuse(p);
            return;
        }
        p.done = true;
        hand_on(p.fd, std::move(p.peer));
    };

    for (;;) {
        bool want_accept = false;
        {
            const std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) break;
            want_accept = queue_.size() < cfg_.max_queued;
        }
        auto now = Clock::now();
        if (now < retry_at) want_accept = false;
        Clock::time_point next = Clock::time_point::max();
        if (retry_at > now) next = retry_at;
        for (Pending& p : pending) {
            if (p.deadline <= now) {
                refuse(p);  // silent past its deadline
            } else {
                next = std::min(next, p.deadline);
            }
        }
        std::erase_if(pending, [](const Pending& p) { return p.done; });

        pfds.clear();
        pfds.push_back({wake_[0], POLLIN, 0});
        if (want_accept) pfds.push_back({listen_fd_, POLLIN, 0});
        const std::size_t first = pfds.size();
        for (const Pending& p : pending) pfds.push_back({p.fd, POLLIN, 0});
        const int timeout =
            next == Clock::time_point::max() ? -1 : ms_until(next, now);
        const int pr = ::poll(pfds.data(), pfds.size(), timeout);
        if (pr < 0) {
            if (errno == EINTR) continue;
            std::this_thread::sleep_for(
                std::chrono::milliseconds(kAcceptBackoffMs));
            continue;
        }
        if (pfds[0].revents != 0) {
            char drain[64];
            while (::read(wake_[0], drain, sizeof(drain)) > 0) {
            }
        }
        for (std::size_t i = first; i < pfds.size(); ++i) {
            if (pfds[i].revents != 0) step(pending[i - first]);
        }
        std::erase_if(pending, [](const Pending& p) { return p.done; });
        now = Clock::now();
        if (want_accept && pfds[1].revents != 0 && !accept_ready(now)) {
            std::fprintf(stderr, "%s: accept keeps failing\n",
                         cfg_.name.c_str());
            const std::lock_guard<std::mutex> lk(mu_);
            failed_ = true;
            cv_.notify_all();
            break;
        }
    }
    for (const Pending& p : pending) ::close(p.fd);
}

}  // namespace locus::pipeline
