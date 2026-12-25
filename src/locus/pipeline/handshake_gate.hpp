#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "locus/pipeline/handshake.hpp"
#include "locus/sys/net.hpp"

namespace locus::pipeline {

/** How a HandshakeGate admits connections. */
struct HandshakeGateConfig {
    /** The shared key; empty: no handshake, an fd is handed on at
     *  accept. */
    std::string key;
    /** Peers allowed to connect (empty: all); others are closed at
     *  accept. */
    std::vector<sys::Cidr> allow;
    /** The longest one handshake may take, ms (> 0). */
    int handshake_timeout_ms = kHandshakeTimeoutMs;
    /** Connections in handshake at once; one more is closed at
     *  accept. */
    std::size_t max_handshakes = 16;
    /** Authenticated fds waiting for pop(). While the queue is full the
     *  gate accepts nothing (new peers wait in the kernel backlog), and
     *  a handshake that ends then is closed. */
    std::size_t max_queued = 16;
    /** The prefix of the gate's log lines (the tool's name). */
    std::string name = "handshake gate";
};

/**
 * Accepts connections for a server that serves one at a time
 * (locus-experts, locus-text-encoder; i#1709), and runs the key
 * handshake off that server's thread. One thread polls the listen fd
 * and every connection in handshake, without blocking, so a silent
 * peer holds one handshake slot until its deadline, not the server.
 * pop() hands on the authenticated fds in the order their handshakes
 * ended, in blocking mode.
 */
class HandshakeGate {
  public:
    /**
     * Starts the gate's thread.
     *
     * @param listen_fd The listening socket (not owned; it must
     *     outlive the gate). The gate sets it non-blocking.
     * @param config How to admit connections.
     * @throws std::runtime_error when the wake pipe cannot be made.
     */
    HandshakeGate(int listen_fd, HandshakeGateConfig config);
    ~HandshakeGate();
    HandshakeGate(const HandshakeGate&) = delete;
    HandshakeGate& operator=(const HandshakeGate&) = delete;

    /**
     * Takes the next authenticated connection.
     *
     * @param peer If non-null, receives the peer's address.
     * @param timeout_ms < 0 waits until there is one; otherwise gives
     *     up after this many ms.
     * @returns The fd (the caller owns it), or -1 on a timeout, after
     *     stop(), or once accept has failed 100 times in a row (see
     *     failed()).
     */
    int pop(std::string* peer = nullptr, int timeout_ms = -1);

    /** @returns Whether accept failed 100 times in a row (out of fds,
     *  say), which ended the gate's thread. */
    bool failed() const;

    /**
     * Ends the thread and closes the fds still in handshake or in the
     * queue; pop() then returns -1. Call it from one thread; the
     * destructor calls it.
     */
    void stop();

  private:
    struct Pending;
    void run();
    void wake();
    void hand_on(int fd, std::string peer);

    int listen_fd_;
    HandshakeGateConfig cfg_;
    int wake_[2] = {-1, -1};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<int, std::string>> queue_;
    bool stopping_ = false;
    bool failed_ = false;
    std::thread thread_;
};

}  // namespace locus::pipeline
