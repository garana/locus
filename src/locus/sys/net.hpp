#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// TCP and address helpers shared by http/, router/, server/ and
// pipeline/ (R65: here in sys/, so http/ does not include pipeline/).
namespace locus::sys {

/** Address family of a parsed address or CIDR. */
enum class AddrFamily { kV4, kV6 };

/**
 * A CIDR range for an incoming-connection allowlist, IPv4 or IPv6:
 * "10.0.0.0/8", "192.168.1.4" (bare == /32), "2001:db8::/32", or
 * "::1" (bare == /128). Restricts which peers a pipeline stage
 * accepts input from. Address bytes are stored big-endian; an IPv4
 * range uses the first four.
 */
struct Cidr {
    AddrFamily family = AddrFamily::kV4;
    std::array<std::uint8_t, 16> net{};  /**< Masked network bytes. */
    std::uint8_t bits = 0;               /**< Prefix length. */

    /** Parses "addr" or "addr/n" (v4 n<=32, v6 n<=128; bare = full
     * length). @returns nullopt on a malformed string. */
    static std::optional<Cidr> parse(const std::string& s);
    /** @returns true if numeric address `ip` is in this range; false
     * on a family mismatch or a malformed `ip`. */
    bool contains(const std::string& ip) const;
};

/** @returns true if `ip` matches any range in `allow`, or if `allow`
 * is empty (an empty allowlist means allow all). */
bool ip_allowed(const std::string& ip, const std::vector<Cidr>& allow);

/**
 * @returns Whether a listen host binds loopback only: "localhost", an
 *     address in 127.0.0.0/8, or ::1. An empty host (every interface)
 *     is not.
 */
bool is_loopback_host(const std::string& host);

/**
 * Applies `allow` in the kernel too (i#851): on Linux, attaches a
 * classic BPF socket filter to the listening socket `fd` that drops
 * every packet whose source address no range in `allow` holds, so a
 * refused peer's SYN never makes a connection. Accepted sockets inherit
 * it. An IPv4 packet is matched against the IPv4 ranges and an IPv6 one
 * against the IPv6 ranges, as ip_allowed matches accept_one's address.
 * Calling it again replaces the filter (a reload); an empty `allow`
 * removes it. Elsewhere it does nothing. The userspace check stays.
 *
 * @returns false when the filter was not attached (too many ranges,
 *     or the kernel refused it); only the userspace check applies then.
 */
bool attach_allow_filter(int fd, const std::vector<Cidr>& allow);

/**
 * Splits a "host:port" endpoint string (as a CLI takes) into its parts.
 * Accepts a bracketed IPv6 literal ("[::1]:8000", brackets stripped),
 * "host:port", and ":port" (empty host == wildcard, for a bind). A bare
 * IPv6 literal is ambiguous with the port colon, so brackets are the
 * way to give one. The port must be in [0, 65535].
 *
 * @param[out] host Receives the host part (may be empty for wildcard).
 * @param[out] port Receives the parsed port.
 * @returns false on a malformed string (host and port left unspecified).
 */
bool parse_hostport(const std::string& s, std::string& host, int& port);

/**
 * Checks a host as parse_hostport returns it (an IPv6 literal without
 * its brackets) before it goes into a table, a log or a metrics label
 * (i#1698: an mDNS SRV target may hold any bytes).
 *
 * @param host A DNS name of [A-Za-z0-9_-] labels of 1 to 63 bytes
 *     joined by dots, 253 bytes at most, with one trailing dot allowed
 *     ("_" since mDNS names carry it); or an IPv4 literal; or an IPv6
 *     literal, optionally with a "%zone" of [A-Za-z0-9._-].
 * @returns Whether `host` is one of those.
 */
bool valid_host(std::string_view host);

/**
 * TCP connection setup for pipeline-parallel inference across hosts
 * (multi-server). Thin blocking-socket helpers over getaddrinfo; the
 * returned fds carry pipeline::Message frames via write_message /
 * read_message. TCP_NODELAY is set so per-token activations are not
 * held by Nagle, and SO_NOSIGPIPE (where available) so a closed peer
 * does not raise SIGPIPE.
 */

/**
 * Opens a listening TCP socket on host:port. port 0 asks the OS for
 * an ephemeral port, written back to *out_port (may be null).
 * SO_REUSEADDR is set. For a wildcard/dual-stack bind an IPv6 socket
 * is preferred with IPV6_V6ONLY disabled, so behavior does not depend
 * on the host's getaddrinfo ordering and one socket accepts both
 * IPv6 and IPv4 (the latter as v4-mapped, normalized by accept_one).
 *
 * @returns The listen fd (>= 0), or -1 on failure.
 */
int listen_on(const std::string& host, int port, int* out_port);

/**
 * Accepts one connection on a listen fd. An IPv4-mapped IPv6 peer
 * (::ffff:a.b.c.d, seen on a dual-stack socket) is normalized to its
 * dotted-quad form so an IPv4 allowlist rule still matches an IPv4
 * client.
 *
 * With timeout_ms > 0 the wait for a peer is bounded (poll on the listen
 * fd, retrying EINTR against a shared deadline) so a peer that never
 * arrives -- e.g. a downstream chain that never wires up -- fails fast
 * instead of blocking forever; timeout_ms == 0 blocks indefinitely.
 *
 * @param peer_ip If non-null, receives the peer's numeric address.
 * @param timeout_ms 0 blocks; otherwise give up after this many ms.
 * @returns The connection fd (>= 0), or -1 on failure/timeout; on an
 *   accept() failure errno is accept()'s.
 */
int accept_one(int listen_fd, std::string* peer_ip = nullptr,
               int timeout_ms = 0);

/**
 * Tells if an accept() error means the process or the host has no room
 * for another socket (EMFILE, ENFILE, ENOBUFS, ENOMEM; i#1677). The
 * pending connection stays in the backlog, so a level-triggered poller
 * keeps reporting the listen fd: the caller stops watching it until a
 * connection closes, or for kAcceptPauseMs when it owns no connection
 * that could close.
 *
 * @param err The errno of the failed accept.
 */
bool accept_out_of_room(int err);

/** How long to stop watching a listen fd after accept_out_of_room. */
inline constexpr int kAcceptPauseMs = 100;

/**
 * Connects to host:port. With timeout_ms > 0 the connect uses a
 * non-blocking socket and gives up after the timeout (so a dead or
 * unreachable downstream fails fast instead of hanging on the OS
 * default); timeout_ms == 0 is a blocking connect.
 *
 * @returns The connection fd (>= 0), or -1 on failure/timeout.
 */
int connect_to(const std::string& host, int port, int timeout_ms = 0);

/**
 * Starts a NON-BLOCKING connect to a numeric `ip`:`port` and returns the
 * socket fd immediately, without waiting for the handshake. The fd is
 * left non-blocking; the caller registers it for write-readiness and,
 * on the first writable event, calls connect_result() once to learn the
 * outcome. `ip` must be a numeric address (resolve a hostname first,
 * e.g. via Resolver), so this issues no DNS and never blocks -- it is
 * the dial primitive for the event loop (issue 39).
 *
 * @returns The fd (>= 0), connecting in the background (or already
 *     connected), or -1 if no socket could be opened / the address was
 *     unparseable / every candidate failed synchronously (not
 *     EINPROGRESS). A -1 is a same-as-failed dial the caller retries.
 */
int dial_start(const std::string& ip, int port);

/**
 * Reads the pending connect outcome on a fd from dial_start exactly ONCE
 * -- SO_ERROR is read-and-clear, so a second read sees success on a
 * failed connect (the lesson from the PR #37 review). Call it on the
 * first write-ready event.
 *
 * @returns 0 if the connection completed, else the connect errno
 *     (ECONNREFUSED, ETIMEDOUT, EHOSTUNREACH, ...) or errno if the
 *     getsockopt itself failed.
 */
int connect_result(int fd);

/**
 * Sets a receive timeout on `fd` (SO_RCVTIMEO): a blocking read that
 * waits longer than `ms` fails with EAGAIN, which read_message reports
 * as kTimeout. ms == 0 clears the timeout (block indefinitely).
 */
void set_recv_timeout(int fd, int ms);

/**
 * Enables and tunes TCP keepalive on `fd` so a silently-dropped peer
 * (crash, cable pull, NAT timeout) is detected in a bounded time
 * instead of a half-open connection hanging forever. idle_s <= 0
 * disables keepalive.
 *
 * Detection takes roughly idle_s + intvl_s * count seconds. Per-OS
 * knobs: Linux TCP_KEEPIDLE/TCP_KEEPINTVL/TCP_KEEPCNT; macOS/BSD
 * TCP_KEEPALIVE (idle) plus TCP_KEEPINTVL/TCP_KEEPCNT where available.
 *
 * @param idle_s  Idle seconds before the first probe (<= 0 disables).
 * @param intvl_s Seconds between probes.
 * @param count   Unacked probes before the connection is dropped.
 */
void set_keepalive(int fd, int idle_s, int intvl_s, int count);

/**
 * Bounds how long sent data may stay unacknowledged on `fd` before the
 * kernel fails the socket (Linux TCP_USER_TIMEOUT; i#1016), so a stream
 * that keeps writing to a host that died is found as fast as keepalive
 * finds an idle one (Linux sends no keepalive probe while data is in
 * flight; the retransmission timeout alone takes about 15 minutes).
 * It also bounds a zero window, so use it where a peer that reads
 * nothing that long is gone anyway (an HTTP client), not on pipeline
 * links. No-op where the OS has no such option (macOS).
 *
 * @param ms The bound in milliseconds; 0 restores the kernel's default.
 */
void set_user_timeout(int fd, int ms);

/** The kernel's round-trip estimate for one TCP connection (i#21). */
struct TcpRtt {
    std::uint32_t rtt_us = 0;     /**< Smoothed round-trip time. */
    std::uint32_t rttvar_us = 0;  /**< Its mean deviation. */
};

/**
 * Reads the kernel's smoothed RTT of a connected TCP socket, with no
 * probe of our own: Linux and FreeBSD TCP_INFO (microseconds), macOS
 * TCP_CONNECTION_INFO (milliseconds, scaled here).
 * @returns nullopt when fd is not a TCP socket, the call fails, or the
 *     platform has no such option.
 */
std::optional<TcpRtt> tcp_rtt(int fd);

/**
 * @returns The numeric "ip:port" of fd's peer ("[ip]:port" for IPv6),
 *     or "" when fd is not a connected socket.
 */
std::string peer_address(int fd);

}  // namespace locus::sys
