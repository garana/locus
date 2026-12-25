#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "locus/auth/token_cache.hpp"
#include "locus/sys/helper_connection.hpp"
#include "locus/sys/helper_message.hpp"

namespace locus::auth {

// The helper transport lives in sys/ (R65); the auth protocol on top of
// it stays here.
using sys::HelperConnection;
using sys::HelperMessage;

/** AuthClient tuning (derived from server config by the caller). */
struct AuthConfig {
    /** Per-helper-request timeout. */
    std::chrono::milliseconds request_timeout{1000};
    /** Positive (allowed) cache: entry cap, byte budget, and a cap
     * on the helper's not_after lifetime (0 = honor not_after). */
    std::size_t positive_capacity = 4096;
    std::size_t positive_max_bytes = 0;
    Nanos positive_ttl_ns = 0;
    /** Negative (denied) cache: entry cap, byte budget, lifetime. */
    std::size_t negative_capacity = 4096;
    std::size_t negative_max_bytes = 0;
    Nanos negative_ttl_ns = 2'000'000'000;  // 2s
    /** Expired-tail purge cap per cache insert. */
    std::size_t max_purge_per_insert = 8;
    /** A longer credential is denied with no helper call (i#1678); 8
     * KiB fits a JWT with claims. 0 = no cap. */
    std::size_t max_credential_bytes = 8192;
    /** Wait before a broken helper's first respawn after a failed or
     * crashed one, doubling per respawn up to respawn_backoff_max; back
     * to the start once a helper answers after a full
     * respawn_backoff_max without a respawn. */
    Nanos respawn_backoff_ns = 100'000'000;       // 100 ms
    Nanos respawn_backoff_max_ns = 5'000'000'000;  // 5 s
};

/**
 * Resolves an opaque credential to an allow/deny + identity by asking
 * a pool of helper connections, with a positive+negative TokenCache
 * and single-flight coalescing (concurrent resolves of the SAME
 * credential issue one helper request and share the answer). Also
 * pushes locus's request-lifecycle events to the helper over the same
 * sockets. Thread-safe: many http::Server worker threads share one
 * client. Fails CLOSED -- a timeout/broken helper resolves to deny
 * and is not cached (so a transient hiccup is not remembered).
 * A broken connection is skipped, and replaced through Hooks::respawn
 * with a backoff (i#1678); each break and respawn is logged.
 */
class AuthClient {
  public:
    struct Result {
        bool ok = false;
        std::string identity;
        /** No helper answered (timeout, or none healthy): the caller
         * answers 503, not 401, since the key may be good (i#1678). */
        bool unavailable = false;
    };

    /** Optional behavior for a broken connection (i#1678). */
    struct Hooks {
        /** Makes a new helper connection, or nullptr with *err set.
         * Empty: a broken connection stays broken (it is skipped). */
        std::function<std::unique_ptr<HelperConnection>(std::string* err)>
            respawn;
        /** Receives one line per break, respawn and failed respawn;
         * empty logs to stderr. */
        std::function<void(const std::string&)> log;
    };

    /** @param conns Helper connections (>=1); injected so the core
     *      is testable over socketpairs. @param clock For cache
     *      expiry and the respawn backoff (wall clock in production;
     *      must outlive this). @param hooks Respawn and log. */
    AuthClient(std::vector<std::unique_ptr<HelperConnection>> conns,
               const Clock& clock, AuthConfig cfg, Hooks hooks = {});

    AuthClient(const AuthClient&) = delete;
    AuthClient& operator=(const AuthClient&) = delete;

    /** Resolves `credential`. Cache hit is immediate; a miss issues
     * (or joins) one helper request. Blocking (safe on an http::Server
     * worker thread). */
    Result resolve(const std::string& credential);

    /**
     * Tells if resolve(credential) would answer from the cache (an
     * allow or a deny that has not expired), so it would do no helper
     * I/O. A pure lookup: no LRU promotion, no metrics. An expired entry
     * is a miss, so a revoked token goes back to the helper.
     *
     * @returns true on a live cache entry of either kind.
     */
    bool cached(const std::string& credential);

    /** Fire-and-forget push of a request-lifecycle event (create /
     * update / cancel) to a helper. */
    void report_event(HelperMessage ev);

  private:
    struct Outcome {
        bool ok = false;
        std::string identity;
        Nanos not_after = 0;
        bool transport_ok = false;  // false = timeout/broken helper
    };
    /** In-flight single-flight state shared by coalesced resolvers. */
    struct InFlight {
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        Result r;
    };

    /** One helper connection and its respawn state. `conn` is read
     * and swapped only under `m`; a request holds its own shared_ptr,
     * so a swap never frees a connection in use. */
    struct Slot {
        std::mutex m;
        std::shared_ptr<HelperConnection> conn;
        Nanos backoff = 0;      // the wait after the next respawn
        Nanos next_try = 0;     // no respawn before this time
        Nanos respawned_at = 0;  // when the last respawn happened
        bool break_logged = false;
    };
    /** A picked connection and the slot it came from. */
    struct Picked {
        std::shared_ptr<HelperConnection> conn;
        Slot* slot = nullptr;
    };

    /** @returns A healthy connection (respawning a broken one whose
     *      backoff has passed), or an empty conn when none is. */
    Picked pick();
    /** With s.m held: logs the break once and respawns when allowed.
     *  @param retired Gets the old connection, to drop after s.m. */
    bool respawn_locked(Slot& s, std::size_t index,
                        std::shared_ptr<HelperConnection>& retired);
    void log(const std::string& line) const;
    Outcome query_helper(const std::string& credential);

    const Clock& clock_;
    AuthConfig cfg_;
    Hooks hooks_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::atomic<std::size_t> rr_{0};

    std::mutex mu_;  // guards caches + inflight_
    TokenCache positive_;
    TokenCache negative_;
    std::unordered_map<std::string, std::shared_ptr<InFlight>>
        inflight_;
};

/**
 * Hooks whose respawn launches `argv` again with sys::spawn_helper
 * (i#1678), for locus-server and locus-router.
 * @returns Hooks with respawn set and the stderr log.
 */
AuthClient::Hooks spawn_hooks(std::vector<std::string> argv);

}  // namespace locus::auth
