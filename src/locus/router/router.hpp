#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "locus/auth/auth_client.hpp"
#include "locus/auth/token_cache.hpp"
#include "locus/http/client.hpp"
#include "locus/http/server.hpp"
#include "locus/pipeline/mdns.hpp"
#include "locus/pipeline/resolver.hpp"
#include "locus/sys/net.hpp"

namespace locus::router {

/**
 * locus-router (issue 388): one URL in front of dedicated locus
 * instances, one kind of request per instance. The router reads each
 * request's path (and, for chat, its body), picks a healthy instance
 * that serves that kind (and the requested model, when it names one),
 * and proxies the request, streaming SSE replies through as they
 * arrive.
 */

/** What a request asks for; an instance lists the kinds it serves in
 * its /v1/models (`locus_kinds`). */
enum class Kind {
    kText,
    kImageToText,
    kImage,
    kVideo,
    kSpeech,
    kRerank,
    kClassify,
    /** /v1/images/edits (i#633); kImage is /v1/images/generations. */
    kImageEdit
};

/** @returns the wire name: text, image-to-text, image, video, speech,
 *  rerank, classify, image-edit. */
std::string_view kind_name(Kind k);

/**
 * A client's text made safe for one log line (i#1890): a backslash or
 * a double quote gets a backslash before it, and every control byte
 * (below 0x20, and 0x7f) becomes \xNN, so a "\r" or an ESC cannot
 * forge a line or drive the terminal. Other bytes pass as they are.
 * @param s The text.
 * @returns The escaped text.
 */
std::string log_safe(std::string_view s);
/** @returns the kind for a wire name, or nullopt. */
std::optional<Kind> parse_kind(std::string_view name);

/** How the router sorts one request. */
struct Route {
    Kind kind = Kind::kText;
    /** The body's `model`, when it names one ("" otherwise). */
    std::string model;
    /** The session key (session_key()); "" when there is none. */
    std::string session;
    /** /v1/embeddings: also served by a classify instance that lists
     *  the body's model (its image embeddings). */
    bool embeddings = false;
};

/**
 * The key that sends one conversation to one instance, so its prefix
 * cache and hot experts are reused: the client's own key when it sends
 * one (the `X-Session-Id` header, OpenAI's `prompt_cache_key`,
 * Anthropic's `metadata.user_id`), else a hash of the prompt's start
 * (the system prompt and the first user turn, which every later turn
 * resends).
 * @param header The X-Session-Id header ("" when absent).
 * @param body The request body (JSON; anything else gives "").
 */
std::string session_key(std::string_view header, std::string_view body);

/** @returns How many request bodies the router parsed in this process
 *  (parse_body in router_json.hpp; for tests: handle() parses each
 *  proxied body once). */
std::uint64_t body_parses();

/**
 * The id the router gives a video job, so a later GET /v1/videos/{id}
 * reaches the instance that made it with no table: "video_", the
 * instance's host:port in hex, "_", then the instance's own id without
 * its "video_" prefix; an id without that prefix goes whole after a
 * second "_", so split_video_id gives back any id. It stays an id of
 * word characters when the instance's id is one.
 * @param instance The instance's host:port.
 * @param id The instance's job id (locus makes "video_" and hex
 *     digits).
 */
std::string router_video_id(std::string_view instance, std::string_view id);

/**
 * Splits an id from router_video_id().
 * @param[out] instance The instance's host:port.
 * @param[out] id The instance's own id.
 * @returns false for an id the router did not make.
 */
bool split_video_id(std::string_view rid, std::string& instance,
                    std::string& id);

/** @returns the rendezvous score of `instance` (host:port) for `key`:
 * a 64-bit FNV-1a hash of both, the same in every router. */
std::uint64_t rendezvous_score(std::string_view key,
                               std::string_view instance);

/**
 * Sorts a request by its path, and for chat, messages and responses by
 * whether the body carries an image part.
 * @param path The request path.
 * @param body The raw body (may be empty).
 * @returns nullopt for a path the router does not proxy.
 */
std::optional<Route> classify(std::string_view path, std::string_view body);

/** One locus instance behind the router, as last seen. */
struct Instance {
    std::string host;
    int port = 0;
    bool healthy = false;
    std::vector<Kind> kinds;
    std::vector<std::string> models;
    /** The /v1/models data entries, for the router's own listing. */
    std::string models_json;
    /** Found by a name: an SRV name or a scan entry (not given as
     *  host:port). One entry per host:port, whichever names list it. */
    bool from_srv = false;
    /** The SRV names and scan entries ("scan:CIDR:PORT") whose last
     *  answer lists it, sorted. */
    std::vector<std::string> srv;
    /** Registered itself (POST /locus/register). */
    bool from_reg = false;
    /** When its last registration runs out. */
    std::chrono::steady_clock::time_point reg_until{};
    /** Found by SRV or by registration, and neither lists it now (no
     *  name lists it, and its registration ran out or was dropped):
     *  never picked again unless it is listed once more. */
    bool gone = false;
};

/** The most instances a router keeps at once, SRV targets and gone
 *  entries included; a new address reuses a gone entry's slot. */
inline constexpr std::size_t kMaxInstances = 1024;

/** Router settings. */
struct RouterConfig {
    /** "127.0.0.1" (the default, as locus-server, i#1695): loopback
     *  only; "::1": IPv6 loopback; "": every interface, IPv6 and IPv4
     *  on one socket; "0.0.0.0": IPv4 only. */
    std::string host = "127.0.0.1";
    int port = 8080;
    /** Instances as host:port (a name is resolved on each connect), or
     * "srv:NAME": the targets of NAME's DNS SRV records (the lowest
     * priority's), looked up again on every refresh, so instances
     * join and leave with the record. An empty or failed answer keeps
     * the targets the name listed last. */
    std::vector<std::string> instances;
    /** The SRV lookup (tests set a fake); null: dns_srv_lookup. */
    std::function<std::vector<pipeline::SrvTarget>(const std::string&)>
        srv_lookup;
    /** An instance may also be "scan:CIDR:PORT" (IPv4, at most 1024
     * addresses, so /22 or longer): every address of the range is
     * probed on PORT for a locus /v1/models, once at start and then
     * every scan_every refreshes; the ones that answer are the
     * instances of that entry until a scan no longer finds them. */
    int scan_every = 6;
    /** An instance may also be "mdns:SERVICE" (for example
     * "mdns:_locus._tcp"): the instances that answer a DNS-SD browse
     * for SERVICE.local on the LAN, browsed again on every refresh.
     * An empty answer keeps the instances it listed last (mDNS
     * packets get lost); one it stops listing drops out. */
    pipeline::MdnsBrowse mdns;
    /** The browse (tests set a fake); null: pipeline::mdns_browse. */
    std::function<std::vector<pipeline::SrvTarget>(const std::string&)>
        mdns_lookup;
    /** Guard instances (--guard, i#1161), as host:port or "srv:NAME":
     * when any is set, each text request (chat, messages, responses,
     * completions, image-to-text) is first sent to one of them
     * (POST /v1/guard/{api}, the client's body) and goes on only when it
     * allows it. Named explicitly, never discovered: a guard decides
     * what passes. None answering rejects the request (503). */
    std::vector<std::string> guards;
    /** Keys an instance may register itself with (POST /locus/register
     * and /locus/deregister, Authorization: Bearer KEY). Empty: registration
     * is off (404), since anyone who could register could take the
     * router's traffic. */
    std::vector<std::string> register_keys;
    /** Refuse an instance or guard host that is not a host name or IP
     *  literal (sys::valid_host, i#1698). Tests turn it off to reach
     *  the /metrics label escape with such a host. */
    bool check_hosts = true;
    /** How often /v1/models is fetched from each instance. */
    int refresh_ms = 10000;
    /** Load bound: an instance with more requests in flight than this
     * times the average over its kind's candidates passes the request
     * to the key's next instance. */
    double load_factor = 1.25;
    /** Idle kept-alive connections kept per instance. */
    int pool_size = 8;
    /** The largest request body the router reads (bytes; the http
     *  server's default, 8 MiB); a larger one is refused. */
    std::size_t max_body_bytes = http::Limits{}.max_body_bytes;
    /** Toward the instances. Media requests can take minutes, so the
     * read deadline is per gap between reads, not per request. */
    http::ClientOptions upstream;
    /** The read timeout of image, speech and video requests (ms; 0 = no
     *  limit): a buffered image sends nothing until it is done, which on
     *  the CPU takes minutes (i#605). */
    int media_read_timeout_ms = 30 * 60 * 1000;
    /** The read timeout of every other request (ms; 0 = no limit): a
     *  buffered chat sends nothing until its reply is done, and a
     *  streamed one nothing during its prefill, both minutes on a CPU
     *  (i#610). A dead instance is caught by the health polls. */
    int text_read_timeout_ms = 30 * 60 * 1000;
    /** The read timeout of a guard check (ms; 0 = no limit): shorter
     *  than a chat's, so a hung guard fails over sooner; above the
     *  guard's cold check (121 s for a 2100-token chat with a 1B
     *  llama-guard on an SSE4 CPU), so a slow guard is not taken for
     *  a hung one. */
    int guard_read_timeout_ms = 300 * 1000;
    int worker_threads = 16;
    /** Open connections one client address may hold (i#625 F21); 0 =
     *  no cap. */
    std::size_t max_conns_per_ip = 0;
    /** TCP keepalive on client sockets (i#994; http::ServerConfig's
     *  keepalive fields): idle seconds (0 = off), interval, count. */
    int keepalive_idle_s = 30;
    int keepalive_intvl_s = 10;
    int keepalive_count = 3;

    /** Client keys: when set, every request but /health needs a key
     * this auth helper allows (Authorization: Bearer, or x-api-key),
     * else a 401. The argv of the helper, as locus-server takes it. */
    std::vector<std::string> auth_helper_argv;
    std::size_t auth_helpers = 1;
    auth::AuthConfig auth_cache;

    /** What the router sends the instances as a credential. */
    enum class UpstreamAuth {
        kClient,  ///< the client's own Authorization / x-api-key
        kNone,    ///< nothing: instances trust the router
        kKey,     ///< the key set for the instance (instance_keys)
    };
    UpstreamAuth upstream_auth = UpstreamAuth::kClient;
    /** For kKey: host:port to key; "*" is the key of any other. */
    std::map<std::string, std::string> instance_keys;
};

/**
 * @returns The startup warning for an "mdns:" or "scan:" source under
 *     UpstreamAuth::kClient (i#537): every client's key then goes to
 *     whatever host answers on the network; "" otherwise.
 */
std::string discovery_auth_warning(const RouterConfig& cfg);

/**
 * @returns The startup warning for a router that is not on loopback
 *     (pipeline::is_loopback_host) and has no auth helper (i#1695):
 *     anyone who reaches it can use it; "" otherwise.
 */
std::string exposure_warning(const RouterConfig& cfg);

/**
 * @returns Why the router must not start, or "" (i#1695): with
 *     UpstreamAuth::kKey, off loopback and no auth helper, any client
 *     that reaches it would be forwarded with the router's own instance
 *     keys.
 */
std::string exposure_error(const RouterConfig& cfg);

/**
 * Parses an instance-keys file: one "host:port key" (or "* key") per
 * line; blank lines and lines starting with '#' are skipped.
 * @throws std::invalid_argument on a malformed line.
 */
std::map<std::string, std::string> parse_instance_keys(std::string_view text);

/**
 * The router: an http::Server whose handler proxies each request to an
 * instance. Instances are polled for their kinds and models on start
 * and every refresh_ms; one that fails the poll is skipped until it
 * answers again.
 */
class Router {
  public:
    /** @throws std::invalid_argument on a malformed instance address. */
    explicit Router(RouterConfig cfg);
    ~Router();
    Router(const Router&) = delete;
    Router& operator=(const Router&) = delete;

    /** Polls the instances once, then serves. @returns the bound port,
     * or -1 if the bind failed. */
    int start();
    /** Stops serving and polling. Safe to call more than once. */
    void stop();
    /** Blocks until stop(). */
    void wait();

    /** Polls every instance now (also run by the refresh thread). */
    void refresh();
    /** @returns a copy of the instances as last polled. */
    std::vector<Instance> instances() const;

    /**
     * @returns the instance indexes that serve `route`, best first: the
     * ones that list its model (when any does), each group in
     * rendezvous order for the session key (or round robin without
     * one), with instances over the load bound moved after the rest.
     */
    std::vector<int> candidates(const Route& route) const;

    /**
     * @returns how many requests named a model no live instance lists
     * and so went to any instance of their kind (i#1890). The first
     * such request for each model name also logs a line.
     */
    std::uint64_t model_fallbacks() const { return model_fallbacks_.load(); }

  private:
    /** Per instance, kept across refreshes: requests in flight and
     * idle connections. */
    struct Slot {
        std::atomic<int> inflight{0};
        /** Bumped (under mu_) when the slot is given to a new address,
         *  so a request or poll that copied the old address can tell. */
        std::atomic<std::uint64_t> gen{0};
        std::mutex mu;
        std::vector<std::shared_ptr<http::Client>> idle;
        // For /metrics: requests answered from this instance, the ones
        // that failed upstream, streams a client left, wall seconds.
        std::atomic<std::uint64_t> requests{0};
        std::atomic<std::uint64_t> errors{0};
        std::atomic<std::uint64_t> client_left{0};
        std::atomic<std::uint64_t> busy_ns{0};
    };

    /** Routes one request. @param caller The client's identity from
     *  the key check (empty with auth off), sent on (i#1791). */
    void handle(const http::Request& req, http::ServerResponse& res,
                const std::string& caller);
    void models(http::ServerResponse& res) const;
    /** The router's own Prometheus metrics, per instance. */
    void metrics(http::ServerResponse& res) const;

    /** One guard instance's /metrics counters (i#1161), kept by
     *  host:port so an SRV refresh does not reset them. */
    struct GuardStats {
        std::atomic<std::uint64_t> checks{0};    ///< answered verdicts
        std::atomic<std::uint64_t> rejects{0};   ///< its 400s
        std::atomic<std::uint64_t> failures{0};  ///< 500s, no answer
        std::atomic<std::uint64_t> ns{0};        ///< time of its checks
    };
    /**
     * Checks a text request with a guard instance (cfg_.guards): tries
     * them in rendezvous order for the session key, moving on after a
     * connect failure, a busy 503 or any reply that is not a verdict.
     * @returns true to go on routing; false when res holds the reply
     *     (the guard's own 400 or 500, or a 503 when none answered).
     */
    bool check_guard(const http::Request& req, const Route& rt,
                     http::ServerResponse& res, const std::string& caller);
    /** @returns The guard instances now, as (host, port): cfg_.guards'
     *  host:port entries and each srv: name's current targets. */
    std::vector<std::pair<std::string, int>> guard_targets() const;
    /** @returns gstats_[key], made on first use. */
    GuardStats& guard_stats(const std::string& key);

    /** One candidate instance, copied under mu_ when it was picked: a
     *  request reads only this copy, never inst_[i] without mu_. */
    struct Pick {
        std::size_t i = 0;      ///< its slot
        std::uint64_t gen = 0;  ///< slots_[i].gen when picked
        /** host, port, from_srv and from_reg only (for the
         *  connection and instance_key). */
        Instance in;
    };
    /** @returns candidates(), with each instance's copy. */
    std::vector<Pick> pick(const Route& route) const;
    /** @returns The copy of inst_[i] a Pick holds (mu_ held). */
    Pick pick_of(std::size_t i) const;

    /**
     * An idle connection to the instance in p's slot, or a new client to
     * p's address. The caller holds a request in flight on the slot, so
     * the slot is not reused meanwhile.
     */
    std::shared_ptr<http::Client> take(const Pick& p);
    /**
     * Returns a client to slot i's pool (up to pool_size), or closes it
     * when the slot went to another address since (its gen is not
     * `gen`).
     */
    void give(std::size_t i, std::shared_ptr<http::Client> c,
              std::uint64_t gen);
    /**
     * Puts a new address in the table (mu_ held): in the first gone
     * slot with no request in flight (its gen bumped, idle pool closed
     * and counters zeroed), else in a new slot.
     * @returns Its index, or kMaxInstances when the table is full.
     */
    std::size_t add_instance(Instance in,
                             std::chrono::steady_clock::time_point now);

    /** The head stage: the client key check (cfg_.auth_helper_argv);
     * a good key's identity goes to ctx.identity (i#1791).
     * @returns true to reject (res holds the 401). */
    bool reject(const http::Request& head, http::ServerResponse& res,
                http::RequestContext& ctx);
    /** The request's headers for instance `in`: the client's, minus
     * hop-by-hop ones and any X-Locus-Caller, with the credential the
     * upstream_auth mode sends, X-Locus-Caller (base64 of `caller`,
     * when not empty, i#1791) and the router's loop mark
     * (X-Locus-Router). */
    std::vector<std::pair<std::string, std::string>> upstream_headers(
        const http::Request& req, const Instance& in,
        const std::string& caller) const;
    /** The instance key for `in`: its own "HOST:PORT KEY" line, else
     * the "*" line, but "*" only for an instance given as host:port:
     * one found by SRV or registration gets a key only from a line
     * that names it, so a key goes only to an address the operator
     * named. @returns nullptr when there is none. */
    const std::string* instance_key(const Instance& in) const;

    RouterConfig cfg_;
    auth::WallClock clock_;
    std::unique_ptr<auth::AuthClient> auth_;  ///< null: no key check
    /** Adds the targets of every SRV name to inst_ and marks the ones
     *  a name no longer lists as gone (run first by refresh). */
    void expand_srv();
    /** Browses every mdns: service and merges its answer (run by
     *  refresh after expand_srv). */
    void expand_mdns();
    /** Probes every scan entry's addresses and merges the ones that
     *  answer (run by refresh every scan_every refreshes). */
    void scan();
    /** Merges one source's current targets (an SRV name's answer, or
     *  a scan's hits) into inst_: adds new host:ports, adds or drops
     *  `name` from each found entry's names, and marks an entry gone
     *  when no source lists it. Takes mu_. */
    void merge_listing(const std::string& name,
                       const std::vector<std::pair<std::string, int>>& targets);
    /** @returns Whether `host` may join the table: sys::valid_host, or
     *  any host when RouterConfig::check_hosts is off. */
    bool host_ok(const std::string& host) const {
        return !cfg_.check_hosts || sys::valid_host(host);
    }

    /** One "scan:CIDR:PORT" entry. */
    struct ScanSpec {
        std::string name;      ///< the entry as given, as its source name
        std::uint32_t first;   ///< the first address probed, host order
        std::uint32_t count;   ///< addresses probed
        int port;
    };
    std::vector<ScanSpec> scans_;
    std::atomic<std::uint64_t> refreshes_{0};  ///< for scan_every
    /** POST /locus/register and /locus/deregister
     *  (RouterConfig::register_keys). */
    void registration(const http::Request& req, http::ServerResponse& res);
    /** Polls one instance's /v1/models into `in` (no lock held). */
    void poll(Instance& in) const;

    mutable std::mutex mu_;
    /** Guard instances' counters, by host:port (gmu_). */
    mutable std::mutex gmu_;
    std::map<std::string, std::unique_ptr<GuardStats>> gstats_;
    /** The guard instances now (gmu_): the host:port entries, then each
     *  srv: name's targets as its last lookup gave them. */
    std::vector<std::pair<std::string, int>> guard_cache_;
    /** Each guard srv: name's last answer (gmu_). */
    std::map<std::string, std::vector<std::pair<std::string, int>>>
        guard_srv_;
    /** The instances (under mu_). It never shrinks; a new address takes
     *  a gone entry's slot when no request is in flight there, and that
     *  bumps slots_[i].gen, so a copied index is checked with its gen. */
    std::vector<Instance> inst_;
    /** One per instance, kMaxInstances allocated up front: adding an
     *  instance never moves a Slot a request is using. */
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::string> srv_names_;
    /** The services of the "mdns:SERVICE" entries. */
    std::vector<std::string> mdns_services_;
    mutable std::atomic<std::uint64_t> rr_{0};
    /** model_fallbacks(), and the model names already logged for it
     *  (fb_mu_; at most kMaxFallbackNames, so a client that sends a new
     *  name each time cannot grow it). */
    mutable std::atomic<std::uint64_t> model_fallbacks_{0};
    mutable std::mutex fb_mu_;
    mutable std::set<std::string> fb_logged_;
    static constexpr std::size_t kMaxFallbackNames = 64;
    std::unique_ptr<http::Server> server_;
    std::thread refresher_;
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stopping_ = false;
};

/**
 * Parses a --register-keys file: one key per line, surrounding spaces
 * trimmed; blank lines and lines starting with '#' are skipped.
 */
std::vector<std::string> parse_register_keys(std::string_view text);

/**
 * Parses a router URL for --register: "http://HOST:PORT", with an
 * optional trailing "/". @returns false for anything else (https is
 * not supported).
 */
bool parse_router_url(std::string_view url, std::string& host, int& port);

/**
 * Keeps one instance registered with a router (locus-server
 * --register): registers it once start() is called, again every
 * ttl_s / 3, and deregisters it on stop(). A failed call is retried on
 * the next tick; an instance that dies without stop() drops out of
 * the router when its last registration runs out.
 */
class Registrar {
  public:
    struct Config {
        std::string router_host;
        int router_port = 0;
        std::string address;  ///< HOST:PORT the router reaches this at
        std::string key;      ///< one of the router's register_keys
        int ttl_s = 30;
        /** Before the first registration, so the server is listening
         *  when the router polls it. */
        int first_delay_ms = 1000;
    };

    explicit Registrar(Config cfg);
    ~Registrar();
    Registrar(const Registrar&) = delete;
    Registrar& operator=(const Registrar&) = delete;

    /** Starts the heartbeat thread. */
    void start();
    /** Stops it and deregisters (idempotent). */
    void stop();

    /** One registration. @returns whether the router took it. */
    bool register_once();
    /** One deregistration. @returns whether the router took it. */
    bool deregister();

  private:
    /** POSTs this instance to `path` (/locus/register or
     *  /locus/deregister). @returns whether the router took it. */
    bool call(const std::string& path);

    Config cfg_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    bool started_ = false;
};

}  // namespace locus::router
