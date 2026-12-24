#include "locus/auth/auth_client.hpp"

#include "locus/sys/helper_spawn.hpp"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>

namespace locus::auth {

AuthClient::AuthClient(
    std::vector<std::unique_ptr<HelperConnection>> conns,
    const Clock& clock, AuthConfig cfg, Hooks hooks)
    : clock_(clock),
      cfg_(cfg),
      hooks_(std::move(hooks)),
      positive_(clock, cfg.positive_capacity, cfg.positive_max_bytes,
                cfg.max_purge_per_insert),
      negative_(clock, cfg.negative_capacity, cfg.negative_max_bytes,
                cfg.max_purge_per_insert) {
    assert(!conns.empty() && "AuthClient needs >= 1 connection");
    for (auto& c : conns) {
        auto s = std::make_unique<Slot>();
        s->conn = std::move(c);
        slots_.push_back(std::move(s));
    }
}

void AuthClient::log(const std::string& line) const {
    if (hooks_.log) {
        hooks_.log(line);
    } else {
        std::fprintf(stderr, "locus: %s\n", line.c_str());
    }
}

bool AuthClient::respawn_locked(Slot& s, std::size_t index,
                                std::shared_ptr<HelperConnection>& retired) {
    const std::string name = "auth helper " + std::to_string(index);
    if (s.conn && !s.break_logged) {
        log(name + " broke");
        s.break_logged = true;
    }
    if (!hooks_.respawn) {
        return false;
    }
    const Nanos now = clock_.now();
    if (now < s.next_try) {
        return false;  // inside the backoff window
    }
    // One respawn per window, whether it works or not, so a key that
    // crashes the helper each time costs one spawn per window.
    const Nanos wait = s.backoff > 0 ? s.backoff : cfg_.respawn_backoff_ns;
    s.next_try = now + wait;
    s.backoff = std::min(wait * 2, cfg_.respawn_backoff_max_ns);
    std::string err;
    std::unique_ptr<HelperConnection> c;
    try {
        // This forks while s.m is held. That is safe only because
        // spawn_helper's child does nothing but dup2() and exec (no
        // malloc, no lock between fork and exec); keep it that way.
        c = hooks_.respawn(&err);
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (!c) {
        log(name + " respawn failed (" + (err.empty() ? "no reason" : err) +
            "); next try in " + std::to_string(wait / 1'000'000) + " ms");
        return false;
    }
    retired = std::move(s.conn);  // dropped (and reaped) after s.m
    s.conn = std::move(c);
    s.respawned_at = now;
    s.break_logged = false;
    log(name + " respawned");
    return true;
}

AuthClient::Picked AuthClient::pick() {
    // Round-robin across helpers; each connection is itself
    // pipelined + thread-safe, so this is only for parallelism. A
    // broken one is skipped, or respawned when its backoff allows.
    const std::size_t n = slots_.size();
    const std::size_t start = rr_.fetch_add(1);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t i = (start + k) % n;
        Slot& s = *slots_[i];
        // Declared before the lock: a replaced connection is destroyed
        // (its child reaped) after s.m is released.
        std::shared_ptr<HelperConnection> retired;
        std::lock_guard<std::mutex> lk(s.m);
        if (s.conn && !s.conn->broken()) {
            return {s.conn, &s};
        }
        if (respawn_locked(s, i, retired)) {
            return {s.conn, &s};
        }
    }
    return {};
}

AuthClient::Outcome AuthClient::query_helper(
    const std::string& credential) {
    HelperMessage req;
    req.type = "auth";
    req.set("credential", credential);
    Outcome o;
    const Picked p = pick();
    if (!p.conn) {
        return o;  // no healthy helper: fail closed, no cache
    }
    auto resp = p.conn->request(std::move(req), cfg_.request_timeout);
    if (!resp) {
        return o;  // transport_ok stays false -> fail closed, no cache
    }
    {
        // An answer ends the slot's backoff only after a full
        // respawn_backoff_max with no respawn: good traffic between
        // crashes of a bad key must not bring the wait back to its
        // start each time.
        std::lock_guard<std::mutex> lk(p.slot->m);
        if (p.slot->conn == p.conn && p.slot->backoff > 0 &&
            clock_.now() - p.slot->respawned_at >=
                cfg_.respawn_backoff_max_ns) {
            p.slot->backoff = 0;
        }
    }
    o.transport_ok = true;
    const std::string* ok = resp->get("ok");
    o.ok = (ok != nullptr && *ok == "1");
    if (o.ok) {
        if (const std::string* id = resp->get("identity")) {
            o.identity = *id;
        }
        if (const std::string* na = resp->get("not_after")) {
            std::int64_t v = 0;
            const char* b = na->data();
            const char* e = b + na->size();
            if (std::from_chars(b, e, v).ec == std::errc()) {
                o.not_after = v;
            }
        }
    }
    return o;
}

bool AuthClient::cached(const std::string& credential) {
    std::lock_guard<std::mutex> lk(mu_);
    return positive_.contains(credential) || negative_.contains(credential);
}

AuthClient::Result AuthClient::resolve(
    const std::string& credential) {
    // An over-long key is a deny with no helper call (i#1678): it would
    // only fill the helper's pipe.
    if (cfg_.max_credential_bytes > 0 &&
        credential.size() > cfg_.max_credential_bytes) {
        return {false, "", false};
    }
    std::shared_ptr<InFlight> shared;
    bool leader = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (const std::string* id = positive_.lookup(credential)) {
            return {true, *id};
        }
        if (negative_.lookup(credential) != nullptr) {
            return {false, ""};
        }
        auto it = inflight_.find(credential);
        if (it != inflight_.end()) {
            shared = it->second;  // join the in-flight resolve
        } else {
            shared = std::make_shared<InFlight>();
            inflight_.emplace(credential, shared);
            leader = true;
        }
    }

    if (!leader) {
        std::unique_lock<std::mutex> lk(shared->m);
        shared->cv.wait(lk, [&] { return shared->done; });
        return shared->r;
    }

    // Leader: issue the one helper request (no locks held), then
    // cache the answer and wake any coalesced followers.
    const Outcome o = query_helper(credential);
    const Result res{o.ok, o.identity, !o.transport_ok};
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (o.transport_ok) {
            if (o.ok) {
                const Nanos now = clock_.now();
                Nanos exp = 0;
                if (o.not_after > 0 && cfg_.positive_ttl_ns > 0) {
                    exp = std::min(o.not_after,
                                   now + cfg_.positive_ttl_ns);
                } else if (o.not_after > 0) {
                    exp = o.not_after;
                } else if (cfg_.positive_ttl_ns > 0) {
                    exp = now + cfg_.positive_ttl_ns;
                }
                if (exp > now) {
                    positive_.insert(credential, o.identity, exp);
                }
            } else if (cfg_.negative_ttl_ns > 0) {
                negative_.insert(credential, "",
                                 clock_.now() + cfg_.negative_ttl_ns);
            }
        }
        inflight_.erase(credential);
    }
    {
        std::lock_guard<std::mutex> lk(shared->m);
        shared->r = res;
        shared->done = true;
    }
    shared->cv.notify_all();
    return res;
}

void AuthClient::report_event(HelperMessage ev) {
    if (const Picked p = pick(); p.conn) {
        p.conn->notify(std::move(ev));
    }  // no healthy helper: the event is dropped
}

AuthClient::Hooks spawn_hooks(std::vector<std::string> argv) {
    AuthClient::Hooks h;
    h.respawn = [argv = std::move(argv)](std::string* err) {
        return sys::spawn_helper(argv, err);
    };
    return h;
}

}  // namespace locus::auth
