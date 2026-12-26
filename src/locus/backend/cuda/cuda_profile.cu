#include "locus/backend/cuda/cuda_profile.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "locus/backend/gpu_profile.hpp"
#include "locus/metrics/expert_metrics.hpp"

namespace locus::backend::cuda_detail {
namespace {

// A new reference event a second: cudaEventElapsedTime returns float
// milliseconds, which lose precision far from their reference (an hour
// away, about 0.25 ms), so each span is timed from a recent one.
constexpr std::uint64_t kRefEveryNs = 1'000'000'000;
// Poll the pending pairs at least this often, or once this many wait.
constexpr std::uint64_t kPollEveryNs = 20'000'000;
constexpr std::size_t kPollPending = 64;
// The GPU-to-host clock offset is the smallest one seen in the last
// one to two of these, so it follows a slow drift between the clocks.
constexpr std::uint64_t kEpochNs = 10'000'000'000;

/** A reference event; abs_ms is its time from the device's first one. */
struct Ref {
    std::uint64_t seq = 0;
    cudaEvent_t ev = nullptr;
    double abs_ms = 0;
    bool known = false;
};

/** One timed scope: its two events, the reference before it, its stack. */
struct Pair {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    std::uint64_t ref_seq = 0;
    std::string stack;
};

struct Device {
    std::string label;
    std::deque<Ref> refs;  // oldest first
    std::uint64_t next_ref_seq = 0;
    std::uint64_t last_ref_ns = 0;
    std::deque<Pair> pending;
    std::vector<cudaEvent_t> free_events;
    // The references of the scopes still open: not pending yet, so
    // trim_refs must keep these as well.
    std::multiset<std::uint64_t> open_refs;
    // host ns = GPU ns + offset. A pair is seen complete no earlier than
    // it ended, so each sighting gives an upper bound on the offset; the
    // smallest over the current and previous epochs is the estimate.
    bool have_cur = false;
    bool have_prev = false;
    double cur = 0;
    double prev = 0;
    std::uint64_t epoch_start = 0;
};

struct State {
    std::mutex mu;
    std::map<int, Device> devices;
    std::uint64_t last_poll_ns = 0;
};

State& state() {
    static State s;
    return s;
}

/** Read on every scope (one atomic load), so a recorder installed or
 *  removed at run time takes effect at once. */
bool enabled() { return gpu_profile() != nullptr; }

thread_local int t_depth = 0;  // default-stream scopes open on a thread

cudaEvent_t take_event(Device& d) {
    if (!d.free_events.empty()) {
        cudaEvent_t e = d.free_events.back();
        d.free_events.pop_back();
        return e;
    }
    cudaEvent_t e = nullptr;
    if (cudaEventCreate(&e) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return e;
}

Device& device_locked(State& s) {
    int dev = 0;
    cudaGetDevice(&dev);
    auto [it, added] = s.devices.try_emplace(dev);
    if (added) {
        it->second.label = "cuda" + std::to_string(dev);
    }
    return it->second;
}

/** Records a reference event on the default stream when the last one
 *  is a second old; the first is time zero. The legacy default stream
 *  orders against blocking streams; the prefetch stream is created
 *  cudaStreamNonBlocking, so a reference never waits on its copies. */
void maybe_ref(Device& d, std::uint64_t now) {
    if (!d.refs.empty() && now - d.last_ref_ns < kRefEveryNs) {
        return;
    }
    cudaEvent_t e = take_event(d);
    if (e == nullptr) {
        return;
    }
    if (cudaEventRecord(e, nullptr) != cudaSuccess) {
        cudaGetLastError();
        d.free_events.push_back(e);
        return;
    }
    Ref r;
    r.seq = d.next_ref_seq++;
    r.ev = e;
    r.known = d.refs.empty();  // the first is time zero
    d.refs.push_back(r);
    d.last_ref_ns = now;
}

/** Places each completed reference on the chain from the first one. */
void resolve_refs(Device& d) {
    for (std::size_t i = 1; i < d.refs.size(); ++i) {
        Ref& r = d.refs[i];
        if (r.known) {
            continue;
        }
        const Ref& p = d.refs[i - 1];
        if (!p.known) {
            break;
        }
        float ms = 0;
        const cudaError_t e = cudaEventElapsedTime(&ms, p.ev, r.ev);
        if (e != cudaSuccess) {
            cudaGetLastError();  // not ready yet: try at the next poll
            break;
        }
        r.abs_ms = p.abs_ms + ms;
        r.known = true;
    }
}

/** Frees the references no pending pair or open scope needs, keeping
 *  the newest one that is placed. */
void trim_refs(Device& d) {
    std::uint64_t need = d.next_ref_seq;
    for (const Pair& p : d.pending) {
        need = std::min(need, p.ref_seq);
    }
    if (!d.open_refs.empty()) {
        need = std::min(need, *d.open_refs.begin());
    }
    while (d.refs.size() > 1 && d.refs[1].known && d.refs[1].seq <= need) {
        d.free_events.push_back(d.refs.front().ev);
        d.refs.pop_front();
    }
}

const Ref* find_ref(const Device& d, std::uint64_t seq) {
    for (const Ref& r : d.refs) {
        if (r.seq == seq) return &r;
    }
    return nullptr;
}

void observe_offset(Device& d, double obs, std::uint64_t now) {
    if (now - d.epoch_start >= kEpochNs) {
        d.prev = d.cur;
        d.have_prev = d.have_cur;
        d.have_cur = false;
        d.epoch_start = now;
    }
    if (!d.have_cur || obs < d.cur) {
        d.cur = obs;
        d.have_cur = true;
    }
}

double offset_of(const Device& d) {
    if (d.have_cur && d.have_prev) return std::min(d.cur, d.prev);
    return d.have_cur ? d.cur : d.prev;
}

void poll_locked(State& s, std::uint64_t now) {
    s.last_poll_ns = now;
    GpuProfile* prof = gpu_profile();
    struct Done {
        double a_ms;
        double b_ms;
        std::string stack;
    };
    for (auto& [dev, d] : s.devices) {
        resolve_refs(d);
        std::vector<Done> done;
        for (auto it = d.pending.begin(); it != d.pending.end();) {
            const Ref* r = find_ref(d, it->ref_seq);
            if (r == nullptr && !d.refs.empty() &&
                it->ref_seq < d.refs.front().seq) {
                // Its reference is gone (it should not be: open scopes
                // keep theirs); drop the pair rather than keep it
                // forever.
                d.free_events.push_back(it->a);
                d.free_events.push_back(it->b);
                it = d.pending.erase(it);
                continue;
            }
            if (r == nullptr || !r->known) {
                ++it;
                continue;
            }
            float ma = 0;
            float mb = 0;
            const cudaError_t ea = cudaEventElapsedTime(&ma, r->ev, it->a);
            const cudaError_t eb = cudaEventElapsedTime(&mb, r->ev, it->b);
            if (ea == cudaErrorNotReady || eb == cudaErrorNotReady) {
                cudaGetLastError();
                ++it;
                continue;
            }
            if (ea == cudaSuccess && eb == cudaSuccess) {
                done.push_back({r->abs_ms + ma, r->abs_ms + mb,
                                std::move(it->stack)});
            } else {
                cudaGetLastError();  // an event that failed: drop it
            }
            d.free_events.push_back(it->a);
            d.free_events.push_back(it->b);
            it = d.pending.erase(it);
        }
        // Every pair seen done ended before now: an offset bound each.
        for (const Done& x : done) {
            observe_offset(d, static_cast<double>(now) - x.b_ms * 1e6, now);
        }
        const double off = offset_of(d);
        for (const Done& x : done) {
            const double a = x.a_ms * 1e6 + off;
            const double b = x.b_ms * 1e6 + off;
            if (prof != nullptr && a > 0 && b > a) {
                prof->add(d.label, x.stack,
                          static_cast<std::uint64_t>(std::llround(a)),
                          static_cast<std::uint64_t>(std::llround(b)));
            }
        }
        trim_refs(d);
    }
}

}  // namespace

ProfScope::ProfScope(std::string_view name, std::string_view detail,
                     cudaStream_t stream)
    : stream_(stream) {
    if (!enabled()) {
        return;
    }
    if (stream == nullptr) {
        counted_ = true;
        if (t_depth++ > 0) {
            return;  // inside another default-stream scope: one span
        }
    }
    const std::string_view phase =
        metrics::run_phase_name(metrics::run_phase());
    std::string s(phase);
    s += ';';
    s += name;
    if (!detail.empty()) {
        s += ' ';
        s += detail;
    }
    const std::size_t n = std::min(s.size(), sizeof(name_) - 1);
    std::copy_n(s.data(), n, name_);
    name_[n] = '\0';

    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    Device& d = device_locked(st);
    maybe_ref(d, gpu_profile_now_ns());
    if (d.refs.empty()) {
        return;
    }
    cudaEvent_t e = take_event(d);
    if (e == nullptr) {
        return;
    }
    if (cudaEventRecord(e, stream_) != cudaSuccess) {
        cudaGetLastError();
        d.free_events.push_back(e);
        return;
    }
    start_ = e;
    // The reference recorded before start_, kept now: by the end
    // another thread may have recorded a newer one, after start_.
    ref_seq_ = d.refs.back().seq;
    d.open_refs.insert(ref_seq_);
}

ProfScope::~ProfScope() {
    if (counted_) {
        --t_depth;
    }
    if (start_ == nullptr) {
        return;
    }
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    Device& d = device_locked(st);
    const auto open = d.open_refs.find(ref_seq_);
    if (open != d.open_refs.end()) {
        d.open_refs.erase(open);  // one instance: others may share it
    }
    cudaEvent_t e = take_event(d);
    if (e == nullptr || cudaEventRecord(e, stream_) != cudaSuccess) {
        cudaGetLastError();
        if (e != nullptr) d.free_events.push_back(e);
        d.free_events.push_back(start_);
        return;
    }
    d.pending.push_back({start_, e, ref_seq_, name_});
    const std::uint64_t now = gpu_profile_now_ns();
    if (d.pending.size() >= kPollPending ||
        now - st.last_poll_ns >= kPollEveryNs) {
        poll_locked(st, now);
    }
}

void prof_poll() {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.devices.empty()) {
        return;  // never recorded: nothing to read back
    }
    poll_locked(st, gpu_profile_now_ns());
}

}  // namespace locus::backend::cuda_detail

namespace locus::backend {

void* cuda_prof_open(const char* name) {
    return new cuda_detail::ProfScope(name);
}

void cuda_prof_close(void* scope) {
    delete static_cast<cuda_detail::ProfScope*>(scope);
}

std::size_t cuda_prof_pending() {
    auto& st = cuda_detail::state();
    std::lock_guard<std::mutex> lock(st.mu);
    std::size_t n = 0;
    for (const auto& [dev, d] : st.devices) {
        n += d.pending.size();
    }
    return n;
}

}  // namespace locus::backend
