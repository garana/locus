#include "locus/backend/gpu_profile.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "locus/sys/pprof.hpp"

namespace locus::backend {
namespace {

constexpr std::uint64_t kSecondNs = 1'000'000'000;

}  // namespace

std::map<std::string, std::uint64_t> share_busy_time(
    const std::vector<GpuSpan>& spans, std::uint64_t from, std::uint64_t to,
    std::uint64_t& idle_ns) {
    std::map<std::string, std::uint64_t> share;
    idle_ns = to > from ? to - from : 0;
    if (to <= from) {
        return share;
    }
    // Each span clipped to the window: a start and an end event. At one
    // time, ends come before starts, so touching spans do not overlap.
    struct Event {
        std::uint64_t t;
        bool start;
        std::size_t span;
    };
    std::vector<Event> ev;
    ev.reserve(spans.size() * 2);
    for (std::size_t i = 0; i < spans.size(); ++i) {
        const std::uint64_t s = std::max(spans[i].start_ns, from);
        const std::uint64_t e = std::min(spans[i].end_ns, to);
        if (s < e) {
            ev.push_back({s, true, i});
            ev.push_back({e, false, i});
        }
    }
    std::sort(ev.begin(), ev.end(), [](const Event& a, const Event& b) {
        if (a.t != b.t) return a.t < b.t;
        if (a.start != b.start) return !a.start;  // ends first
        return a.span < b.span;
    });
    std::vector<std::size_t> active;  // span indices, kept sorted
    std::uint64_t busy = 0;
    std::uint64_t prev = from;
    for (const Event& x : ev) {
        if (x.t > prev && !active.empty()) {
            const std::uint64_t dt = x.t - prev;
            const std::uint64_t k = active.size();
            const std::uint64_t each = dt / k;
            std::uint64_t extra = dt % k;  // 1 ns more to the first ones
            for (std::size_t i : active) {
                share[spans[i].stack] += each + (extra > 0 ? 1 : 0);
                if (extra > 0) --extra;
            }
            busy += dt;
        }
        prev = x.t;
        if (x.start) {
            active.insert(
                std::lower_bound(active.begin(), active.end(), x.span),
                x.span);
        } else {
            active.erase(
                std::lower_bound(active.begin(), active.end(), x.span));
        }
    }
    idle_ns -= busy;
    return share;
}

GpuProfile::GpuProfile(std::uint64_t lag_ns)
    : lag_ns_(lag_ns), ring_(kSeconds) {}

void GpuProfile::add(std::string_view device, std::string_view stack,
                     std::uint64_t start_ns, std::uint64_t end_ns) {
    if (end_ns <= start_ns) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = devices_.find(device);
    if (it == devices_.end()) {
        it = devices_.emplace(std::string(device), Device{}).first;
    }
    Device& d = it->second;
    if (!d.started) {
        // Sums begin at the second of the device's first span.
        d.committed = start_ns - start_ns % kSecondNs;
        d.started = true;
    }
    if (end_ns <= d.committed) {
        late_ns_ += end_ns - start_ns;
        return;
    }
    if (start_ns < d.committed) {
        late_ns_ += d.committed - start_ns;
        start_ns = d.committed;
    }
    d.pending.push_back(
        {std::string(device) + ";" + std::string(stack), start_ns, end_ns});
    // Bound the pending spans: a busy device closes its old seconds
    // without waiting for a reader.
    // Whole seconds only, so a second's idle time is counted once.
    if (d.pending.size() >= 8192 && end_ns > lag_ns_) {
        const std::uint64_t until = end_ns - lag_ns_;
        commit_locked(until - until % kSecondNs);
    }
}

std::map<std::string, std::uint64_t>& GpuProfile::second_locked(
    std::uint64_t idx) {
    Second& s = ring_[idx % kSeconds];
    if (s.index != idx) {
        s.index = idx;
        s.ns.clear();
    }
    return s.ns;
}

void GpuProfile::commit_locked(std::uint64_t until) {
    for (auto& [name, d] : devices_) {
        while (d.committed < until) {
            if (d.pending.empty()) {
                d.committed = until;
                break;
            }
            // Skip the seconds before the earliest pending span: they
            // had no GPU work and add nothing.
            std::uint64_t first = d.pending.front().start_ns;
            for (const GpuSpan& s : d.pending) {
                first = std::min(first, s.start_ns);
            }
            if (first >= until) {
                d.committed = until;
                break;
            }
            if (first > d.committed) {
                d.committed = std::max(d.committed, first - first % kSecondNs);
            }
            const std::uint64_t idx = d.committed / kSecondNs;
            const std::uint64_t end =
                std::min(until, (idx + 1) * kSecondNs);
            std::uint64_t idle = 0;
            auto share = share_busy_time(d.pending, d.committed, end, idle);
            if (!share.empty()) {
                auto& sec = second_locked(idx);
                for (auto& [stack, ns] : share) {
                    sec[stack] += ns;
                }
                if (idle > 0) {
                    sec[name + ";idle"] += idle;
                }
            }
            d.committed = end;
            // Spans wholly before the closed point are done.
            std::erase_if(d.pending, [&](const GpuSpan& s) {
                return s.end_ns <= d.committed;
            });
        }
    }
}

std::map<std::string, std::uint64_t> GpuProfile::window(
    std::uint64_t now_ns, std::uint32_t seconds) {
    std::map<std::string, std::uint64_t> out;
    if (now_ns < lag_ns_) {
        return out;
    }
    seconds = std::min(seconds, kSeconds);
    const std::uint64_t closed = now_ns - lag_ns_;
    const std::uint64_t last = closed / kSecondNs;  // the open second
    std::lock_guard<std::mutex> lock(mu_);
    commit_locked(last * kSecondNs);
    for (std::uint64_t idx = last >= seconds ? last - seconds : 0;
         idx < last; ++idx) {
        const Second& s = ring_[idx % kSeconds];
        if (s.index != idx) {
            continue;
        }
        for (const auto& [stack, ns] : s.ns) {
            out[stack] += ns;
        }
    }
    return out;
}

std::uint64_t GpuProfile::late_ns() const {
    std::lock_guard<std::mutex> lock(mu_);
    return late_ns_;
}

namespace {

std::atomic<GpuProfile*>& current_profile() {
    static std::atomic<GpuProfile*> p{[] {
        const char* e = std::getenv("LOCUS_GPU_PROFILE");
        return e != nullptr && std::strcmp(e, "1") == 0 ? new GpuProfile()
                                                        : nullptr;
    }()};
    return p;
}

}  // namespace

GpuProfile* gpu_profile() {
    return current_profile().load(std::memory_order_acquire);
}

GpuProfile* set_gpu_profile(GpuProfile* p) {
    return current_profile().exchange(p, std::memory_order_acq_rel);
}

std::string gpu_profile_pprof(GpuProfile* p, std::uint64_t now_ns,
                              std::uint32_t seconds,
                              std::int64_t unix_now_ns) {
    seconds = std::clamp<std::uint32_t>(seconds, 1, GpuProfile::kSeconds);
    std::map<std::string, std::uint64_t> totals;
    std::int64_t lag = 0;
    if (p != nullptr) {
        totals = p->window(now_ns, seconds);
        lag = static_cast<std::int64_t>(p->lag_ns());
    }
    std::vector<sys::PprofSample> samples;
    samples.reserve(totals.size());
    for (const auto& [stack, ns] : totals) {
        sys::PprofSample s;
        std::string_view rest(stack);
        for (;;) {
            const std::size_t cut = rest.find(';');
            s.frames.push_back(rest.substr(0, cut));
            if (cut == std::string_view::npos) break;
            rest.remove_prefix(cut + 1);
        }
        s.value = static_cast<std::int64_t>(ns);
        samples.push_back(std::move(s));
    }
    const std::int64_t duration = static_cast<std::int64_t>(
        std::uint64_t{seconds} * kSecondNs);
    return sys::encode_pprof(samples, "gpu", "nanoseconds",
                             unix_now_ns - lag - duration, duration);
}

std::uint64_t gpu_profile_now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}  // namespace locus::backend
