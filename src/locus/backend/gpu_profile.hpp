#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace locus::backend {

/** One kernel's run on a device, in steady-clock nanoseconds. */
struct GpuSpan {
    std::string stack;  ///< frames, root first, joined by ';'
    std::uint64_t start_ns = 0;
    std::uint64_t end_ns = 0;
};

/**
 * Shares the time [from, to) among the spans that run in it (i#1394):
 * where k spans overlap, each gets 1 / k of that stretch, so the shares
 * add up to the time at least one span ran (the device's busy time),
 * never more. A remainder of a nanosecond goes to the earliest spans,
 * so the sum is exact.
 * @param spans The spans, in any order; parts outside [from, to) are
 *     ignored.
 * @param from Window start.
 * @param to Window end.
 * @param idle_ns Set to the time in the window no span covers.
 * @returns Each stack's share, in nanoseconds.
 */
std::map<std::string, std::uint64_t> share_busy_time(
    const std::vector<GpuSpan>& spans, std::uint64_t from, std::uint64_t to,
    std::uint64_t& idle_ns);

/**
 * GPU time by stack for the GPU flame graphs (i#1394). Backends report
 * each kernel's span; the recorder keeps the last kSeconds seconds as
 * per-second totals, each stack prefixed with its device ("cuda0;..."),
 * shared by share_busy_time. A second in which a device ran anything
 * also gets "<device>;idle" for its gaps, so busy and idle add up to
 * the wall time; a second with no GPU work adds nothing.
 *
 * Spans arrive late (a backend reads its timestamps after the work), so
 * a second is summed only once it is `lag_ns` old. A span that starts
 * before that point keeps only its later part, counted in late_ns().
 * Thread safe.
 */
class GpuProfile {
  public:
    /** Seconds of per-second totals kept. */
    static constexpr std::uint32_t kSeconds = 120;

    /** @param lag_ns How old a second must be before it is summed. */
    explicit GpuProfile(std::uint64_t lag_ns = 2'000'000'000);

    /**
     * Records one kernel's run.
     * @param device The device's frame, e.g. "cuda0".
     * @param stack The frames under it, root first, joined by ';'.
     * @param start_ns Start, steady-clock nanoseconds.
     * @param end_ns End; a span with end_ns <= start_ns is dropped.
     */
    void add(std::string_view device, std::string_view stack,
             std::uint64_t start_ns, std::uint64_t end_ns);

    /**
     * Sums the last whole seconds that are lag_ns old at now_ns.
     * @param now_ns The current steady-clock time.
     * @param seconds How many seconds, at most kSeconds.
     * @returns Each "<device>;<stack>" with its nanoseconds.
     */
    std::map<std::string, std::uint64_t> window(std::uint64_t now_ns,
                                                std::uint32_t seconds);

    /** @returns Span time dropped for arriving after its second closed. */
    std::uint64_t late_ns() const;

    /** @returns How old a second must be before it is summed. */
    std::uint64_t lag_ns() const { return lag_ns_; }

  private:
    struct Device {
        std::vector<GpuSpan> pending;
        std::uint64_t committed = 0;  // sums are closed before this
        bool started = false;
    };
    struct Second {
        std::uint64_t index = ~std::uint64_t{0};
        std::map<std::string, std::uint64_t> ns;
    };

    void commit_locked(std::uint64_t until);
    std::map<std::string, std::uint64_t>& second_locked(std::uint64_t idx);

    const std::uint64_t lag_ns_;
    mutable std::mutex mu_;
    std::map<std::string, Device, std::less<>> devices_;
    std::vector<Second> ring_;
    std::uint64_t late_ns_ = 0;
};

/** @returns The process's recorder, or null unless the environment has
 *  LOCUS_GPU_PROFILE=1 (read once) or set_gpu_profile installed one.
 *  Backends time kernels only while it is set. */
GpuProfile* gpu_profile();

/**
 * Installs a recorder in place of the process's one (tests).
 * @param p The recorder, or null to stop recording.
 * @returns The one it replaces.
 */
GpuProfile* set_gpu_profile(GpuProfile* p);

/** @returns Steady-clock nanoseconds, the time base of every span. */
std::uint64_t gpu_profile_now_ns();

/**
 * The last `seconds` seconds of a recorder as a pprof profile (sample
 * type "gpu", unit "nanoseconds"), each stack split at ';' into frames.
 * GET /debug/pprof/gpu?seconds=N serves it (i#1395).
 * @param p The recorder; null gives an empty profile.
 * @param now_ns The current steady-clock time.
 * @param seconds How many seconds, 1 to GpuProfile::kSeconds.
 * @param unix_now_ns The current Unix time, for the profile's start.
 * @returns The encoded profile.
 */
std::string gpu_profile_pprof(GpuProfile* p, std::uint64_t now_ns,
                              std::uint32_t seconds,
                              std::int64_t unix_now_ns);

}  // namespace locus::backend
