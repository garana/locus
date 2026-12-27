#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <chrono>
#include <cstring>
#include <random>
#include <thread>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/gpu_profile.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/pprof.hpp"

using locus::backend::GpuProfile;
using locus::backend::share_busy_time;

namespace {

constexpr std::uint64_t kSec = 1'000'000'000;

std::uint64_t total(const std::map<std::string, std::uint64_t>& m) {
    std::uint64_t t = 0;
    for (const auto& [k, v] : m) t += v;
    return t;
}

// A minimal protobuf reader for the encoder's output: the top-level
// fields as (field number, varint value or bytes).
struct Field {
    std::uint32_t num;
    std::uint64_t varint = 0;
    std::string_view bytes;
};

std::uint64_t read_varint(std::string_view& in) {
    std::uint64_t v = 0;
    for (int shift = 0; !in.empty(); shift += 7) {
        const auto b = static_cast<unsigned char>(in.front());
        in.remove_prefix(1);
        v |= std::uint64_t{b & 0x7fu} << shift;
        if ((b & 0x80u) == 0) break;
    }
    return v;
}

std::vector<Field> parse(std::string_view in) {
    std::vector<Field> out;
    while (!in.empty()) {
        const std::uint64_t key = read_varint(in);
        Field f{static_cast<std::uint32_t>(key >> 3), 0, {}};
        if ((key & 7) == 0) {
            f.varint = read_varint(in);
        } else {
            REQUIRE((key & 7) == 2);
            const std::uint64_t n = read_varint(in);
            REQUIRE(n <= in.size());
            f.bytes = in.substr(0, n);
            in.remove_prefix(n);
        }
        out.push_back(f);
    }
    return out;
}

std::vector<std::uint64_t> packed(std::string_view in) {
    std::vector<std::uint64_t> v;
    while (!in.empty()) v.push_back(read_varint(in));
    return v;
}

}  // namespace

TEST_CASE("share_busy_time splits overlapped time and sums to busy time",
          "[gpu_profile]") {
    std::uint64_t idle = 0;

    SECTION("disjoint spans keep their lengths; the gaps are idle") {
        auto s = share_busy_time({{"a", 0, 10}, {"b", 20, 30}}, 0, 40, idle);
        REQUIRE(s["a"] == 10);
        REQUIRE(s["b"] == 10);
        REQUIRE(idle == 20);
    }
    SECTION("an overlap is shared in halves, the odd ns to the first") {
        auto s = share_busy_time({{"a", 0, 10}, {"b", 5, 15}}, 0, 20, idle);
        // [0,5) a alone, [5,10) both (5 ns: 3 to a, 2 to b), [10,15) b.
        REQUIRE(s["a"] == 8);
        REQUIRE(s["b"] == 7);
        REQUIRE(total(s) == 15);
        REQUIRE(idle == 5);
    }
    SECTION("a nested span shares only its own stretch") {
        auto s = share_busy_time({{"a", 0, 30}, {"b", 10, 20}}, 0, 30, idle);
        REQUIRE(s["a"] == 25);
        REQUIRE(s["b"] == 5);
        REQUIRE(idle == 0);
    }
    SECTION("touching spans do not overlap") {
        auto s = share_busy_time({{"a", 0, 10}, {"b", 10, 20}}, 0, 20, idle);
        REQUIRE(s["a"] == 10);
        REQUIRE(s["b"] == 10);
        REQUIRE(idle == 0);
    }
    SECTION("three at once take a third each; the total is the union") {
        auto s = share_busy_time(
            {{"a", 0, 9}, {"b", 0, 9}, {"c", 0, 9}, {"a", 3, 12}}, 0, 12,
            idle);
        // [0,3): a, b, c 1 each. [3,9): four spans, 6 ns: 1 each, the
        // 2 odd ns to the first two (a, b). [9,12): the second a alone.
        REQUIRE(s["a"] == 1 + 2 + 1 + 3);
        REQUIRE(s["b"] == 1 + 2);
        REQUIRE(s["c"] == 1 + 1);
        REQUIRE(total(s) == 12);
        REQUIRE(idle == 0);
    }
    SECTION("spans are clipped to the window, in any order") {
        auto s = share_busy_time({{"b", 15, 40}, {"a", 2, 12}}, 10, 20,
                                 idle);
        REQUIRE(s["a"] == 2);  // [10,12)
        REQUIRE(s["b"] == 5);  // [15,20)
        REQUIRE(idle == 3);    // [12,15)
    }
    SECTION("an empty window gives nothing") {
        auto s = share_busy_time({{"a", 0, 10}}, 5, 5, idle);
        REQUIRE(s.empty());
        REQUIRE(idle == 0);
    }
}

TEST_CASE("GpuProfile sums closed seconds per device (idle where busy)",
          "[gpu_profile]") {
    GpuProfile p(kSec);  // a second is summed once 1 s old
    // Second 10: a kernel for 0.25 s and two overlapping for 0.5 s.
    p.add("gpu0", "prefill;k1", 10 * kSec, 10 * kSec + kSec / 4);
    p.add("gpu0", "prefill;k2", 10 * kSec + kSec / 2, 11 * kSec);
    p.add("gpu0", "prefill;k3", 10 * kSec + kSec / 2, 11 * kSec);
    // Second 12 on another device; second 11 has no work at all.
    p.add("gpu1", "decode;k1", 12 * kSec, 12 * kSec + kSec / 10);

    // At 13 s, seconds up to 12 are closed (12 itself is still open).
    auto w = p.window(13 * kSec + kSec / 2, 5);
    REQUIRE(w["gpu0;prefill;k1"] == kSec / 4);
    REQUIRE(w["gpu0;prefill;k2"] == kSec / 4);
    REQUIRE(w["gpu0;prefill;k3"] == kSec / 4);
    REQUIRE(w["gpu0;idle"] == kSec / 4);  // the gap in second 10 only
    REQUIRE(w.count("gpu1;decode;k1") == 0);

    // Later, second 12 is closed: gpu1's work and its idle remainder.
    w = p.window(14 * kSec, 5);
    REQUIRE(w["gpu1;decode;k1"] == kSec / 10);
    REQUIRE(w["gpu1;idle"] == kSec - kSec / 10);
    REQUIRE(total(w) == 2 * kSec);  // two busy seconds, nothing else

    // A span that arrives after its second closed is counted as late.
    p.add("gpu0", "prefill;late", 11 * kSec, 11 * kSec + 100);
    REQUIRE(p.late_ns() == 100);

    // The window asks for the last second only: second 12.
    w = p.window(14 * kSec, 1);
    REQUIRE(w.count("gpu0;prefill;k1") == 0);
    REQUIRE(w["gpu1;decode;k1"] == kSec / 10);
}

TEST_CASE("encode_pprof writes a profile go tool pprof can read",
          "[gpu_profile]") {
    const std::string out = locus::sys::encode_pprof(
        {{{"gpu0", "prefill", "k1"}, 30}, {{"gpu0", "idle"}, 70}}, "gpu",
        "nanoseconds", 1000, 2000);
    std::vector<std::string_view> strings;
    std::vector<std::string_view> samples;
    std::map<std::uint64_t, std::uint64_t> loc_fn;   // location -> function
    std::map<std::uint64_t, std::uint64_t> fn_name;  // function -> string
    std::uint64_t time_nanos = 0, duration = 0, period = 0;
    for (const Field& f : parse(out)) {
        switch (f.num) {
            case 2: samples.push_back(f.bytes); break;
            case 4: {
                std::uint64_t id = 0, fn = 0;
                for (const Field& g : parse(f.bytes)) {
                    if (g.num == 1) id = g.varint;
                    if (g.num == 4) fn = parse(g.bytes).at(0).varint;
                }
                loc_fn[id] = fn;
                break;
            }
            case 5: {
                std::uint64_t id = 0, name = 0;
                for (const Field& g : parse(f.bytes)) {
                    if (g.num == 1) id = g.varint;
                    if (g.num == 2) name = g.varint;
                }
                fn_name[id] = name;
                break;
            }
            case 6: strings.push_back(f.bytes); break;
            case 9: time_nanos = f.varint; break;
            case 10: duration = f.varint; break;
            case 12: period = f.varint; break;
            default: break;
        }
    }
    REQUIRE(strings.at(0).empty());
    REQUIRE(time_nanos == 1000);
    REQUIRE(duration == 2000);
    REQUIRE(period == 1);
    REQUIRE(samples.size() == 2);
    // The first sample: locations leaf first (k1, prefill, gpu0), 30.
    const auto fields = parse(samples[0]);
    const auto locs = packed(fields.at(0).bytes);
    REQUIRE(locs.size() == 3);
    const auto name_of = [&](std::uint64_t loc) {
        return strings.at(fn_name.at(loc_fn.at(loc)));
    };
    REQUIRE(name_of(locs[0]) == "k1");
    REQUIRE(name_of(locs[1]) == "prefill");
    REQUIRE(name_of(locs[2]) == "gpu0");
    REQUIRE(packed(fields.at(1).bytes) == std::vector<std::uint64_t>{30});
    // "gpu0" is one location shared by both samples.
    const auto locs2 = packed(parse(samples[1]).at(0).bytes);
    REQUIRE(locs2.back() == locs.back());
}

TEST_CASE("cuda matvecs report their GPU time to the recorder",
          "[gpu_profile][cuda]") {
    using namespace locus::backend;
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    // A Q8_0 matrix big enough for measurable kernels.
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const std::uint32_t rows = 1024, cols = 1024;
    std::vector<std::byte> w(std::size_t{rows} * (cols / 32) * 34);
    for (std::size_t bl = 0; bl < w.size() / 34; ++bl) {
        const std::uint16_t d = f32_to_f16(0.02f);
        std::memcpy(w.data() + bl * 34, &d, 2);
        for (int i = 0; i < 32; ++i) {
            w[bl * 34 + 2 + i] =
                static_cast<std::byte>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    std::vector<float> x(cols), out(rows);
    for (auto& v : x) v = xd(rng);
    const Mat m{locus::gguf::TensorType::kQ8_0, w.data(), rows, cols};
    matvec_cuda(m, x, out);  // the weights uploaded before timing

    GpuProfile p(0);  // a second is summed as soon as it is over
    GpuProfile* const prev = set_gpu_profile(&p);
    const std::uint64_t t0 = gpu_profile_now_ns();
    for (int i = 0; i < 50; ++i) {
        matvec_cuda(m, x, out);
    }
    const std::uint64_t t1 = gpu_profile_now_ns();
    set_gpu_profile(prev);

    // Every second up to two seconds from now, closed.
    const auto win = p.window(t1 + 2 * kSec, GpuProfile::kSeconds);
    std::uint64_t matvec = 0, busy = 0;
    for (const auto& [stack, ns] : win) {
        REQUIRE(stack.rfind("cuda", 0) == 0);  // the device frame first
        if (stack.find(";idle") == std::string::npos) busy += ns;
        if (stack.find(";prefill;matvec q8_0") != std::string::npos) {
            matvec += ns;
        }
    }
    INFO("busy " << busy << " ns over " << (t1 - t0) << " ns");
    REQUIRE(matvec > 0);
    REQUIRE(busy <= t1 - t0);  // never more than the wall time
    REQUIRE(p.late_ns() == 0);
}

TEST_CASE("a cuda scope open across a newer reference still reports",
          "[gpu_profile][cuda]") {
    using namespace locus::backend;
    if (!cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    GpuProfile p(0);
    GpuProfile* const prev = set_gpu_profile(&p);
    // A scope stays open on this thread while another thread, a second
    // later, records a newer reference, has it placed and trimmed (the
    // finish syncs and polls). The open scope's reference must survive
    // that, and its pair must be read back, not kept forever.
    void* outer = cuda_prof_open("outer");
    // Catch2 asserts only on the test's own thread: the result comes back.
    bool other_ok = false;
    std::thread([&other_ok] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        cuda_prof_close(cuda_prof_open("other"));
        other_ok = cuda_dev_finish();
    }).join();
    REQUIRE(other_ok);
    cuda_prof_close(outer);
    REQUIRE(cuda_dev_finish());
    REQUIRE(cuda_prof_pending() == 0);
    set_gpu_profile(prev);

    const auto win =
        p.window(gpu_profile_now_ns() + 2 * kSec, GpuProfile::kSeconds);
    bool outer_seen = false;
    for (const auto& [stack, ns] : win) {
        if (stack.find(";outer") != std::string::npos) outer_seen = true;
    }
    REQUIRE(outer_seen);
}

TEST_CASE("gpu_profile_pprof is an empty profile without a recorder",
          "[gpu_profile]") {
    const std::string out =
        locus::backend::gpu_profile_pprof(nullptr, 5 * kSec, 15, 0);
    std::size_t samples = 0;
    for (const Field& f : parse(out)) {
        if (f.num == 2) ++samples;
    }
    REQUIRE(samples == 0);
}
