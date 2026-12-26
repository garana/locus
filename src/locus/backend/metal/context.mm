// The Metal backend's device state (i#865); see context.hpp.
#include "locus/backend/metal/context.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/gpu_profile.hpp"
// kKernelParts: kernels.metal, embedded by CMake in pieces.
#include "locus/backend/metal/kernels_src.hpp"
#include "locus/metrics/expert_metrics.hpp"

namespace locus::backend::metal {

namespace {

std::string ns_error(NSError* err) {
    return err != nil ? std::string([[err localizedDescription] UTF8String])
                      : std::string("unknown error");
}

/**
 * metal_early_commit()'s default. M4 Max, one split a batch: decode
 * +3.1% (Llama 3.2 1B) and +2.7% (Qwen3-Coder-30B-A3B), prefill as
 * before (docs/HOSTS.md has the numbers). More splits, or a later
 * one, slowed a short prompt's first token by up to 2x on the MoE
 * model (i#1689).
 */
constexpr std::size_t kEarlyCommit = 16;

/**
 * LOCUS_METAL_EARLY_COMMIT: a batch commits its first this many
 * dispatches without waiting and records the rest in a second command
 * buffer, so the GPU starts while the CPU still encodes (i#1689); 0
 * keeps one command buffer a batch. Read when the context is made.
 */
std::size_t metal_early_commit() {
    const char* e = std::getenv("LOCUS_METAL_EARLY_COMMIT");
    if (e != nullptr) {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(e, &end, 10);
        if (end != e && *end == '\0') {
            return static_cast<std::size_t>(v);
        }
    }
    return kEarlyCommit;
}

}  // namespace

struct Context::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string name;
    int apple_family = 0;
    // A pipeline and its dispatch counter in locus_gpu_kernel_dispatches
    // (looked up once, here, so a dispatch only adds one).
    struct Kernel {
        id<MTLComputePipelineState> pso = nil;
        KernelCount* count = nullptr;
    };
    // Hashes a string_view, so a dispatch finds its kernel without
    // building a std::string from the name.
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };
    std::unordered_map<std::string, Kernel, NameHash, std::equal_to<>>
        kernels;
    // The open batch (nil when none).
    id<MTLCommandBuffer> batch = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    // The open batch's command buffers already committed by the early
    // commit (i#1689), oldest first, and the dispatches recorded since
    // the last commit.
    std::vector<id<MTLCommandBuffer>> pending;
    std::size_t since_commit = 0;
    // Dispatches in a batch's early part; 0: one command buffer a batch.
    // From LOCUS_METAL_EARLY_COMMIT; set_early_commit() overrides it.
    std::size_t early_commit = metal_early_commit();
    // The dispatches the open part takes before it commits: early_commit
    // at begin_batch, 0 once the early part is committed.
    std::size_t part_len = 0;
    // Dispatches recorded in the open batch, and whether the next one
    // may run alongside the one before (no barrier between them).
    std::size_t n_rec = 0;
    bool overlap_next = false;
    // While gpu_profile() records (i#1426): the open batch is timed, one
    // encoder a dispatch with a timestamp at each end (Apple GPUs sample
    // only at the encoder's ends), and these are its kernels' names and
    // the device's CPU / GPU clocks read at its start.
    bool timed = false;
    // Batches begun while gpu_profile() records; every timed_every()-th
    // is timed.
    std::uint64_t profiled_batches = 0;
    // The timed batch's place in the current stride of timed_every(),
    // drawn at random when a stride starts, so the pick does not lock to
    // a token's batch count (the MoE path's L + 1 a token) and always
    // time the same layers; xorshift64 state, never 0.
    std::uint64_t timed_slot = 0;
    std::uint64_t rng = 0x9e3779b97f4a7c15ull;
    bool time_next = false;  // time_next_batch(): the next one is timed
    std::vector<std::string> timed_names;
    MTLTimestamp cpu0 = 0;
    MTLTimestamp gpu0 = 0;
    // Timestamp sample buffers, made as a timed batch needs them. Metal
    // caps one at 32 KB, 4096 samples of 8 bytes (the M2 Pro refuses
    // more), so each holds 2048 dispatches' two ends; a batch takes up
    // to kMaxSampleBufs of them, and dispatches past that are not timed.
    std::vector<id<MTLCounterSampleBuffer>> samples;
    static constexpr std::size_t kBufSamples = 4096;
    static constexpr std::size_t kMaxSampleBufs = 16;
    // The timestamp counter set, when the device samples it at the stage
    // boundary (looked up once; nil when it does not).
    id<MTLCounterSet> ts_set = nil;
    bool ts_checked = false;

    /** @returns Whether the device samples timestamps at the stage
     *  boundary, the start and end of an encoder. */
    bool can_sample() {
        if (!ts_checked) {
            ts_checked = true;
            if ([device supportsCounterSampling:
                            MTLCounterSamplingPointAtStageBoundary]) {
                for (id<MTLCounterSet> s in [device counterSets]) {
                    if ([[s name]
                            isEqualToString:MTLCommonCounterSetTimestamp]) {
                        ts_set = s;
                    }
                }
            }
        }
        return ts_set != nil;
    }

    /** @returns Sample buffer i, made on first use; nil when the device
     *  cannot sample, i is past kMaxSampleBufs, or Metal refuses one. */
    id<MTLCounterSampleBuffer> sample_buffer(std::size_t i) {
        if (!can_sample() || i >= kMaxSampleBufs) {
            return nil;
        }
        while (samples.size() <= i) {
            MTLCounterSampleBufferDescriptor* d =
                [MTLCounterSampleBufferDescriptor new];
            d.counterSet = ts_set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = kBufSamples;
            id<MTLCounterSampleBuffer> b =
                [device newCounterSampleBufferWithDescriptor:d error:nil];
            if (b == nil) {
                return nil;
            }
            samples.push_back(b);
        }
        return samples[i];
    }
};

namespace {

/** @returns This thread's forward phase, as a GpuMetrics phase slot. */
std::size_t phase_slot() {
    static_assert(static_cast<std::size_t>(metrics::RunPhase::kVerify) <
                  kGpuPhaseSlots);
    return static_cast<std::size_t>(metrics::run_phase());
}

/**
 * @returns How many profiled batches go by per timed one (i#1426):
 * LOCUS_GPU_PROFILE_EVERY (1 times every batch), else 16, which keeps
 * the profile's decode cost near CUDA's 2% (timing every batch cost
 * Llama 1B decode 25% on the M2 Pro). Read once.
 */
std::uint64_t timed_every() {
    static const std::uint64_t n = [] {
        const char* e = std::getenv("LOCUS_GPU_PROFILE_EVERY");
        if (e != nullptr) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(e, &end, 10);
            if (end != e && *end == '\0' && v > 0) {
                return static_cast<std::uint64_t>(v);
            }
        }
        return std::uint64_t{16};
    }();
    return n;
}

/**
 * @returns The offset, in ns, from Metal's host time (mach absolute
 * time, the base of GPUStartTime and GPUEndTime) to the steady clock of
 * gpu_profile_now_ns(). The two differ by the time the machine slept
 * (46 s on a 31-day-up M2 Pro), so it is read again for each span.
 */
double host_to_steady_ns() {
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t{};
        mach_timebase_info(&t);
        return t;
    }();
    const double host_ns = static_cast<double>(mach_absolute_time()) *
                           tb.numer / tb.denom;
    return static_cast<double>(gpu_profile_now_ns()) - host_ns;
}

/**
 * Waits for the committed cb and adds it to the GPU counters (i#1381):
 * one submit, the host wait since t0, and its GPU time (GPUStartTime
 * to GPUEndTime, which Metal fills in at no cost to the GPU) in all and
 * for this thread's phase. Batches never overlap (each is waited for
 * before the next is made), and a batch's command buffers run in
 * commit order on the one queue, so the times add up to busy time.
 * While gpu_profile() records (i#1426), the same span goes to it as
 * "metal <device>;<phase>;<what>": "batch" for a batch, the kernel's
 * name for a dispatch run alone; not when `span` is false (a timed
 * batch, which reports its kernels instead).
 */
void settle(id<MTLCommandBuffer> cb, std::string_view what,
            const std::string& device, bool span,
            std::chrono::steady_clock::time_point t0) {
    [cb waitUntilCompleted];
    const auto wait = std::chrono::steady_clock::now() - t0;
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("metal: " + std::string(what) + ": " +
                                 ns_error([cb error]));
    }
    constexpr auto kRelaxed = std::memory_order_relaxed;
    GpuMetrics& gm = gpu_metrics(GpuApi::kMetal);
    gm.submits.fetch_add(1, kRelaxed);
    gm.wait_ns.fetch_add(
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(wait)
                .count()),
        kRelaxed);
    const double t_start = [cb GPUStartTime];
    const double t_end = [cb GPUEndTime];
    const double sec = t_end - t_start;
    if (sec > 0) {
        const auto ns = static_cast<std::uint64_t>(sec * 1e9);
        gm.device_ns.fetch_add(ns, kRelaxed);
        gm.phase_ns[phase_slot()].fetch_add(ns, kRelaxed);
        GpuProfile* gp = span ? gpu_profile() : nullptr;
        if (gp != nullptr) {
            const double off = host_to_steady_ns();
            std::string stack(metrics::run_phase_name(metrics::run_phase()));
            stack += ';';
            stack += what;
            gp->add("metal " + device, stack,
                    static_cast<std::uint64_t>(t_start * 1e9 + off),
                    static_cast<std::uint64_t>(t_end * 1e9 + off));
        }
    }
    gm.device_samples.fetch_add(1, kRelaxed);
}

/** Commits cb, then settle()s it. */
void finish(id<MTLCommandBuffer> cb, std::string_view what,
            const std::string& device, bool span = true) {
    const auto t0 = std::chrono::steady_clock::now();
    [cb commit];
    settle(cb, what, device, span, t0);
}

/**
 * LOCUS_METAL_PROFILE=1: every dispatch runs in a command buffer of its
 * own, its GPU time added to its kernel's total, and the totals go to
 * stderr at exit (most first). Dispatches that overlap in a batch run
 * one after another here, so it shows each kernel's share, not the
 * batch's wall time. A batch's dispatches have already run when it is
 * abandoned in this mode (a profiling switch only).
 */
struct Profile {
    struct Row {
        double sec = 0;
        std::uint64_t n = 0;
    };
    std::mutex mu;
    std::unordered_map<std::string, Row> rows;

    static Profile* get() {
        static Profile* p = [] () -> Profile* {
            const char* e = std::getenv("LOCUS_METAL_PROFILE");
            if (e == nullptr || std::string_view(e) != "1") {
                return nullptr;
            }
            auto* q = new Profile;
            std::atexit([] { Profile::get()->print(); });
            return q;
        }();
        return p;
    }

    void add(std::string_view name, double sec) {
        std::lock_guard lk(mu);
        Row& r = rows[std::string(name)];
        r.sec += sec;
        ++r.n;
    }

    void print() {
        std::lock_guard lk(mu);
        std::vector<std::pair<std::string, Row>> v(rows.begin(), rows.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return a.second.sec > b.second.sec;
        });
        double total = 0;
        for (const auto& [k, r] : v) {
            total += r.sec;
        }
        std::fprintf(stderr, "metal profile: %.1f ms GPU in all\n",
                     total * 1e3);
        for (const auto& [k, r] : v) {
            std::fprintf(stderr, "  %-28s %9.2f ms %5.1f%% %7llu\n",
                         k.c_str(), r.sec * 1e3, 100.0 * r.sec / total,
                         static_cast<unsigned long long>(r.n));
        }
    }
};

}  // namespace

bool Context::usable() {
    static const bool ok = [] {
        @autoreleasepool {
            id<MTLDevice> d = MTLCreateSystemDefaultDevice();
            return d != nil;
        }
    }();
    return ok;
}

namespace {

/** Set once get() has made the context. */
std::atomic<bool> g_made{false};

}  // namespace

Context& Context::get() {
    static Context* ctx = [] {
        @autoreleasepool {
            auto impl = std::make_unique<Impl>();
            impl->device = MTLCreateSystemDefaultDevice();
            if (impl->device == nil) {
                throw std::runtime_error("metal: no Metal device");
            }
            impl->name = [[impl->device name] UTF8String];
            if ([impl->device supportsFamily:MTLGPUFamilyApple9]) {
                impl->apple_family = 9;
            } else if ([impl->device supportsFamily:MTLGPUFamilyApple8]) {
                impl->apple_family = 8;
            } else if ([impl->device supportsFamily:MTLGPUFamilyApple7]) {
                impl->apple_family = 7;
            }
            impl->queue = [impl->device newCommandQueue];
            if (impl->queue == nil) {
                throw std::runtime_error("metal: no command queue");
            }
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.mathMode = MTLMathModeSafe;  // no fast-math reassociation
            std::string src;
            for (const char* piece : kKernelParts) {
                src += piece;
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [impl->device
                newLibraryWithSource:[NSString
                                         stringWithUTF8String:src.c_str()]
                             options:opt
                               error:&err];
            if (lib == nil) {
                throw std::runtime_error("metal: kernels: " + ns_error(err));
            }
            for (NSString* fname in [lib functionNames]) {
                id<MTLFunction> fn = [lib newFunctionWithName:fname];
                id<MTLComputePipelineState> pso = [impl->device
                    newComputePipelineStateWithFunction:fn
                                                  error:&err];
                if (pso == nil) {
                    throw std::runtime_error(
                        "metal: pipeline " + std::string([fname UTF8String]) +
                        ": " + ns_error(err));
                }
                const std::string kname = [fname UTF8String];
                impl->kernels.emplace(
                    kname, Impl::Kernel{pso, &kernel_count(GpuApi::kMetal,
                                                           kname)});
            }
            // Leaked on purpose: the context lives for the whole
            // process, and no static destructor runs after Metal's own
            // teardown.
            return new Context(std::move(impl));
        }
    }();
    g_made.store(true, std::memory_order_relaxed);
    return *ctx;
}

bool Context::made() { return g_made.load(std::memory_order_relaxed); }

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Context::~Context() = default;

const std::string& Context::device_name() const { return impl_->name; }

int Context::apple_family() const { return impl_->apple_family; }

Context::Buffer Context::alloc(std::size_t bytes) {
    @autoreleasepool {
        const std::size_t n = bytes == 0 ? 1 : bytes;
        id<MTLBuffer> b =
            [impl_->device newBufferWithLength:n
                                       options:MTLResourceStorageModeShared];
        if (b == nil) {
            throw std::runtime_error("metal: cannot allocate " +
                                     std::to_string(n) + " bytes");
        }
        // Owned by the Buffer until free(): +1 retained across ARC.
        Buffer out;
        out.handle = (__bridge_retained void*)b;
        out.data = [b contents];
        out.bytes = bytes;
        std::memset(out.data, 0, n);
        return out;
    }
}

Context::Buffer Context::upload(std::span<const std::byte> src) {
    Buffer b = alloc(src.size());
    if (!src.empty()) {
        std::memcpy(b.data, src.data(), src.size());
    }
    return b;
}

Context::Wrapped Context::wrap(const void* p, std::size_t n) {
    @autoreleasepool {
        const std::uintptr_t page = vm_page_size;
        const auto at = reinterpret_cast<std::uintptr_t>(p);
        const std::uintptr_t lo = at / page * page;
        const std::uintptr_t hi = (at + (n == 0 ? 1 : n) + page - 1) / page *
                                  page;
        id<MTLBuffer> b = [impl_->device
            newBufferWithBytesNoCopy:reinterpret_cast<void*>(lo)
                              length:hi - lo
                             options:MTLResourceStorageModeShared
                         deallocator:nil];
        if (b == nil) {
            throw std::runtime_error("metal: cannot wrap " +
                                     std::to_string(hi - lo) + " bytes");
        }
        Wrapped w;
        w.buf.handle = (__bridge_retained void*)b;
        w.buf.data = reinterpret_cast<void*>(lo);
        w.buf.bytes = hi - lo;
        w.offset = at - lo;
        return w;
    }
}

void Context::free(Buffer& b) {
    if (b.handle != nullptr) {
        @autoreleasepool {
            id<MTLBuffer> mb = (__bridge_transfer id<MTLBuffer>)b.handle;
            (void)mb;  // released at the end of this scope
        }
    }
    b = Buffer{};
}

bool Context::times_dispatches() { return impl_->sample_buffer(0) != nil; }

bool Context::samples_stage_boundary() { return impl_->can_sample(); }

void Context::time_next_batch() { impl_->time_next = true; }

void Context::set_early_commit(std::size_t n) { impl_->early_commit = n; }

std::size_t Context::early_commit() const { return impl_->early_commit; }

bool Context::has_kernel(std::string_view name) const {
    return impl_->kernels.contains(name);
}

void Context::begin_batch() {
    if (impl_->batch != nil) {
        throw std::logic_error("metal: a batch is already open");
    }
    // The command buffer and encoder come autoreleased: drain them here,
    // not in a caller's pool that may never come (a server thread has
    // none). The strong ivars keep both alive (R32).
    @autoreleasepool {
    impl_->batch = [impl_->queue commandBuffer];
    impl_->n_rec = 0;
    impl_->since_commit = 0;
    impl_->part_len = impl_->early_commit;
    impl_->overlap_next = false;
    // While gpu_profile() records, one batch in each stride of
    // timed_every() is timed, at a random place in the stride (one
    // encoder a dispatch costs a decode step about 25% on the M2 Pro, as
    // the dispatches no longer overlap); the others report their whole
    // span as "batch". Not under the debug profile, which runs every
    // dispatch alone anyway, nor where the device cannot sample.
    impl_->timed = false;
    if (gpu_profile() != nullptr && Profile::get() == nullptr &&
        impl_->sample_buffer(0) != nil) {
        const std::uint64_t every = timed_every();
        const std::uint64_t pos = impl_->profiled_batches++ % every;
        if (pos == 0) {
            std::uint64_t& x = impl_->rng;  // xorshift64
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            impl_->timed_slot = x % every;
        }
        impl_->timed = pos == impl_->timed_slot || impl_->time_next;
    }
    impl_->time_next = false;
    impl_->timed_names.clear();
    if (impl_->timed) {
        // The CPU / GPU clock pair, to place the GPU timestamps.
        [impl_->device sampleTimestamps:&impl_->cpu0
                           gpuTimestamp:&impl_->gpu0];
        impl_->enc = nil;  // one encoder a dispatch, in dispatch()
        return;
    }
    impl_->enc = [impl_->batch
        computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }  // @autoreleasepool
}

bool Context::batch_open() const { return impl_->batch != nil; }

void Context::overlap_next() { impl_->overlap_next = true; }

void Context::end_batch() {
    if (impl_->batch == nil) {
        throw std::logic_error("metal: no open batch");
    }
    id<MTLCommandBuffer> cb = impl_->batch;
    [impl_->enc endEncoding];  // nil (a no-op) for a timed batch
    impl_->enc = nil;
    impl_->batch = nil;
    const bool timed = impl_->timed;
    impl_->timed = false;
    std::vector<id<MTLCommandBuffer>> parts;
    parts.swap(impl_->pending);
    @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        // The open part is empty when the last dispatch ended a part: it
        // is dropped, never committed.
        const bool tail = parts.empty() || impl_->since_commit != 0;
        if (tail) {
            [cb commit];
        }
        // Wait for every part before any check can throw: a caller that
        // goes on after an error must not write a buffer a part still
        // reads. Then each part counts as a submit of its own, the first
        // failed one throws, and the host wait (t0 to the last one done)
        // is counted once, on the last.
        for (id<MTLCommandBuffer> p : parts) {
            [p waitUntilCompleted];
        }
        if (tail) {
            [cb waitUntilCompleted];
        }
        const auto done = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const bool last = !tail && i + 1 == parts.size();
            settle(parts[i], "batch", impl_->name, true,
                   last ? t0 : done);
        }
        if (tail) {
            settle(cb, "batch", impl_->name, !timed, t0);
        }
        GpuProfile* gp = gpu_profile();
        if (!timed || gp == nullptr || impl_->timed_names.empty()) {
            return;
        }
        // Each dispatch's span from its encoder's two timestamps, placed
        // on the CPU clock by the pairs read before and after the batch,
        // then on the steady clock as finish() does.
        MTLTimestamp cpu1 = 0, gpu1 = 0;
        [impl_->device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        const double rate =
            gpu1 > impl_->gpu0
                ? static_cast<double>(cpu1 - impl_->cpu0) /
                      static_cast<double>(gpu1 - impl_->gpu0)
                : 1.0;
        const auto to_cpu = [&](MTLTimestamp g) {
            return static_cast<double>(impl_->cpu0) +
                   (static_cast<double>(g) - static_cast<double>(impl_->gpu0)) *
                       rate;
        };
        const double off = host_to_steady_ns();
        const std::string device = "metal " + impl_->name;
        std::string stack(metrics::run_phase_name(metrics::run_phase()));
        stack += ';';
        const std::size_t root = stack.size();
        constexpr std::size_t kPerBuf = Impl::kBufSamples / 2;
        const std::size_t n = impl_->timed_names.size();
        for (std::size_t j = 0; j * kPerBuf < n; ++j) {
            // Buffer j holds dispatches j kPerBuf on, two samples each.
            const std::size_t m = std::min(kPerBuf, n - j * kPerBuf);
            NSData* data = [impl_->samples[j]
                resolveCounterRange:NSMakeRange(0, 2 * m)];
            if (data == nil ||
                [data length] < 2 * m * sizeof(MTLCounterResultTimestamp)) {
                continue;
            }
            const auto* ts =
                static_cast<const MTLCounterResultTimestamp*>([data bytes]);
            for (std::size_t i = 0; i < m; ++i) {
                const MTLTimestamp a = ts[2 * i].timestamp;
                const MTLTimestamp b = ts[2 * i + 1].timestamp;
                if (a == MTLCounterErrorValue || b == MTLCounterErrorValue ||
                    b <= a) {
                    continue;
                }
                stack.resize(root);
                stack += impl_->timed_names[j * kPerBuf + i];
                gp->add(device, stack,
                        static_cast<std::uint64_t>(to_cpu(a) + off),
                        static_cast<std::uint64_t>(to_cpu(b) + off));
            }
        }
    }
}

void Context::abandon_batch() noexcept {
    if (impl_->batch == nil) {
        return;
    }
    // The open part is never committed, so the GPU never runs it. The
    // parts already committed run: wait for them, so no buffer they use
    // is freed under them.
    [impl_->enc endEncoding];  // nil (a no-op) for a timed batch
    impl_->enc = nil;
    impl_->batch = nil;
    impl_->timed = false;
    for (id<MTLCommandBuffer> p : impl_->pending) {
        [p waitUntilCompleted];
    }
    impl_->pending.clear();
}

void Context::dispatch(std::string_view name, std::span<const Arg> args,
                       std::span<const std::byte> params,
                       std::uint32_t threads, std::uint32_t group,
                       std::uint32_t tg_mem) {
    const auto it = impl_->kernels.find(name);
    if (it == impl_->kernels.end()) {
        throw std::invalid_argument("metal: no kernel " + std::string(name));
    }
    id<MTLComputePipelineState> pso = it->second.pso;
    if (group == 0 || group > [pso maxTotalThreadsPerThreadgroup]) {
        throw std::invalid_argument(
            "metal: group of " + std::to_string(group) + " for " +
            std::string(name) + " (max " +
            std::to_string([pso maxTotalThreadsPerThreadgroup]) + ")");
    }
    if (threads == 0) {
        return;
    }
    it->second.count->n[phase_slot()].fetch_add(1,
                                                std::memory_order_relaxed);
    gpu_metrics(GpuApi::kMetal).dispatches.fetch_add(
        1, std::memory_order_relaxed);
    @autoreleasepool {
        const bool alone = impl_->batch == nil;
        const bool timed = !alone && impl_->timed;
        id<MTLCommandBuffer> cb =
            alone ? [impl_->queue commandBuffer] : impl_->batch;
        id<MTLComputeCommandEncoder> enc =
            alone ? [cb computeCommandEncoder] : impl_->enc;
        if (timed) {
            // A timed batch (i#1426): this dispatch in an encoder of its
            // own, timestamped at both ends. Encoders run in order, and
            // the tracked buffers keep their writes before later reads,
            // so no barrier is needed (dispatches marked to overlap run
            // one after the other here). Past the sample buffer's room
            // the encoder is not timed.
            const std::size_t k = impl_->timed_names.size();
            MTLComputePassDescriptor* pd =
                [MTLComputePassDescriptor computePassDescriptor];
            // Its two samples: buffer 2k / kBufSamples, index 2k in it
            // (kBufSamples is even, so both land in one buffer).
            if (id<MTLCounterSampleBuffer> sb = impl_->sample_buffer(
                    2 * k / Impl::kBufSamples)) {
                const std::size_t at0 = 2 * k % Impl::kBufSamples;
                auto* at = pd.sampleBufferAttachments[0];
                at.sampleBuffer = sb;
                at.startOfEncoderSampleIndex = at0;
                at.endOfEncoderSampleIndex = at0 + 1;
                impl_->timed_names.emplace_back(name);
            }
            enc = [cb computeCommandEncoderWithDescriptor:pd];
            impl_->overlap_next = false;
            ++impl_->n_rec;
        } else if (!alone) {
            // A barrier before each dispatch but the first, unless the
            // caller said this one is independent of the one before.
            if (impl_->n_rec > 0 && !impl_->overlap_next) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            impl_->overlap_next = false;
            ++impl_->n_rec;
        }
        [enc setComputePipelineState:pso];
        NSUInteger i = 0;
        for (const Arg& a : args) {
            const NSUInteger at =
                a.index >= 0 ? static_cast<NSUInteger>(a.index) : i++;
            [enc setBuffer:(__bridge id<MTLBuffer>)a.buf->handle
                    offset:a.offset
                   atIndex:at];
        }
        if (!params.empty()) {
            [enc setBytes:params.data() length:params.size() atIndex:i];
        }
        if (tg_mem != 0) {
            [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake((threads + group - 1) / group,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        if (timed) {
            [enc endEncoding];
        } else if (alone) {
            [enc endEncoding];
            finish(cb, name, impl_->name);
            if (Profile* pr = Profile::get()) {
                pr->add(name, [cb GPUEndTime] - [cb GPUStartTime]);
            }
        } else if (Profile* pr = Profile::get()) {
            // Run this dispatch alone, then reopen the batch.
            [enc endEncoding];
            finish(cb, name, impl_->name);
            pr->add(name, [cb GPUEndTime] - [cb GPUStartTime]);
            impl_->batch = [impl_->queue commandBuffer];
            impl_->enc = [impl_->batch
                computeCommandEncoderWithDispatchType:
                    MTLDispatchTypeConcurrent];
        } else if (++impl_->since_commit == impl_->part_len) {
            // The early commit (i#1689): the GPU starts on this part now.
            // The next part's first dispatch needs no barrier: the queue
            // runs command buffers in order and tracks their buffers.
            // since_commit counts on after it, so end_batch sees whether
            // the tail holds any dispatch.
            [enc endEncoding];
            [cb commit];
            impl_->pending.push_back(cb);
            impl_->batch = [impl_->queue commandBuffer];
            impl_->enc = [impl_->batch
                computeCommandEncoderWithDispatchType:
                    MTLDispatchTypeConcurrent];
            impl_->n_rec = 0;
            impl_->since_commit = 0;
            impl_->part_len = 0;
        }
    }
}

std::mutex& device_mutex() {
    // Leaked: a model or cache freed by a static destructor at exit
    // still finds it.
    static std::mutex* mu = new std::mutex;
    return *mu;
}

}  // namespace locus::backend::metal
