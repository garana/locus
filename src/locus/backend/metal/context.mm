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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/gpu_profile.hpp"
// kKernelParts: kernels.metal, embedded by CMake in pieces.
#include "locus/backend/metal/kernels_src.hpp"
#include "locus/model/expert_metrics.hpp"

namespace locus::backend::metal {

namespace {

std::string ns_error(NSError* err) {
    return err != nil ? std::string([[err localizedDescription] UTF8String])
                      : std::string("unknown error");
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
    std::unordered_map<std::string, Kernel> kernels;
    // The open batch (nil when none).
    id<MTLCommandBuffer> batch = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    // Dispatches recorded in the open batch, and whether the next one
    // may run alongside the one before (no barrier between them).
    std::size_t n_rec = 0;
    bool overlap_next = false;
};

namespace {

/** @returns This thread's forward phase, as a GpuMetrics phase slot. */
std::size_t phase_slot() {
    static_assert(static_cast<std::size_t>(model::RunPhase::kVerify) <
                  kGpuPhaseSlots);
    return static_cast<std::size_t>(model::run_phase());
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
 * Commits cb, waits for it, and adds it to the GPU counters (i#1381):
 * one submit, the host wait, and its GPU time (GPUStartTime to
 * GPUEndTime, which Metal fills in at no cost to the GPU) in all and
 * for this thread's phase. Batches never overlap (each is waited for
 * here before the next is made), so the times add up to busy time.
 * While gpu_profile() records (i#1426), the same span goes to it as
 * "metal <device>;<phase>;<what>": "batch" for a batch, the kernel's
 * name for a dispatch run alone.
 */
void finish(id<MTLCommandBuffer> cb, std::string_view what,
            const std::string& device) {
    const auto t0 = std::chrono::steady_clock::now();
    [cb commit];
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
        if (GpuProfile* gp = gpu_profile()) {
            const double off = host_to_steady_ns();
            std::string stack(model::run_phase_name(model::run_phase()));
            stack += ';';
            stack += what;
            gp->add("metal " + device, stack,
                    static_cast<std::uint64_t>(t_start * 1e9 + off),
                    static_cast<std::uint64_t>(t_end * 1e9 + off));
        }
    }
    gm.device_samples.fetch_add(1, kRelaxed);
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

bool Context::has_kernel(std::string_view name) const {
    return impl_->kernels.count(std::string(name)) != 0;
}

void Context::begin_batch() {
    if (impl_->batch != nil) {
        throw std::logic_error("metal: a batch is already open");
    }
    impl_->batch = [impl_->queue commandBuffer];
    impl_->n_rec = 0;
    impl_->overlap_next = false;
    impl_->enc = [impl_->batch
        computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

bool Context::batch_open() const { return impl_->batch != nil; }

void Context::overlap_next() { impl_->overlap_next = true; }

void Context::end_batch() {
    if (impl_->batch == nil) {
        throw std::logic_error("metal: no open batch");
    }
    id<MTLCommandBuffer> cb = impl_->batch;
    [impl_->enc endEncoding];
    impl_->enc = nil;
    impl_->batch = nil;
    @autoreleasepool {
        finish(cb, "batch", impl_->name);
    }
}

void Context::abandon_batch() noexcept {
    if (impl_->batch == nil) {
        return;
    }
    // Never committed, so the GPU never touches its buffers.
    [impl_->enc endEncoding];
    impl_->enc = nil;
    impl_->batch = nil;
}

void Context::dispatch(std::string_view name, std::span<const Arg> args,
                       std::span<const std::byte> params,
                       std::uint32_t threads, std::uint32_t group,
                       std::uint32_t tg_mem) {
    const auto it = impl_->kernels.find(std::string(name));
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
        id<MTLCommandBuffer> cb =
            alone ? [impl_->queue commandBuffer] : impl_->batch;
        id<MTLComputeCommandEncoder> enc =
            alone ? [cb computeCommandEncoder] : impl_->enc;
        if (!alone) {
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
        if (alone) {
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
