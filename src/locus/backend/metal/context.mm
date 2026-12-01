// The Metal backend's device state (i#865); see context.hpp.
#include "locus/backend/metal/context.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// kKernelParts: kernels.metal, embedded by CMake in pieces.
#include "locus/backend/metal/kernels_src.hpp"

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
    std::unordered_map<std::string, id<MTLComputePipelineState>> kernels;
    // The open batch (nil when none).
    id<MTLCommandBuffer> batch = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    // Dispatches recorded in the open batch, and whether the next one
    // may run alongside the one before (no barrier between them).
    std::size_t n_rec = 0;
    bool overlap_next = false;
};

namespace {

void finish(id<MTLCommandBuffer> cb, std::string_view what) {
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("metal: " + std::string(what) + ": " +
                                 ns_error([cb error]));
    }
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
            if (std::getenv("LOCUS_METAL_FASTMATH") != nullptr) {
                opt.mathMode = MTLMathModeFast;  // i#1074 test only
            }
            if (const char* lv = std::getenv("LOCUS_METAL_LANG")) {
                // i#1074 test only: 32 = 3.2, 40 = 4.0.
                const int v = std::atoi(lv);
                opt.languageVersion = static_cast<MTLLanguageVersion>(
                    ((v / 10) << 16) | (v % 10));
            }
            if (std::getenv("LOCUS_METAL_PSO_INFO") != nullptr) {
                std::fprintf(stderr, "metal language version 0x%lx\n",
                             static_cast<unsigned long>(opt.languageVersion));
            }
            std::string src;
            for (const char* piece : kKernelParts) {
                src += piece;
            }
            NSError* err = nil;
            id<MTLLibrary> lib = nil;
            if (const char* ml = std::getenv("LOCUS_METAL_LIB")) {
                // i#1074 test only: a metallib compiled offline.
                lib = [impl->device
                    newLibraryWithURL:[NSURL fileURLWithPath:
                                                 [NSString
                                                     stringWithUTF8String:ml]]
                                error:&err];
            } else {
                lib = [impl->device
                    newLibraryWithSource:[NSString
                                             stringWithUTF8String:src.c_str()]
                                 options:opt
                                   error:&err];
            }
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
                if (std::getenv("LOCUS_METAL_PSO_INFO") != nullptr) {
                    std::fprintf(stderr, "pso %-32s max_threads %4lu tg_mem %6lu\n",
                                 [fname UTF8String],
                                 static_cast<unsigned long>(
                                     [pso maxTotalThreadsPerThreadgroup]),
                                 static_cast<unsigned long>(
                                     [pso staticThreadgroupMemoryLength]));
                }
                impl->kernels.emplace([fname UTF8String], pso);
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
        finish(cb, "batch");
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
                       std::uint32_t threads, std::uint32_t group) {
    const auto it = impl_->kernels.find(std::string(name));
    if (it == impl_->kernels.end()) {
        throw std::invalid_argument("metal: no kernel " + std::string(name));
    }
    id<MTLComputePipelineState> pso = it->second;
    if (group == 0 || group > [pso maxTotalThreadsPerThreadgroup]) {
        throw std::invalid_argument(
            "metal: group of " + std::to_string(group) + " for " +
            std::string(name) + " (max " +
            std::to_string([pso maxTotalThreadsPerThreadgroup]) + ")");
    }
    if (threads == 0) {
        return;
    }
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
        [enc dispatchThreadgroups:MTLSizeMake((threads + group - 1) / group,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        if (alone) {
            [enc endEncoding];
            finish(cb, name);
            if (Profile* pr = Profile::get()) {
                pr->add(name, [cb GPUEndTime] - [cb GPUStartTime]);
            }
        } else if (Profile* pr = Profile::get()) {
            // Run this dispatch alone, then reopen the batch.
            [enc endEncoding];
            finish(cb, name);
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
