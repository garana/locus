#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <stdexcept>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "iq_grids.h"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/backend/vulkan/forward_state.hpp"
#include "locus/backend/vulkan/limits.hpp"
#include "locus/backend/vulkan/mem_fit.hpp"
#include "locus/backend/vulkan/q8_layout.hpp"
#include "locus/backend/vulkan/weight_pool.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/meminfo.hpp"
#include "locus/sys/mmap_file.hpp"

namespace locus::backend {

using namespace vkf;

namespace vkf {

/** @returns On-disk bytes of one weight matrix (exact). */
std::size_t weight_bytes(const Mat& w) {
    std::size_t b;
    switch (w.type) {
        case gguf::TensorType::kF32:
            b = static_cast<std::size_t>(w.rows) * w.cols * 4;
            break;
        case gguf::TensorType::kF16:
        case gguf::TensorType::kBF16:
            b = static_cast<std::size_t>(w.rows) * w.cols * 2;
            break;
        case gguf::TensorType::kQ8_0:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 32) * 34;
            break;
        case gguf::TensorType::kQ4_0:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 32) * 18;
            break;
        case gguf::TensorType::kQ5_0:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 32) * 22;
            break;
        case gguf::TensorType::kQ4_K:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 144;
            break;
        case gguf::TensorType::kQ5_K:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 176;
            break;
        case gguf::TensorType::kQ6_K:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 210;
            break;
        case gguf::TensorType::kQ2_K:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 84;
            break;
        case gguf::TensorType::kIQ2_XXS:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 66;
            break;
        case gguf::TensorType::kIQ2_S:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 82;
            break;
        case gguf::TensorType::kQ3_K:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 110;
            break;
        case gguf::TensorType::kIQ3_XXS:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 98;
            break;
        case gguf::TensorType::kIQ4_XS:
            b = static_cast<std::size_t>(w.rows) *
                (w.cols / 256) * 136;
            break;
        default:
            return 0;  // no GPU kernel for this type
    }
    return b;
}

/** @returns The matvec kernel for w, or kCount_ if unsupported. */
Kernel matvec_kernel(const Mat& w) {
    switch (w.type) {
        case gguf::TensorType::kF32: return Kernel::kMatvecF32;
        case gguf::TensorType::kF16: return Kernel::kMatvecF16;
        case gguf::TensorType::kBF16: return Kernel::kMatvecBF16;
        case gguf::TensorType::kQ8_0: return Kernel::kMatvecQ8_0;
        case gguf::TensorType::kQ4_0: return Kernel::kMatvecQ4_0;
        case gguf::TensorType::kQ5_0: return Kernel::kMatvecQ5_0;
        case gguf::TensorType::kQ4_K: return Kernel::kMatvecQ4_K;
        case gguf::TensorType::kQ5_K: return Kernel::kMatvecQ5_K;
        case gguf::TensorType::kQ6_K: return Kernel::kMatvecQ6_K;
        case gguf::TensorType::kQ2_K: return Kernel::kMatvecQ2_K;
        case gguf::TensorType::kIQ2_XXS:
            return Kernel::kMatvecIQ2_XXS;
        case gguf::TensorType::kIQ2_S: return Kernel::kMatvecIQ2_S;
        case gguf::TensorType::kQ3_K: return Kernel::kMatvecQ3_K;
        case gguf::TensorType::kIQ3_XXS:
            return Kernel::kMatvecIQ3_XXS;
        case gguf::TensorType::kIQ4_XS:
            return Kernel::kMatvecIQ4_XS;
        default: return Kernel::kCount_;
    }
}

/** @returns The batched (*_b) matvec kernel for w, or kCount_. */
Kernel batched_kernel(const Mat& w) {
    switch (w.type) {
        case gguf::TensorType::kF32: return Kernel::kMatvecF32B;
        case gguf::TensorType::kF16: return Kernel::kMatvecF16B;
        case gguf::TensorType::kBF16: return Kernel::kMatvecBF16B;
        case gguf::TensorType::kQ8_0: return Kernel::kMatvecQ8_0B;
        case gguf::TensorType::kQ4_K: return Kernel::kMatvecQ4_KB;
        case gguf::TensorType::kQ6_K: return Kernel::kMatvecQ6_KB;
        case gguf::TensorType::kQ5_0: return Kernel::kMatvecQ5_0B;
        case gguf::TensorType::kQ4_0: return Kernel::kMatvecQ4_0B;
        case gguf::TensorType::kQ3_K: return Kernel::kMatvecQ3_KB;
        case gguf::TensorType::kIQ2_S: return Kernel::kMatvecIQ2_SB;
        case gguf::TensorType::kIQ2_XXS: return Kernel::kMatvecIQ2_XXSB;
        default: return Kernel::kCount_;
    }
}

/** Converts a byte offset into shader w_off units for w's type. */
std::uint32_t w_off_units(const Mat& w, std::uint64_t bytes) {
    switch (w.type) {
        case gguf::TensorType::kF32:
            return static_cast<std::uint32_t>(bytes / 4);
        case gguf::TensorType::kF16:
        case gguf::TensorType::kBF16:
            return static_cast<std::uint32_t>(bytes / 2);
        default:
            return static_cast<std::uint32_t>(bytes);
    }
}

void on_unmap(const void* p, std::size_t n);

/** Whether device d's State exists: set by its constructor, cleared
 *  by its destructor, so a cache destroyed after it at exit does not
 *  touch it. */
std::atomic<bool> g_state_alive[kMaxDevices] = {};

/** Live States, so the one unmap hook is set while any lives. */
std::atomic<int> g_states_live{0};

/** The process's device (vulkan_set_device; -1: the first). */
std::atomic<int> g_vk_device{-1};

/** The calling thread's device (vulkan_bind_thread; -2: unbound, so
 *  the process's device). */
thread_local int t_vk_device = -2;

/** @returns The device index whose State the calling thread uses. */
int current_device() {
    const int d = t_vk_device != -2 ? t_vk_device : g_vk_device.load();
    return d < 0 ? 0 : d;
}

/** @returns Whether the calling thread's device's State is constructed
 *  and not torn down. */
bool state_alive() { return g_state_alive[current_device()].load(); }

/** Each device's maxStorageBufferRange (its State sets it, as does the
 *  test seam); 0 until that device's State exists. One per device: a
 *  State made on another device (a thread bound to it) must not change
 *  what this one may bind. */
std::atomic<std::uint64_t> g_bind_limit[kMaxDevices] = {};

/** Makes the calling thread's device's State, so its g_bind_limit slot
 *  is set (defined after state()). */
void make_state();

/**
 * @returns Whether a buffer of `bytes`, bound whole, stays within the
 *     calling thread's device's storage-buffer limit (i#1818). A weight
 *     past it (a 0.5 to 1B model's output head on llvmpipe's 128 MiB)
 *     is bound in row slices where gpu_weight_slices allows (the per-op
 *     entries, the head); elsewhere it runs on the CPU, and the GPU
 *     forwards decline a model with such a layer weight (i#1845).
 *     Before that device's State exists (the first
 *     matvec on a thread, a check at load), the State is made here: the
 *     caller is about to use it anyway, and the limit must be known.
 *     That only happens from a caller that holds no lock: the forwards
 *     and the MoE route call state() before they check, so their slot
 *     is set. With no usable Vulkan device (a CPU-only run, a test
 *     asking vulkan_forward_supported), no State is made and the answer
 *     is true, as before: nothing can bind then.
 */
bool gpu_bytes_fit(std::uint64_t bytes) {
    const int d = current_device();
    std::uint64_t lim = g_bind_limit[d].load(std::memory_order_relaxed);
    if (lim == 0) {
        if (!vulkan_backend_usable()) {
            return true;  // no device: nothing will bind (a CPU-only run)
        }
        make_state();
        lim = g_bind_limit[d].load(std::memory_order_relaxed);
    }
    return VulkanContext::bound_bytes(vk::gpu_alloc_bytes(
               static_cast<std::size_t>(bytes))) <= lim;
}

/** @returns gpu_bytes_fit for w's whole buffer (true for no weight). */
bool gpu_weight_fits(const Mat& w) {
    return w.rows == 0 || gpu_bytes_fit(weight_bytes(w));
}

/** Each device's maxMemoryAllocationSize, set with g_bind_limit by its
 *  State (i#1845); 0 until that device's State exists. */
std::atomic<std::uint64_t> g_alloc_limit[kMaxDevices] = {};

/**
 * Row slices (i#1845) start at a multiple of this many bytes. Vulkan
 * caps minStorageBufferOffsetAlignment at 256, so every device takes
 * the offset; and each byte keeps its address mod 256 inside the slice,
 * so the shaders take the same aligned paths as on a whole binding.
 */
constexpr std::uint64_t kSliceAlign = 256;

/**
 * @returns The most rows of `row_bytes` that one slice binding holds
 *     within `limit`: the rows, the lead below the aligned start (under
 *     kSliceAlign) and the buffer slack; 0 when not one row fits.
 */
std::uint64_t slice_rows_max(std::uint64_t row_bytes, std::uint64_t limit) {
    const std::uint64_t pad = VulkanContext::kBufferSlack + kSliceAlign;
    return limit > pad && row_bytes > 0 ? (limit - pad) / row_bytes : 0;
}

/**
 * @returns Whether w, past the calling thread's device's binding limit
 *     (gpu_weight_fits is false), still runs on the GPU in row slices
 *     (i#1845): its one buffer within the device's allocation cap, and
 *     one row within a slice. False before that device's State exists:
 *     gpu_weight_fits makes it, so ask that first.
 */
bool gpu_weight_slices(const Mat& w) {
    const int d = current_device();
    const std::uint64_t lim = g_bind_limit[d].load(std::memory_order_relaxed);
    const std::uint64_t cap = g_alloc_limit[d].load(std::memory_order_relaxed);
    const std::uint64_t bytes = weight_bytes(w);
    return lim != 0 && w.rows != 0 && bytes != 0 &&
           VulkanContext::bound_bytes(vk::gpu_alloc_bytes(
               static_cast<std::size_t>(bytes))) <= cap &&
           slice_rows_max(bytes / w.rows, lim) != 0;
}

/**
 * Splits a weight's dispatch into row slices when its buffer wb, bound
 * whole, passes the storage-buffer limit (i#1845). Rows [0, w.rows) of
 * w start w_byte_off bytes into wb. A slice of n rows from row r0
 * starts at its first byte rounded down to kSliceAlign, and is bound
 * as buffer 0 for f(r0, n, slice, lead): lead is the bytes from the
 * binding's start to row r0 (the kernel's w_off).
 *
 * @returns false, and f is not called, when wb fits whole.
 * @throws std::runtime_error when not one row fits a slice.
 */
template <typename F>
bool in_row_slices(const VulkanContext& ctx, const Mat& w,
                   VulkanContext::Buffer wb, std::uint64_t w_byte_off,
                   F&& f) {
    const std::uint64_t lim = ctx.max_storage_range();
    const std::uint64_t whole = ctx.bound_range(wb);
    if (whole <= lim || w.rows == 0) {
        return false;
    }
    const std::uint64_t rb = weight_bytes(w) / w.rows;
    const std::uint64_t per = slice_rows_max(rb, lim);
    if (per == 0) {
        throw std::runtime_error(
            "vulkan: one weight row passes the storage-buffer limit");
    }
    for (std::uint32_t r0 = 0; r0 < w.rows;) {
        const auto n = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(per, w.rows - r0));
        const std::uint64_t start = w_byte_off + std::uint64_t{r0} * rb;
        const std::uint64_t off = start / kSliceAlign * kSliceAlign;
        const std::uint64_t bytes = start - off + std::uint64_t{n} * rb;
        const VulkanContext::BindSlice slice{
            0, off,
            std::min(bytes + VulkanContext::kBufferSlack, whole - off)};
        f(r0, n, slice, start - off);
        r0 += n;
    }
    return true;
}

/** Which device each KV pool (by host pointer) was allocated on, under
 *  its own lock: a cache may be freed, or used, from a thread bound to
 *  another device, and must not take that device's state lock to ask. */
// Leaked on purpose (as the fallback registry): a cache freed at exit,
// after the States, must still find them alive.
std::mutex& pool_owner_mu() {
    static auto* mu = new std::mutex;
    return *mu;
}
std::unordered_map<const void*, int>& pool_owner() {
    static auto* m = new std::unordered_map<const void*, int>;
    return *m;
}

/** @throws std::runtime_error when `p` is a KV pool of another device
 *  than the calling thread's (a cache made on one GPU, used on another:
 *  fail loudly, not as a silent CPU fallback). */
void check_pool_device(const void* p) {
    std::lock_guard lk(pool_owner_mu());
    const auto it = pool_owner().find(p);
    if (it != pool_owner().end() && it->second != current_device()) {
        throw std::runtime_error(
            "vulkan: this KV cache was made on device " +
            std::to_string(it->second) + ", but the thread runs on " +
            std::to_string(current_device()));
    }
}

/** KV pools freed from a thread that held another device's lock, by
 *  device: their own device frees them when it next builds or looks
 *  up its State (drain_kv_frees), so no thread waits on a second
 *  device lock. Leaked as pool_owner(), for frees at exit. */
std::mutex& kv_free_mu() {
    static auto* mu = new std::mutex;
    return *mu;
}
std::vector<const void*>* kv_frees() {
    static auto* v = new std::vector<const void*>[kMaxDevices];
    return v;
}

/** Prints each live State's reports at exit (defined after states()). */
void report_states();

State::State(int d) : ctx(d), device(d) {
    g_bind_limit[d].store(ctx.max_storage_range());
    g_alloc_limit[d].store(ctx.max_alloc_bytes());
    pool.create = [this](std::size_t n) {
        return ctx.create_buffer(n, MemKind::kWeights);
    };
    pool.destroy = [this](VulkanContext::Buffer b) {
        ctx.destroy_buffer(b);
    };
    // A discrete GPU (i#1164): a weight that missed the device heap
    // fell back to pinned system memory. The pool keeps such spills
    // under a quarter of the host's RAM (LOCUS_GPU_SPILL_MB
    // overrides), so a model a little larger than the device stays
    // resident and an MoE's experts never pin the whole model.
    // Unified memory has nothing to spill.
    if (ctx.device_local_weights()) {
        // A weight whose staging buffer failed (host memory short,
        // i#1686) is in system memory too, but the device is not
        // full: it counts as a device entry, so the pool neither
        // clamps its budget nor spills the weights after it.
        pool.spilled = [this](VulkanContext::Buffer b) {
            return !ctx.device_local(b) && !ctx.staging_failed(b);
        };
        pool.spill_cap_ =
            static_cast<std::size_t>(sys::total_ram_bytes() / 4);
        if (sys::env_str("LOCUS_GPU_SPILL_MB")) {
            pool.spill_cap_ = static_cast<std::size_t>(sys::env_u64(
                                  "LOCUS_GPU_SPILL_MB", 0))
                              << 20;
        }
    }
    // A model file unmapped drops the buffers over its pages.
    if (g_states_live.fetch_add(1) == 0) {
        sys::set_unmap_hook(&on_unmap);
    }
    g_state_alive[device].store(true);
    // The States are never destroyed (states()), so their reports
    // print from here at exit. Registered after ctx loaded the
    // driver, it runs before the driver's own exit handlers.
    static std::once_flag report_once;
    std::call_once(report_once, [] { std::atexit(report_states); });
}

void State::drop_kv_mirror(KvPool& kp) {
    if (kp.mirror.impl == nullptr) {
        return;
    }
    ctx.destroy_buffer(kp.mirror);
    kp.mirror = {};
    if (pool.budget_ != 0 &&
        pool.budget_ != std::numeric_limits<std::size_t>::max()) {
        pool.budget_ += kp.bytes;
    }
}

State::~State() {
    g_state_alive[device].store(false);
    if (g_states_live.fetch_sub(1) == 1) {
        sys::set_unmap_hook(nullptr);
    }
    pool.report();
    ctx.report_profile();
    // Free every GPU buffer while ctx (and its VkDevice) is still
    // alive: ctx is the first member, so it is destroyed last. The
    // tools (locus-run / locus-server) keep this singleton for the
    // whole process, so without this the device was destroyed with
    // buffers still live (VUID-vkDestroyDevice-device-00378, i#124).
    free_buffers();
}

void State::free_buffers(bool kv) {
    // Weight pool: every model's weights are uploaded once and kept
    // resident (unbounded by default) -- the unbounded accumulator
    // across a multi-model test process. Free them all, and the
    // spill state with them (i#1164): the next model starts with
    // an empty spill cache and the full budget.
    pool.reset();
    // GPU-mapped KV pools still live (vulkan_free_kv frees one when
    // its cache goes): only at teardown.
    if (kv) {
        std::lock_guard ok(pool_owner_mu());
        for (auto& [map, kp] : kv_pools) {
            drop_kv_mirror(kp);
            ctx.destroy_buffer(kp.host);
            pool_owner().erase(map);  // gone with this device
        }
        kv_pools.clear();
        // Queued frees named pools just destroyed: a later State
        // here must not free a new pool at the same address.
        std::lock_guard fk(kv_free_mu());
        kv_frees()[device].clear();
    }
    moe_gpu_fits.clear();
    // Buffers retired by grow() mid-batch; end_batch frees these,
    // but free them here too in case a batch never closed.
    for (auto b : retired) {
        ctx.destroy_buffer(b);
    }
    retired.clear();
    // Activation scratch: bounded, but release it too so a large
    // model's buffers are not held across the rest of the run; each
    // regrows on next use.
    auto drop = [&](VulkanContext::Buffer& b, std::size_t& cap) {
        if (cap != 0) {
            ctx.destroy_buffer(b);
            b = VulkanContext::Buffer{};
            cap = 0;
        }
    };
    drop(x, x_n);
    drop(xb, xb_n);
    drop(img_q, img_q_n);
    drop(img_k, img_k_n);
    drop(img_v, img_v_n);
    drop(img_s, img_s_n);
    drop(img_o, img_o_n);
    drop(conv_in, conv_in_n);
    drop(conv_out, conv_out_n);
    drop(q, q_n);
    drop(gate, gate_n);
    drop(up, up_n);
    drop(attout, attout_n);
    drop(att, att_n);
    drop(logits, logits_n);
    drop(table, table_n);
    drop(ones, ones_n);
    drop(kv_a, kv_a_n);
    drop(q_abs, q_abs_n);
    drop(latent, latent_n);
    drop(q_a, q_a_n);
    drop(router, router_n);
    drop(route, route_n);
    drop(attn_part, attn_part_n);
    drop(attn_round, attn_round_n);
    drop(res, res_n);
    drop(zeros, zeros_n);
    for (int c = 0; c < kChunkCount_; ++c) {
        drop(chunk[c], chunk_n[c]);
    }
    for (std::size_t i = 0; i < kMultiMax; ++i) {
        drop(mtable[i], mtable_n[i]);
    }
    // IQ grid+signs tables: uploaded once, resident; re-created
    // lazily after a reset (the ready flag drives grid_table).
    auto drop_tbl = [&](VulkanContext::Buffer& b, bool& ready) {
        if (ready) {
            ctx.destroy_buffer(b);
            b = VulkanContext::Buffer{};
            ready = false;
        }
    };
    drop_tbl(iq2xxs_tbl, iq2xxs_tbl_ready);
    drop_tbl(iq3xxs_tbl, iq3xxs_tbl_ready);
    drop_tbl(iq2s_tbl, iq2s_tbl_ready);
}

/** Device d's state lock (state_mu() is the calling thread's). */
DeviceMutex& device_mu(int d);

/** Frees device d's deferred KV pools; the caller holds d's lock and
 *  no batch is open on it (a dropped cache's pool is in no batch, but
 *  a batch is never changed under its feet). */
void drain_kv_frees(State& s) {
    std::vector<const void*> mine;
    {
        std::lock_guard fk(kv_free_mu());
        mine.swap(kv_frees()[s.device]);
    }
    for (const void* p : mine) {
        const auto it = s.kv_pools.find(p);
        if (it != s.kv_pools.end()) {
            s.drop_kv_mirror(it->second);
            s.ctx.destroy_buffer(it->second.host);
            s.kv_pools.erase(it);
        }
    }
}

/** The States, by device index (null until first used there). Never
 *  freed, as the mutexes above: a static's destructor would run from
 *  the exit handlers, after the NVIDIA driver's own teardown, and its
 *  Vulkan calls would jump into unmapped code (i#1119). The OS takes
 *  the device back at exit. */
std::unique_ptr<State>* states() {
    static auto* s = new std::unique_ptr<State>[kMaxDevices];
    return s;
}

/** The pool budget line and LOCUS_VK_PROFILE's report of every live
 *  State, which ~State printed when the States were destroyed at exit.
 *  Both only read counters (no Vulkan call), and no lock is taken: the
 *  process is exiting, and a thread stuck in a backend call must not
 *  hang it. */
void report_states() {
    for (int d = 0; d < kMaxDevices; ++d) {
        if (const auto& s = states()[d]) {
            s->pool.report();
            s->ctx.report_profile();
        }
    }
}

/** @returns The calling thread's device's State, made on first use
 *  (its constructor may throw: a later call tries again). */
State& state() {
    const int d = current_device();
    if (d >= kMaxDevices) {
        throw std::out_of_range("vulkan: device index past " +
                                std::to_string(kMaxDevices - 1));
    }
    // Under this device's own lock (callers hold it already; it is
    // recursive), so building one device's State, seconds of kernel
    // compiles, never stalls another device's work.
    std::lock_guard lk(device_mu(d));
    if (!states()[d]) {
        states()[d] = std::make_unique<State>(d);
    }
    State& s = *states()[d];
    if (!s.ctx.batch_open()) {
        drain_kv_frees(s);
    }
    return s;
}

/**
 * Serializes every exported entry point that touches state() (i#268).
 * The server reaches the backend from the engine thread and from HTTP
 * threads (image, vision, embeddings, audio) at once, and State's
 * scratch buffers, open command batch and weight pool are shared.
 * Recursive, so an entry point may reach another through the model's
 * ops while holding it.
 */
DeviceMutex& state_mu();

/**
 * sys unmap hook (set while State lives): a model file's mapping is
 * going away, so drop every pool buffer over its pages (#317).
 */
DeviceMutex& device_mu(int d) {
    static DeviceMutex mu[kMaxDevices];
    return mu[d];
}

int DeviceMutex::index() const {
    return static_cast<int>(this - &device_mu(0));
}

void on_unmap(const void* p, std::size_t n) {
    // Every device that uploaded from the file drops its copy.
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!g_state_alive[d].load()) {
            continue;
        }
        if (DeviceMutex::holds_other(d)) {
            // Taking d's lock here could cross with a thread that holds
            // d's and waits on this one's (i#620). Unmapping a model
            // from inside another device's backend call is a bug in
            // the caller. Runs from ~MappedFile: no throw.
            std::fprintf(stderr,
                         "[vulkan] model file unmapped while holding "
                         "another device's lock\n");
            std::abort();
        }
        std::lock_guard lk(device_mu(d));
        State& s = *states()[d];
        if (s.ctx.batch_open()) {
            // A recorded batch still references these weights; freeing
            // them under it is undefined. Runs from ~MappedFile: no
            // throw.
            std::fprintf(stderr,
                         "[vulkan] model file unmapped while a batch still "
                         "uses its weights\n");
            std::abort();
        }
        s.pool.release_range(p, n);
    }
}

DeviceMutex& state_mu() {
    const int d = current_device();
    return device_mu(d < kMaxDevices ? d : 0);
}

void make_state() {
    std::lock_guard lk(state_mu());  // recursive: a forward may hold it
    state();
}

/**
 * Records matvec kernel `k` over `rows` rows: the row groups on x, and
 * as z slices when they pass the device's x limit (i#1770).
 *
 * @param gy The kernel's own y count (batch column, slot, segment).
 */
void dispatch_rows(VulkanContext& ctx, Kernel k,
                   std::span<const VulkanContext::Buffer> bufs,
                   std::span<const std::uint32_t> push, std::uint32_t rows,
                   std::uint32_t gy) {
    const std::array<std::uint32_t, 2> g = ctx.matvec_grid(k, rows);
    ctx.dispatch(k, bufs, push, g[0], gy, g[1]);
}

/** Records one matvec dispatch into the open batch. */
void rec_matvec(State& s, const Mat& w, VulkanContext::Buffer x,
                VulkanContext::Buffer out,
                std::uint32_t out_offset, bool accumulate,
                std::uint64_t w_byte_off,
                std::uint32_t x_off, float scale,
                VulkanContext::Buffer* whole) {
    const VulkanContext::Buffer wb =
        whole != nullptr ? *whole
                         : s.upload_w(w);
    const Kernel k = matvec_kernel(w);
    const VulkanContext::Buffer grid = s.grid_for(k);
    const VulkanContext::Buffer bufs[] = {wb, x, out, grid};
    const std::size_t nbuf = grid.impl != nullptr ? 4u : 3u;
    // A weight past the binding limit: one dispatch per row slice, its
    // rows written from their own output offset (i#1845).
    if (in_row_slices(s.ctx, w, wb, w_byte_off,
                      [&](std::uint32_t r0, std::uint32_t n,
                          const VulkanContext::BindSlice& slice,
                          std::uint64_t lead) {
                          const std::uint32_t push[] = {
                              n,
                              w.cols,
                              out_offset + r0,
                              accumulate ? 1u : 0u,
                              w_off_units(w, lead),
                              x_off,
                              fbits(scale)};
                          const auto g = s.ctx.matvec_grid(k, n);
                          s.ctx.dispatch(k, {bufs, nbuf}, push, slice, g[0],
                                         1, g[1]);
                      })) {
        return;
    }
    const std::uint32_t push[] = {w.rows,
                                  w.cols,
                                  out_offset,
                                  accumulate ? 1u : 0u,
                                  w_off_units(w, w_byte_off),
                                  x_off,
                                  fbits(scale)};
    dispatch_rows(s.ctx, k, {bufs, nbuf}, push, w.rows);
}

/**
 * @returns Whether ms (2 or 3 matrices) can run as one
 * rec_matvec_seg dispatch: all Q8_0 of one width, their stacked buffer
 * (upload_cat) within the binding limit (i#1818).
 */
bool seg_ok(std::span<const Mat* const> ms) {
    std::uint64_t total = 0;
    for (const Mat* w : ms) {
        if (w->type != gguf::TensorType::kQ8_0 ||
            w->cols != ms[0]->cols) {
            return false;
        }
        total += weight_bytes(*w);
    }
    return (ms.size() == 2 || ms.size() == 3) && gpu_bytes_fit(total);
}

/**
 * The dispatch matvec_q8_0_seg and matvec_q4_k_seg share: checks the
 * rope spec against the epilogue's pairing, builds their common push
 * block (segment rows and offsets, then the rope words) and records
 * kernel k with `bufs`, whose weight layout is the caller's.
 *
 * @param name The kernel's name, for the error.
 * @throws std::logic_error when the rope spec breaks the pairing.
 */
void rec_seg_dispatch(State& s, Kernel k, const char* name,
                      std::span<const Mat* const> ms,
                      std::span<const VulkanContext::Buffer> bufs,
                      std::uint32_t out_off, std::uint32_t off1,
                      std::uint32_t off2, const SegRope& rope) {
    const std::uint32_t seg1 = ms[0]->rows;
    const std::uint32_t seg2 = seg1 + ms[1]->rows;
    // The epilogue's pairing assumptions (vk::seg_rope_fits, segment 1
    // starting on an even row) hold for every caller by construction;
    // check them so a new caller fails loudly instead of roping the
    // wrong pairs. accumulate is always 0 here: rope then write.
    if ((rope.rd0 != 0 || rope.rd1 != 0) &&
        (seg1 % 2 != 0 ||
         !vk::seg_rope_fits(seg1, rope.hs0, rope.ro0, rope.rd0) ||
         !vk::seg_rope_fits(ms[1]->rows, rope.hs1, rope.ro1, rope.rd1))) {
        throw std::logic_error(std::string(name) +
                               ": rope spec breaks the epilogue's pairing "
                               "invariants");
    }
    const std::uint32_t rows = seg2 + (ms.size() > 2 ? ms[2]->rows : 0);
    const std::uint32_t push[] = {
        rows,         ms[0]->cols, out_off,     0,
        0,            0,           fbits(1.0f), seg1,
        off1,         seg2,        off2,        rope.hs0,
        rope.ro0,     rope.rd0,    rope.hs1,    rope.ro1,
        rope.rd1,     rope.pos,    rope.base_bits, rope.fs_bits,
        rope.lo_bits, rope.hi_bits};
    dispatch_rows(s.ctx, k, bufs, push, rows);
}

/**
 * Records the matvecs of 2 or 3 matrices reading x (seg_ok) as one
 * dispatch over their stacked rows (State::upload_cat): ms[0]'s rows
 * to out at out_off, ms[1]'s to out2 at off1, ms[2]'s (if any) to
 * out2 at off2, roped per `rope` (default: none).
 */
void rec_matvec_seg(State& s, std::span<const Mat* const> ms,
                    VulkanContext::Buffer x, VulkanContext::Buffer out,
                    std::uint32_t out_off, VulkanContext::Buffer out2,
                    std::uint32_t off1, std::uint32_t off2,
                    const SegRope& rope) {
    const VulkanContext::Buffer bufs[] = {
        s.upload_cat(ms), x, out, out2,
        rope.divisors.impl != nullptr ? rope.divisors : x};
    rec_seg_dispatch(s, Kernel::kMatvecQ8_0Seg, "matvec_q8_0_seg", ms, bufs,
                     out_off, off1, off2, rope);
}

/**
 * @returns How many of q, k, v (in that order) can run as one
 * rec_matvec_q4k_seg dispatch: q and k of one width, both Q4_K or both
 * Q3_K (2), and v too when it matches them (3); 0 otherwise.
 */
std::size_t q4k_seg_count(const Mat& q, const Mat& k, const Mat& v) {
    const auto t = q.type;
    if ((t != gguf::TensorType::kQ4_K && t != gguf::TensorType::kQ3_K) ||
        k.type != t || k.cols != q.cols) {
        return 0;
    }
    return v.type == t && v.cols == q.cols ? 3 : 2;
}

/**
 * Records the matvecs of 2 or 3 Q4_K matrices reading x
 * (q4k_seg_count) as one matvec_q4_k_seg dispatch, each read from its
 * own upload: ms[0]'s rows to out at out_off, ms[1]'s to out2 at off1,
 * ms[2]'s (if any) to out2 at off2, roped per `rope` (default: none),
 * as rec_matvec_seg.
 */
void rec_matvec_q4k_seg(State& s, std::span<const Mat* const> ms,
                        VulkanContext::Buffer x, VulkanContext::Buffer out,
                        std::uint32_t out_off, VulkanContext::Buffer out2,
                        std::uint32_t off1, std::uint32_t off2,
                        const SegRope& rope) {
    // Each matrix from its own upload; the pairs are two rows of one
    // 8-row workgroup, under rec_seg_dispatch's checks.
    const VulkanContext::Buffer w1 = s.upload_w(*ms[1]);
    const VulkanContext::Buffer bufs[] = {
        s.upload_w(*ms[0]), x, out, out2, w1,
        ms.size() > 2 ? s.upload_w(*ms[2]) : w1,
        rope.divisors.impl != nullptr ? rope.divisors : x};
    // Q3_K q / k / v run matvec_q4_k.comp's TYPE_Q3K build (i#173).
    const bool q3 = ms[0]->type == gguf::TensorType::kQ3_K;
    rec_seg_dispatch(s, q3 ? Kernel::kMatvecQ3_KSeg : Kernel::kMatvecQ4_KSeg,
                     q3 ? "matvec_q3_k_seg" : "matvec_q4_k_seg", ms, bufs,
                     out_off, off1, off2, rope);
}

}  // namespace vkf

namespace vkf {

/**
 * Records one batched matvec: `slots` matrices of w's shape in
 * `wb`, slot k at byte offset w_byte_off + id * w_stride_bytes
 * reading x at x_off + k * x_stride. Split mode (no kSlotSum)
 * runs a workgroup row per slot writing out_offset + k *
 * out_stride; kSlotSum sums the slots, weighted by the route
 * buffer, into one output row. `route` must be bound even when
 * unused (pass any buffer). row_stride (F32/F16 only; 0 = w.cols)
 * lets w.cols be a column chunk of wider rows.
 */
void rec_matvec_b(State& s, const Mat& w, VulkanContext::Buffer wb,
                  VulkanContext::Buffer x, VulkanContext::Buffer out,
                  std::uint32_t out_offset, bool accumulate,
                  std::uint64_t w_byte_off, std::uint32_t x_off,
                  std::uint64_t w_stride_bytes, std::uint32_t x_stride,
                  std::uint32_t out_stride, std::uint32_t slots,
                  std::uint32_t mode, VulkanContext::Buffer route,
                  std::uint32_t row_stride) {
    const Kernel k = batched_kernel(w);
    // IQ kernels bind their grid table after the route (binding 4).
    const VulkanContext::Buffer grid = s.grid_for(k);
    const VulkanContext::Buffer bufs[] = {wb, x, out, route, grid};
    const std::size_t nbuf = grid.impl != nullptr ? 5u : 4u;
    const std::uint32_t push[] = {w.rows,
                                  w.cols,
                                  out_offset,
                                  accumulate ? 1u : 0u,
                                  w_off_units(w, w_byte_off),
                                  x_off,
                                  fbits(1.0f),
                                  w_off_units(w, w_stride_bytes),
                                  x_stride,
                                  out_stride,
                                  slots,
                                  mode,
                                  row_stride};
    dispatch_rows(s.ctx, k, {bufs, nbuf}, push, w.rows,
                  (mode & kSlotSum) != 0 ? 1u : slots);
}

/** @returns k's f16-staging variant under --prefill-f16, else k
 * (the K-quant matmuls have none: they always stage f32). */
Kernel staged(const State& s, Kernel k) {
    if (!s.prefill_f16) {
        return k;
    }
    switch (k) {
        case Kernel::kMatmulQ8_0: return Kernel::kMatmulQ8_0H;
        case Kernel::kMatmulF32: return Kernel::kMatmulF32H;
        case Kernel::kMatmulQ8_0Id: return Kernel::kMatmulQ8_0IdH;
        case Kernel::kMatmulPagedF32: return Kernel::kMatmulPagedF32H;
        case Kernel::kMatmulPagedTF32: return Kernel::kMatmulPagedTF32H;
        default: return k;
    }
}

/** @returns The prefill matmul kernel for w, or kCount_. */
Kernel matmul_kernel(const Mat& w) {
    switch (w.type) {
        case gguf::TensorType::kQ8_0: return Kernel::kMatmulQ8_0;
        case gguf::TensorType::kQ4_K: return Kernel::kMatmulQ4_K;
        case gguf::TensorType::kQ6_K: return Kernel::kMatmulQ6_K;
        case gguf::TensorType::kQ5_0: return Kernel::kMatmulQ5_0;
        case gguf::TensorType::kQ4_0: return Kernel::kMatmulQ4_0;
        case gguf::TensorType::kQ3_K: return Kernel::kMatmulQ3_K;
        case gguf::TensorType::kQ5_K: return Kernel::kMatmulQ5_K;
        case gguf::TensorType::kIQ2_S: return Kernel::kMatmulIQ2_S;
        case gguf::TensorType::kIQ2_XXS: return Kernel::kMatmulIQ2_XXS;
        case gguf::TensorType::kF32: return Kernel::kMatmulF32;
        case gguf::TensorType::kF16: return Kernel::kMatmulF16;
        case gguf::TensorType::kBF16: return Kernel::kMatmulBF16;
        default: return Kernel::kCount_;
    }
}

/** @returns The routed-expert (MOE_ID) matmul kernel for w, or
 * kCount_. */
Kernel matmul_id_kernel(const Mat& w) {
    switch (w.type) {
        case gguf::TensorType::kQ8_0: return Kernel::kMatmulQ8_0Id;
        case gguf::TensorType::kQ4_K: return Kernel::kMatmulQ4_KId;
        case gguf::TensorType::kQ5_0: return Kernel::kMatmulQ5_0Id;
        case gguf::TensorType::kQ6_K: return Kernel::kMatmulQ6_KId;
        case gguf::TensorType::kQ3_K: return Kernel::kMatmulQ3_KId;
        case gguf::TensorType::kQ5_K: return Kernel::kMatmulQ5_KId;
        case gguf::TensorType::kIQ2_S: return Kernel::kMatmulIQ2_SId;
        case gguf::TensorType::kIQ2_XXS: return Kernel::kMatmulIQ2_XXSId;
        case gguf::TensorType::kF32: return Kernel::kMatmulF32Id;
        default: return Kernel::kCount_;
    }
}

/** @returns The short-batch (matvec_q8_0_n family) kernel for w over
 * n_tok <= kSmallBatch tokens, or kCount_. 16-bit and K-quant weights
 * take the NT 2 build for up to 2 tokens (matvec_q8_0_n.comp,
 * matvec_k_n.comp). */
Kernel small_batch_kernel(const Mat& w, std::uint32_t n_tok) {
    const bool two = n_tok <= 2;
    const bool four = n_tok <= 4;  // K-quants' NT 4 builds (#541)
    switch (w.type) {
        case gguf::TensorType::kQ8_0: return Kernel::kMatvecQ8_0N;
        case gguf::TensorType::kF32: return Kernel::kMatvecF32N;
        case gguf::TensorType::kF16:
            return two ? Kernel::kMatvecF16N2 : Kernel::kMatvecF16N;
        case gguf::TensorType::kBF16:
            return two ? Kernel::kMatvecBF16N2 : Kernel::kMatvecBF16N;
        case gguf::TensorType::kQ4_K:
            return two    ? Kernel::kMatvecQ4_KN2
                   : four ? Kernel::kMatvecQ4_KN4
                          : Kernel::kMatvecQ4_KN;
        case gguf::TensorType::kQ6_K:
            return two    ? Kernel::kMatvecQ6_KN2
                   : four ? Kernel::kMatvecQ6_KN4
                          : Kernel::kMatvecQ6_KN;
        default: return Kernel::kCount_;
    }
}

/**
 * @returns The matvec_q8_0_n build for k over n tokens: the NT 2 build
 * for n <= 2 (#432: its 2 accumulators and planes, against 8, make a
 * lone sequence about 15% faster on an M4 Max), the NT 4 build for 3
 * or 4 (#516), else k or its
 * guard-free build (NOGUARD) where that one is faster: Apple M1 / M2
 * GPUs (i#471: +3% on an M2 Pro, -4% on an M4 Max;
 * LOCUS_VK_Q8N_GUARDS=0 / 1 overrides). The builds run the same
 * per-token arithmetic, so a token's bits do not depend on which one
 * its batch size picks ("vulkan short-batch builds give the same bits"
 * checks that on each device).
 */
Kernel q8n_variant(const VulkanContext& ctx, Kernel k, std::uint32_t n) {
    // The NT 1 builds (i#511): matvec_q8_0's loop for a lone sequence,
    // on V3D, where with the NT 2 loop a lone Q8_0 1B decode took 2080
    // ms of GPU time per token against the single path's 1468
    // (LOCUS_VK_Q8N1=0 turns it off). V3D only: its loop shape differs
    // from the shared one, and Mesa's V3D compiler (no FMA, no
    // reassociation) gives it the same bits, which the builds test
    // checks; MoltenVK's fast math does not (i#511), so elsewhere the
    // NT 2 build stays, whatever the variable says.
    // Only for n == 1: the NT 1 build computes token 0 only.
    static const bool n1 = [&] {
        if (ctx.device_name().find("V3D") == std::string::npos) {
            return false;
        }
        return sys::env_flag("LOCUS_VK_Q8N1", true);
    }();
    if (n == 1 && n1) {
        if (k == Kernel::kMatvecQ8_0N) {
            return Kernel::kMatvecQ8_0N1;
        }
        if (k == Kernel::kMatvecQ8_0NGlu) {
            return Kernel::kMatvecQ8_0N1Glu;
        }
    }
    if (n <= 2) {
        if (k == Kernel::kMatvecQ8_0N) {
            return Kernel::kMatvecQ8_0N2;
        }
        if (k == Kernel::kMatvecQ8_0NGlu) {
            return Kernel::kMatvecQ8_0N2Glu;
        }
    } else if (n <= 4) {
        if (k == Kernel::kMatvecQ8_0N) {
            return Kernel::kMatvecQ8_0N4;
        }
        if (k == Kernel::kMatvecQ8_0NGlu) {
            return Kernel::kMatvecQ8_0N4Glu;
        }
    }
    static const bool guards = [&] {
        if (sys::env_str("LOCUS_VK_Q8N_GUARDS")) {
            return sys::env_flag("LOCUS_VK_Q8N_GUARDS", true);
        }
        const std::string& n = ctx.device_name();
        return n.find("Apple M1") == std::string::npos &&
               n.find("Apple M2") == std::string::npos;
    }();
    if (guards) {
        return k;
    }
    if (k == Kernel::kMatvecQ8_0N) {
        return Kernel::kMatvecQ8_0NNg;
    }
    if (k == Kernel::kMatvecQ8_0NGlu) {
        return Kernel::kMatvecQ8_0NGluNg;
    }
    return k;
}

namespace {

/**
 * @returns The short-batch kernel rec_matmul takes for w and r, or
 *     kCount_ when it takes a matmul tile (or the per-token matvecs).
 */
Kernel matmul_small(const State& s, const Mat& w, const MatmulRows& r) {
    const Kernel small =
        q8n_variant(s.ctx, small_batch_kernel(w, r.n_tok), r.n_tok);
    return r.n_tok <= kSmallBatch && r.div == 1 && r.w_bdiv == 1
               ? small
               : Kernel::kCount_;
}

/**
 * rec_matmul with w bound as `slice` (BindSlice: ~0u index for whole),
 * w_byte_off then counted from the slice's start (i#1845). With a slice,
 * w has a short-batch kernel or a matmul tile (matmul_small,
 * matmul_kernel): the per-token matvecs bind wb themselves.
 */
void rec_matmul_bound(State& s, const Mat& w, VulkanContext::Buffer wb,
                      VulkanContext::Buffer x, VulkanContext::Buffer out,
                      const MatmulRows& r, bool accumulate,
                      std::uint64_t w_byte_off, float scale,
                      const VulkanContext::BindSlice& slice) {
    // A short batch (a speculative verify, a tiny chunk, the CFG pair of
    // vulkan_forward_multi): one weight read for all its tokens
    // (matvec_*_n, bandwidth-bound) instead of a mostly-padding matmul
    // tile.
    const Kernel small = matmul_small(s, w, r);
    if (small != Kernel::kCount_) {
        const VulkanContext::Buffer bufs[] = {wb, x, out};
        const std::uint32_t push[] = {w.rows,
                                      w.cols,
                                      r.out_off,
                                      accumulate ? 1u : 0u,
                                      w_off_units(w, w_byte_off),
                                      r.x_off,
                                      fbits(scale),
                                      r.n_tok,
                                      r.x_stride,
                                      r.out_stride,
                                      w_off_units(w, r.w_bstride_bytes),
                                      r.x_bstride,
                                      r.out_bstride};
        const auto g = s.ctx.matvec_grid(small, w.rows);
        s.ctx.dispatch(small, bufs, push, slice, g[0], r.n_batch, g[1]);
        return;
    }
    const Kernel k = matmul_kernel(w);
    if (k == Kernel::kCount_) {
        for (std::uint32_t b = 0; b < r.n_batch; ++b) {
            for (std::uint32_t t = 0; t < r.n_tok; ++t) {
                rec_matvec(s, w, x, out,
                           r.out_off + b * r.out_bstride +
                               t * r.out_stride,
                           accumulate, w_byte_off + b * r.w_bstride_bytes,
                           r.x_off + b * r.x_bstride + t * r.x_stride,
                           scale, &wb);
            }
        }
        return;
    }
    const std::uint32_t tiles = (r.n_tok + kMatmulToks - 1) / kMatmulToks;
    constexpr std::uint32_t kMinGroups = 256;
    constexpr std::uint32_t kSplitCols = 256;
    const std::uint32_t row_tiles = (w.rows + kMatmulRows - 1) / kMatmulRows;
    const std::uint32_t groups = row_tiles * tiles * r.n_batch;
    const bool tight = r.n_batch == 1 && r.out_off == 0 &&
                       r.out_stride == w.rows && r.div == 1;
    const std::uint32_t k_splits =
        !tight || groups >= kMinGroups
            ? 1
            : std::clamp<std::uint32_t>((kMinGroups + groups - 1) / groups,
                                        1, std::max(w.cols / kSplitCols, 1u));
    const std::uint32_t plane = r.n_tok * w.rows;
    const VulkanContext::Buffer dst =
        k_splits > 1
            ? s.chunk_buf(State::kCSplit, std::size_t{k_splits} * plane)
            : out;
    // IQ kernels bind their grid table at binding 3.
    const VulkanContext::Buffer grid = s.grid_for(k);
    const VulkanContext::Buffer bufs_all[] = {wb, x, dst, grid};
    const std::span<const VulkanContext::Buffer> bufs(
        bufs_all, grid.impl != nullptr ? 4u : 3u);
    const std::uint32_t push[] = {w.rows,
                                  w.cols,
                                  r.n_tok,
                                  accumulate ? 1u : 0u,
                                  w_off_units(w, w_byte_off),
                                  r.x_off,
                                  r.x_stride,
                                  r.out_off,
                                  r.out_stride,
                                  fbits(scale),
                                  w_off_units(w, r.w_bstride_bytes),
                                  r.x_bstride,
                                  r.out_bstride,
                                  tiles,
                                  r.div,
                                  0,
                                  r.w_bdiv,
                                  0,
                                  0,
                                  0,
                                  k_splits,
                                  plane,
                                  r.x_inner,
                                  r.out_inner};
    s.ctx.dispatch(staged(s, k), bufs, push, slice, row_tiles,
                   tiles * r.n_batch * k_splits);
    if (k_splits > 1) {
        const VulkanContext::Buffer sbufs[] = {dst, out};
        const std::uint32_t spush[] = {plane, k_splits, 0,
                                       accumulate ? 1u : 0u};
        s.ctx.dispatch(Kernel::kSumSplits, sbufs, spush,
                       (plane + 255) / 256);
    }
}

}  // namespace

/**
 * Records out[t] (+)= scale * W x[t] for every token row t (and
 * batch b) in one matmul dispatch, reading each weight tile once per
 * kMatmulToks tokens. Weight types without a matmul kernel fall back
 * to one matvec per (batch, token): correct, just not amortized.
 *
 * A grid under kMinGroups workgroups (few weight rows, e.g. MLA's
 * kv_a, or a short chunk) splits the K range over more of them, as
 * rec_paged_matmul does, when the output is one tight plane (single
 * batch, out_off 0, rows apart) that sum_splits can add up.
 */
void rec_matmul(State& s, const Mat& w, VulkanContext::Buffer wb,
                VulkanContext::Buffer x, VulkanContext::Buffer out,
                const MatmulRows& r, bool accumulate,
                std::uint64_t w_byte_off, float scale) {
    // A weight past the binding limit (i#1845): one short-batch or tile
    // dispatch per row slice, its rows written from their own output
    // offset. The per-token matvecs (no such kernel) slice in
    // rec_matvec.
    if (matmul_small(s, w, r) != Kernel::kCount_ ||
        matmul_kernel(w) != Kernel::kCount_) {
        const auto one = [&](std::uint32_t r0, std::uint32_t n,
                             const VulkanContext::BindSlice& slice,
                             std::uint64_t lead) {
            if (r.n_batch != 1) {
                // A batch stride would leave the slice: no caller has
                // such a weight past the limit.
                throw std::runtime_error(
                    "vulkan: a batched matmul weight passes the "
                    "storage-buffer limit");
            }
            MatmulRows rs = r;
            rs.out_off += r0;
            rec_matmul_bound(s, mat_rows(w, r0, n), wb, x, out, rs,
                             accumulate, lead, scale, slice);
        };
        if (in_row_slices(s.ctx, w, wb, w_byte_off, one)) {
            return;
        }
    }
    rec_matmul_bound(s, w, wb, x, out, r, accumulate, w_byte_off, scale,
                     VulkanContext::BindSlice{});
}

/**
 * Records out[out_off + r] += bias[r]: an F32 matvec of the bias
 * column by a constant 1, accumulated (q / k / v biases, qwen2moe,
 * without a dedicated kernel).
 */
void rec_bias(State& s, std::span<const float> bias,
              VulkanContext::Buffer out, std::uint32_t out_off) {
    static const float kOne = 1.0f;
    const Mat b{gguf::TensorType::kF32,
                reinterpret_cast<const std::byte*>(bias.data()),
                static_cast<std::uint32_t>(bias.size()), 1};
    rec_matvec(s, b, s.upload(&kOne, sizeof kOne), out, out_off, true);
}

/**
 * Dispatches kv_scatter (or kv_scatter_f16) with push p in the
 * shader's layout (width, pos0, block_tokens, block_stride, row_w,
 * dst_off, src_off, src_stride, src_plane, dst_plane) over a
 * (1, rows, planes) grid. The f16 build first checks its even-pair
 * invariant (vk::kv_scatter_f16_fits).
 * @throws std::logic_error when an f16 scatter's terms are not even.
 */
void rec_kv_scatter(State& s, bool f16,
                    std::span<const VulkanContext::Buffer> bufs,
                    std::span<const std::uint32_t, 10> p,
                    std::uint32_t rows, std::uint32_t planes) {
    if (f16 && !vk::kv_scatter_f16_fits(p[0], p[3], p[4], p[5], p[9])) {
        throw std::logic_error(
            "kv_scatter_f16: width, block_stride, row_w, dst_off and "
            "dst_plane must be even");
    }
    s.ctx.dispatch(f16 ? Kernel::kKvScatterF16 : Kernel::kKvScatter, bufs,
                   p, 1, rows, planes);
}

/**
 * @returns The most MOE_ID matmul token tiles n_tok tokens' n_tok * k
 * pairs can fill across n_expert experts: every expert's last tile
 * may be partial, so ceil(pairs / tile) + n_expert, and never more
 * than n_expert times one expert's worst case.
 */
std::uint32_t moe_tiles_max(std::uint32_t n_tok, std::uint32_t k,
                            std::uint32_t n_expert) {
    const std::uint32_t pairs = n_tok * k;
    return std::min((pairs + kMatmulToksId - 1) / kMatmulToksId + n_expert,
                    n_expert * ((n_tok + kMatmulToksId - 1) / kMatmulToksId));
}

/**
 * Records the routed-expert matmul for a prefill chunk: every
 * expert's weights (stacked in wb, expert_bytes apart) applied once
 * to the (token, slot) pairs moe_group listed for it in ids, one
 * workgroup row per entry of moe_group's tile list (n_tok tokens of
 * k slots each). Pair p reads X row p / x_div and writes output row p.
 * w must have a matmul_id_kernel.
 */
void rec_matmul_id(State& s, const Mat& w, VulkanContext::Buffer wb,
                   VulkanContext::Buffer x, VulkanContext::Buffer out,
                   VulkanContext::Buffer ids, std::uint32_t n_tok,
                   std::uint32_t k, std::uint32_t n_expert,
                   std::uint64_t expert_bytes, std::uint32_t x_stride,
                   std::uint32_t x_div, std::uint32_t out_stride) {
    // IQ kernels bind their grid table after the ids (binding 4).
    const Kernel kid = matmul_id_kernel(w);
    const VulkanContext::Buffer grid = s.grid_for(kid);
    const VulkanContext::Buffer bufs_all[] = {wb, x, out, ids, grid};
    const std::span<const VulkanContext::Buffer> bufs(
        bufs_all, grid.impl != nullptr ? 5u : 4u);
    const std::uint32_t push[] = {w.rows,
                                  w.cols,
                                  n_tok,
                                  0,
                                  0,
                                  0,
                                  x_stride,
                                  0,
                                  out_stride,
                                  fbits(1.0f),
                                  // per expert, in w_off units (F32
                                  // experts index floats, not bytes)
                                  w_off_units(w, expert_bytes),
                                  0,
                                  0,
                                  n_expert,
                                  x_div,
                                  n_tok,
                                  1,
                                  0,
                                  0,
                                  0,
                                  1,
                                  0,
                                  0,
                                  0};
    s.ctx.dispatch(staged(s, matmul_id_kernel(w)), bufs, push,
                   (w.rows + kMatmulRows - 1) / kMatmulRows,
                   moe_tiles_max(n_tok, k, n_expert));
}

/**
 * Records a matmul whose weight is the paged pool (kMatmulPagedF32:
 * row r = cache position r; kMatmulPagedTF32: column c = cache
 * position c), w_off floats into each position's cache row.
 * r.w_bstride_bytes moves w_off per weight slice.
 *
 * When the grid would be under kMinGroups workgroups (a decode
 * token: few output tiles), the K range is split over more of them,
 * each writing a partial plane of `plane` floats -- the output's
 * extent from r.out_off, which must then be 0 -- that sum_splits
 * adds into out.
 */
void rec_paged_matmul(State& s, Kernel k, const PagedPool& pp,
                      std::uint32_t rows, std::uint32_t cols,
                      std::uint32_t w_off, VulkanContext::Buffer x,
                      VulkanContext::Buffer out, const MatmulRows& r,
                      bool accumulate, std::uint32_t plane) {
    // Fewer workgroups than this leave the GPU partly idle; a split
    // keeps at least kSplitCols columns.
    constexpr std::uint32_t kMinGroups = 128;
    constexpr std::uint32_t kSplitCols = 32;
    const std::uint32_t tiles = (r.n_tok + kMatmulToks - 1) / kMatmulToks;
    const std::uint32_t groups =
        (rows + kMatmulRows - 1) / kMatmulRows * tiles * r.n_batch;
    const std::uint32_t k_splits =
        groups >= kMinGroups
            ? 1
            : std::clamp<std::uint32_t>((kMinGroups + groups - 1) / groups,
                                        1, std::max(cols / kSplitCols, 1u));
    const VulkanContext::Buffer dst =
        k_splits > 1
            ? s.chunk_buf(State::kCSplit, std::size_t{k_splits} * plane)
            : out;
    if (pp.f16) {
        k = k == Kernel::kMatmulPagedF32 ? Kernel::kMatmulPagedF16
                                         : Kernel::kMatmulPagedTF16;
    }
    const VulkanContext::Buffer bufs[] = {pp.pool, x, dst, pp.table};
    const std::uint32_t push[] = {
        rows,         cols,
        r.n_tok,      accumulate ? 1u : 0u,
        w_off,        r.x_off,
        r.x_stride,   k_splits > 1 ? 0 : r.out_off,
        r.out_stride, fbits(1.0f),
        static_cast<std::uint32_t>(r.w_bstride_bytes / 4),
        r.x_bstride,  r.out_bstride,
        tiles,        r.div,
        0,            r.w_bdiv,
        pp.block_tokens, pp.block_stride,
        pp.row_w,     k_splits,
        plane,        r.x_inner,
        r.out_inner};
    s.ctx.dispatch(staged(s, k), bufs, push,
                   (rows + kMatmulRows - 1) / kMatmulRows,
                   tiles * r.n_batch * k_splits);
    if (k_splits > 1) {
        // Partial planes start at 0; out_off moves the sum (an
        // attention query sub-block's rows).
        const VulkanContext::Buffer sbufs[] = {dst, out};
        const std::uint32_t spush[] = {plane, k_splits, r.out_off,
                                       accumulate ? 1u : 0u};
        s.ctx.dispatch(Kernel::kSumSplits, sbufs, spush, (plane + 255) / 256);
    }
}

/**
 * Attention score scratch cap, in floats (1 GiB): one buffer stays
 * within maxStorageBufferRange on every device and its indices far
 * below 2^32 (i#313).
 */
constexpr std::size_t kAttnScratchFloats = std::size_t{1} << 28;

/** The cap in use (vulkan_set_attn_scratch_floats; tests only). */
std::atomic<std::size_t> attn_scratch_floats{kAttnScratchFloats};

/**
 * Decode attention's partials cap, in blocks per round (i#116): past
 * it the blocks merge in rounds of this many (attn_combine_part), so
 * the partials scratch stays at cap * heads * (dv + 2) floats however
 * long the context (DeepSeek-V2-Lite at 128k: about 8 MB, not 134).
 * 256 grouped blocks are 8192 positions, so shorter contexts keep the
 * one-round path and its bits.
 */
constexpr std::uint32_t kAttnPartBlocks = 256;

/** The cap in use (vulkan_set_attn_part_blocks; tests only). */
std::atomic<std::uint32_t> attn_part_blocks{kAttnPartBlocks};

/**
 * vulkan_attn_block at the cap in use, also kept within a storage
 * binding of `limit_bytes` (the device's maxStorageBufferRange less
 * the buffer slack: 128 MiB on llvmpipe, under the 1 GiB cap; i#1818).
 */
std::uint32_t attn_block(std::uint32_t n, std::uint32_t heads,
                         std::uint32_t n_pos,
                         std::uint64_t limit_bytes) {
    const std::size_t per = std::size_t{heads} * n_pos;
    std::size_t cap = attn_scratch_floats.load();
    if (limit_bytes != UINT64_MAX) {
        const std::uint64_t room =
            limit_bytes > VulkanContext::kBufferSlack
                ? limit_bytes - VulkanContext::kBufferSlack
                : 0;
        cap = std::min<std::size_t>(cap, static_cast<std::size_t>(room / 4));
    }
    return static_cast<std::uint32_t>(std::clamp<std::size_t>(
        cap / std::max<std::size_t>(per, 1), 1, std::max(n, 1u)));
}

/**
 * Workgroups for a grid-stride kernel (its shader loops over
 * gl_NumWorkGroups, so fewer groups only take more steps each): groups,
 * at most `cap` and the device's x limit (i#1685).
 */
std::uint32_t stride_groups(const VulkanContext& ctx, std::uint64_t groups,
                            std::uint32_t cap) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        {groups, cap, ctx.max_groups()[0]}));
}

/** Records the causal softmax over `rows` score rows (attn_softmax). */
void rec_softmax(State& s, VulkanContext::Buffer scores, std::uint32_t rows,
                 std::uint32_t n_pos, std::uint32_t heads, std::uint32_t base,
                 float scale, std::uint32_t window = 0) {
    const VulkanContext::Buffer bufs[] = {scores};
    const std::uint32_t push[] = {n_pos, heads, base, fbits(scale), rows,
                                  window};
    // One workgroup a row, the rows folded over x and y (the shader
    // reads row = y * nx + x).
    const std::uint32_t gx = stride_groups(s.ctx, std::max(rows, 1u));
    s.ctx.dispatch(Kernel::kAttnSoftmax, bufs, push, gx,
                   (rows + gx - 1) / gx);
}

/**
 * Records causal GQA attention for n query tokens at positions
 * base .. base + n - 1 of one layer as matmuls over the paged pool:
 * S = K Q^T, masked softmax, O = V^T P, one batch per K/V head whose
 * `group` query heads are extra token rows (row t * group + i), so
 * each K/V tile is read once for all of them. Q and out rows are
 * q_dim floats per token (head h at h * hd). Queries run in
 * sub-blocks of attn_block(n, heads, base + n) tokens, each over the
 * positions it can see; scores holds one sub-block's rows. With a
 * sliding `window` W (0 = none) the query at position q sees only the
 * positions p with q - p < W: the decode kernels start at q + 1 - W,
 * the matmul path masks below it in attn_softmax (one rule for decode
 * and prefill).
 */
/** One attention segment set for rec_attn_decode (see attn_decode.comp). */
struct DecodeAttn {
    VulkanContext::Buffer q1, q2, out;
    std::uint32_t k_off, v_off, kv_stride, group, d1, d2, q1_stride,
        q2_stride, q2_off, dv, out_stride;
    float scale;
    /** First position attended: a sliding window's start (0 = all). */
    std::uint32_t first = 0;
};

/**
 * @returns Whether attn_decode_grp can run a: vec4 V loads (dv % 4,
 * 4-float aligned V rows) and dv within vk::kAttnGrpDvMax.
 */
bool grp_ok(const PagedPool& pp, const DecodeAttn& a) {
    return vk::attn_grp_dv_fits(a.dv) && a.v_off % 4 == 0 &&
           a.kv_stride % 4 == 0 && pp.row_w % 4 == 0 &&
           pp.block_stride % 4 == 0;
}

/**
 * Records flash-decoding attention for one query token over cache
 * positions a.first .. n_pos - 1, plus attn_combine when there is more
 * than one block: attn_decode per (64-position block, head), or with
 * `grouped` (grp_ok) attn_decode_grp per (32-position block, KV
 * head), reading each K/V row once for the KV head's query heads.
 * The test "vulkan decode attention rounds merge on one pool" copies
 * its grouped rounds dispatches; keep the two in step.
 */
void rec_attn_decode(State& s, const PagedPool& pp, std::uint32_t n_pos,
                     std::uint32_t heads, const DecodeAttn& a,
                     bool grouped) {
    if (a.first >= n_pos) {
        throw std::logic_error(
            "rec_attn_decode: window start past the last position");
    }
    // Positions per block: attn_decode_grp.comp / attn_decode.comp CH.
    const std::uint32_t block = grouped ? 32 : 64;
    const std::uint32_t blocks = (n_pos - a.first + block - 1) / block;
    // Past attn_part_blocks the blocks run in rounds of that many, each
    // merged into one partial (attn_combine_part), so the partials
    // scratch stays bounded (i#116); up to it, one round as before.
    const std::uint32_t cap = attn_part_blocks.load();
    const std::uint32_t rounds = blocks > cap ? (blocks + cap - 1) / cap : 1;
    const std::uint32_t per = rounds > 1 ? cap : blocks;
    VulkanContext::Buffer part = a.out;
    if (blocks > 1) {
        s.grow(s.attn_part, s.attn_part_n,
               std::size_t{per} * heads * (a.dv + 2));
        part = s.attn_part;
    }
    if (rounds > 1) {
        s.grow(s.attn_round, s.attn_round_n,
               std::size_t{rounds} * heads * (a.dv + 2));
    }
    const VulkanContext::Buffer bufs[] = {pp.pool, pp.table, a.q1,
                                          a.q2,    a.out,    part};
    Kernel k = pp.f16 ? Kernel::kAttnDecodeF16 : Kernel::kAttnDecode;
    std::uint32_t groups_y = heads;
    if (grouped) {
        // Workgroup y: KV head x chunks of hg heads (attn_decode_grp
        // HG): 8 for a group that fits, so no duplicate-head lanes.
        const bool hg8 = a.group <= 8;
        const std::uint32_t hg = hg8 ? 8 : 16;
        const std::uint32_t chunks = (a.group + hg - 1) / hg;
        k = hg8 ? (pp.f16 ? Kernel::kAttnDecodeGrp8F16
                          : Kernel::kAttnDecodeGrp8)
                : (pp.f16 ? Kernel::kAttnDecodeGrpF16
                          : Kernel::kAttnDecodeGrp);
        groups_y = heads / a.group * chunks;
    }
    for (std::uint32_t r = 0; r < rounds; ++r) {
        const std::uint32_t c_base = r * per;
        const std::uint32_t nb = std::min(per, blocks - c_base);
        const std::uint32_t push[] = {n_pos,       pp.block_tokens,
                                      pp.block_stride, pp.row_w,
                                      a.k_off,     a.v_off,
                                      a.kv_stride, a.group,
                                      a.d1,        a.d2,
                                      a.q1_stride, a.q2_stride,
                                      a.q2_off,    a.dv,
                                      fbits(a.scale), a.out_stride,
                                      c_base,      blocks,
                                      a.first};
        s.ctx.dispatch(k, bufs, push, nb, groups_y);
        if (rounds > 1) {
            const VulkanContext::Buffer cbufs[] = {part, s.attn_round};
            const std::uint32_t cpush[] = {nb, heads, a.dv, a.out_stride,
                                           r,  rounds};
            s.ctx.dispatch(Kernel::kAttnCombinePart, cbufs, cpush,
                           (a.dv + 63) / 64, heads);
        }
    }
    if (blocks > 1) {
        const VulkanContext::Buffer cbufs[] = {
            rounds > 1 ? s.attn_round : part, a.out};
        const std::uint32_t cpush[] = {rounds > 1 ? rounds : blocks, heads,
                                       a.dv, a.out_stride};
        s.ctx.dispatch(Kernel::kAttnCombine, cbufs, cpush,
                       (a.dv + 63) / 64, heads);
    }
}

void rec_attn_gqa(State& s, const PagedPool& pp, VulkanContext::Buffer q,
                  VulkanContext::Buffer scores, VulkanContext::Buffer out,
                  std::uint32_t n, std::uint32_t base, std::uint32_t heads,
                  std::uint32_t group, std::uint32_t hd, std::uint32_t q_dim,
                  std::uint32_t layer_off, std::uint32_t v_offset,
                  std::uint32_t window) {
    const std::uint32_t n_pos = base + n;
    // The lone decode query sits at base: its window's first position.
    const std::uint32_t first =
        window > 0 && base + 1 > window ? base + 1 - window : 0;
    DecodeAttn da{q,  q,     out, layer_off, layer_off + v_offset,
                  hd, group, hd,  0,         hd,
                  0,  0,     hd,  hd,
                  1.0f / std::sqrt(static_cast<float>(hd))};
    da.first = first;
    const bool grouped = group > 1 && grp_ok(pp, da);
    if (n == 1 && (grouped || vk::attn_decode_fits(hd))) {
        rec_attn_decode(s, pp, n_pos, heads, da, grouped);
        return;
    }
    const std::uint32_t n_kv = heads / group;
    const std::uint32_t mb =
        attn_block(n, heads, n_pos, s.ctx.max_storage_range());
    for (std::uint32_t t0 = 0; t0 < n; t0 += mb) {
        // Queries t0 .. t0 + m - 1 see positions [0, np).
        const std::uint32_t m = std::min(mb, n - t0);
        const std::uint32_t np = base + t0 + m;
        MatmulRows sr{m * group, t0 * q_dim, q_dim, 0, heads * np};
        sr.n_batch = n_kv;
        sr.x_bstride = group * hd;
        sr.out_bstride = group * np;
        sr.w_bstride_bytes = std::uint64_t{hd} * 4;
        sr.div = group;
        sr.x_inner = hd;
        sr.out_inner = np;
        rec_paged_matmul(s, Kernel::kMatmulPagedF32, pp, np, hd, layer_off,
                         q, scores, sr, false, m * heads * np);
        rec_softmax(s, scores, m * heads, np, heads, base + t0,
                    1.0f / std::sqrt(static_cast<float>(hd)), window);
        MatmulRows orow{m * group, 0, heads * np, t0 * q_dim, q_dim};
        orow.n_batch = n_kv;
        orow.x_bstride = group * np;
        orow.out_bstride = group * hd;
        orow.w_bstride_bytes = std::uint64_t{hd} * 4;
        orow.div = group;
        orow.x_inner = np;
        orow.out_inner = hd;
        rec_paged_matmul(s, Kernel::kMatmulPagedTF32, pp, hd, np,
                         layer_off + v_offset, scores, out, orow, false,
                         m * q_dim);
    }
}

/**
 * Records causal MLA attention for n query tokens at positions
 * base .. base + n - 1 of one layer. Every head reads the same
 * latent rows, so the n * heads (token, head) pairs are the query
 * rows of one matmul (each latent tile read once for all of them):
 * S = C q_abs^T + K_pe q_pe^T, masked softmax, latent = C^T P.
 * q is [token][head][nope + rope], q_abs and lat [token][head][rank].
 */
void rec_attn_mla(State& s, const PagedPool& pp, VulkanContext::Buffer q,
                  VulkanContext::Buffer q_abs, VulkanContext::Buffer scores,
                  VulkanContext::Buffer lat, std::uint32_t n,
                  std::uint32_t base, std::uint32_t heads, std::uint32_t rank,
                  std::uint32_t nope, std::uint32_t rope_d,
                  std::uint32_t layer_off, float kq_scale) {
    const std::uint32_t n_pos = base + n;
    // Decode: flash-decoding, q_abs . latent + q_pe . k_pe on the
    // one shared latent row (group = heads), with attn_decode_grp
    // reading each row once for 16 heads (M4 Max,
    // deepseek-coder-v2-lite decode at 3k: 64 -> 82 tok/s over the
    // matmul form below). Else attn_decode per head up to ~1k
    // positions (it reads the latent once per head).
    const DecodeAttn da{q_abs, q,    lat,          layer_off, layer_off,
                        0,     heads, rank,        rope_d,    rank,
                        nope + rope_d, nope,       rank,      rank,
                        kq_scale};
    if (n == 1 && grp_ok(pp, da)) {
        rec_attn_decode(s, pp, n_pos, heads, da, true);
        return;
    }
    if (n == 1 && n_pos <= 1024 && vk::attn_decode_fits(rank + rope_d)) {
        rec_attn_decode(s, pp, n_pos, heads, da, false);
        return;
    }
    // Query sub-blocks as rec_attn_gqa: tokens t0 .. t0 + m - 1 are
    // rows t0 * heads .. of q_abs / q / lat and see positions [0, np).
    const std::uint32_t qw = nope + rope_d;
    const std::uint32_t mb =
        attn_block(n, heads, n_pos, s.ctx.max_storage_range());
    for (std::uint32_t t0 = 0; t0 < n; t0 += mb) {
        const std::uint32_t m = std::min(mb, n - t0);
        const std::uint32_t np = base + t0 + m;
        const std::uint32_t rows = m * heads;
        const std::uint32_t r0 = t0 * heads;
        rec_paged_matmul(s, Kernel::kMatmulPagedF32, pp, np, rank,
                         layer_off, q_abs, scores,
                         MatmulRows{rows, r0 * rank, rank, 0, np}, false,
                         rows * np);
        rec_paged_matmul(s, Kernel::kMatmulPagedF32, pp, np, rope_d,
                         layer_off + rank, q, scores,
                         MatmulRows{rows, r0 * qw + nope, qw, 0, np}, true,
                         rows * np);
        rec_softmax(s, scores, rows, np, heads, base + t0, kq_scale);
        rec_paged_matmul(s, Kernel::kMatmulPagedTF32, pp, rank, np,
                         layer_off, scores, lat,
                         MatmulRows{rows, 0, np, r0 * rank, rank}, false,
                         rows * rank);
    }
}

}  // namespace vkf

void vulkan_set_prefill_f16(bool on) {
    // Tools call this unconditionally: on a box without a usable
    // device it must not build the context (that throws).
    if (!vulkan_backend_usable()) {
        if (on) {
            std::fprintf(stderr,
                         "locus: --prefill-f16 ignored: no usable "
                         "Vulkan device\n");
        }
        return;
    }
    // Off is a new State's value: with no State yet there is nothing to
    // set, and building one here (every pipeline compiled) would charge
    // each CPU run on a GPU host for it (i#1303).
    if (!on && !state_alive()) {
        return;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    if (on && !s.ctx.has_f16()) {
        std::fprintf(stderr,
                     "locus: --prefill-f16 ignored: the Vulkan device "
                     "has no shaderFloat16 (prefill stays f32)\n");
        on = false;
    }
    s.prefill_f16 = on;
}

bool vulkan_prefill_f16() {
    if (!vulkan_backend_usable() || !state_alive()) {
        return false;  // as a new State
    }
    std::lock_guard lk(state_mu());
    return state().prefill_f16;
}

std::uint32_t vulkan_attn_block(std::uint32_t n, std::uint32_t heads,
                                std::uint32_t n_pos,
                                std::uint64_t limit_bytes) {
    return attn_block(n, heads, n_pos, limit_bytes);
}

void vulkan_set_attn_scratch_floats(std::size_t floats) {
    attn_scratch_floats.store(floats != 0 ? floats : kAttnScratchFloats);
}

void vulkan_set_attn_part_blocks(std::uint32_t blocks) {
    attn_part_blocks.store(blocks != 0 ? blocks : kAttnPartBlocks);
}

bool vulkan_backend_usable() {
    // Probes the device the State will open (vulkan_set_device, i#572),
    // once per device: a working device 1 must not be refused because
    // device 0 fails, nor a failing chosen device pass on device 0.
    // The calling thread's device (i#573): each probed once.
    static std::mutex mu;
    static int result[kMaxDevices] = {};  // 0 unknown, 1 ok, 2 not
    const int want = current_device();
    if (want >= kMaxDevices) {
        return false;
    }
    // probe() opens the device without building a pipeline (i#1303):
    // a CPU run on a host with a GPU must not pay the driver's compile
    // of every shader at start; the State builds them on first use.
    std::lock_guard lk(mu);
    if (result[want] == 0) {
        result[want] = VulkanContext::probe(want) ? 1 : 2;
    }
    return result[want] == 1;
}

bool vulkan_kernels_build() {
    if (!vulkan_backend_usable()) {
        return false;
    }
    // Once per device; not under the probe's lock, since state() takes
    // the device locks and a caller may already hold state_mu().
    static std::atomic<int> result[kMaxDevices];  // 0 unknown, 1, 2
    const int d = current_device();  // < kMaxDevices: usable checked
    int r = result[d].load();
    if (r == 0) {
        try {
            std::lock_guard lk(state_mu());
            (void)state();
            r = 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "locus: Vulkan device %d opens, but its kernels "
                         "failed to build: %s\n",
                         d, e.what());
            r = 2;
        }
        result[d].store(r);
    }
    return r == 1;
}

float* vulkan_alloc_kv(std::size_t n_floats) {
    std::lock_guard lk(state_mu());
    State& s = state();
    // The forwards bind the pool whole and index it with 32-bit
    // offsets. A pool past maxStorageBufferRange (a uint32_t, so also
    // past any 2^32 offset) gets nullptr: make_cache then keeps the KV
    // in host memory and the forwards decline to the per-op path
    // (i#1673). Binding the pool per layer (offset + range) would make
    // the limit per binding, so a larger pool could stay on the GPU.
    // Compared as bound: a VK_WHOLE_SIZE binding also covers the
    // buffer's slack (VulkanContext::bound_bytes, i#1814).
    const std::uint64_t bytes = std::uint64_t{n_floats} * 4;
    const std::uint64_t limit = s.ctx.max_storage_range();
    if (VulkanContext::bound_bytes(bytes) > limit) {
        std::fprintf(stderr,
                     "locus: vulkan: the KV pool needs %llu MiB, over "
                     "this device's %llu MiB storage-buffer limit "
                     "(maxStorageBufferRange); the KV cache stays in host "
                     "memory and attention runs on the CPU. A smaller "
                     "--ctx (the pool's tokens), or --kv-type q8 / q4, "
                     "makes it fit on the GPU.\n",
                     // Rounded up, so a pool just past the limit does
                     // not read as equal to it.
                     static_cast<unsigned long long>(
                         (bytes + (std::uint64_t{1} << 20) - 1) >> 20),
                     static_cast<unsigned long long>(limit >> 20));
        return nullptr;
    }
    auto buf = s.ctx.create_buffer(n_floats * 4, MemKind::kKv);
    void* map = s.ctx.mapped(buf);
    std::memset(map, 0, n_floats * 4);
    State::KvPool kp{buf, {}, n_floats * 4};
    // A split_memory device (a discrete GPU): a device-local mirror the
    // kernels bind, so decode attention does not read the KV over PCIe
    // (i#1687). Its bytes come off a bounded weight budget. Only when
    // the model's weights not yet on the device still fit whole beside
    // it, with 64 MiB left for scratch: a spill costs far more than the
    // mirror gains. Not under LOCUS_VK_KV_MIRROR=0.
    constexpr std::uint64_t kScratchRoom = std::uint64_t{64} << 20;
    const std::uint64_t weights_left =
        s.kv_weight_reserve > s.pool.used_
            ? s.kv_weight_reserve - s.pool.used_
            : 0;
    if (s.ctx.device_local_weights() &&
        sys::env_flag("LOCUS_VK_KV_MIRROR", true) &&
        s.ctx.memory_available() >= bytes + weights_left + kScratchRoom) {
        kp.mirror = s.ctx.create_device_buffer(kp.bytes, MemKind::kKv);
        if (kp.mirror.impl != nullptr) {
            s.ctx.begin_batch();
            s.ctx.fill_zero(kp.mirror, kp.bytes);
            s.ctx.end_batch();
            if (s.pool.budget_ == 0) {
                s.pool.init_budget();
            }
            if (s.pool.budget_ !=
                std::numeric_limits<std::size_t>::max()) {
                s.pool.budget_ -= std::min(s.pool.budget_, kp.bytes);
            }
        }
    }
    s.kv_pools.emplace(map, kp);
    {
        std::lock_guard ok(pool_owner_mu());
        pool_owner()[map] = s.device;
    }
    return static_cast<float*>(map);
}

std::size_t vulkan_kv_pool_count() {
    if (!state_alive()) {
        return 0;
    }
    std::lock_guard lk(state_mu());
    return state().kv_pools.size();
}

namespace {

/** The State owning `pool` with its device lock held, and the pool's
 *  entry there; throws on a pool no device knows or a caller already
 *  inside a backend call (a copy must not run in an open batch). */
struct KvLock {
    std::unique_lock<DeviceMutex> lk;
    State* s = nullptr;
    State::KvPool* kp = nullptr;
};

KvLock lock_kv(const void* pool) {
    int d = -1;
    {
        std::lock_guard ok(pool_owner_mu());
        const auto it = pool_owner().find(pool);
        if (it == pool_owner().end()) {
            return {};
        }
        d = it->second;
    }
    if (!g_state_alive[d].load()) {
        return {};
    }
    if (DeviceMutex::holds_other(d)) {
        throw std::logic_error(
            "vulkan KV copy: called while holding another device");
    }
    KvLock k{std::unique_lock<DeviceMutex>(device_mu(d)),
             states()[d].get(), nullptr};
    if (k.s == nullptr) {
        return {};
    }
    if (k.s->ctx.batch_open()) {
        throw std::logic_error("vulkan KV copy: called inside a batch");
    }
    const auto it = k.s->kv_pools.find(pool);
    if (it != k.s->kv_pools.end()) {
        k.kp = &it->second;
    }
    return k;
}

/** One batch of range copies between kp's host buffer and mirror. */
void kv_copy(State& s, State::KvPool& kp, const std::size_t* off,
             const std::size_t* len, std::size_t n, bool to_host) {
    std::size_t total = 0;
    s.ctx.begin_batch();
    for (std::size_t i = 0; i < n; ++i) {
        if (len[i] == 0) {
            continue;
        }
        if (off[i] + len[i] > kp.bytes) {
            s.ctx.abandon_batch();
            throw std::out_of_range("vulkan KV copy: range past the pool");
        }
        if (to_host) {
            s.ctx.copy_buffer(kp.mirror, off[i], kp.host, off[i], len[i]);
        } else {
            s.ctx.copy_buffer(kp.host, off[i], kp.mirror, off[i], len[i]);
        }
        total += len[i];
    }
    s.ctx.end_batch();
    (to_host ? s.kv_stats.pulls : s.kv_stats.pushes) += 1;
    s.kv_stats.bytes += total;
}

}  // namespace

void vulkan_kv_pull(const void* pool, const std::size_t* off,
                    const std::size_t* len, std::size_t n) {
    KvLock k = lock_kv(pool);
    if (k.kp != nullptr && k.kp->mirror.impl != nullptr && n > 0) {
        kv_copy(*k.s, *k.kp, off, len, n, true);
    }
}

void vulkan_kv_push(const void* pool, const std::size_t* off,
                    const std::size_t* len, std::size_t n) {
    KvLock k = lock_kv(pool);
    if (k.kp != nullptr && k.kp->mirror.impl != nullptr && n > 0) {
        kv_copy(*k.s, *k.kp, off, len, n, false);
    }
}

void vulkan_kv_to_host(const void* pool, const std::size_t* off,
                       const std::size_t* len, std::size_t n) {
    KvLock k = lock_kv(pool);
    if (k.kp == nullptr || k.kp->mirror.impl == nullptr) {
        return;
    }
    if (n > 0) {
        kv_copy(*k.s, *k.kp, off, len, n, true);
    }
    k.s->drop_kv_mirror(*k.kp);
    ++k.s->kv_stats.demotions;
}

void vulkan_kv_mirror_reserve(std::uint64_t weight_bytes) {
    std::lock_guard lk(state_mu());
    state().kv_weight_reserve = weight_bytes;
}

bool vulkan_kv_mirrored(const void* pool) {
    KvLock k = lock_kv(pool);
    return k.kp != nullptr && k.kp->mirror.impl != nullptr;
}

VulkanKvStats vulkan_kv_stats() {
    std::lock_guard lk(state_mu());
    return state().kv_stats;
}

void vulkan_fail_allocations_for_test(int n) {
    std::lock_guard lk(state_mu());
    state().ctx.fail_allocations_for_test(n);
}

void vulkan_moe_misfit_for_test(bool on) {
    std::lock_guard lk(state_mu());
    State& s = state();
    s.moe_misfit_for_test = on;
    s.moe_gpu_fits.clear();
}

void vulkan_free_kv(float* pool) {
    if (pool == nullptr) {
        return;
    }
    // The cache may be dropped on a thread bound to another device:
    // free the pool on the device that made it. When this thread holds
    // another device's lock (inside a backend call there), taking the
    // owner's could cross with a thread doing the same the other way
    // round (i#620): queue the pool for its owner to free instead.
    int d = -1;
    {
        std::lock_guard ok(pool_owner_mu());
        const auto it = pool_owner().find(pool);
        if (it == pool_owner().end()) {
            return;
        }
        d = it->second;
        pool_owner().erase(it);
    }
    if (!g_state_alive[d].load()) {
        return;
    }
    if (DeviceMutex::holds_other(d)) {
        std::lock_guard fk(kv_free_mu());
        kv_frees()[d].push_back(pool);
        return;
    }
    std::lock_guard lk(device_mu(d));
    State& s = *states()[d];
    if (s.ctx.batch_open()) {
        // This thread's own open batch (a cache dropped mid-call):
        // after it.
        std::lock_guard fk(kv_free_mu());
        kv_frees()[d].push_back(pool);
        return;
    }
    drain_kv_frees(s);
    const auto it = s.kv_pools.find(pool);
    if (it != s.kv_pools.end()) {
        s.drop_kv_mirror(it->second);
        s.ctx.destroy_buffer(it->second.host);
        s.kv_pools.erase(it);
    }
}

void vulkan_bind_thread(int index) {
    const std::size_t n = VulkanContext::devices().size();
    if (index < 0 || static_cast<std::size_t>(index) >= n ||
        index >= kMaxDevices) {
        throw std::out_of_range(
            "vulkan: no device " + std::to_string(index) + " (" +
            std::to_string(n) + " with a compute queue)");
    }
    t_vk_device = index;
}

int vulkan_thread_device() { return current_device(); }

namespace vkf {
// -1: not read from the env yet; 0 off; 1 on, set (env or
// vulkan_set_batch_invariant); 2 on by the device default.
std::atomic<int> g_batch_invariant{-1};

int batch_invariant_state() {
    int v = g_batch_invariant.load();
    if (v < 0) {
        const auto e = sys::env_str("LOCUS_VK_BATCH_INVARIANT");
        if (e && !e->empty()) {
            v = sys::env_flag("LOCUS_VK_BATCH_INVARIANT", true) ? 1 : 0;
        } else {
            // On by default where a lone sequence was measured to cost
            // little in this mode: Apple GPUs (M2 Pro level, M4 Max
            // -5%), V3D (2.3% for a lone Q8_0 sequence with the NT 1
            // build, i#791) and NVIDIA (a lone Q8_0 decode 6% faster on
            // a GTX 750 Ti, i#977); off elsewhere.
            const std::string name = vulkan_device_name();
            v = name.find("Apple") != std::string::npos ||
                        name.find("V3D") != std::string::npos ||
                        vulkan_device_vendor() == VulkanContext::kVendorNvidia
                    ? 2
                    : 0;
        }
        int expected = -1;
        g_batch_invariant.compare_exchange_strong(expected, v);
        v = g_batch_invariant.load();
    }
    return v;
}
}  // namespace vkf

void vulkan_set_batch_invariant(bool on) {
    g_batch_invariant.store(on ? 1 : 0);
}

void vulkan_reset_batch_invariant() { g_batch_invariant.store(-1); }

bool vulkan_batch_invariant() { return batch_invariant_state() >= 1; }

void vulkan_reset_state() {
    std::lock_guard lk(state_mu());
    state().free_buffers(false);
}

void vulkan_set_max_groups_for_test(std::uint32_t x, std::uint32_t y,
                                    std::uint32_t z) {
    std::lock_guard lk(state_mu());
    state().ctx.set_max_groups_for_test({x, y, z});
}

void vulkan_set_max_storage_range_for_test(std::uint64_t bytes) {
    std::lock_guard lk(state_mu());
    State& s = state();
    s.ctx.set_max_storage_range_for_test(bytes);
    g_bind_limit[s.device].store(s.ctx.max_storage_range());  // the weights
}

VulkanBufferLimits vulkan_buffer_limits() {
    std::lock_guard lk(state_mu());
    const State& s = state();
    return {s.ctx.max_storage_range(), s.ctx.max_alloc_bytes()};
}

void vulkan_rebuild_state_for_test(std::uint32_t row_groups_z) {
    std::lock_guard lk(state_mu());
    VulkanContext::set_row_groups_z_for_test(row_groups_z);
    const int d = current_device();
    if (d < kMaxDevices && states()[d]) {
        if (states()[d]->ctx.batch_open()) {
            throw std::logic_error(
                "vulkan_rebuild_state_for_test: batch open");
        }
        states()[d].reset();
    }
}

void vulkan_release_weights(const void* p, std::size_t n) {
    if (!vulkan_backend_usable()) {
        return;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    if (s.ctx.batch_open()) {
        throw std::logic_error("vulkan_release_weights: batch open");
    }
    s.pool.release_range(p, n);
}

namespace {

/**
 * w . x into out on the GPU (w has a matvec kernel): the dispatch is
 * recorded `reps` times in one batch, each over the same buffers, so
 * out holds one product (i#1023: matvec_vulkan and
 * vulkan_matvec_repeat's one path).
 * @returns The batch's submit-to-done time in milliseconds.
 */
double run_matvec(const Mat& w, std::span<const float> x,
                  std::span<float> out, std::uint32_t reps) {
    std::lock_guard lk(state_mu());
    State& s = state();
    auto wb = s.upload_w(w);
    s.grow(s.x, s.x_n, x.size());
    s.grow(s.xb, s.xb_n, out.size());
    s.ctx.write_buffer(s.x, std::as_bytes(x));
    s.grid_for(matvec_kernel(w));  // made before the batch, as before
    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    for (std::uint32_t i = 0; i < reps; ++i) {
        // One dispatch, or one per row slice past the limit (i#1845).
        rec_matvec(s, w, s.x, s.xb, 0, false, 0, 0, 1.0f, &wb);
    }
    const auto t0 = std::chrono::steady_clock::now();
    s.end_batch();
    const auto t1 = std::chrono::steady_clock::now();
    s.ctx.read_buffer(s.xb, std::as_writable_bytes(out));
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

void matvec_vulkan(const Mat& w, std::span<const float> x,
                   std::span<float> out) {
    if (matvec_kernel(w) == Kernel::kCount_) {
        static Fallback& f =
            fallback("vulkan", "cpu", "no matvec shader for the weight type");
        f.add();
        matvec(w, x, out);  // no shader for this weight type
        return;
    }
    if (!gpu_weight_fits(w) && !gpu_weight_slices(w)) {
        // Past the binding limit, and too large to allocate or a row
        // too wide to bind in slices (i#1845).
        static Fallback& f = fallback("vulkan", "cpu",
                                      "weight past the storage-buffer limit");
        f.add();
        matvec(w, x, out);
        return;
    }
    run_matvec(w, x, out, 1);
}

double vulkan_matvec_repeat(const Mat& w, std::span<const float> x,
                            std::span<float> out, std::uint32_t reps) {
    if (matvec_kernel(w) == Kernel::kCount_) {
        throw std::invalid_argument(
            "vulkan_matvec_repeat: no matvec shader for the weight type");
    }
    if (reps == 0 || x.size() != w.cols || out.size() != w.rows) {
        throw std::invalid_argument("vulkan_matvec_repeat: arguments");
    }
    return run_matvec(w, x, out, reps) / reps;
}

void matvec_batch_vulkan(const Mat& w, std::span<const float> x,
                         std::span<float> out, std::uint32_t n) {
    if (n == 0) {
        return;
    }
    if ((matmul_kernel(w) == Kernel::kCount_ &&
         matvec_kernel(w) == Kernel::kCount_) ||
        (!gpu_weight_fits(w) && !gpu_weight_slices(w))) {
        // No shader for this type, or a weight past the binding limit
        // that row slices cannot keep on the GPU (i#1845).
        matvec_batch_scalar(w, x, out, n);
        return;
    }
    const std::size_t rows = w.rows;
    std::vector<float> tok(rows * n);
    vulkan_linear_tokens(w, x, n, tok);
    // The GPU writes token-major; the matvec_batch contract is
    // row-major (out[r * n + t]).
    for (std::size_t t = 0; t < n; ++t) {
        for (std::size_t r = 0; r < rows; ++r) {
            out[r * n + t] = tok[t * rows + r];
        }
    }
}

void vulkan_linear_tokens(const Mat& w, std::span<const float> x,
                          std::uint32_t n, std::span<float> out) {
    if (n == 0) {
        return;
    }
    const std::size_t rows = w.rows, cols = w.cols;
    if (x.size() < cols * n || out.size() < rows * n) {
        throw std::invalid_argument("vulkan_linear_tokens: short spans");
    }
    if ((matmul_kernel(w) == Kernel::kCount_ &&
         matvec_kernel(w) == Kernel::kCount_) ||
        (!gpu_weight_fits(w) && !gpu_weight_slices(w))) {
        // No shader for this type, or a weight past the binding limit
        // that row slices cannot keep on the GPU (i#1845).
        for (std::size_t t = 0; t < n; ++t) {
            matvec(w, x.subspan(t * cols, cols), out.subspan(t * rows, rows));
        }
        return;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    auto wb = s.upload_w(w);
    s.grow(s.x, s.x_n, cols * n);
    s.grow(s.xb, s.xb_n, rows * n);
    s.ctx.write_buffer(s.x, std::as_bytes(x.first(cols * n)));
    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    rec_matmul(s, w, wb, s.x, s.xb, MatmulRows{n, 0, w.cols, 0, w.rows},
               false);
    s.end_batch();
    s.ctx.read_buffer(s.xb, std::as_writable_bytes(out.first(rows * n)));
}

const Ops& vulkan_image_ops() {
    // Not the vulkan backend entry's Ops: that one leaves matvec_batch
    // null so the language-model paths keep their own batching. No
    // matvec_q8k: the image models do not use it, and the CPU kernel
    // would run on one thread under self_parallel.
    static const Ops ops{.matvec = &matvec_vulkan,
                         .dequant_row = &dequant_row,
                         .matvec_batch = &matvec_batch_vulkan,
                         .self_parallel = true,
                         .alloc_kv = nullptr,
                         .free_kv = nullptr,
                         .prefetch = nullptr,
                         .evict = nullptr,
                         .pool_budget = nullptr,
                         .pool_expect = nullptr,
                         .mt_safe = false,
                         .seq = SeqKind::kVulkan};
    return ops;
}

void vulkan_attention(std::span<const float> q, std::uint32_t nq,
                      std::span<const float> kh, std::span<const float> vt,
                      std::uint32_t nk, std::uint32_t heads, std::uint32_t hd,
                      std::span<float> out) {
    const std::uint32_t w = heads * hd;
    const std::size_t qn = std::size_t{nq} * w,
                      kn = std::size_t{heads} * nk * hd,
                      row = std::size_t{heads} * nk;
    // Every buffer must fit one storage binding (maxStorageBufferRange
    // is about 4 GB): at most 2^30 floats each. The scores run in query
    // sub-blocks within the attention scratch cap (1 GiB unless a test
    // lowers it), as attn_block does for the language models.
    constexpr std::size_t kMaxFloats = std::size_t{1} << 30;
    if (nq == 0 || nk == 0 || q.size() < qn || kh.size() < kn ||
        vt.size() < kn || out.size() < qn || qn > kMaxFloats ||
        kn > kMaxFloats || row > kMaxFloats) {
        throw std::invalid_argument("vulkan_attention: bad sizes");
    }
    const std::uint32_t mb = static_cast<std::uint32_t>(std::clamp<std::size_t>(
        attn_scratch_floats.load() / row, 1, nq));
    std::lock_guard lk(state_mu());
    State& s = state();
    s.grow(s.img_q, s.img_q_n, qn);
    s.grow(s.img_k, s.img_k_n, kn);
    s.grow(s.img_v, s.img_v_n, kn);
    s.grow(s.img_s, s.img_s_n, row * mb);
    s.grow(s.img_o, s.img_o_n, qn);
    s.ctx.write_buffer(s.img_q, std::as_bytes(q.first(qn)));
    s.ctx.write_buffer(s.img_k, std::as_bytes(kh.first(kn)));
    s.ctx.write_buffer(s.img_v, std::as_bytes(vt.first(kn)));
    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (std::uint32_t t0 = 0; t0 < nq; t0 += mb) {
        // Queries t0 .. t0 + m - 1; their scores fill img_s as
        // [heads][m][nk].
        const std::uint32_t m = std::min(mb, nq - t0);
        // S_h[t][j] = K_h[j] . Q[t][h]: K_h ([nk][hd], head h's slice
        // of img_k) as the weight, Q's head-h columns as the token rows.
        for (std::uint32_t h = 0; h < heads; ++h) {
            const Mat km{gguf::TensorType::kF32, nullptr, nk, hd};
            rec_matmul(s, km, s.img_k, s.img_q, s.img_s,
                       MatmulRows{m, t0 * w + h * hd, w, h * m * nk, nk},
                       false, std::uint64_t{h} * nk * hd * 4);
        }
        // Softmax of every row over all nk keys (no mask): the causal
        // shader with heads = rows and base = nk - 1 makes each row's
        // valid span exactly nk.
        rec_softmax(s, s.img_s, heads * m, nk, heads * m, nk - 1, scale);
        // O[t][h] = V_h^T P_h[t]: V_h^T ([hd][nk]) as the weight.
        for (std::uint32_t h = 0; h < heads; ++h) {
            const Mat vm{gguf::TensorType::kF32, nullptr, hd, nk};
            rec_matmul(s, vm, s.img_v, s.img_s, s.img_o,
                       MatmulRows{m, h * m * nk, nk, t0 * w + h * hd, w},
                       false, std::uint64_t{h} * hd * nk * 4);
        }
    }
    s.end_batch();
    s.ctx.read_buffer(s.img_o, std::as_writable_bytes(out.first(qn)));
}

void conv2d_vulkan(std::span<const float> in, std::uint32_t in_ch,
                   std::uint32_t in_h, std::uint32_t in_w,
                   std::span<const float> weight, std::uint32_t out_ch,
                   std::uint32_t kh, std::uint32_t kw,
                   std::span<const float> bias, std::uint32_t stride,
                   std::uint32_t pad, std::uint32_t groups,
                   std::span<float> out) {
    conv2d_check_args(in, in_ch, in_h, in_w, weight, out_ch, kh, kw, bias,
                      stride, pad, groups, out);
    const std::uint32_t oh = conv1d_out_len(in_h, kh, stride, 1, pad);
    const std::uint32_t ow = conv1d_out_len(in_w, kw, stride, 1, pad);
    std::lock_guard lk(state_mu());
    State& s = state();
    // Weights and bias come from the model file (stable pointers): the
    // pool keeps them. Input and output are scratch.
    const auto wb = s.upload(weight.data(), weight.size_bytes());
    const auto bb = bias.empty() ? wb : s.upload(bias.data(), bias.size_bytes());
    s.grow(s.conv_in, s.conv_in_n, in.size());
    s.grow(s.conv_out, s.conv_out_n, out.size());
    s.ctx.write_buffer(s.conv_in, std::as_bytes(in));
    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    const VulkanContext::Buffer bufs[] = {s.conv_in, wb, bb, s.conv_out};
    std::uint32_t push[] = {in_ch, in_h, in_w,   out_ch, oh,     ow,
                            kh,    kw,   stride, pad,    groups,
                            bias.empty() ? 0u : 1u, 0u};
    // x tiles the output plane in 64 pixels (both kernels). A plane of
    // more tiles than the device's x limit (65535 on V3D and llvmpipe: a
    // 2048 x 2048 plane is 65536) goes as several dispatches, each with
    // its first tile in push[12] (tile0; i#1685). The pieces write
    // disjoint tiles; the context's barrier between dispatches is not
    // needed for them, but costs little.
    const std::uint64_t tiles = (std::uint64_t{oh} * ow + 63) / 64;
    const std::uint64_t max_x = s.ctx.max_groups()[0];
    for (std::uint64_t t0 = 0; t0 < tiles; t0 += max_x) {
        push[12] = static_cast<std::uint32_t>(t0);
        const auto nx = static_cast<std::uint32_t>(std::min(max_x, tiles - t0));
        if (groups == 1) {
            // Implicit GEMM: y tiles the output channels in 128.
            s.ctx.dispatch(Kernel::kConv2dGemm, bufs, push, nx,
                           (out_ch + 127) / 128);
        } else {
            // y is the output channel: at most out_ch groups, which the
            // y check in dispatch() refuses past the device's limit.
            s.ctx.dispatch(Kernel::kConv2d, bufs, push, nx, out_ch);
        }
    }
    s.end_batch();
    s.ctx.read_buffer(s.conv_out, std::as_writable_bytes(out));
}

bool vulkan_imports_host_memory() {
    if (!vulkan_kernels_build()) {
        return false;
    }
    std::lock_guard lk(state_mu());
    return state().ctx.host_import();
}

std::string vulkan_device_name() {
    if (!vulkan_kernels_build()) {
        return "";
    }
    std::lock_guard lk(state_mu());
    return state().ctx.device_name();
}

std::uint32_t vulkan_device_vendor() {
    if (!vulkan_backend_usable()) {
        return 0;
    }
    std::lock_guard lk(state_mu());
    return state().ctx.vendor_id();
}

std::vector<VulkanDeviceInfo> vulkan_devices() {
    std::vector<VulkanDeviceInfo> out;
    for (const auto& d : VulkanContext::devices()) {
        out.push_back({d.name, d.type});
    }
    return out;
}

void vulkan_set_device(int index) {
    const std::size_t n = VulkanContext::devices().size();
    if (n == 0) {
        throw std::runtime_error(
            "vulkan: no Vulkan device (or a build without Vulkan)");
    }
    if (index < 0 || static_cast<std::size_t>(index) >= n ||
        index >= kMaxDevices) {
        throw std::out_of_range(
            "vulkan: no device " + std::to_string(index) + " (" +
            std::to_string(n) + " with a compute queue)");
    }
    // The process device's own lock and State, whatever the calling
    // thread is bound to: its State opens its device once, so a later
    // change would leave its weights, KV pools and kernels behind.
    const int was = g_vk_device.load();
    const int cur = was < 0 ? 0 : was;
    std::lock_guard lk(device_mu(cur));
    if (g_state_alive[cur].load() && was != index &&
        !(was < 0 && index == 0)) {
        throw std::runtime_error(
            "vulkan_set_device: the backend already runs on another "
            "device; set it before the first Vulkan use");
    }
    g_vk_device.store(index);
}

const char* vulkan_api_name() {
    static const char* const name = [] {
        if (!vulkan_backend_usable()) return "vulkan";
        std::lock_guard lk(state_mu());
        return state().ctx.moltenvk() ? "moltenvk" : "vulkan";
    }();
    return name;
}

bool VulkanSeq::available() { return vulkan_backend_usable(); }

struct VulkanSeq::Impl {
    std::unique_lock<DeviceMutex> lk;
    State& s;
    /** Floats of seq_consts used by the open batch. */
    std::size_t consts_used = 0;
    explicit Impl(DeviceMutex& mu) : lk(mu), s(state()) {}

    VulkanContext::Buffer slot(Slot i) const {
        if (i >= kSlots || s.seq_n[i] == 0) {
            throw std::invalid_argument("VulkanSeq: slot not reserved");
        }
        return s.seq[i];
    }

    /** Copies v into this batch's constants; @returns its buffer and
     *  float offset. A full buffer is retired (the ops already recorded
     *  still read it) for a bigger one. */
    std::pair<VulkanContext::Buffer, std::uint32_t> put(
        std::span<const float> v) {
        if (consts_used + v.size() > s.seq_consts_n) {
            s.grow(s.seq_consts, s.seq_consts_n,
                   std::max(v.size(), 2 * s.seq_consts_n + (1u << 20)));
            consts_used = 0;
        }
        const auto at = static_cast<std::uint32_t>(consts_used);
        std::memcpy(static_cast<float*>(s.ctx.mapped(s.seq_consts)) + at,
                    v.data(), v.size_bytes());
        consts_used += (v.size() + 63) & ~std::size_t{63};
        return {s.seq_consts, at};
    }
};

VulkanSeq::VulkanSeq() {
    if (!vulkan_backend_usable()) {
        throw std::runtime_error("VulkanSeq: Vulkan is not usable");
    }
    im_ = std::make_unique<Impl>(state_mu());
    im_->s.ctx.begin_batch();
}

VulkanSeq::~VulkanSeq() {
    if (im_->s.ctx.batch_open()) {
        im_->s.abandon_batch();
    }
}

void VulkanSeq::reserve(Slot i, std::size_t n) {
    if (i >= kSlots || n == 0) {
        throw std::invalid_argument("VulkanSeq: bad slot or size");
    }
    im_->s.grow(im_->s.seq[i], im_->s.seq_n[i], n);
}

void VulkanSeq::write(Slot i, std::size_t off, std::span<const float> v) {
    const auto b = im_->slot(i);
    if (off + v.size() > im_->s.seq_n[i]) {
        throw std::invalid_argument("VulkanSeq: write past the slot");
    }
    flush();
    std::memcpy(static_cast<float*>(im_->s.ctx.mapped(b)) + off, v.data(),
                v.size_bytes());
}

void VulkanSeq::read(Slot i, std::size_t off, std::span<float> out) {
    const auto b = im_->slot(i);
    if (off + out.size() > im_->s.seq_n[i]) {
        throw std::invalid_argument("VulkanSeq: read past the slot");
    }
    flush();
    std::memcpy(out.data(), static_cast<const float*>(im_->s.ctx.mapped(b)) +
                                off,
                out.size_bytes());
}

void VulkanSeq::flush() {
    im_->s.end_batch();
    im_->consts_used = 0;
    im_->s.ctx.begin_batch();
}

void VulkanSeq::linear_add(const Mat& w, Rows x, Rows out, std::uint32_t n,
                           float scale) {
    State& s = im_->s;
    rec_matmul(s, w, s.upload_w(w), im_->slot(x.slot), im_->slot(out.slot),
               MatmulRows{n, x.off, x.stride, out.off, out.stride}, true, 0,
               scale);
}

void VulkanSeq::linear(const Mat& w, std::span<const float> b, Rows x,
                       Rows out, std::uint32_t n) {
    if (!b.empty() && b.size() != w.rows) {
        throw std::invalid_argument("VulkanSeq::linear: bias size");
    }
    State& s = im_->s;
    const auto ob = im_->slot(out.slot);
    rec_matmul(s, w, s.upload_w(w), im_->slot(x.slot), ob,
               MatmulRows{n, x.off, x.stride, out.off, out.stride}, false);
    if (!b.empty()) {
        const auto [cb, at] = im_->put(b);
        const VulkanContext::Buffer bufs[] = {cb, ob};
        const std::uint32_t push[] = {w.rows, n, out.off, out.stride, at};
        s.ctx.dispatch(
            Kernel::kBiasRows, bufs, push,
            stride_groups(s.ctx, (std::uint64_t{w.rows} * n + 255) / 256,
                          4096));
    }
}

namespace {

/** Grid (x, y) for one workgroup per row, folded over x and y (the
 *  shader reads row = y * nx + x); x at most the device's limit. */
std::pair<std::uint32_t, std::uint32_t> row_grid(const VulkanContext& ctx,
                                                 std::uint32_t rows) {
    const std::uint32_t gx = stride_groups(ctx, std::max(rows, 1u));
    return {gx, (rows + gx - 1) / gx};
}

}  // namespace

void VulkanSeq::ln_mod(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                       Slot mod, std::uint32_t shift_off,
                       std::uint32_t scale_off, float eps) {
    const VulkanContext::Buffer bufs[] = {im_->slot(x.slot), im_->slot(mod),
                                          im_->slot(out.slot)};
    const std::uint32_t push[] = {d,         n,          x.off,
                                  x.stride,  out.off,    out.stride,
                                  shift_off, scale_off,  fbits(eps)};
    const auto [gx, gy] = row_grid(im_->s.ctx, n);
    im_->s.ctx.dispatch(Kernel::kLnMod, bufs, push, gx, gy);
}

void VulkanSeq::rms_norm(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                         Slot m, std::uint32_t shift_off,
                         std::uint32_t scale_off, float eps) {
    const VulkanContext::Buffer bufs[] = {im_->slot(x.slot), im_->slot(m),
                                          im_->slot(out.slot)};
    const std::uint32_t push[] = {d,         n,          x.off,
                                  x.stride,  out.off,    out.stride,
                                  shift_off, scale_off,  fbits(eps)};
    const auto [gx, gy] = row_grid(im_->s.ctx, n);
    im_->s.ctx.dispatch(Kernel::kRmsMod, bufs, push, gx, gy);
}

void VulkanSeq::head_norm_rope(Rows x, std::uint32_t n, std::uint32_t heads,
                               std::uint32_t hd, std::span<const float> norm,
                               Slot cos_s, Slot sin_s,
                               std::uint32_t rope_row0, float eps,
                               bool rotate_half) {
    if (norm.size() != hd) {
        throw std::invalid_argument("VulkanSeq::head_norm_rope: norm size");
    }
    const auto [cb, at] = im_->put(norm);
    const VulkanContext::Buffer bufs[] = {im_->slot(x.slot), cb,
                                          im_->slot(cos_s), im_->slot(sin_s)};
    const std::uint32_t push[] = {n,  heads,     hd,       x.off,
                                  x.stride, at, rope_row0, fbits(eps)};
    const auto [gx, gy] = row_grid(im_->s.ctx, n * heads);
    im_->s.ctx.dispatch(
        rotate_half ? Kernel::kHeadNormRopeHalf : Kernel::kHeadNormRope, bufs,
        push, gx, gy);
}

namespace {

/** @returns Whether flash_attn.comp takes these operands: heads of at
 *  most kFlashAttnHdMax floats, everything on vec4 boundaries. */
bool flash_fits(VulkanSeq::Rows q, VulkanSeq::Rows k, VulkanSeq::Rows v,
                VulkanSeq::Rows out, std::uint32_t hd) {
    if (hd == 0 || hd % 4 != 0 || hd > VulkanContext::kFlashAttnHdMax) {
        return false;
    }
    for (const auto& r : {q, k, v, out}) {
        if (r.off % 4 != 0 || r.stride % 4 != 0) return false;
    }
    return true;
}

/** @returns false when LOCUS_VK_FLASH=0 keeps the score-matrix path
 *  (matmul, softmax, matmul), for comparison. */
bool flash_enabled() {
    return sys::env_flag("LOCUS_VK_FLASH", true);
}

}  // namespace

void VulkanSeq::attention(Rows q, Rows k, Rows v, Rows out, std::uint32_t n,
                          std::uint32_t heads, std::uint32_t hd, Slot kh,
                          Slot vt, Slot scores) {
    cross_attention(q, n, k, v, n, out, heads, hd, kh, vt, scores);
}

void VulkanSeq::cross_attention(Rows q, std::uint32_t n_q, Rows k, Rows v,
                                std::uint32_t n_kv, Rows out,
                                std::uint32_t heads, std::uint32_t hd,
                                Slot kh, Slot vt, Slot scores) {
    State& s = im_->s;
    const std::size_t plane = std::size_t{heads} * n_kv * hd;
    const std::size_t row = std::size_t{heads} * n_kv;
    constexpr std::size_t kMaxFloats = std::size_t{1} << 30;
    if (n_q == 0 || n_kv == 0 || plane > kMaxFloats || row > kMaxFloats) {
        throw std::invalid_argument("VulkanSeq::attention: bad sizes");
    }
    if (flash_fits(q, k, v, out, hd) && flash_enabled()) {
        // One pass, no score matrix (i#640): a workgroup per block of
        // queries of one head.
        const std::uint32_t br =
            s.ctx.small_variant(Kernel::kFlashAttn)
                ? VulkanContext::kFlashAttnRowsSmall
                : VulkanContext::kFlashAttnRows;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd)) *
                            1.44269504088896340736f;  // log2(e)
        const VulkanContext::Buffer bufs[] = {
            im_->slot(q.slot), im_->slot(k.slot), im_->slot(v.slot),
            im_->slot(out.slot)};
        const std::uint32_t push[] = {
            n_q,      n_kv,       hd,         q.off,  q.stride,
            k.off,    k.stride,   v.off,      v.stride, out.off,
            out.stride, fbits(scale)};
        s.ctx.dispatch(Kernel::kFlashAttn, bufs, push, (n_q + br - 1) / br,
                       heads);
        return;
    }
    const std::uint32_t mb = static_cast<std::uint32_t>(
        std::clamp<std::size_t>(attn_scratch_floats.load() / row, 1, n_q));
    reserve(kh, plane);
    reserve(vt, plane);
    reserve(scores, row * mb);
    const auto khb = im_->slot(kh), vtb = im_->slot(vt);
    const auto sb = im_->slot(scores);
    const std::uint32_t groups =
        stride_groups(im_->s.ctx, (std::uint64_t{plane} + 255) / 256, 4096);
    for (const bool t : {false, true}) {
        const Rows src = t ? v : k;
        const VulkanContext::Buffer bufs[] = {im_->slot(src.slot),
                                              t ? vtb : khb};
        const std::uint32_t push[] = {n_kv,    heads,      hd,
                                      src.off, src.stride, t ? 1u : 0u};
        s.ctx.dispatch(Kernel::kHeadSplit, bufs, push, groups);
    }
    const auto qb = im_->slot(q.slot), ob = im_->slot(out.slot);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (std::uint32_t t0 = 0; t0 < n_q; t0 += mb) {
        // Queries t0 .. t0 + m - 1, all heads at once (batch h): their
        // scores fill the block as [heads][m][n_kv].
        const std::uint32_t m = std::min(mb, n_q - t0);
        // S_h[t][j] = K_h[j] . Q[t][h]: K_h ([n_kv][hd]) as the weight.
        const Mat km{gguf::TensorType::kF32, nullptr, n_kv, hd};
        MatmulRows sr{m, q.off + t0 * q.stride, q.stride, 0, n_kv};
        sr.n_batch = heads;
        sr.w_bstride_bytes = std::uint64_t{n_kv} * hd * 4;
        sr.x_bstride = hd;
        sr.out_bstride = m * n_kv;
        rec_matmul(s, km, khb, qb, sb, sr, false);
        // Unmasked: the causal shader with base n_kv - 1 sees all keys.
        rec_softmax(s, sb, heads * m, n_kv, heads * m, n_kv - 1, scale);
        // O[t][h] = V_h^T P_h[t]: V_h^T ([hd][n_kv]) as the weight.
        const Mat vm{gguf::TensorType::kF32, nullptr, hd, n_kv};
        MatmulRows orr{m, 0, n_kv, out.off + t0 * out.stride, out.stride};
        orr.n_batch = heads;
        orr.w_bstride_bytes = std::uint64_t{hd} * n_kv * 4;
        orr.x_bstride = m * n_kv;
        orr.out_bstride = hd;
        rec_matmul(s, vm, vtb, sb, ob, orr, false);
    }
}

void VulkanSeq::gelu_tanh(Rows x, std::uint32_t n, std::uint32_t d) {
    const auto xb = im_->slot(x.slot);
    const VulkanContext::Buffer bufs[] = {xb, xb, xb};
    const std::uint32_t push[] = {n, d, x.off, x.stride, 0, 0, 0};
    im_->s.ctx.dispatch(
        Kernel::kGeluTanh, bufs, push,
        stride_groups(im_->s.ctx, (std::uint64_t{n} * d + 255) / 256, 4096));
}

void VulkanSeq::gelu_erf(Rows x, std::uint32_t n, std::uint32_t d) {
    const auto xb = im_->slot(x.slot);
    const VulkanContext::Buffer bufs[] = {xb, xb, xb};
    const std::uint32_t push[] = {n, d, x.off, x.stride, 0, 0, 0};
    im_->s.ctx.dispatch(
        Kernel::kGeluErf, bufs, push,
        stride_groups(im_->s.ctx, (std::uint64_t{n} * d + 255) / 256, 4096));
}

void VulkanSeq::swiglu(Rows x, Rows y, std::uint32_t n, std::uint32_t d) {
    const auto xb = im_->slot(x.slot);
    const VulkanContext::Buffer bufs[] = {im_->slot(y.slot), xb, xb};
    const std::uint32_t push[] = {n, d, x.off, x.stride, y.off, y.stride, 0};
    im_->s.ctx.dispatch(
        Kernel::kSwiglu, bufs, push,
        stride_groups(im_->s.ctx, (std::uint64_t{n} * d + 255) / 256, 4096));
}

void VulkanSeq::layer_norm(Rows x, Rows out, std::uint32_t n,
                           std::uint32_t d, std::span<const float> w,
                           std::span<const float> b, float eps) {
    if (w.size() != d || b.size() != d) {
        throw std::invalid_argument("VulkanSeq::layer_norm: w / b size");
    }
    // One put, so the weight and the bias share a buffer binding.
    std::vector<float> wb(std::size_t{2} * d);
    std::copy(w.begin(), w.end(), wb.begin());
    std::copy(b.begin(), b.end(), wb.begin() + d);
    const auto [cb, at] = im_->put(wb);
    const VulkanContext::Buffer bufs[] = {im_->slot(x.slot), cb,
                                          im_->slot(out.slot)};
    const std::uint32_t push[] = {d,        n,       x.off,  x.stride,
                                  out.off,  out.stride, at + d, at,
                                  fbits(eps)};
    const auto [gx, gy] = row_grid(im_->s.ctx, n);
    im_->s.ctx.dispatch(Kernel::kLayerNorm, bufs, push, gx, gy);
}

void VulkanSeq::add(Rows x, Rows y, std::uint32_t n, std::uint32_t d) {
    const std::vector<float> ones(d, 1.0f);
    const auto [cb, at] = im_->put(ones);
    const VulkanContext::Buffer bufs[] = {im_->slot(y.slot), cb,
                                          im_->slot(x.slot)};
    const std::uint32_t push[] = {n, d, x.off, x.stride, y.off, y.stride, at};
    im_->s.ctx.dispatch(
        Kernel::kGatedAdd, bufs, push,
        stride_groups(im_->s.ctx, (std::uint64_t{n} * d + 255) / 256, 4096));
}

void VulkanSeq::gated_add(Rows x, Rows y, std::uint32_t n, std::uint32_t d,
                          Slot gate_s, std::uint32_t gate_off) {
    const VulkanContext::Buffer bufs[] = {im_->slot(y.slot), im_->slot(gate_s),
                                          im_->slot(x.slot)};
    const std::uint32_t push[] = {n,     d,        x.off,   x.stride,
                                  y.off, y.stride, gate_off};
    im_->s.ctx.dispatch(
        Kernel::kGatedAdd, bufs, push,
        stride_groups(im_->s.ctx, (std::uint64_t{n} * d + 255) / 256, 4096));
}

}  // namespace locus::backend
