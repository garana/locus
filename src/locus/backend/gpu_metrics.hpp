#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace locus::backend {

/** What a GPU allocation holds, for the memory-by-kind metrics. */
enum class MemKind : std::uint8_t {
    kWeights,  ///< weights and other model data copied to the device
    kMapped,   ///< weights the device reads in place from the file map
    kKv,       ///< the KV cache
    kScratch,  ///< activations and other per-step buffers
    kTable,    ///< constant lookup tables (quant grids, ones)
    kCount
};

/** @returns The kind's metric label ("weights", "mapped", ...). */
const char* mem_kind_name(MemKind k);

/** The GPU APIs that keep counters. */
enum class GpuApi : std::uint8_t { kVulkan, kCuda, kMetal, kCount };

/** @returns The API's metric label ("vulkan", "cuda" or "metal"). */
const char* gpu_api_name(GpuApi a);

/** Slots for counters by forward phase (index: metrics::RunPhase:
 *  prefill, decode, verify). */
constexpr std::size_t kGpuPhaseSlots = 3;

/**
 * One kernel's dispatches by forward phase, for
 * locus_gpu_kernel_dispatches_total (i#1381). Relaxed atomics: the
 * backend adds one per dispatch, /metrics reads them unlocked.
 */
struct KernelCount {
    std::atomic<std::uint64_t> n[kGpuPhaseSlots] = {};
};

/**
 * @param a The API whose kernel the counter belongs to.
 * @param name The kernel's name, its metric label.
 * @returns The counter for (a, name), made on first use. It stays at
 *     the same address for the life of the process, so a backend looks
 *     it up once and keeps the pointer.
 */
KernelCount& kernel_count(GpuApi a, std::string_view name);

/**
 * Calls fn(name, count) for each kernel counter of API a, in name
 * order, under the registry's lock (fn must not call kernel_count).
 */
void for_each_kernel_count(
    GpuApi a,
    const std::function<void(const std::string&, const KernelCount&)>& fn);

/**
 * Process-wide GPU counters for one API (i#285), always on. The backend
 * writes them as relaxed atomics where it already reads the clock or
 * allocates, so /metrics reads them without the GPU lock.
 *
 * - submits: command batches (Vulkan, Metal) or synchronizing calls
 *   (CUDA).
 * - dispatches: kernels recorded (Vulkan, Metal).
 * - record_ns: host time spent recording a batch, from its begin to its
 *   submit (Vulkan only).
 * - wait_ns: host time from the submit to the result being ready.
 * - device_ns: device time between a batch's first and last command, by
 *   GPU timestamps (Vulkan, when the queue has them; Metal); 0 on CUDA.
 *   On Vulkan an estimate: about 1 batch in 16 is timed and counts 16
 *   times. On Metal every command buffer is timed (its GPUStartTime to
 *   GPUEndTime, read once it completes, no work added on the GPU).
 * - device_samples: the batches timed for device_ns. Few samples mean
 *   a rough estimate (a short request may sample none of its prefill).
 * - phase_ns: device_ns by forward phase (index: metrics::RunPhase),
 *   Metal only, every batch.
 * - stage_ns: device time by forward stage (index: metrics::Stage), from
 *   the timestamps the forward writes at each stage's end (Vulkan);
 *   unmarked_ns: the time outside a marked stage (a single matvec, the
 *   image and video models). Estimated from fewer batches than
 *   device_ns (1 timed batch in 4, counted 4 times more), so their sum
 *   tracks device_ns over many batches, not exactly.
 * - stage_samples: the batches timed for stage_ns.
 * - bytes: device memory this process holds, per MemKind.
 */
struct GpuMetrics {
    /** Slots in stage_ns, at least metrics::Stage::kCount. */
    static constexpr std::size_t kStageSlots = 16;

    std::atomic<std::uint64_t> submits{0};
    std::atomic<std::uint64_t> dispatches{0};
    std::atomic<std::uint64_t> record_ns{0};
    std::atomic<std::uint64_t> wait_ns{0};
    std::atomic<std::uint64_t> device_ns{0};
    std::atomic<std::uint64_t> device_samples{0};
    std::atomic<std::uint64_t> phase_ns[kGpuPhaseSlots] = {};
    std::atomic<std::uint64_t> stage_ns[kStageSlots] = {};
    std::atomic<std::uint64_t> unmarked_ns{0};
    std::atomic<std::uint64_t> stage_samples{0};
    std::atomic<std::int64_t> bytes[static_cast<int>(MemKind::kCount)] = {};

    /** Adds `n` (negative to free) to the bytes held for kind k. */
    void add_bytes(MemKind k, std::int64_t n) {
        bytes[static_cast<int>(k)].fetch_add(n, std::memory_order_relaxed);
    }

    /** @returns The bytes held for kind k. */
    std::int64_t held(MemKind k) const {
        return bytes[static_cast<int>(k)].load(std::memory_order_relaxed);
    }
};

/** @returns The process's counters for API a. */
GpuMetrics& gpu_metrics(GpuApi a);

}  // namespace locus::backend
