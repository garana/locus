#pragma once

// Host helpers the CUDA translation units share: cuda_matvec.cu defines
// the functions, cuda_conv.cu and cuda_attend.cu use them.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "locus/backend/gpu_metrics.hpp"

namespace locus::backend::cuda_detail {

/** @returns Whether a CUDA call succeeded; callers fall back to the CPU
 *  path when it did not. On a failure it also clears the thread's last
 *  error (the caller handles that failure), so a later launch check
 *  does not report it again. */
bool cuda_ok(cudaError_t e);

/**
 * Binds the calling thread to the process-selected CUDA device if one
 * was chosen (cuda_set_device). Cheap (a thread-local set) and
 * idempotent; called at the top of every CUDA entry so whichever thread
 * runs the forward lands on the selected device, and so the device set
 * precedes the first weight-pool cudaMalloc by construction.
 */
void ensure_device();

/**
 * Makes room on the current device for the KV mirror, which comes
 * before the prefill GEMM (i#1411): step 0 frees the idle GEMM scratch
 * (slot 0 of the idle scratch sets), step 1 also turns the GEMM off and
 * frees its cuBLAS handle. @returns false when step has nothing left to
 * free (the caller gives up).
 */
bool free_vram_for_kv(int step);

/**
 * Evicts unpinned weight-pool pages, least recently used first, until
 * `bytes` fit in free device memory with headroom (i#1659: a large
 * conv's activations). @returns Whether they fit now.
 */
bool cuda_make_room(std::size_t bytes);

/**
 * Turns the prefill GEMM on again when free_vram_for_kv turned it off,
 * once a KV mirror freed its memory (i#1420): a cache that dropped its
 * mirror on a full card would otherwise prefill with the tile kernels
 * for the rest of the run (Llama 1B Q8_0 at 8k tokens on a 2 GB card:
 * 27 tok/s, against 33 with no mirror). cuda_kv_mirror_free calls it
 * only for the process's last mirror (i#1436), so with two caches on one
 * card freeing one leaves the GEMM off while the other mirror is there.
 */
void kv_room_back();

/**
 * cudaDeviceSynchronize after a launch, charging the wait to the CUDA
 * metrics (i#285): one submit and the host time until the device is
 * done. A call may launch more than one kernel, so dispatches stays 0.
 *
 * @returns Whether the sync succeeded.
 */
bool sync_counted();

/**
 * cuBLAS's strided batched sgemm on the default stream, column-major:
 * C_b = alpha * op(A_b) * op(B_b) + beta * C_b for b below batch, with
 * X_b = X + b * stride_x (i#1609: attention over token-major rows, one
 * head per b). ta / tb transpose A / B. Runs under the lock that keeps
 * the cuBLAS handle alive.
 * @returns false, launching nothing, without cuBLAS in the build or
 *     when the handle cannot be made; false when the call fails.
 */
bool sgemm_strided_batched(bool ta, bool tb, int m, int n, int k,
                           float alpha, const float* a, int lda,
                           long long stride_a, const float* b, int ldb,
                           long long stride_b, float beta, float* c, int ldc,
                           long long stride_c, int batch);

/** RAII-ish scoped device buffer; frees on scope exit. Not copyable:
 *  a copy would free the pointer twice. */
struct DevBuf {
    void* p = nullptr;
    std::size_t bytes_ = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool alloc(std::size_t bytes) {
        if (!cuda_ok(cudaMalloc(&p, bytes))) {
            return false;
        }
        bytes_ = bytes;
        gpu_metrics(GpuApi::kCuda)
            .add_bytes(MemKind::kScratch, static_cast<std::int64_t>(bytes));
        return true;
    }
    ~DevBuf() {
        if (p != nullptr) {
            cudaFree(p);
            gpu_metrics(GpuApi::kCuda)
                .add_bytes(MemKind::kScratch,
                           -static_cast<std::int64_t>(bytes_));
        }
    }
};

}  // namespace locus::backend::cuda_detail
