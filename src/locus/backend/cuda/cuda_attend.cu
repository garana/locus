// CUDA attention over the paged KV cache: the device mirror of the
// cache (alloc, store, load, free) and cuda_kv_attend, a two-pass GQA
// attention (per-chunk partials, then a combine in chunk order, so the
// bits do not depend on how many queries share a launch). A shape the
// kernels do not take returns false and the host attends. A mirror
// holds the host pool's element type: f32, or f16 for an f16 cache
// (i#1420), so the GPU attends over the same values as the host.

#include "locus/backend/cuda/cuda_common.cuh"
#include "locus/backend/cuda/cuda_profile.cuh"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/env.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace locus::backend {

using namespace cuda_detail;

namespace {

/**
 * A mirror reserved with the CUDA virtual memory API (i#1411): its
 * address range is fixed at alloc, and granules (2 MB) are backed as the
 * cache commits the blocks in them, so a short sequence holds only its
 * own blocks and leaves the rest of the card to the weights and the
 * prefill GEMM.
 */
struct Reserved {
    CUmemAllocationProp prop{};
    std::size_t size = 0;  // bytes reserved, a multiple of gran
    std::size_t gran = 0;
    std::size_t backed = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
    std::vector<char> mapped;
};

std::mutex g_res_mu;

/** Reserved mirrors by base address; never destroyed, so a cache freed
 *  during static teardown still finds its entry. */
std::unordered_map<CUdeviceptr, Reserved>& reserved() {
    static auto* m = new std::unordered_map<CUdeviceptr, Reserved>;
    return *m;
}

/** Bytes of one element (4 or 2) of every live mirror, by base address
 *  (reserved or allocated whole); guarded by g_res_mu. */
std::unordered_map<CUdeviceptr, std::size_t>& elems() {
    static auto* m = new std::unordered_map<CUdeviceptr, std::size_t>;
    return *m;
}

/** @returns The element bytes of mirror `dev`; 0 for an unknown one. */
std::size_t elem_of(const void* dev) {
    std::lock_guard<std::mutex> lk(g_res_mu);
    const auto it = elems().find(reinterpret_cast<CUdeviceptr>(dev));
    return it == elems().end() ? 0 : it->second;
}

bool cu_ok(CUresult r) { return r == CUDA_SUCCESS; }

/**
 * Fills `prop` and `gran` for device `dev` when its mirrors grow:
 * the device supports virtual memory management and LOCUS_CUDA_KV_GROW
 * is not 0 (0: one cudaMalloc of the whole pool, as before i#1411).
 */
bool grow_on(int dev, CUmemAllocationProp& prop, std::size_t& gran) {
    static const bool off = !sys::env_flag("LOCUS_CUDA_KV_GROW", true);
    CUdevice cu = 0;
    int vmm = 0;
    if (off || !cu_ok(cuDeviceGet(&cu, dev)) ||
        !cu_ok(cuDeviceGetAttribute(
            &vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            cu)) ||
        vmm == 0) {
        return false;
    }
    prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cu;
    return cu_ok(cuMemGetAllocationGranularity(
               &gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)) &&
           gran > 0;
}

/** Backs granule g of `r` at `base`, zeroed. On a full device it frees
 *  the GEMM's room first (free_vram_for_kv), then gives up. */
bool map_granule(Reserved& r, CUdeviceptr base, std::size_t g) {
    CUmemGenericAllocationHandle h = 0;
    CUresult e = cuMemCreate(&h, r.gran, &r.prop, 0);
    for (int step = 0; e == CUDA_ERROR_OUT_OF_MEMORY && step < 2; ++step) {
        if (free_vram_for_kv(step)) {
            e = cuMemCreate(&h, r.gran, &r.prop, 0);
        }
    }
    if (!cu_ok(e)) {
        return false;
    }
    const CUdeviceptr at = base + g * r.gran;
    if (!cu_ok(cuMemMap(at, r.gran, 0, h, 0))) {
        cuMemRelease(h);
        return false;
    }
    CUmemAccessDesc acc{};
    acc.location = r.prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // Zeroed, so a row read before its first store is 0, not garbage.
    if (!cu_ok(cuMemSetAccess(at, r.gran, &acc, 1)) ||
        !cuda_ok(cudaMemset(reinterpret_cast<void*>(at), 0, r.gran))) {
        cuMemUnmap(at, r.gran);
        cuMemRelease(h);
        return false;
    }
    r.handles[g] = h;
    r.mapped[g] = 1;
    r.backed += r.gran;
    return true;
}

}  // namespace

void* cuda_kv_mirror_alloc(std::size_t n, std::size_t elem) {
    ensure_device();
    if (elem != sizeof(float) && elem != sizeof(__half)) {
        return nullptr;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    // The runtime's context, current for the driver calls below. The
    // virtual memory calls take the device from their arguments, so a
    // later commit on a thread with no context of its own works too
    // (the CUDA growth test commits from a fresh thread).
    cudaFree(nullptr);
    CUmemAllocationProp prop{};
    std::size_t gran = 0;
    if (n != 0 && grow_on(dev, prop, gran)) {
        const std::size_t bytes = n * elem;
        const std::size_t size = (bytes + gran - 1) / gran * gran;
        CUdeviceptr base = 0;
        if (cu_ok(cuMemAddressReserve(&base, size, 0, 0, 0))) {
            Reserved r;
            r.prop = prop;
            r.size = size;
            r.gran = gran;
            r.handles.assign(size / gran, 0);
            r.mapped.assign(size / gran, 0);
            std::lock_guard<std::mutex> lk(g_res_mu);
            reserved().emplace(base, std::move(r));
            elems()[base] = elem;
            return reinterpret_cast<void*>(base);
        }
    }
    void* p = nullptr;
    if (n == 0 || !cuda_ok(cudaMalloc(&p, n * elem))) {
        return nullptr;
    }
    // Zeroed, so a row read before its first store is 0, not garbage.
    if (!cuda_ok(cudaMemset(p, 0, n * elem))) {
        cudaFree(p);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_res_mu);
    elems()[reinterpret_cast<CUdeviceptr>(p)] = elem;
    return p;
}

namespace {

/** Whether bytes [b0, b1) of mirror `dev` are backed: always for a
 *  mirror allocated whole. A copy into a reserved range with no memory
 *  behind it would fault the GPU, so store and load refuse it. */
bool backed_range(const void* dev, std::size_t b0, std::size_t b1) {
    std::lock_guard<std::mutex> lk(g_res_mu);
    const auto it = reserved().find(reinterpret_cast<CUdeviceptr>(dev));
    if (it == reserved().end()) {
        return true;
    }
    const Reserved& r = it->second;
    if (b1 > r.size) {
        return false;
    }
    for (std::size_t g = b0 / r.gran; g * r.gran < b1; ++g) {
        if (r.mapped[g] == 0) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool cuda_kv_mirror_store(void* dev, std::size_t off, const void* src,
                          std::size_t n) {
    ensure_device();
    const std::size_t e = elem_of(dev);
    return e != 0 && backed_range(dev, off * e, (off + n) * e) &&
           cuda_ok(cudaMemcpy(static_cast<char*>(dev) + off * e, src,
                              n * e, cudaMemcpyHostToDevice));
}

bool cuda_kv_mirror_load(const void* dev, std::size_t off, void* dst,
                         std::size_t n) {
    ensure_device();
    const std::size_t e = elem_of(dev);
    return e != 0 && backed_range(dev, off * e, (off + n) * e) &&
           cuda_ok(cudaMemcpy(dst, static_cast<const char*>(dev) + off * e,
                              n * e, cudaMemcpyDeviceToHost));
}

void cuda_kv_mirror_free(void* dev) {
    ensure_device();
    // The GEMM's room goes back only with the last mirror (i#1436):
    // another cache's mirror may still fill the card.
    bool last = false;
    {
        std::lock_guard<std::mutex> lk(g_res_mu);
        const auto base = reinterpret_cast<CUdeviceptr>(dev);
        elems().erase(base);
        last = elems().empty();
        if (auto it = reserved().find(base); it != reserved().end()) {
            Reserved& r = it->second;
            cudaDeviceSynchronize();  // no kernel still reads it
            for (std::size_t g = 0; g < r.mapped.size(); ++g) {
                if (r.mapped[g] != 0) {
                    cuMemUnmap(base + g * r.gran, r.gran);
                    cuMemRelease(r.handles[g]);
                }
            }
            cuMemAddressFree(base, r.size);
            reserved().erase(it);
            if (last) {
                kv_room_back();
            }
            return;
        }
    }
    cudaFree(dev);
    if (last) {
        kv_room_back();
    }
}

bool cuda_kv_mirror_commit(void* dev, std::size_t off, std::size_t n) {
    ensure_device();
    std::lock_guard<std::mutex> lk(g_res_mu);
    const auto base = reinterpret_cast<CUdeviceptr>(dev);
    auto it = reserved().find(base);
    if (it == reserved().end()) {
        return true;  // allocated whole
    }
    Reserved& r = it->second;
    const std::size_t e = elems()[base];
    const std::size_t b0 = off * e;
    const std::size_t b1 = (off + n) * e;
    if (b1 > r.size) {
        return false;
    }
    for (std::size_t g = b0 / r.gran; g * r.gran < b1; ++g) {
        if (r.mapped[g] == 0 && !map_granule(r, base, g)) {
            return false;
        }
    }
    return true;
}

std::size_t cuda_kv_mirror_backed(const void* dev) {
    std::lock_guard<std::mutex> lk(g_res_mu);
    const auto it = reserved().find(reinterpret_cast<CUdeviceptr>(dev));
    return it == reserved().end() ? SIZE_MAX : it->second.backed;
}

namespace {

constexpr unsigned kAttendThreads = 256;

/** Positions per chunk of gqa_attend_partial. Fixed, so a query's chunks
 *  (and so its bits) do not depend on how many queries share a launch. */
constexpr std::uint32_t kAttendChunk = 128;
/** The default cap on the two-pass partials of one cuda_kv_attend call
 *  (i#1768). At 32k with 32 heads of 64 a query's partials are 32 x 256
 *  x 66 x 4 B = 2.1 MB, so one 64 MB slice holds 31 queries. */
constexpr std::size_t kPartCap = std::size_t{64} << 20;

/**
 * Reads of a mirror element type T (float, or __half for an F16 cache's
 * mirror): kVec elements a 16-byte load (Vec), widened to floats in
 * order, or one element at p, or two (p 8-byte or 4-byte aligned).
 */
template <class T>
struct KvElem;

template <>
struct KvElem<float> {
    static constexpr std::uint32_t kVec = 4;
    using Vec = float4;
    __device__ static void widen(const float4 u, float f[4]) {
        f[0] = u.x;
        f[1] = u.y;
        f[2] = u.z;
        f[3] = u.w;
    }
    __device__ static float one(const float* p) { return __ldg(p); }
    __device__ static float2 two(const float* p) {
        return __ldg(reinterpret_cast<const float2*>(p));
    }
};

template <>
struct KvElem<__half> {
    static constexpr std::uint32_t kVec = 8;
    using Vec = uint4;
    __device__ static void widen(const uint4 u, float f[8]) {
        const auto* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 t = __half22float2(h[k]);
            f[2 * k] = t.x;
            f[2 * k + 1] = t.y;
        }
    }
    __device__ static float one(const __half* p) {
        return __half2float(__ldg(p));
    }
    __device__ static float2 two(const __half* p) {
        return __half22float2(__ldg(reinterpret_cast<const __half2*>(p)));
    }
};

/**
 * GQA attention, first pass: one block per (KV head, query, chunk of
 * kAttendChunk positions). The block scores the query's `group` heads
 * of that KV head on the chunk's positions (8 lanes per K row when hd is
 * a multiple of 8, else a warp; each row read once for all of the
 * group), takes each head's softmax in one warp, and writes per head the
 * chunk's max m, sum l of exp(s - m) and weighted value sum acc, for
 * gqa_attend_combine. A chunk past the query's positions writes nothing.
 *
 * part layout, per (query, KV head, chunk, head of the group): m, l, then
 * hd floats of acc. Shared memory: group * hd floats of q, group *
 * kAttendChunk scores, the value pass's partial sums (group *
 * blockDim), kAttendChunk row offsets.
 * The group size is a template parameter, so its loops unroll and the
 * accumulators stay in registers. Needs hd dividing blockDim. T is the
 * mirror's element type (KvElem).
 *
 * Capped at 32 registers a thread for a group of up to 4, so 8 blocks fit
 * an SM where 64 fit 4 (i#1420: on sm_50 a block waits mostly on its
 * loads, and a 2048-token decode of Llama 3.2 1B has 136 blocks a layer
 * for 5 SMs; 167 -> 136 us a layer). A larger group gets 40 (6 blocks):
 * at 32 its accumulators spill, and Qwen2.5 0.5B (group 7) decoded 1%
 * slower than with no cap; with none (83 registers), 3% slower.
 */
template <class T, std::uint32_t group>
__global__ void __launch_bounds__(kAttendThreads, group <= 4 ? 8 : 6)
    gqa_attend_partial(
    const T* __restrict__ kv, const std::uint32_t* __restrict__ blocks,
    std::size_t block_stride, std::size_t layer_off, std::size_t v_off,
    std::uint32_t bt, std::uint32_t kv_dim, std::uint32_t hd, float scale,
    const std::uint32_t* __restrict__ qpos,
    const std::uint32_t* __restrict__ qtab, const float* __restrict__ q,
    std::size_t q_stride, float* __restrict__ part) {
    extern __shared__ float sh[];
    const std::uint32_t kvh = blockIdx.x, qi = blockIdx.y, c = blockIdx.z;
    const std::uint32_t npos = qpos[qi] + 1;
    blocks += qtab[qi];  // this query's sequence
    const std::uint32_t t0 = c * kAttendChunk;
    if (t0 >= npos) {
        return;  // the whole block leaves: no barrier is skipped
    }
    const std::uint32_t n = min(kAttendChunk, npos - t0);
    const unsigned tid = threadIdx.x, nt = blockDim.x;
    const unsigned lane = tid % 32, warp = tid / 32, nw = nt / 32;
    float* qs = sh;
    float* sc = qs + group * hd;
    float* red = sc + group * kAttendChunk;  // group * nt floats
    // Rounded up to an even float count, so the offsets are 8-byte aligned.
    const std::size_t rows_at = (std::size_t{group} *
                                     (hd + kAttendChunk + nt) + 1) & ~std::size_t{1};
    auto* rows = reinterpret_cast<std::size_t*>(sh + rows_at);
    const std::size_t head0 = std::size_t{kvh} * group * hd;
    const float* qrow = q + qi * q_stride + head0;
    for (std::uint32_t i = tid; i < group * hd; i += nt) {
        qs[i] = qrow[i];
    }
    // The chunk's K row offsets, once (V is v_off past each).
    for (std::uint32_t j = tid; j < n; j += nt) {
        const std::uint32_t t = t0 + j;
        rows[j] = blocks[t / bt] * block_stride + layer_off +
                  std::size_t{t % bt} * kv_dim + std::size_t{kvh} * hd;
    }
    __syncthreads();

    // Scores. With hd a multiple of W (rows 16-byte aligned): L = 4 lanes
    // a row and 8 rows a warp, lane sl reading loads sl, sl + 4, ... of
    // its row (W elements a load: 4 floats or 8 halves), so a row's sum
    // takes 2 xor steps a head (i#1420: with 8 lanes a row, the shuffles
    // bound the loop over an f16 mirror; 4 lanes took 105.5 -> 94.9 us a
    // layer, 2 lanes 98, 1 lane 112, and two rows a lane group 99; f32
    // stays at 125, bound by the memory bus). Else warp w takes positions
    // w, w + nw, ... and its lanes split the row. A fixed xor tree sums a
    // row either way.
    using E = KvElem<T>;
    constexpr std::uint32_t W = E::kVec;
    if (hd % W == 0) {
        constexpr std::uint32_t L = 4;
        const std::uint32_t sl = lane % L, hw = hd / W, h4 = hd / 4;
        const auto* q4 = reinterpret_cast<const float4*>(qs);
        for (std::uint32_t j0 = (32 / L) * warp; j0 < n;
             j0 += (32 / L) * nw) {
            const std::uint32_t j = j0 + lane / L;
            float s[group];
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                s[g] = 0.0f;
            }
            if (j < n) {
                const auto* kr =
                    reinterpret_cast<const typename E::Vec*>(kv + rows[j]);
#pragma unroll 4
                for (std::uint32_t i = sl; i < hw; i += L) {
                    float x[W];
                    E::widen(__ldg(kr + i), x);
#pragma unroll
                    for (std::uint32_t g = 0; g < group; ++g) {
                        const float4 qa = q4[g * h4 + (W / 4) * i];
                        s[g] += qa.x * x[0] + qa.y * x[1] + qa.z * x[2] +
                                qa.w * x[3];
                        if constexpr (W == 8) {
                            const float4 qb = q4[g * h4 + 2 * i + 1];
                            s[g] += qb.x * x[4] + qb.y * x[5] + qb.z * x[6] +
                                    qb.w * x[7];
                        }
                    }
                }
            }
            // All 32 lanes shuffle (a row past n adds zeros): xor 2 and 1
            // stay within a row's 4 lanes.
#pragma unroll
            for (int o = L / 2; o > 0; o >>= 1) {
#pragma unroll
                for (std::uint32_t g = 0; g < group; ++g) {
                    s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
                }
            }
            if (sl == 0 && j < n) {
#pragma unroll
                for (std::uint32_t g = 0; g < group; ++g) {
                    sc[g * kAttendChunk + j] = s[g] * scale;
                }
            }
        }
    }
    for (std::uint32_t j = warp; hd % W != 0 && j < n; j += nw) {
        const T* k = kv + rows[j];
        float s[group];
#pragma unroll
        for (std::uint32_t g = 0; g < group; ++g) {
            s[g] = 0.0f;
        }
        for (std::uint32_t i = lane; i < hd; i += 32) {
            const float kk = E::one(k + i);
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                s[g] += qs[g * hd + i] * kk;
            }
        }
        // The group's xor trees interleave, so their shuffles overlap.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                sc[g * kAttendChunk + j] = s[g] * scale;
            }
        }
    }
    __syncthreads();

    float* pq = part + ((std::size_t{qi} * gridDim.x + kvh) * gridDim.z + c) *
                           group * (hd + 2);
    // The chunk's softmax a head: warp g takes head g (and g + nw, ...),
    // its max and sum by a fixed xor tree, so no block barrier until the
    // value pass (i#1420: two block reductions a head took 16 barriers).
    for (std::uint32_t g = warp; g < group; g += nw) {
        float* s = sc + g * kAttendChunk;
        float m = -INFINITY;
        for (std::uint32_t j = lane; j < n; j += 32) {
            m = fmaxf(m, s[j]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        float l = 0.0f;
        for (std::uint32_t j = lane; j < n; j += 32) {
            const float e = expf(s[j] - m);
            s[j] = e;
            l += e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            l += __shfl_xor_sync(0xffffffffu, l, o);
        }
        if (lane == 0) {
            pq[g * (hd + 2)] = m;
            pq[g * (hd + 2) + 1] = l;
        }
    }
    __syncthreads();

    // Weighted value sum: thread (p, d) takes dimension d of positions
    // p, p + P, ... (P = nt / hd slices) for every head of the group, so
    // each V float is read once; the P slices then add in slice order.
    // With rows of an even element count, a thread takes dimensions d and
    // d + 1 of positions p, p + 2P, ... (2P slices) in one 2-element load,
    // so each score read from shared memory serves two multiply-adds
    // (i#1420: 136 -> 127 us a layer with an f32 cache, 132 -> 114 with
    // f16, whose one-half loads were 2 bytes). `even` is the same for the
    // whole block, so its barrier is reached by every thread.
    const std::uint32_t P = nt / hd;
    const bool even = hd % 2 == 0 && kv_dim % 2 == 0 &&
                      block_stride % 2 == 0 && layer_off % 2 == 0 &&
                      v_off % 2 == 0;
    if (even) {
        const std::uint32_t hh = hd / 2, p = tid / hh, d = 2 * (tid % hh);
        float a0[group], a1[group];
#pragma unroll
        for (std::uint32_t g = 0; g < group; ++g) {
            a0[g] = 0.0f;
            a1[g] = 0.0f;
        }
#pragma unroll 4
        for (std::uint32_t j = p; j < n; j += 2 * P) {
            const float2 v = E::two(kv + rows[j] + v_off + d);
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                const float w = sc[g * kAttendChunk + j];
                a0[g] += w * v.x;
                a1[g] += w * v.y;
            }
        }
        // 2P slices, red holds P: the upper half stores, the lower half
        // adds it to its own, so red ends with P slices as below.
        if (p >= P) {
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                red[g * nt + (p - P) * hd + d] = a0[g];
                red[g * nt + (p - P) * hd + d + 1] = a1[g];
            }
        }
        __syncthreads();
        if (p < P) {
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                red[g * nt + p * hd + d] += a0[g];
                red[g * nt + p * hd + d + 1] += a1[g];
            }
        }
    } else {
        const std::uint32_t p = tid / hd, d = tid % hd;
        float acc[group];
#pragma unroll
        for (std::uint32_t g = 0; g < group; ++g) {
            acc[g] = 0.0f;
        }
#pragma unroll 4
        for (std::uint32_t j = p; j < n; j += P) {
            const float v = E::one(kv + rows[j] + v_off + d);
#pragma unroll
            for (std::uint32_t g = 0; g < group; ++g) {
                acc[g] += sc[g * kAttendChunk + j] * v;
            }
        }
#pragma unroll
        for (std::uint32_t g = 0; g < group; ++g) {
            red[g * nt + tid] = acc[g];
        }
    }
    __syncthreads();
    for (std::uint32_t i = tid; i < group * hd; i += nt) {
        const std::uint32_t g = i / hd, dd = i % hd;
        float s = 0.0f;
        for (std::uint32_t k = 0; k < P; ++k) {
            s += red[g * nt + k * hd + dd];
        }
        pq[g * (hd + 2) + 2 + dd] = s;
    }
}

/**
 * GQA attention, second pass: one block per (KV head, query) merges the
 * query's chunks in chunk order, rescaling each by exp(m_c - M) for the
 * overall max M, and writes acc / l into out.
 */
__global__ void gqa_attend_combine(const float* __restrict__ part,
                                   std::uint32_t hd, std::uint32_t group,
                                   const std::uint32_t* __restrict__ qpos,
                                   std::uint32_t chunks,
                                   float* __restrict__ out,
                                   std::size_t q_stride) {
    const std::uint32_t kvh = blockIdx.x, qi = blockIdx.y;
    const std::uint32_t npos = qpos[qi] + 1;
    const std::uint32_t used = (npos + kAttendChunk - 1) / kAttendChunk;
    const std::size_t head0 = std::size_t{kvh} * group * hd;
    const float* pq =
        part + (std::size_t{qi} * gridDim.x + kvh) * chunks * group * (hd + 2);
    const std::size_t per_chunk = std::size_t{group} * (hd + 2);
    for (std::uint32_t i = threadIdx.x; i < group * hd; i += blockDim.x) {
        const std::uint32_t g = i / hd, d = i % hd;
        float mx = -INFINITY;
        for (std::uint32_t c = 0; c < used; ++c) {
            mx = fmaxf(mx, pq[c * per_chunk + g * (hd + 2)]);
        }
        float l = 0.0f, acc = 0.0f;
        for (std::uint32_t c = 0; c < used; ++c) {
            const float* p = pq + c * per_chunk + g * (hd + 2);
            const float w = expf(p[0] - mx);
            l += p[1] * w;
            acc += p[2 + d] * w;
        }
        out[qi * q_stride + head0 + i] = acc / l;
    }
}

/** Query-heads a flash block takes: up to 32 (the tile's queries times
 *  the group). */
constexpr std::uint32_t kFlashHeads = 32;

/**
 * Flash attention for a prefill chunk of one sequence (i#1254): one
 * block per (KV head, tile of QT = kFlashHeads / group queries). K and
 * V are staged in shared memory KT positions at a time, read once for
 * the tile's QT * group query-heads; a thread takes whole (query-head,
 * position) dots; each query-head keeps a running max and sum (online
 * softmax, its tile max and sum reduced by shuffles over the head's
 * score lanes in the same pass as the scores) and its output in
 * registers, so there is no partial buffer and no second pass. A
 * position past a query is masked. Its sums run in another order than
 * gqa_attend_partial's, so a prefill's attention is close to, not bit
 * for bit, a decode's (DESIGN 16).
 *
 * Shared memory: H * (HD + 1) floats of q and KT * (HD + 1) of the K or
 * V tile (rows padded by one float, so lanes on different rows hit
 * different banks), H * KT scores, 3 H for the running max, sum and
 * rescale; KT row offsets, computed once a tile. A thread scores one
 * query-head against 4 positions, and sums the outputs of HW heads by
 * HD / 32 columns, so a position's V floats and scores each serve
 * several sums (i#1254). Launched with kAttendThreads threads. T is the
 * mirror's element type (KvElem).
 */
template <class T, std::uint32_t HD>
__global__ void gqa_attend_flash(
    const T* __restrict__ kv, const std::uint32_t* __restrict__ blocks,
    std::size_t block_stride, std::size_t layer_off, std::size_t v_off,
    std::uint32_t bt, std::uint32_t kv_dim, float scale,
    const std::uint32_t* __restrict__ qpos, std::uint32_t n_q,
    std::uint32_t group, const float* __restrict__ q, std::size_t q_stride,
    float* __restrict__ out) {
    constexpr std::uint32_t KT = HD <= 64 ? 32 : 16;
    constexpr std::uint32_t KS = HD + 1;  // padded row stride
    constexpr std::uint32_t HW = kFlashHeads / (kAttendThreads / 32);
    constexpr std::uint32_t R = HD / 32;  // output columns a lane
    static_assert(HD % 32 == 0 && kFlashHeads % (kAttendThreads / 32) == 0,
                  "outputs: R columns a lane, HW heads a warp");
    constexpr std::uint32_t JG = 4;  // positions a thread scores at once
    constexpr std::uint32_t GL = KT / JG;  // a query-head's score lanes
    static_assert(32 % GL == 0, "a head's score lanes sit in one warp");
    static_assert(kFlashHeads * GL <= kAttendThreads,
                  "one score item a thread at most");
    extern __shared__ float sh[];
    __shared__ std::size_t rowoff[KT];  // the tile's K row offsets
    const std::uint32_t qt = kFlashHeads / group;
    const std::uint32_t H = qt * group;
    const std::uint32_t kvh = blockIdx.x, q0 = blockIdx.y * qt;
    const std::uint32_t nq = min(qt, n_q - q0);
    const unsigned tid = threadIdx.x, nt = blockDim.x;
    // The score and output steps map threads for exactly kAttendThreads;
    // another launch size would drop heads, so it stops here instead.
    if (nt != kAttendThreads) {
        __trap();
    }
    float* qs = sh;                    // [h][KS], h = query * group + g
    float* kvs = qs + H * KS;          // [KT][KS]
    float* ps = kvs + KT * KS;         // [h][KT]
    float* mh = ps + H * KT;           // running max a query-head
    float* lh = mh + H;                // running sum
    float* rs = lh + H;                // this tile's rescale
    const std::size_t head0 = std::size_t{kvh} * group * HD;
    std::uint32_t last = 0;  // the tile's positions: up to its last query
    for (std::uint32_t i = 0; i < nq; ++i) {
        last = max(last, qpos[q0 + i] + 1);
    }
    for (std::uint32_t e = tid; e < H * HD; e += nt) {
        const std::uint32_t h = e / HD, i = h / group;
        // Rows padded to KS: the score loop's 4 query-heads a warp read
        // different banks.
        qs[h * KS + e % HD] =
            i < nq ? q[(q0 + i) * q_stride + head0 +
                       std::size_t{h % group} * HD + e % HD]
                   : 0.0f;
    }
    for (std::uint32_t h = tid; h < H; h += nt) {
        mh[h] = -INFINITY;
        lh[h] = 0.0f;
    }
    // Outputs: warp w owns query-heads w HW .. w HW + HW - 1, lane l the
    // columns l, l + 32, ... (R of them), so a position's V floats serve
    // HW heads and its HW scores R columns; neighbouring lanes read
    // neighbouring banks.
    const std::uint32_t ow = tid / 32, ol = tid % 32;
    float acc[HW][R];
#pragma unroll
    for (std::uint32_t a = 0; a < HW; ++a) {
#pragma unroll
        for (std::uint32_t r = 0; r < R; ++r) {
            acc[a][r] = 0.0f;
        }
    }
    const auto row_of = [&](std::uint32_t t) {
        return blocks[t / bt] * block_stride + layer_off +
               std::size_t{t % bt} * kv_dim + std::size_t{kvh} * HD;
    };
    // The tile's K (extra 0) or V (extra v_off) rows into kvs as floats:
    // W elements a load (4 floats or 8 halves) when every row start is
    // 16-byte aligned (the pool from cudaMalloc and offsets in whole
    // loads; HD is a multiple of 32), else one; the same values either
    // way.
    using E = KvElem<T>;
    constexpr std::uint32_t W = E::kVec;
    const bool ldw = reinterpret_cast<std::uintptr_t>(kv) % 16 == 0 &&
                     block_stride % W == 0 && layer_off % W == 0 &&
                     v_off % W == 0 && kv_dim % W == 0;
    const auto stage = [&](std::size_t extra, std::uint32_t n) {
        if (ldw) {
            for (std::uint32_t e = tid; e < KT * HD / W; e += nt) {
                const std::uint32_t j = e / (HD / W), d = (e % (HD / W)) * W;
                float x[W];
                if (j < n) {
                    E::widen(__ldg(reinterpret_cast<const typename E::Vec*>(
                                 kv + rowoff[j] + extra + d)),
                             x);
                } else {
#pragma unroll
                    for (std::uint32_t k = 0; k < W; ++k) {
                        x[k] = 0.0f;
                    }
                }
                float* o = kvs + j * KS + d;
#pragma unroll
                for (std::uint32_t k = 0; k < W; ++k) {
                    o[k] = x[k];
                }
            }
        } else {
            for (std::uint32_t e = tid; e < KT * HD; e += nt) {
                const std::uint32_t j = e / HD, d = e % HD;
                kvs[j * KS + d] =
                    j < n ? E::one(kv + rowoff[j] + extra + d) : 0.0f;
            }
        }
    };
    for (std::uint32_t t0 = 0; t0 < last; t0 += KT) {
        const std::uint32_t n = min(KT, last - t0);
        __syncthreads();  // the last tile's V, scores and rows are used
        // Each position's row offset once a tile (a division by bt each),
        // not once a staged float.
        if (tid < KT) {
            rowoff[tid] = tid < n ? row_of(t0 + tid) : 0;
        }
        __syncthreads();
        stage(0, n);
        __syncthreads();
        // Scores and the online softmax in one pass: thread e takes
        // query-head e / GL and JG positions, so each q float read
        // serves JG dots; a head's GL threads are adjacent lanes of one
        // warp, so its tile max and sum reduce over them by shuffles,
        // and one lane updates the head's running max, sum and rescale.
        // Every thread runs it (an idle one scores -INFINITY), so the
        // shuffles never diverge.
        {
            const std::uint32_t e = tid;
            const bool live = e < H * GL;
            const std::uint32_t h = live ? e / GL : 0;
            const std::uint32_t j0 = (e % GL) * JG;
            const std::uint32_t i = h / group;
            float d[JG];
#pragma unroll
            for (std::uint32_t g = 0; g < JG; ++g) {
                d[g] = 0.0f;
            }
            if (live) {
                const float* qr = qs + h * KS;
#pragma unroll 16
                for (std::uint32_t x = 0; x < HD; ++x) {
                    const float qv = qr[x];
#pragma unroll
                    for (std::uint32_t g = 0; g < JG; ++g) {
                        d[g] += qv * kvs[(j0 + g) * KS + x];
                    }
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (std::uint32_t g = 0; g < JG; ++g) {
                const std::uint32_t j = j0 + g;
                d[g] = live && i < nq && j < n && t0 + j <= qpos[q0 + i]
                           ? d[g] * scale
                           : -INFINITY;
                mx = fmaxf(mx, d[g]);
            }
#pragma unroll
            for (std::uint32_t o = GL / 2; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = live ? mh[h] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (std::uint32_t g = 0; g < JG; ++g) {
                const float p = d[g] == -INFINITY ? 0.0f : expf(d[g] - m_new);
                if (live) {
                    ps[h * KT + j0 + g] = p;
                }
                sum += p;
            }
#pragma unroll
            for (std::uint32_t o = GL / 2; o > 0; o >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            if (live && e % GL == 0) {
                const float r =
                    m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
                rs[h] = r;
                lh[h] = lh[h] * r + sum;
                mh[h] = m_new;
            }
        }
        __syncthreads();
        // V into the same tile buffer.
        stage(v_off, n);
        __syncthreads();
        // O += P V for this thread's HW heads and R columns; per (head,
        // column) the sum runs over j in order, as before.
#pragma unroll
        for (std::uint32_t a = 0; a < HW; ++a) {
            const std::uint32_t h = ow * HW + a;
            if (h < H) {
#pragma unroll
                for (std::uint32_t r = 0; r < R; ++r) {
                    acc[a][r] *= rs[h];
                }
            }
        }
        for (std::uint32_t j = 0; j < n; ++j) {
            float vv[R];
#pragma unroll
            for (std::uint32_t r = 0; r < R; ++r) {
                vv[r] = kvs[j * KS + ol + 32 * r];
            }
#pragma unroll
            for (std::uint32_t a = 0; a < HW; ++a) {
                const std::uint32_t h = ow * HW + a;
                if (h < H) {
                    const float p = ps[h * KT + j];
#pragma unroll
                    for (std::uint32_t r = 0; r < R; ++r) {
                        acc[a][r] += p * vv[r];
                    }
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t a = 0; a < HW; ++a) {
        const std::uint32_t h = ow * HW + a;
        const std::uint32_t i = h / group;
        if (h < H && i < nq) {
#pragma unroll
            for (std::uint32_t r = 0; r < R; ++r) {
                out[(q0 + i) * q_stride + head0 +
                    std::size_t{h % group} * HD + ol + 32 * r] =
                    acc[a][r] / lh[h];
            }
        }
    }
}

/** Grow-only device scratch for cuda_kv_attend; callers hold mu. */
struct AttendScratch {
    std::mutex mu;
    void* q = nullptr;
    void* out = nullptr;
    void* blocks = nullptr;
    void* part = nullptr;
    void* meta = nullptr;  // n_q positions, then n_q table offsets
    std::size_t q_bytes = 0, out_bytes = 0, blocks_bytes = 0,
                part_bytes = 0, meta_bytes = 0;
    /** The two-pass partials cap (i#1768); 0: kPartCap. */
    std::size_t part_cap = 0;

    static bool grow(void*& p, std::size_t& have, std::size_t want) {
        if (want <= have) {
            return true;
        }
        cudaFree(p);
        p = nullptr;
        have = 0;
        if (!cuda_ok(cudaMalloc(&p, want))) {
            p = nullptr;
            return false;
        }
        have = want;
        return true;
    }
};

AttendScratch& attend_scratch() {
    static AttendScratch s;
    return s;
}

}  // namespace

std::size_t cuda_attend_part_bytes() {
    AttendScratch& s = attend_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.part_bytes;
}

std::size_t cuda_attend_io_bytes() {
    AttendScratch& s = attend_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.q_bytes + s.out_bytes;
}

void cuda_attend_set_part_cap(std::size_t bytes) {
    AttendScratch& s = attend_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    s.part_cap = bytes;
}

bool cuda_kv_attend(const KvAttend& a) {
    if (a.mirror == nullptr || a.n_q == 0 || a.n_kv_heads == 0 ||
        a.head_dim == 0 || a.block_tokens == 0 ||
        a.n_heads % a.n_kv_heads != 0) {
        return false;
    }
    const ProfScope prof(a.n_q > 1 ? "attend_prefill" : "attend");
    const std::uint32_t group = a.n_heads / a.n_kv_heads;
    // Each query's position and the start of its sequence's block table:
    // one sequence (base + i, 0) or several (q_pos, q_table). The same
    // numbers give the same bits whichever way they came.
    std::vector<std::uint32_t> meta(std::size_t{a.n_q} * 2);
    std::uint32_t max_pos = 0;
    for (std::uint32_t i = 0; i < a.n_q; ++i) {
        const std::uint32_t pos = a.q_pos ? a.q_pos[i] : a.base + i;
        const std::uint32_t tab = a.q_table ? a.q_table[i] : 0;
        if (std::size_t{tab} + pos / a.block_tokens >= a.n_blocks) {
            return false;  // a position past the block table
        }
        meta[i] = pos;
        meta[a.n_q + i] = tab;
        max_pos = std::max(max_pos, pos + 1);
    }
    // Groups 1 to 8: Qwen2.5-0.5B's is 7 and Llama 3.2 3B's 3 (i#1196).
    if (group < 1 || group > 8 || a.n_heads % a.n_kv_heads != 0 ||
        a.head_dim > kAttendThreads ||
        kAttendThreads % a.head_dim != 0) {
        return false;  // a shape the kernel does not take: host attends
    }
    const std::size_t shared =
        ((std::size_t{group} * (a.head_dim + kAttendChunk + kAttendThreads) +
          1) & ~std::size_t{1}) * sizeof(float) +
        kAttendChunk * sizeof(std::size_t);
    if (shared > 48 * 1024) {
        return false;  // q heads too wide for one block
    }
    const std::uint32_t chunks = (max_pos + kAttendChunk - 1) / kAttendChunk;
    if (a.n_q > 65535 || chunks > 65535) {
        // The kernels launch with gridDim.y = n_q and gridDim.z =
        // chunks, each at most 65535; a larger prefill budget (n_q is
        // not capped by code) attends on the host.
        return false;
    }
    ensure_device();
    AttendScratch& s = attend_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    const std::size_t width = std::size_t{a.n_heads} * a.head_dim;
    const std::size_t q_floats = (a.n_q - 1) * a.q_stride + width;
    const std::size_t q_bytes = q_floats * sizeof(float);
    // device_io: q and out are the caller's device buffers (a CUDA
    // forward), so neither is copied. Tables the caller already put on
    // the device skip their upload (a pageable upload waits for the
    // queued work). Only the buffers a call reads grow (i#1903): they
    // are kept for the process, by a plain cudaMalloc, so a grow the
    // call does not need could fail on a full card and send the chunk
    // to the host.
    const bool dev_tables = a.device_io && a.dev_blocks != nullptr &&
                            a.dev_meta != nullptr;
    if ((!a.device_io &&
         (!AttendScratch::grow(s.q, s.q_bytes, q_bytes) ||
          !AttendScratch::grow(s.out, s.out_bytes, q_bytes))) ||
        (!dev_tables &&
         (!AttendScratch::grow(s.blocks, s.blocks_bytes,
                               a.n_blocks * sizeof(std::uint32_t)) ||
          !AttendScratch::grow(s.meta, s.meta_bytes,
                               meta.size() * sizeof(std::uint32_t))))) {
        return false;
    }
    const float* dq =
        a.device_io ? a.q : static_cast<const float*>(s.q);
    float* dout = a.device_io ? a.out : static_cast<float*>(s.out);
    if ((!a.device_io &&
         !cuda_ok(cudaMemcpy(s.q, a.q, q_bytes, cudaMemcpyHostToDevice))) ||
        (!dev_tables &&
         (!cuda_ok(cudaMemcpy(s.blocks, a.blocks,
                              a.n_blocks * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice)) ||
          !cuda_ok(cudaMemcpy(s.meta, meta.data(),
                              meta.size() * sizeof(std::uint32_t),
                              cudaMemcpyHostToDevice))))) {
        return false;
    }
    const auto* dblocks = static_cast<const std::uint32_t*>(
        dev_tables ? a.dev_blocks : s.blocks);
    const auto* qpos = static_cast<const std::uint32_t*>(
        dev_tables ? a.dev_meta : s.meta);
    const auto* qtab = qpos + a.n_q;
    // A run of queries that share a block table is one sequence's
    // prefill chunk (each sequence has its own offset in the blocks
    // array, so equal offsets mean one sequence): a run of 2 or more
    // takes the flash kernel (i#1254), also when the call holds several
    // sequences (i#1768). Single queries (decode) and runs the flash
    // kernel declines take the two passes below. LOCUS_CUDA_FLASH=0
    // keeps the two passes for all.
    static const bool flash_on = sys::env_flag("LOCUS_CUDA_FLASH", true);
    // The two passes run in query slices whose partials fit the cap
    // (one query at least), so a call never asks for more: two 256-token
    // chunks at 32k with 32 heads would need about 1.1 GB at once.
    const std::size_t per_q = std::size_t{a.n_heads} * chunks *
                              (a.head_dim + 2) * sizeof(float);
    const std::size_t cap = s.part_cap != 0 ? s.part_cap : kPartCap;
    const auto slice_max = static_cast<std::uint32_t>(std::clamp<std::size_t>(
        cap / per_q, 1, a.n_q));
    // The kernels for the mirror's element type: T is float, or __half
    // for an f16 cache's mirror (a.half).
    const auto launch = [&](auto tag) {
        using T = decltype(tag);
        const auto* kv = static_cast<const T*>(a.mirror);
        // Queries [q0, q0 + n) of one sequence through the flash kernel.
        const auto flash = [&](auto kernel, std::uint32_t hd,
                               std::uint32_t q0, std::uint32_t n) {
            const std::uint32_t kt = hd <= 64 ? 32 : 16;
            const std::uint32_t h = kFlashHeads / group * group;
            const std::size_t sh =
                (std::size_t{h} * (hd + 1) + std::size_t{kt} * (hd + 1) +
                 std::size_t{h} * kt + 3 * std::size_t{h}) * sizeof(float);
            if (sh > 48 * 1024) {
                return false;
            }
            const std::uint32_t qt = kFlashHeads / group;
            // The sequence's table starts at its offset in the blocks
            // array (the run's queries share it), as qtab does for the
            // two-pass kernels; the n_blocks check above covers tab + pos
            // / bt.
            kernel<<<dim3(a.n_kv_heads, (n + qt - 1) / qt), kAttendThreads,
                     sh>>>(
                kv, dblocks + meta[a.n_q + q0], a.block_stride, a.layer_off,
                a.v_off, a.block_tokens, a.n_kv_heads * a.head_dim,
                a.kq_scale, qpos + q0, n, group, dq + q0 * a.q_stride,
                a.q_stride, dout + q0 * a.q_stride);
            return true;
        };
        const auto try_flash = [&](std::uint32_t q0, std::uint32_t n) {
            if (!flash_on || n < 2) {
                return false;
            }
            if (a.head_dim == 64) {
                return flash(gqa_attend_flash<T, 64>, 64, q0, n);
            }
            if (a.head_dim == 128) {
                return flash(gqa_attend_flash<T, 128>, 128, q0, n);
            }
            return false;
        };
        // Queries [q0, q0 + n) through the two passes, a slice at a
        // time. The partial sums are grown here, not up front, as the
        // flash kernel never reads them (i#1750); stream order keeps a
        // slice's partials until its combine has read them. A failed
        // grow sends the call to the host path, as before.
        const auto two_pass = [&](std::uint32_t q0, std::uint32_t n) {
            if (!AttendScratch::grow(s.part, s.part_bytes,
                                     std::min(n, slice_max) * per_q)) {
                return false;
            }
            for (std::uint32_t off = 0; off < n; off += slice_max) {
                const std::uint32_t first = q0 + off;
                const std::uint32_t len = std::min(slice_max, n - off);
                const auto partial = [&](auto kernel) {
                    kernel<<<dim3(a.n_kv_heads, len, chunks),
                             kAttendThreads, shared>>>(
                        kv, dblocks, a.block_stride, a.layer_off, a.v_off,
                        a.block_tokens, a.n_kv_heads * a.head_dim,
                        a.head_dim, a.kq_scale, qpos + first, qtab + first,
                        dq + first * a.q_stride, a.q_stride,
                        static_cast<float*>(s.part));
                };
                switch (group) {
                    case 1: partial(gqa_attend_partial<T, 1>); break;
                    case 2: partial(gqa_attend_partial<T, 2>); break;
                    case 3: partial(gqa_attend_partial<T, 3>); break;
                    case 4: partial(gqa_attend_partial<T, 4>); break;
                    case 5: partial(gqa_attend_partial<T, 5>); break;
                    case 6: partial(gqa_attend_partial<T, 6>); break;
                    case 7: partial(gqa_attend_partial<T, 7>); break;
                    case 8: partial(gqa_attend_partial<T, 8>); break;
                    default: return false;  // checked above: host
                }
                gqa_attend_combine<<<dim3(a.n_kv_heads, len),
                                     kAttendThreads>>>(
                    static_cast<const float*>(s.part), a.head_dim, group,
                    qpos + first, chunks, dout + first * a.q_stride,
                    a.q_stride);
            }
            return true;
        };
        // A false return after some flash launches leaves part of dout
        // written; the caller's host path then computes every query and
        // never reads dout, so no mixed result goes out.
        // Runs by adjacency: a sequence whose queries come in two places
        // (A, B, A) is two runs, two flash launches over one table.
        // Consecutive runs the flash kernel does not take are one
        // two-pass range.
        std::uint32_t pend = 0, pend_n = 0;
        for (std::uint32_t i = 0; i < a.n_q;) {
            std::uint32_t j = i + 1;
            while (j < a.n_q && meta[a.n_q + j] == meta[a.n_q + i]) {
                ++j;
            }
            if (try_flash(i, j - i)) {
                if (pend_n != 0 && !two_pass(pend, pend_n)) {
                    return false;
                }
                pend_n = 0;
            } else {
                if (pend_n == 0) {
                    pend = i;
                }
                pend_n += j - i;
            }
            i = j;
        }
        return pend_n == 0 || two_pass(pend, pend_n);
    };
    if (!(a.half ? launch(__half{}) : launch(float{}))) {
        return false;
    }
    if (!cuda_ok(cudaGetLastError())) {
        return false;
    }
    if (a.device_io) {
        return true;  // left on the device; the caller syncs
    }
    // Row by row: the gaps between q_stride rows stay the caller's.
    const std::size_t pitch = a.q_stride * sizeof(float);
    return cuda_ok(cudaMemcpy2D(a.out, pitch, s.out, pitch,
                                width * sizeof(float), a.n_q,
                                cudaMemcpyDeviceToHost));
}

}  // namespace locus::backend
