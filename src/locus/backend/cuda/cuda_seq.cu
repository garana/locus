// CudaSeq (i#1608): the image transformers' op sequence on CUDA, with
// the interface of VulkanSeq and metal::Seq. Activations stay in device
// slots between ops; the matmuls run the CUDA matvec kernels through
// cuda_dev_matvec_batch (the weight pool, the prefill GEMM where it
// applies), and the norms, RoPE and elementwise ops are kernels here.

#include "locus/backend/cuda/cuda_common.cuh"
#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/thread_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace locus::backend {

using namespace cuda_detail;

namespace {

constexpr unsigned kThreads = 256;

/** @returns Blocks of kThreads covering n items, capped (the kernels
 *  loop over the rest). */
unsigned blocks(std::size_t n) {
    return static_cast<unsigned>(
        std::clamp<std::size_t>((n + kThreads - 1) / kThreads, 1, 65535));
}

/** The sum of v over the block (blockDim.x a multiple of 32, at most
 *  1024); every thread gets it. sh holds 32 floats. */
__device__ float block_sum(float v, float* sh) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < blockDim.x / 32 ? sh[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
        }
        if (lane == 0) {
            sh[0] = v;
        }
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();  // sh is free for the next call
    return r;
}

/** Copies n rows of cols floats, stride apart, to packed rows. */
__global__ void seq_gather_kernel(const float* __restrict__ src,
                                  std::uint32_t stride, float* __restrict__ dst,
                                  std::uint32_t cols) {
    const std::uint32_t t = blockIdx.y;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cols;
         i += gridDim.x * blockDim.x) {
        dst[std::size_t{t} * cols + i] = src[std::size_t{t} * stride + i];
    }
}

/** out[t * ostride + r] = (acc ? out : 0) + alpha * tmp[t * rows + r]
 *  (+ bias[r]); tmp may be out itself when ostride is rows. */
__global__ void seq_store_kernel(const float* tmp, std::uint32_t rows,
                                 float* out, std::uint32_t ostride,
                                 const float* __restrict__ bias, float alpha,
                                 bool acc) {
    const std::uint32_t t = blockIdx.y;
    for (std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows;
         r += gridDim.x * blockDim.x) {
        float v = alpha * tmp[std::size_t{t} * rows + r];
        if (bias != nullptr) {
            v += bias[r];
        }
        float& o = out[std::size_t{t} * ostride + r];
        o = acc ? o + v : v;
    }
}

/**
 * One block per row of width d: LayerNorm without affine (rms false:
 * mean and variance, two passes) or an RMS norm (rms true), then
 * out = n(x) * (sc_add + sc[i]) + sh[i]. x and out may be the same
 * rows: a thread writes only the elements it read.
 */
__global__ void seq_norm_kernel(const float* x, std::uint32_t xs, float* out,
                                std::uint32_t os, std::uint32_t d,
                                const float* __restrict__ sc, float sc_add,
                                const float* __restrict__ sh, float eps,
                                bool rms) {
    __shared__ float part[32];
    const float* xr = x + std::size_t{blockIdx.x} * xs;
    float* orow = out + std::size_t{blockIdx.x} * os;
    float mean = 0.0f;
    if (!rms) {
        float s = 0.0f;
        for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            s += xr[i];
        }
        mean = block_sum(s, part) / static_cast<float>(d);
    }
    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float c = xr[i] - mean;
        ss += c * c;
    }
    const float inv =
        1.0f / sqrtf(block_sum(ss, part) / static_cast<float>(d) + eps);
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        orow[i] = (xr[i] - mean) * inv * (sc_add + sc[i]) + sh[i];
    }
}

/**
 * One block per (token, head): an RMS norm over the head's hd floats
 * times norm, then RoPE of pair (2 p, 2 p + 1), or (p, p + hd / 2) with
 * half, by the angle at row row0 + t of the cosine and sine tables (hd
 * floats a row). In place: each thread reads and writes its own pairs.
 */
__global__ void seq_head_norm_rope_kernel(
    float* x, std::uint32_t xs, std::uint32_t heads, std::uint32_t hd,
    const float* __restrict__ norm, const float* __restrict__ cs,
    const float* __restrict__ sn, std::uint32_t row0, float eps, bool half) {
    __shared__ float part[32];
    const std::uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads;
    float* xr = x + std::size_t{t} * xs + std::size_t{h} * hd;
    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        ss += xr[i] * xr[i];
    }
    const float inv =
        1.0f / sqrtf(block_sum(ss, part) / static_cast<float>(hd) + eps);
    const std::size_t tab = std::size_t{row0 + t} * hd;
    for (std::uint32_t p = threadIdx.x; p < hd / 2; p += blockDim.x) {
        const std::uint32_t i0 = half ? p : 2 * p;
        const std::uint32_t i1 = half ? p + hd / 2 : 2 * p + 1;
        const float a = xr[i0] * inv * norm[i0];
        const float b = xr[i1] * inv * norm[i1];
        xr[i0] = a * cs[tab + i0] - b * sn[tab + i0];
        xr[i1] = b * cs[tab + i1] + a * sn[tab + i1];
    }
}

/** The max of v over the block, as block_sum. */
__device__ float block_max(float v, float* sh) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < blockDim.x / 32 ? sh[lane] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        }
        if (lane == 0) {
            sh[0] = v;
        }
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

/** Softmax in place over each block's row of w (already scaled)
 *  scores. */
__global__ void seq_softmax_kernel(float* s, std::uint32_t w) {
    __shared__ float part[32];
    float* r = s + std::size_t{blockIdx.x} * w;
    float mx = -INFINITY;
    for (std::uint32_t i = threadIdx.x; i < w; i += blockDim.x) {
        mx = fmaxf(mx, r[i]);
    }
    mx = block_max(mx, part);
    float sum = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < w; i += blockDim.x) {
        const float e = expf(r[i] - mx);
        r[i] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum, part);
    for (std::uint32_t i = threadIdx.x; i < w; i += blockDim.x) {
        r[i] *= inv;
    }
}

/** The largest head the warp attention kernel holds (8 floats a lane). */
constexpr std::uint32_t kAttnHdMax = 256;

/**
 * Attention without cuBLAS: one warp per (query, head) walks the keys
 * with an online softmax; lane l holds head elements l, l + 32, ...
 * (hd at most kAttnHdMax).
 */
__global__ void seq_attn_warp_kernel(
    const float* __restrict__ q, std::uint32_t qs,
    const float* __restrict__ k, std::uint32_t ks,
    const float* __restrict__ v, std::uint32_t vs, float* __restrict__ o,
    std::uint32_t os, std::uint32_t n_q, std::uint32_t n_kv,
    std::uint32_t heads, std::uint32_t hd, float scale) {
    constexpr int kPer = kAttnHdMax / 32;
    const std::size_t id =
        (std::size_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32;
    if (id >= std::size_t{n_q} * heads) {
        return;  // the whole warp: id is the same for its lanes
    }
    const unsigned lane = threadIdx.x % 32;
    const std::size_t t = id / heads, h = id % heads;
    float qv[kPer], acc[kPer];
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t i = lane + 32u * j;
        qv[j] = i < hd ? q[t * qs + h * hd + i] * scale : 0.0f;
        acc[j] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (std::uint32_t key = 0; key < n_kv; ++key) {
        const float* kr = k + std::size_t{key} * ks + h * hd;
        float dot = 0.0f;
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t i = lane + 32u * j;
            if (i < hd) {
                dot += qv[j] * kr[i];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float mn = fmaxf(m, dot);
        const float c = expf(m - mn), p = expf(dot - mn);
        l = l * c + p;
        const float* vr = v + std::size_t{key} * vs + h * hd;
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t i = lane + 32u * j;
            if (i < hd) {
                acc[j] = acc[j] * c + p * vr[i];
            }
        }
        m = mn;
    }
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t i = lane + 32u * j;
        if (i < hd) {
            o[t * os + h * hd + i] = acc[j] / l;
        }
    }
}

/** @returns false when LOCUS_CUDA_ATTN_GEMM=0 asks for the warp
 *  kernel (tests compare the two). */
bool attn_gemm_enabled() {
    return sys::env_flag("LOCUS_CUDA_ATTN_GEMM", true);
}

/** @returns The score floats one block of queries may use: 64 MB, or
 *  LOCUS_CUDA_ATTN_SCORE_FLOATS (tests split the queries with it). */
std::size_t score_floats() {
    const std::size_t v = sys::env_u64("LOCUS_CUDA_ATTN_SCORE_FLOATS", 0);
    return v != 0 ? v : std::size_t{1} << 24;
}

enum class Elem : int { kGeluTanh, kGeluErf, kSwiglu, kGatedAdd };

/** An elementwise op in place on x's n rows of width d (y and gate as
 *  the op needs them; a null gate is an add). */
__global__ void seq_elem_kernel(float* x, std::uint32_t xs,
                                const float* __restrict__ y, std::uint32_t ys,
                                const float* __restrict__ gate,
                                std::uint32_t n, std::uint32_t d, Elem op) {
    const std::size_t total = std::size_t{n} * d;
    for (std::size_t k = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
         k < total; k += std::size_t{gridDim.x} * blockDim.x) {
        const std::size_t t = k / d, i = k % d;
        float& v = x[t * xs + i];
        switch (op) {
            case Elem::kGeluTanh: {
                const float u =
                    0.7978845608028654f * (v + 0.044715f * v * v * v);
                v = 0.5f * v * (1.0f + tanhf(u));
                break;
            }
            case Elem::kGeluErf:
                v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
                break;
            case Elem::kSwiglu:
                v = v / (1.0f + expf(-v)) * y[t * ys + i];
                break;
            case Elem::kGatedAdd:
                v = gate != nullptr ? v + gate[i] * y[t * ys + i]
                                    : v + y[t * ys + i];
                break;
        }
    }
}

/** Throws std::runtime_error naming `what` when ok is false. */
void check(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(std::string("CudaSeq: ") + what +
                                 " failed");
    }
}

/** A grown device buffer of floats (contents dropped on growth). */
struct DevFloats {
    float* p = nullptr;
    std::size_t cap = 0;

    float* get(std::size_t n) {
        if (n > cap) {
            release();
            p = cuda_dev_alloc(n);  // makes room in the pool (i#1662)
            check(p != nullptr, "device allocation");
            cap = n;
        }
        return p;
    }

    void release() {
        if (p != nullptr) {
            cuda_dev_free(p);  // cudaFree waits for queued users
        }
        p = nullptr;
        cap = 0;
    }
};

}  // namespace

struct CudaSeq::Impl {
    /** Q8_0 on f32 activations for the Seq's life (the image models'
     *  outliers; LOCUS_CUDA_Q8_INT8 is for the LLMs). The Seq runs on
     *  one thread, the one that made it, so the thread-local scope holds
     *  for every op. */
    CudaF32Activations f32_act;
    DevFloats slots[kSlots];
    /** Packed x rows, a matmul's output before its strided store, and
     *  the batch kernel's scratch. */
    DevFloats tmp_x, tmp_out, scratch;
    /** This batch's biases and norm weights. */
    DevFloats consts;
    std::size_t consts_used = 0;

    float* slot(Slot s) {
        if (s >= kSlots || slots[s].cap == 0) {
            throw std::invalid_argument("CudaSeq: slot not reserved");
        }
        return slots[s].p;
    }

    /** @returns The first of r's n rows of width w; throws when the last
     *  row ends past the slot. */
    float* rows(Rows r, std::uint32_t n, std::uint32_t w) {
        float* p = slot(r.slot);
        const std::size_t end =
            n == 0 ? 0
                   : r.off + std::size_t{n - 1} * r.stride + std::size_t{w};
        if (end > slots[r.slot].cap) {
            throw std::invalid_argument("CudaSeq: rows past the slot");
        }
        return p + r.off;
    }

    /** Copies v to this batch's constants; @returns its device copy. A
     *  full buffer is freed (cudaFree waits for its readers) for a
     *  bigger one, so an op makes one put and launches before the
     *  next. */
    const float* put(std::span<const float> v) {
        if (consts_used + v.size() > consts.cap) {
            consts.get(std::max(v.size(), 2 * consts.cap + (1u << 16)));
            consts_used = 0;
        }
        float* d = consts.p + consts_used;
        check(cuda_dev_upload(d, v.data(), v.size()), "constant upload");
        consts_used += (v.size() + 63) & ~std::size_t{63};
        return d;
    }

    /** out[t] = (acc ? out[t] : 0) + alpha * w x[t] (+ b) for n rows. */
    void linear(const Mat& w, std::span<const float> b, Rows x, Rows out,
                std::uint32_t n, float alpha, bool acc);

    void finish() {
        check(cuda_dev_finish(), "synchronize");
        consts_used = 0;
    }
};

void CudaSeq::Impl::linear(const Mat& w, std::span<const float> b, Rows x,
                           Rows out, std::uint32_t n, float alpha, bool acc) {
    if (n == 0) {
        return;
    }
    const float* dx = rows(x, n, w.cols);
    float* dout = rows(out, n, w.rows);
    const float* db = b.empty() ? nullptr : put(b);
    if (x.stride != w.cols) {
        float* px = tmp_x.get(std::size_t{n} * w.cols);
        seq_gather_kernel<<<dim3(blocks(w.cols), n), kThreads>>>(
            dx, x.stride, px, w.cols);
        check(cuda_ok(cudaGetLastError()), "gather");
        dx = px;
    }
    // The matmul writes packed rows: straight into out when out is
    // packed and nothing accumulates, else into tmp_out.
    const bool direct = !acc && out.stride == w.rows;
    float* dst = direct ? dout : tmp_out.get(std::size_t{n} * w.rows);
    float* scr = scratch.get(std::size_t{w.rows} * std::min(n, 32u));
    if (!cuda_dev_matvec_batch(w, dx, dst, n, scr)) {
        // No device kernel or room for w: the CPU engine's batched
        // kernel (best_backend), on slices of the tokens across the
        // thread pool the CPU convs use (i#1662: the scalar matvec on
        // one thread ran a 12B DiT step for tens of minutes). The image
        // forward calls this from its request thread, not a pool task.
        finish();
        std::vector<float> hx(std::size_t{n} * w.cols);
        std::vector<float> ho(std::size_t{n} * w.rows);
        check(cuda_dev_download(hx.data(), dx, hx.size()), "download");
        const auto batch = best_backend().ops.matvec_batch;
        auto& pool = sys::ThreadPool::instance();
        const std::size_t parts = std::min<std::size_t>(n, pool.parallelism());
        pool.parallel_for(parts, [&](std::size_t p) {
            const std::size_t t0 = n * p / parts, t1 = n * (p + 1) / parts;
            const std::size_t m = t1 - t0;
            // matvec_batch writes row-major (row r, token j at r * m +
            // j); ho is token-major, as the device rows are.
            std::vector<float> rm(m * w.rows);
            batch(w, {hx.data() + t0 * w.cols, m * w.cols}, rm,
                  static_cast<std::uint32_t>(m));
            for (std::size_t r = 0; r < w.rows; ++r) {
                for (std::size_t j = 0; j < m; ++j) {
                    ho[(t0 + j) * w.rows + r] = rm[r * m + j];
                }
            }
        });
        check(cuda_dev_upload(dst, ho.data(), ho.size()), "upload");
        if (db != nullptr) {
            db = put(b);  // finish() reset the constants
        }
    }
    if (!direct || db != nullptr || alpha != 1.0f) {
        seq_store_kernel<<<dim3(blocks(w.rows), n), kThreads>>>(
            dst, w.rows, dout, out.stride, db, alpha, acc);
        check(cuda_ok(cudaGetLastError()), "store");
    }
}

bool CudaSeq::available() { return cuda_backend_usable(); }

CudaSeq::CudaSeq() {
    if (!cuda_backend_usable()) {
        throw std::runtime_error("CudaSeq: CUDA is not usable");
    }
    ensure_device();
    im_ = std::make_unique<Impl>();
}

CudaSeq::~CudaSeq() {
    cuda_dev_finish();  // unpin this step's weights
    for (auto& s : im_->slots) {
        s.release();
    }
    im_->tmp_x.release();
    im_->tmp_out.release();
    im_->scratch.release();
    im_->consts.release();
}

void CudaSeq::reserve(Slot s, std::size_t n) {
    if (s >= kSlots || n == 0) {
        throw std::invalid_argument("CudaSeq: bad slot or size");
    }
    im_->slots[s].get(n);
}

void CudaSeq::write(Slot s, std::size_t off, std::span<const float> v) {
    float* p = im_->slot(s);
    if (off + v.size() > im_->slots[s].cap) {
        throw std::invalid_argument("CudaSeq: write past the slot");
    }
    flush();
    check(cuda_dev_upload(p + off, v.data(), v.size()), "write");
}

void CudaSeq::read(Slot s, std::size_t off, std::span<float> out) {
    const float* p = im_->slot(s);
    if (off + out.size() > im_->slots[s].cap) {
        throw std::invalid_argument("CudaSeq: read past the slot");
    }
    flush();
    check(cuda_dev_download(out.data(), p + off, out.size()), "read");
}

void CudaSeq::flush() { im_->finish(); }

void CudaSeq::linear(const Mat& w, std::span<const float> b, Rows x,
                     Rows out, std::uint32_t n) {
    if (!b.empty() && b.size() != w.rows) {
        throw std::invalid_argument("CudaSeq::linear: bias size");
    }
    im_->linear(w, b, x, out, n, 1.0f, false);
}

void CudaSeq::linear_add(const Mat& w, Rows x, Rows out, std::uint32_t n,
                         float scale) {
    im_->linear(w, {}, x, out, n, scale, true);
}

void CudaSeq::ln_mod(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                     Slot mod, std::uint32_t shift_off,
                     std::uint32_t scale_off, float eps) {
    if (n == 0) {
        return;
    }
    const float* m = im_->rows(Rows{mod, 0, 0}, 1,
                               std::max(shift_off, scale_off) + d);
    seq_norm_kernel<<<n, kThreads>>>(im_->rows(x, n, d), x.stride,
                                     im_->rows(out, n, d), out.stride, d,
                                     m + scale_off, 1.0f, m + shift_off, eps,
                                     false);
    check(cuda_ok(cudaGetLastError()), "ln_mod");
}

void CudaSeq::rms_norm(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                       Slot m, std::uint32_t shift_off,
                       std::uint32_t scale_off, float eps) {
    if (n == 0) {
        return;
    }
    const float* mp =
        im_->rows(Rows{m, 0, 0}, 1, std::max(shift_off, scale_off) + d);
    seq_norm_kernel<<<n, kThreads>>>(im_->rows(x, n, d), x.stride,
                                     im_->rows(out, n, d), out.stride, d,
                                     mp + scale_off, 0.0f, mp + shift_off,
                                     eps, true);
    check(cuda_ok(cudaGetLastError()), "rms_norm");
}

void CudaSeq::layer_norm(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                         std::span<const float> w, std::span<const float> b,
                         float eps) {
    if (w.size() != d || b.size() != d) {
        throw std::invalid_argument("CudaSeq::layer_norm: w / b size");
    }
    if (n == 0) {
        return;
    }
    // One put: a second could grow (free) the buffer the first used.
    std::vector<float> wb(std::size_t{2} * d);
    std::copy(w.begin(), w.end(), wb.begin());
    std::copy(b.begin(), b.end(), wb.begin() + d);
    const float* dw = im_->put(wb);
    seq_norm_kernel<<<n, kThreads>>>(im_->rows(x, n, d), x.stride,
                                     im_->rows(out, n, d), out.stride, d, dw,
                                     0.0f, dw + d, eps, false);
    check(cuda_ok(cudaGetLastError()), "layer_norm");
}

void CudaSeq::head_norm_rope(Rows x, std::uint32_t n, std::uint32_t heads,
                             std::uint32_t hd, std::span<const float> norm,
                             Slot cos_s, Slot sin_s, std::uint32_t rope_row0,
                             float eps, bool rotate_half) {
    if (norm.size() != hd || hd % 2 != 0) {
        throw std::invalid_argument("CudaSeq::head_norm_rope: norm size");
    }
    if (n == 0 || heads == 0) {
        return;
    }
    const std::uint32_t table = rope_row0 + n;
    const float* cs = im_->rows(Rows{cos_s, 0, hd}, table, hd);
    const float* sn = im_->rows(Rows{sin_s, 0, hd}, table, hd);
    const float* dn = im_->put(norm);
    seq_head_norm_rope_kernel<<<n * heads, 128>>>(
        im_->rows(x, n, heads * hd), x.stride, heads, hd, dn, cs, sn,
        rope_row0, eps, rotate_half);
    check(cuda_ok(cudaGetLastError()), "head_norm_rope");
}

void CudaSeq::attention(Rows q, Rows k, Rows v, Rows out, std::uint32_t n,
                        std::uint32_t heads, std::uint32_t hd, Slot kh,
                        Slot vt, Slot scores) {
    cross_attention(q, n, k, v, n, out, heads, hd, kh, vt, scores);
}

void CudaSeq::cross_attention(Rows q, std::uint32_t n_q, Rows k, Rows v,
                              std::uint32_t n_kv, Rows out,
                              std::uint32_t heads, std::uint32_t hd, Slot kh,
                              Slot vt, Slot scores) {
    (void)kh, (void)vt;
    if (n_q == 0 || n_kv == 0 || heads == 0 || hd == 0 || hd > kAttnHdMax) {
        throw std::invalid_argument("CudaSeq::attention: bad sizes");
    }
    const std::uint32_t width = heads * hd;
    const float* qp = im_->rows(q, n_q, width);
    const float* kp = im_->rows(k, n_kv, width);
    const float* vp = im_->rows(v, n_kv, width);
    float* op = im_->rows(out, n_q, width);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    if (attn_gemm_enabled()) {
        // Per head h (batch entry h, every operand hd floats further):
        // S = K_h Q_h^T column-major is the token-major score rows
        // [h][t][j] (n_kv long); then out_h^T = V_h^T P^T writes the
        // token-major out rows.
        const std::size_t row = std::size_t{heads} * n_kv;
        const auto mb = static_cast<std::uint32_t>(
            std::clamp<std::size_t>(score_floats() / row, 1, n_q));
        reserve(scores, row * mb);
        float* sp = im_->slot(scores);
        const int ihd = static_cast<int>(hd), ikv = static_cast<int>(n_kv);
        for (std::uint32_t t0 = 0; t0 < n_q; t0 += mb) {
            const std::uint32_t m = std::min(mb, n_q - t0);
            const long long sstride = static_cast<long long>(m) * n_kv;
            const bool ok = sgemm_strided_batched(
                true, false, ikv, static_cast<int>(m), ihd, scale, kp,
                static_cast<int>(k.stride), hd,
                qp + std::size_t{t0} * q.stride, static_cast<int>(q.stride),
                hd, 0.0f, sp, ikv, sstride, static_cast<int>(heads));
            if (!ok && t0 == 0) {
                break;  // no cuBLAS: the warp kernel below
            }
            check(ok, "attention scores");
            seq_softmax_kernel<<<heads * m, kThreads>>>(sp, n_kv);
            check(cuda_ok(cudaGetLastError()), "attention softmax");
            check(sgemm_strided_batched(
                      false, false, ihd, static_cast<int>(m), ikv, 1.0f, vp,
                      static_cast<int>(v.stride), hd, sp, ikv, sstride, 0.0f,
                      op + std::size_t{t0} * out.stride,
                      static_cast<int>(out.stride), hd,
                      static_cast<int>(heads)),
                  "attention output");
            if (t0 + m == n_q) {
                return;
            }
        }
    }
    const std::size_t threads = std::size_t{n_q} * heads * 32;
    seq_attn_warp_kernel<<<static_cast<unsigned>((threads + kThreads - 1) /
                                                 kThreads),
                           kThreads>>>(qp, q.stride, kp, k.stride, vp,
                                       v.stride, op, out.stride, n_q, n_kv,
                                       heads, hd, scale);
    check(cuda_ok(cudaGetLastError()), "attention");
}

void CudaSeq::gelu_tanh(Rows x, std::uint32_t n, std::uint32_t d) {
    seq_elem_kernel<<<blocks(std::size_t{n} * d), kThreads>>>(
        im_->rows(x, n, d), x.stride, nullptr, 0, nullptr, n, d,
        Elem::kGeluTanh);
    check(cuda_ok(cudaGetLastError()), "gelu_tanh");
}

void CudaSeq::gelu_erf(Rows x, std::uint32_t n, std::uint32_t d) {
    seq_elem_kernel<<<blocks(std::size_t{n} * d), kThreads>>>(
        im_->rows(x, n, d), x.stride, nullptr, 0, nullptr, n, d,
        Elem::kGeluErf);
    check(cuda_ok(cudaGetLastError()), "gelu_erf");
}

void CudaSeq::swiglu(Rows x, Rows y, std::uint32_t n, std::uint32_t d) {
    seq_elem_kernel<<<blocks(std::size_t{n} * d), kThreads>>>(
        im_->rows(x, n, d), x.stride, im_->rows(y, n, d), y.stride, nullptr,
        n, d, Elem::kSwiglu);
    check(cuda_ok(cudaGetLastError()), "swiglu");
}

void CudaSeq::add(Rows x, Rows y, std::uint32_t n, std::uint32_t d) {
    seq_elem_kernel<<<blocks(std::size_t{n} * d), kThreads>>>(
        im_->rows(x, n, d), x.stride, im_->rows(y, n, d), y.stride, nullptr,
        n, d, Elem::kGatedAdd);
    check(cuda_ok(cudaGetLastError()), "add");
}

void CudaSeq::gated_add(Rows x, Rows y, std::uint32_t n, std::uint32_t d,
                        Slot gate_s, std::uint32_t gate_off) {
    const float* g = im_->rows(Rows{gate_s, gate_off, 0}, 1, d);
    seq_elem_kernel<<<blocks(std::size_t{n} * d), kThreads>>>(
        im_->rows(x, n, d), x.stride, im_->rows(y, n, d), y.stride, g, n, d,
        Elem::kGatedAdd);
    check(cuda_ok(cudaGetLastError()), "gated_add");
}

bool cuda_attention(std::span<const float> q, std::uint32_t nq,
                    std::span<const float> k, std::span<const float> v,
                    std::uint32_t nk, std::uint32_t heads, std::uint32_t hd,
                    std::span<float> out) {
    const std::size_t w = std::size_t{heads} * hd;
    if (q.size() < nq * w || k.size() < nk * w || v.size() < nk * w ||
        out.size() < nq * w) {
        throw std::invalid_argument("cuda_attention: short span");
    }
    if (nq == 0 || nk == 0 || heads == 0 || hd == 0 || hd > kAttnHdMax ||
        !CudaSeq::available()) {
        return false;
    }
    // Slots 0 to 3: q, k, v, out; slot 4 the score rows, which
    // cross_attention sizes and fills a block of queries at a time. A
    // CUDA error (out of memory) gives false, so the caller's CPU path
    // writes all of out, not a failed request. Each call makes and frees
    // its slots; the bench "dense attention cpu vs cuda" weighs that.
    try {
        CudaSeq seq;
        const auto width = static_cast<std::uint32_t>(w);
        seq.reserve(0, nq * w);
        seq.reserve(1, nk * w);
        seq.reserve(2, nk * w);
        seq.reserve(3, nq * w);
        seq.write(0, 0, q.first(nq * w));
        seq.write(1, 0, k.first(nk * w));
        seq.write(2, 0, v.first(nk * w));
        seq.cross_attention({0, 0, width}, nq, {1, 0, width}, {2, 0, width},
                            nk, {3, 0, width}, heads, hd, 5, 6, 4);
        seq.read(3, 0, out.first(nq * w));
    } catch (const std::runtime_error&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;  // host memory for a slot: the CPU path too
    }
    return true;
}

}  // namespace locus::backend
