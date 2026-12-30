// Fallback definitions of the CUDA backend entry points, compiled
// only when the build has no CUDA toolkit (LOCUS_HAS_CUDA unset).
// Keeps registry.cpp linking on non-CUDA hosts: matvec delegates to
// the scalar reference and the backend reports itself unusable.

#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"

#ifndef LOCUS_HAS_CUDA

#include <stdexcept>
#include <string>

namespace locus::backend {

void matvec_cuda(const Mat& w, std::span<const float> x,
                 std::span<float> out) {
    matvec(w, x, out);
}

void matvec_cuda_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out) {
    matvec_q8k(w, x, out);
}

void cuda_prefetch(const Mat&) {}

void cuda_evict(const Mat&) {}

std::size_t cuda_pool_budget() { return 0; }
void cuda_pool_expect(const void*, std::size_t) {}
void cuda_pool_forget(const void*) {}
bool cuda_gemm_tight() { return false; }
void cuda_set_gemm_tight(bool) {}
std::uint64_t cuda_gemm_changes() { return 0; }
bool cuda_prefill_gemm_on() { return false; }
bool cuda_q8_int8_on() { return false; }
CudaF32Activations::CudaF32Activations() : prev_(false) {}
CudaF32Activations::~CudaF32Activations() = default;
bool cuda_quantize_q8_0_act(std::span<const float>, float*, std::int8_t*) {
    return false;
}

void* cuda_kv_mirror_alloc(std::size_t, std::size_t) { return nullptr; }

bool cuda_kv_mirror_store(void*, std::size_t, const void*, std::size_t) {
    return false;
}

bool cuda_kv_mirror_load(const void*, std::size_t, void*, std::size_t) {
    return false;
}

void cuda_kv_mirror_free(void*) {}
bool cuda_kv_mirror_commit(void*, std::size_t, std::size_t) {
    return false;
}
std::size_t cuda_kv_mirror_backed(const void*) { return 0; }

bool cuda_kv_attend(const KvAttend&) { return false; }
std::size_t cuda_attend_part_bytes() { return 0; }
std::size_t cuda_attend_io_bytes() { return 0; }
void cuda_attend_set_part_cap(std::size_t) {}

float* cuda_dev_alloc(std::size_t) { return nullptr; }
void cuda_dev_free(float*) {}
bool cuda_dev_upload(float*, const float*, std::size_t) { return false; }
bool cuda_dev_download(float*, const float*, std::size_t) { return false; }
const float* cuda_dev_const(const float*, std::size_t) { return nullptr; }
std::size_t cuda_dev_const_arena_bytes() { return 0; }
bool cuda_dev_matvec(const Mat&, const float*, float*) { return false; }
bool cuda_dev_matvec_batch(const Mat&, const float*, float*, std::uint32_t,
                           float*) {
    return false;
}
bool cuda_dev_rmsnorm(const float*, const float*, float, float*,
                      std::uint32_t, std::uint32_t) {
    return false;
}
bool cuda_dev_rope(float*, const float*, std::uint32_t, std::uint32_t,
                   std::size_t, std::uint32_t, bool) {
    return false;
}
bool cuda_dev_silu_mul(float*, const float*, std::size_t) { return false; }
bool cuda_dev_add(float*, const float*, std::size_t) { return false; }
bool cuda_dev_add_rows(float*, const float*, std::size_t, std::uint32_t) {
    return false;
}
void* cuda_dev_alloc_bytes(std::size_t) { return nullptr; }
void cuda_dev_free_bytes(void*) {}
bool cuda_dev_upload_bytes(void*, const void*, std::size_t) { return false; }
bool cuda_dev_kv_scatter(const float*, const float*, std::uint32_t,
                         std::uint32_t, const std::uint64_t*, std::size_t,
                         std::size_t, void*, bool, float*, std::size_t,
                         std::size_t) {
    return false;
}
bool cuda_dev_finish() { return false; }
void* cuda_prof_open(const char*) { return nullptr; }
void cuda_prof_close(void*) {}
std::size_t cuda_prof_pending() { return 0; }

void matvec_batch_cuda(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n) {
    matvec_batch_scalar(w, x_batch, out_batch, n);
}

bool cuda_attention(std::span<const float>, std::uint32_t,
                    std::span<const float>, std::span<const float>,
                    std::uint32_t, std::uint32_t, std::uint32_t,
                    std::span<float>) {
    return false;
}

void cuda_linear_tokens(const Mat& w, std::span<const float> x,
                        std::uint32_t n, std::span<float> out) {
    for (std::uint32_t t = 0; t < n; ++t) {
        matvec(w, x.subspan(std::size_t{t} * w.cols, w.cols),
               out.subspan(std::size_t{t} * w.rows, w.rows));
    }
}

bool cuda_backend_usable() { return false; }
bool cuda_gemm_takes(gguf::TensorType) { return false; }

std::string cuda_device_name() { return ""; }

void cuda_set_device(int ordinal) {
    // Fail loud: a GPU executor was requested on a build with no CUDA
    // toolkit. Never silently fall back to the CPU (i#24 inc 4).
    throw std::runtime_error(
        "cannot select CUDA device " + std::to_string(ordinal) +
        ": this is a non-CUDA build");
}

void cuda_pool_reset() {}
bool cuda_scratch_trim() { return false; }

void cuda_pool_set_upload_hook(bool (*)(const void*)) {}

std::pair<std::size_t, std::size_t> cuda_pool_resident() { return {0, 0}; }

void cuda_pool_set_budget(std::size_t) {}

std::uint64_t cuda_pool_uploaded() { return 0; }

bool cuda_pool_register(const void*, std::size_t) { return false; }

void cuda_pool_unregister(const void*, std::size_t) {}

std::uint64_t cuda_pool_unpooled() { return 0; }

std::size_t cuda_free_bytes() { return 0; }

void conv1d_cuda(std::span<const float> in, std::uint32_t in_ch,
                 std::uint32_t in_len, std::span<const float> weight,
                 std::uint32_t out_ch, std::uint32_t k,
                 std::span<const float> bias, std::uint32_t stride,
                 std::uint32_t dilation, std::uint32_t pad,
                 std::uint32_t groups, std::span<float> out) {
    conv1d(in, in_ch, in_len, weight, out_ch, k, bias, stride, dilation,
           pad, groups, out);
}

void conv1d_transpose_cuda(std::span<const float> in,
                           std::uint32_t in_ch, std::uint32_t in_len,
                           std::span<const float> weight,
                           std::uint32_t out_ch, std::uint32_t k,
                           std::span<const float> bias,
                           std::uint32_t stride, std::uint32_t dilation,
                           std::uint32_t pad, std::uint32_t groups,
                           std::span<float> out) {
    conv1d_transpose(in, in_ch, in_len, weight, out_ch, k, bias, stride,
                     dilation, pad, groups, out);
}

void snake1d_cuda(std::span<float> x, std::uint32_t ch,
                  std::uint32_t len, std::span<const float> alpha,
                  float eps) {
    snake1d(x, ch, len, alpha, eps);
}

void conv2d_cuda(std::span<const float> in, std::uint32_t in_ch,
                 std::uint32_t in_h, std::uint32_t in_w,
                 std::span<const float> weight, std::uint32_t out_ch,
                 std::uint32_t kh, std::uint32_t kw,
                 std::span<const float> bias, std::uint32_t stride,
                 std::uint32_t pad, std::uint32_t groups,
                 std::span<float> out) {
    conv2d_check_args(in, in_ch, in_h, in_w, weight, out_ch, kh, kw, bias,
                      stride, pad, groups, out);
    // The threaded host conv (i#1659), not the one-core scalar one.
    conv2d_mt(in, in_ch, in_h, in_w, weight, out_ch, kh, kw, bias, stride,
              pad, groups, out);
}

// CudaSeq without CUDA: unusable, so the constructor throws and the
// ops are never reached.
struct CudaSeq::Impl {};

bool CudaSeq::available() { return false; }
CudaSeq::CudaSeq() {
    throw std::runtime_error("CudaSeq: CUDA is not built");
}
CudaSeq::~CudaSeq() = default;
void CudaSeq::reserve(Slot, std::size_t) {}
void CudaSeq::write(Slot, std::size_t, std::span<const float>) {}
void CudaSeq::read(Slot, std::size_t, std::span<float>) {}
void CudaSeq::flush() {}
void CudaSeq::linear(const Mat&, std::span<const float>, Rows, Rows,
                     std::uint32_t) {}
void CudaSeq::linear_add(const Mat&, Rows, Rows, std::uint32_t, float) {}
void CudaSeq::ln_mod(Rows, Rows, std::uint32_t, std::uint32_t, Slot,
                     std::uint32_t, std::uint32_t, float) {}
void CudaSeq::rms_norm(Rows, Rows, std::uint32_t, std::uint32_t, Slot,
                       std::uint32_t, std::uint32_t, float) {}
void CudaSeq::head_norm_rope(Rows, std::uint32_t, std::uint32_t,
                             std::uint32_t, std::span<const float>, Slot,
                             Slot, std::uint32_t, float, bool) {}
void CudaSeq::attention(Rows, Rows, Rows, Rows, std::uint32_t,
                        std::uint32_t, std::uint32_t, Slot, Slot, Slot) {}
void CudaSeq::cross_attention(Rows, std::uint32_t, Rows, Rows,
                              std::uint32_t, Rows, std::uint32_t,
                              std::uint32_t, Slot, Slot, Slot) {}
void CudaSeq::gelu_tanh(Rows, std::uint32_t, std::uint32_t) {}
void CudaSeq::gelu_erf(Rows, std::uint32_t, std::uint32_t) {}
void CudaSeq::swiglu(Rows, Rows, std::uint32_t, std::uint32_t) {}
void CudaSeq::layer_norm(Rows, Rows, std::uint32_t, std::uint32_t,
                         std::span<const float>, std::span<const float>,
                         float) {}
void CudaSeq::add(Rows, Rows, std::uint32_t, std::uint32_t) {}
void CudaSeq::gated_add(Rows, Rows, std::uint32_t, std::uint32_t, Slot,
                        std::uint32_t) {}

}  // namespace locus::backend

#endif  // !LOCUS_HAS_CUDA
