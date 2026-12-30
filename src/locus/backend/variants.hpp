#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/pool_claim.hpp"

namespace locus::backend {

struct KvAttend;  // registry.hpp

#if defined(__aarch64__)
/**
 * NEON-vectorized matvec: F32 and Q8_0 rows use NEON inner loops;
 * other weight types delegate to the scalar reference.
 */
void matvec_neon(const Mat& w, std::span<const float> x,
                 std::span<float> out);

/**
 * NEON 8-bit activation matvec (R16): quantizes x once (Q8_K for Q4_K
 * / Q6_K rows, Q8_0 for block-32 rows) and integer-dots it with the
 * weights. Q4_K / Q6_K use matvec_batch_neon_q8k's kernels with one
 * token (exact integers per block, one float step per block), so a
 * token's value is the same alone or in a batch, and within f32
 * rounding of scalar matvec_q8k. Block-32 rows are bit-identical to
 * the scalar dot. Other types delegate to scalar matvec_q8k.
 */
void matvec_neon_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);

/**
 * NEON register-blocked batched matvec (R11, Ops::matvec_batch):
 * applies w to all n token vectors in x_batch (token-major, token t
 * at t*w.cols) into out_batch (row-major, out[r*n + t]). Q4_K and
 * Q6_K rows are weight-stationary -- each weight block is read and
 * dequantized ONCE, then FMA'd into all n token accumulators, so
 * weight DRAM traffic drops ~n-fold vs n matvec() calls. F32 / BF16 /
 * F16 use 2-row x 4-token tiles; these are byte-identical to n
 * matvec_neon() calls. Q8_0 and IQ1_S go per token. The other types,
 * when n > 1, dequantize row blocks to f32 for the F32 tiles (i#1684),
 * which is close to the per-token result but not bit-equal.
 * Single-threaded: the model row-slices and calls this per slice.
 */
void matvec_batch_neon(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch,
                       std::uint32_t n);

/**
 * matvec_neon_q8k on n tokens (Ops::matvec_q8k_batch): token-major
 * x_batch, row-major out_batch (out[r*n + t]). Each token is quantized
 * once, then each weight row is dotted against four tokens at a time
 * while it is in cache. Byte-identical to n matvec_neon_q8k() calls
 * (the same row dot on the same quants).
 */
void matvec_batch_neon_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);

/**
 * matvec_batch_neon_q8k's block-32 and Q4_K / Q6_K paths in their two
 * halves (Ops::q8k_batch_size, q8k_batch_quantize and
 * matvec_q8k_batch_pre, i#1198): the same quantization and row
 * kernels, so the same bits, the batch quantized once for every row
 * slice. q8k_batch_size_neon returns false for the other types.
 */
bool q8k_batch_size_neon(const Mat& w, std::uint32_t n, QuantBatch& b);
void q8k_batch_quantize_neon(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);
void matvec_q8k_batch_pre_neon(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n);

/** quantize_activation_q8k with NEON: bit-identical to it (the same
 *  operations, the same rounding, no contraction). */
void quantize_activation_q8k_neon(std::span<const float> x, float* d,
                                  std::int8_t* qs, std::int16_t* bsums);
/** quantize_activation_q8_0 with NEON, bit-identical to it. */
void quantize_activation_q8_0_neon(std::span<const float> x, float* d,
                                   std::int8_t* qs);

#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
/**
 * The four NEON entry points above, compiled again with the 8-bit
 * dot-product extension (matvec_neon_dotprod.cpp) for a build whose
 * default target lacks it. Bit-identical to the baseline ones; the
 * registry uses them when sys::detect() reports dotprod.
 */
namespace neon_dotprod {
void matvec_neon(const Mat& w, std::span<const float> x,
                 std::span<float> out);
void matvec_neon_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);
void matvec_batch_neon(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n);
void matvec_batch_neon_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);
bool q8k_batch_size_neon(const Mat& w, std::uint32_t n, QuantBatch& b);
void q8k_batch_quantize_neon(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);
void matvec_q8k_batch_pre_neon(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n);
}  // namespace neon_dotprod
#endif

#if defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)
/**
 * Q8_0 weights through sdot by lane on four interleaved rows
 * (matvec_neon_dotprod_fast.cpp), in the block-32 order every CPU
 * kernel has (i#1076): the registry takes its batch kernel on any CPU
 * with dotprod. A token gets the same bits alone or batched, except in
 * a Q4_0 prefill with the asm gemm on (LOCUS_CPU_ASM=0 turns it off).
 * Other weight types go to the baseline kernels.
 */
namespace neon_dotprod_fast {
void matvec_neon_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);
void matvec_batch_neon_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);
/** The i#1198 halves of matvec_batch_neon_q8k: Q8_0 here, the other
 *  types through the baseline (dotprod) build's. */
bool q8k_batch_size_neon(const Mat& w, std::uint32_t n, QuantBatch& b);
void q8k_batch_quantize_neon(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);
void matvec_q8k_batch_pre_neon(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n);
/**
 * Turns llama.cpp's asm Q4_0 gemm (i#1334) on or off for the Q4_0
 * copy's token-major batch (on by default; LOCUS_CPU_ASM=0 starts it
 * off): tests compare it with the intrinsics kernel, its reference.
 * @returns The previous setting (false where it is not built).
 */
bool set_q4_0_asm(bool on);
/** matvec_q8k_batch_pre_neon written token major (Ops::
 *  matvec_q8k_batch_pre_tm): the copy kernels' types and Q8_0; false
 *  for the others. */
bool matvec_q8k_batch_pre_tm_neon(const Mat& w, const QuantBatch& b,
                                  float* out, std::size_t ldo,
                                  std::uint32_t n);
}  // namespace neon_dotprod_fast
#endif
#endif

#if defined(__x86_64__)
/**
 * SSE4-vectorized matvec: F32 and Q8_0 rows use 128-bit SSE4.1
 * inner loops; other weight types delegate to the scalar
 * reference. Compiled only on x86-64 hosts (per-source -msse4.1).
 * The baseline x86 vector path for CPUs without AVX2.
 */
void matvec_sse4(const Mat& w, std::span<const float> x,
                 std::span<float> out);

/**
 * SSE4 Q8_K-activation matvec (ggml parity, DESIGN.md R16): quantizes
 * x to Q8_K once and integer-dots it with the quantized weight using
 * SSE4.1 (per-lane integer sums, bit-identical to scalar matvec_q8k).
 * Q8_0 (against Q8_0 activations) and Q2_K..Q6_K are vectorized; other
 * types delegate to scalar matvec_q8k.
 */
void matvec_sse4_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);

/**
 * matvec_sse4_q8k on n tokens (Ops::matvec_q8k_batch): each token's
 * activation quantized once, then each weight row dotted with a tile
 * of tokens while it is in cache, through the same row kernels, so the
 * result is byte-identical to n matvec_sse4_q8k calls. out_batch is
 * row-major (out[r*n + t]).
 */
void matvec_batch_sse4_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);

/**
 * matvec_batch_sse4_q8k in its two halves (Ops::q8k_batch_size,
 * q8k_batch_quantize and matvec_q8k_batch_pre, i#1198): the same
 * quantization and row kernels, so the same bits, with the batch
 * quantized once for every row slice.
 */
bool q8k_batch_size_sse4(const Mat& w, std::uint32_t n, QuantBatch& b);
void q8k_batch_quantize_sse4(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);
void matvec_q8k_batch_pre_sse4(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n);

/**
 * SSE4 batched matvec (R11 Ops::matvec_batch): Q4_K/Q6_K use a
 * register-blocked kernel (weight block dequanted once, FMA'd into n
 * token accumulators -- byte-identical to n matvec_sse4() calls but
 * ~n-fold less weight traffic); F32 / BF16 use 4-token tiles; other
 * types, when n > 1, dequantize row blocks to f32 for the F32 tiles
 * (i#1684), which is close to per-token but not bit-equal.
 * out_batch is row-major (out[r*n + t]).
 */
void matvec_batch_sse4(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n);

/** quantize_activation_q8k in SSE4.1, bit-identical to it (the same
 *  operations and rounding; qs in the plain order). */
void quantize_activation_q8k_sse4(std::span<const float> x, float* d,
                                  std::int8_t* qs, std::int16_t* bsums);

/**
 * The five SSE4 entry points above, compiled again with AVX
 * (matvec_sse4_avx.cpp) for CPUs with AVX but not AVX2. Bit-identical
 * to the SSE4 ones; the registry uses them when sys::detect() reports
 * AVX.
 */
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
namespace sse4_avx {
void matvec_sse4(const Mat& w, std::span<const float> x,
                 std::span<float> out);
void matvec_sse4_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);
void matvec_batch_sse4_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);
bool q8k_batch_size_sse4(const Mat& w, std::uint32_t n, QuantBatch& b);
void q8k_batch_quantize_sse4(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);
void matvec_q8k_batch_pre_sse4(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n);
void matvec_batch_sse4(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n);
void quantize_activation_q8k_sse4(std::span<const float> x, float* d,
                                  std::int8_t* qs, std::int16_t* bsums);
/**
 * One token through llama.cpp's x86 __AVX__ Q4_K / Q6_K rows (i#801):
 * its float order, not the scalar kernel's; the AVX build's
 * matvec_sse4_q8k takes it for one token (i#1244).
 *
 * @returns false (out untouched) for any other weight type.
 */
bool matvec_q8k_llama_avx(const Mat& w, std::span<const float> x,
                          std::span<float> out);
}  // namespace sse4_avx
#endif

/**
 * AVX2-vectorized matvec: F32, BF16 and F16 (by F16C) rows with
 * eight-lane FMA sums;
 * other weight types delegate to the sse4 matvec (its AVX build when
 * there is one). matvec_batch_avx2 is its batch twin: the two give the
 * same bits per token, so the registry uses them as a pair.
 * Compiled only on x86-64 hosts (an AVX2 + FMA target pragma).
 */
void matvec_avx2(const Mat& w, std::span<const float> x,
                 std::span<float> out);

/**
 * The batch of matvec_avx2 (Ops::matvec_batch): F32, BF16 and F16 in row
 * blocks that stay in L2, four tokens per row, with matvec_avx2's bits
 * per token; Q4_K / Q6_K and one-token calls go to matvec_batch_sse4;
 * other types dequantize row blocks to f32 for the F32 batch (i#1684).
 * out_batch is row-major (row r, token t at r * n + t).
 */
void matvec_batch_avx2(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n);

/**
 * The 8-bit activation dot (Ops::matvec_q8k) with AVX2: block-32
 * weights (Q8_0, Q4_0, IQ4_NL, Q5_0) against a Q8_0 activation, and
 * Q2_K..Q6_K and IQ4_XS against a Q8_K one (llama.cpp's AVX2 kernels for
 * the K-quants). Block-32 rows go eight a group, row l in lane l, one
 * FMA per block for the eight; a K-quant row takes one FMA per block
 * into eight float sums (neither the scalar float order); other types
 * go to matvec_sse4_q8k (its AVX build when there is one).
 */
void matvec_avx2_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);

/**
 * Sizes b for n tokens of w (Ops::q8k_batch_size): Q2_K..Q6_K, IQ4_XS take
 * the Q8_K quants in their plain order and no Q6_K offsets; other
 * types the sse4 layout (q8k_batch_size_sse4).
 *
 * @returns false for a type with no batched 8-bit dot.
 */
bool q8k_batch_size_avx2(const Mat& w, std::uint32_t n, QuantBatch& b);

/** Quantizes tokens [t0, t1) of x_batch into b, sized by
 *  q8k_batch_size_avx2 (Ops::q8k_batch_quantize). */
void q8k_batch_quantize_avx2(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b);

/**
 * matvec_avx2_q8k for a batch quantized by q8k_batch_quantize_avx2:
 * block-32 types eight rows by two tokens a pass, Q2_K..Q6_K / IQ4_XS four
 * tokens per decoded row, each (row, token) with matvec_avx2_q8k's
 * bits; other types go to matvec_q8k_batch_pre_sse4. out_batch is
 * row-major (row r, token t at r * n + t).
 */
void matvec_q8k_batch_pre_avx2(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch,
                               std::uint32_t n);

/** Quantizes x_batch (n tokens) and runs matvec_q8k_batch_pre_avx2;
 *  types it has no kernel for go to matvec_batch_sse4_q8k. */
void matvec_batch_avx2_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n);
#endif

/**
 * Vulkan matvec: weights with a kernel (F32, F16, BF16, Q8_0,
 * Q4_0, Q5_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ4_XS) run
 * on the GPU (uploaded once, resident, cached by host pointer);
 * other types delegate to the scalar reference.
 * Attention and norms stay on the CPU (hybrid backend).
 */
void matvec_vulkan(const Mat& w, std::span<const float> x,
                   std::span<float> out);

/**
 * A bench hook (i#784): records `reps` copies of w's decode matvec
 * (the kernel matvec_vulkan runs) in one batch, each after a barrier
 * as in a decode step, submits it and waits.
 * @param x The input, w.cols floats.
 * @param out The result of the last copy, w.rows floats.
 * @returns The submit-to-done wall time per copy, in ms.
 * @throws std::invalid_argument for a weight type without a matvec
 *     shader, reps 0, or mismatched spans.
 */
double vulkan_matvec_repeat(const Mat& w, std::span<const float> x,
                            std::span<float> out, std::uint32_t reps);

/**
 * matvec_batch on the GPU: w applied to n token-major inputs in one
 * batched matmul dispatch (rec_matmul), output row-major
 * (out[r * n + t]) as the Ops contract says. Weights are cached by
 * host pointer like matvec_vulkan's, so pass only stable (mmapped)
 * weights, never temporary host buffers.
 */
void matvec_batch_vulkan(const Mat& w, std::span<const float> x,
                         std::span<float> out, std::uint32_t n);

/**
 * Ops for the image models (T5, PixArt DiT, VAE) on Vulkan: matvec and
 * matvec_batch on the GPU, self_parallel, so dense::linear hands over
 * whole matrices and all tokens at once. Kept apart from the vulkan
 * backend entry, whose language-model paths do their own batching.
 */
/**
 * matvec_batch_vulkan's GPU work with the output token-major
 * (out[t * rows + r]), as the image models hold activations, so no
 * transpose either way. Same weight rule: stable (mmapped) weights only.
 */
void vulkan_linear_tokens(const Mat& w, std::span<const float> x,
                          std::uint32_t n, std::span<float> out);

/**
 * conv2d on the GPU (conv2d.comp: one invocation per output, summing
 * ci, ky, kx in conv2d's order), same arguments and checks
 * (conv2d_check_args). The weight and bias are cached by host pointer
 * like the matvec weights, so pass only stable (mmapped) ones.
 */
void conv2d_vulkan(std::span<const float> in, std::uint32_t in_ch,
                   std::uint32_t in_h, std::uint32_t in_w,
                   std::span<const float> weight, std::uint32_t out_ch,
                   std::uint32_t kh, std::uint32_t kw,
                   std::span<const float> bias, std::uint32_t stride,
                   std::uint32_t pad, std::uint32_t groups,
                   std::span<float> out);

struct Ops;
const Ops& vulkan_image_ops();

/**
 * @returns The CUDA image ops (i#1610): matvec and matvec_batch on the
 *     GPU (weights pooled by host pointer), and, where an image model
 *     tests for this object, its convs on conv2d_cuda and its
 *     token-major linears on cuda_linear_tokens. On a build or host
 *     without CUDA these run the scalar paths.
 */
const Ops& cuda_image_ops();

/**
 * matvec_batch_cuda's GPU work with the output token-major
 * (out[t * rows + r]), as the image models hold activations: x
 * uploaded once, the batch kernels (or the prefill GEMM) on the
 * device, out read back. Weights are pooled by host pointer, so pass
 * stable (mmapped) ones. Without a device path for w, n matvec_cuda
 * calls.
 */
void cuda_linear_tokens(const Mat& w, std::span<const float> x,
                        std::uint32_t n, std::span<float> out);

/**
 * Multi-head attention without a mask on CUDA (i#1643), for the dense
 * image encoders: q, k and v go to CudaSeq scratch slots (never the
 * weight pool, so temporary host buffers are fine), then the strided
 * batched GEMM, softmax and GEMM of CudaSeq::cross_attention, then out
 * comes back.
 *
 * @param q nq token rows of heads * hd floats (head h at h * hd).
 * @param k nk token rows, the same layout.
 * @param v nk token rows, the same layout.
 * @param out nq token rows of heads * hd floats.
 * @returns false (out untouched) on a non-CUDA build, no usable device
 *     or a head width over 256: the caller attends on the CPU.
 * @throws std::invalid_argument on short spans.
 */
bool cuda_attention(std::span<const float> q, std::uint32_t nq,
                    std::span<const float> k, std::span<const float> v,
                    std::uint32_t nk, std::uint32_t heads, std::uint32_t hd,
                    std::span<float> out);

/**
 * Multi-head attention without a mask on the GPU, in one batch:
 * S_h = Q_h K_h^T / sqrt(hd), a softmax per row, O_h = P_h V_h. The
 * operands go to scratch buffers rewritten every call (never the weight
 * pool), so temporary host buffers are fine here.
 *
 * @param q nq rows of heads * hd floats (head h at h * hd).
 * @param kh Per-head keys: [heads][nk][hd].
 * @param vt Per-head values, transposed: [heads][hd][nk].
 * @param out nq rows of heads * hd floats.
 * @throws std::invalid_argument on short spans or a score buffer past
 *     2^32 floats.
 */
void vulkan_attention(std::span<const float> q, std::uint32_t nq,
                      std::span<const float> kh, std::span<const float> vt,
                      std::uint32_t nk, std::uint32_t heads, std::uint32_t hd,
                      std::span<float> out);

/**
 * @returns true when the Vulkan device can import host memory in
 * place (VK_EXT_external_memory_host, unified memory as on Apple):
 * mmapped F16, F32 and K-quant weights then cost it no device memory.
 * Q8_0 weights are still copied (repacked for the GPU), so a Q8_0 T5
 * would take about 5 GB of the pool. Without import the image models'
 * F16 / F32 weights (T5-XXL alone is 9.5 GB) would be copied into the
 * weight pool next to a language model's.
 */
bool vulkan_imports_host_memory();

/** @returns true when the build has the Vulkan kernels and the calling
 *  thread's device opens (VulkanContext::probe: no pipeline built). */
bool vulkan_backend_usable();

/**
 * @returns true when vulkan_backend_usable() and the device's kernels
 *     build (its State, every pipeline: the first call compiles them).
 *     A failure is cached and reported once, never thrown, so a caller
 *     that picks Vulkan for itself (the server's encoder engine) falls
 *     back to the CPU on a driver that opens but cannot build.
 */
bool vulkan_kernels_build();

/**
 * @returns The Vulkan device's name, or "" when no device is usable.
 *     Opens the device on first use and takes the GPU lock, so call it
 *     once at startup, not on a hot path.
 */
std::string vulkan_device_name();

/**
 * @returns The Vulkan device's PCI vendor id (0x10DE for NVIDIA), or 0
 *     when no device is usable; opens the device as vulkan_device_name.
 */
std::uint32_t vulkan_device_vendor();

/** A Vulkan device with a compute queue (i#572). */
struct VulkanDeviceInfo {
    std::string name;
    /** "discrete", "integrated", "virtual", "cpu" or "other". */
    std::string type;
};

/** @returns The Vulkan devices with a compute queue, in the order
 *  vulkan_set_device counts them; empty without Vulkan. Opens no
 *  device. */
std::vector<VulkanDeviceInfo> vulkan_devices();

/**
 * Runs the Vulkan backend on device `index` of vulkan_devices() instead
 * of the first, for the whole process (as cuda_set_device). Call it
 * before the first Vulkan use (before the model loads); a call after
 * that names the same device or throws.
 * @throws std::out_of_range for an index past vulkan_devices();
 *     std::runtime_error when the backend already runs on another
 *     device, or in a build without Vulkan.
 */
void vulkan_set_device(int index);

/**
 * Runs the calling thread's Vulkan work on device `index` (i#573): each
 * device has its own backend state (context, kernels, weight uploads,
 * KV pools), so two threads bound to two devices run independently.
 * A thread never bound uses the process's device (vulkan_set_device).
 * A KV cache belongs to the device of the thread that made it; using
 * it from a thread bound to another throws. vulkan_set_prefill_f16,
 * vulkan_reset_state and vulkan_release_weights act on the calling
 * thread's device only.
 * @throws std::out_of_range for an index past vulkan_devices().
 */
void vulkan_bind_thread(int index);

/** @returns The device index the calling thread's Vulkan work uses. */
int vulkan_thread_device();

/**
 * @returns "moltenvk" when the Vulkan driver is MoltenVK, else
 *     "vulkan" (also when no device is usable). Asks the device once
 *     and caches the answer, so it is cheap on a hot path.
 */
const char* vulkan_api_name();

/**
 * Opt-in (--prefill-f16): the Vulkan prefill matmuls stage both
 * operands as f16 in shared memory (~+18% prefill on an M4 Max). Off
 * (the default) keeps prefill f32-exact.
 * @param on Whether to stage in f16 from now on.
 */
void vulkan_set_prefill_f16(bool on);

/** @returns Whether prefill stages operands in f16 (the effective
 *  vulkan_set_prefill_f16 setting; false without a usable device). */
bool vulkan_prefill_f16();

/**
 * @returns The query tokens per attention sub-block of the batched
 * Vulkan prefill for n queries of `heads` heads over n_pos positions:
 * as many as keep the heads x n_pos score rows within the scratch cap
 * (1 GiB of floats by default), at least 1 and at most n (i#313); with
 * `limit_bytes` (a device's maxStorageBufferRange), also within one
 * binding of that size (i#1818).
 */
std::uint32_t vulkan_attn_block(std::uint32_t n, std::uint32_t heads,
                                std::uint32_t n_pos,
                                std::uint64_t limit_bytes = UINT64_MAX);

/**
 * Sets the batched prefill's attention scratch cap to `floats` (0
 * restores the default). TEST USE ONLY: lets a small model run its
 * chunk's queries in several sub-blocks.
 */
void vulkan_set_attn_scratch_floats(std::size_t floats);

/**
 * Sets decode attention's partials cap to `blocks` per round (0
 * restores the default, 256). TEST USE ONLY: lets a short context take
 * the multi-round merge (i#116).
 */
void vulkan_set_attn_part_blocks(std::uint32_t blocks);

/** KV-pool allocator returning a GPU-mapped pointer (Ops hook). */
float* vulkan_alloc_kv(std::size_t n_floats);
/** Frees a pool from vulkan_alloc_kv (no-op for an unknown pointer, or
 *  once the Vulkan state is torn down at exit). */
void vulkan_free_kv(float* pool);
/** @returns The GPU-mapped KV pools alive now (for tests). */
std::size_t vulkan_kv_pool_count();
/**
 * Device to host copy of byte ranges of a pool's device-local mirror
 * (i#1687), before the host reads them; waits for the GPU. A no-op
 * for a pool with no mirror (unified memory, or demoted).
 *
 * @param pool A vulkan_alloc_kv pointer.
 * @param off Byte offsets into the pool, `n` of them.
 * @param len Byte lengths, `n` of them.
 */
void vulkan_kv_pull(const void* pool, const std::size_t* off,
                    const std::size_t* len, std::size_t n);
/** Host to device copy of byte ranges (after the host wrote them);
 *  as vulkan_kv_pull otherwise. */
void vulkan_kv_push(const void* pool, const std::size_t* off,
                    const std::size_t* len, std::size_t n);
/**
 * Makes the host copy the pool's only copy (i#1687): pulls the byte
 * ranges given (every block but those the host is filling, a disk load
 * in flight) and frees the mirror, so the GPU binds the host pool from
 * then on. A no-op without a mirror. For a cache the CPU forward is
 * about to use.
 */
void vulkan_kv_to_host(const void* pool, const std::size_t* off,
                       const std::size_t* len, std::size_t n);
/**
 * The tensor bytes of the model whose caches come next, on the calling
 * thread's device (i#1687): vulkan_alloc_kv makes a mirror only when
 * those weights still fit whole in device memory beside it, so a
 * mirror never makes the weights spill.
 */
void vulkan_kv_mirror_reserve(std::uint64_t weight_bytes);
/** @returns Whether `pool` has a device-local mirror now. */
bool vulkan_kv_mirrored(const void* pool);
/** Counters of the KV mirror's copies (i#1687), for tests. */
struct VulkanKvStats {
    std::uint64_t pulls = 0;
    std::uint64_t pushes = 0;
    std::uint64_t bytes = 0;
    std::uint64_t demotions = 0;
};
/** @returns The counters on the calling thread's device. */
VulkanKvStats vulkan_kv_stats();
/**
 * Test seam (i#976): on the calling thread's device, the next `n`
 * buffer allocations fail, as an out-of-memory device's do; 0 clears
 * it.
 */
void vulkan_fail_allocations_for_test(int n);

/**
 * Test seam (i#1174): while on, the calling thread's device finds that
 * no model's MoE experts fit, so they route on the host (and run on
 * the CPU, as on a small GPU); setting it drops the cached verdicts.
 */
void vulkan_moe_misfit_for_test(bool on);

/**
 * Frees the process-lifetime Vulkan backend state: the weight pool
 * buffers and activation scratch; the GPU-mapped KV pools stay with
 * their caches, which free them (i#428). TEST
 * USE ONLY -- the singleton's pool is the intended resident working
 * set in production (one model per process); this exists so a test
 * process running many models across many cases does not accumulate
 * GPU allocations until the device runs out. Call between tests.
 */
void vulkan_reset_state();

/**
 * Batch-invariant Vulkan decode (#432): when on, a lone sequence also
 * decodes through vulkan_forward_multi's kernels, so a request's
 * logits are bit-identical alone or batched; off, it takes
 * vulkan_forward's single-sequence kernels. The default is per device:
 * on for Apple GPUs, where a lone sequence costs little (level on an
 * M2 Pro, -5% on an M4 Max), off elsewhere (-33% on V3D; others not
 * measured). Under the default, a lone sequence on a model with Q4_K
 * or Q6_K weights still takes vulkan_forward (their short-batch
 * kernels cost it 9 to 11% on an M2 Pro), so such a model is not
 * batch-invariant unless the mode is set. LOCUS_VK_BATCH_INVARIANT=1 /
 * 0 (or this call) sets it, for every weight type.
 */
void vulkan_set_batch_invariant(bool on);
/**
 * Lowers the workgroup limits the calling thread's Vulkan state checks
 * (VulkanContext::set_max_groups_for_test), so a test can make a grid
 * pass them at a small size; 0, 0, 0 restores the device's (i#1685).
 */
void vulkan_set_max_groups_for_test(std::uint32_t x, std::uint32_t y,
                                    std::uint32_t z);
/**
 * Lowers the storage-buffer limit the calling thread's Vulkan state
 * checks (VulkanContext::set_max_storage_range_for_test), so a test can
 * make vulkan_alloc_kv refuse a small pool; 0 restores the device's
 * (i#1673).
 */
void vulkan_set_max_storage_range_for_test(std::uint64_t bytes);

/** The buffer limits of the calling thread's Vulkan device (i#1845). */
struct VulkanBufferLimits {
    /** maxStorageBufferRange, or the lower test limit: the most bytes
     *  one binding covers. */
    std::uint64_t storage_range = 0;
    /** maxMemoryAllocationSize: the largest buffer. A weight past
     *  storage_range runs on the GPU in row slices while its buffer
     *  stays within this. */
    std::uint64_t max_alloc = 0;
};

/**
 * @returns The calling thread's device's buffer limits (its State is
 *     made if needed), so a test can tell a decline the limits call for
 *     from a wrong one.
 */
VulkanBufferLimits vulkan_buffer_limits();
/**
 * Drops the calling thread's Vulkan state (its context, pipelines and
 * cached weights) and sets the matvec z slice size the next state's
 * pipelines get (VulkanContext::set_row_groups_z_for_test; 0 restores
 * the default), so a test reaches the z slices of i#1770 with a small
 * head. TEST USE ONLY: no batch open, and no KV pool of the state
 * alive.
 * @throws std::logic_error when a batch is open.
 */
void vulkan_rebuild_state_for_test(std::uint32_t row_groups_z);
/** Drops a vulkan_set_batch_invariant setting: back to the
 * LOCUS_VK_BATCH_INVARIANT or per-device default. */
void vulkan_reset_batch_invariant();
/** @returns Whether batch-invariant Vulkan decode is on. */
bool vulkan_batch_invariant();

/**
 * Drops the Vulkan weight-pool buffers (copies and in-place imports)
 * over host memory [p, p + n), as an unmap does: an image pipeline
 * whose parts do not all fit the GPU at once releases one part before
 * the next (FLUX: T5-XXL before the DiT). The next use uploads or
 * imports them again. No-op without Vulkan.
 * @throws std::logic_error inside an open batch.
 */
void vulkan_release_weights(const void* p, std::size_t n);

/**
 * CUDA matvec: F32, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K and the
 * IQ1_S/IQ2_XXS/IQ3_XXS/IQ4_XS families run on an NVIDIA GPU
 * (pooled/paged); other types delegate to scalar.
 * When the build has no CUDA toolkit a stub delegates entirely to
 * scalar and reports the backend unusable.
 */
void matvec_cuda(const Mat& w, std::span<const float> x,
                 std::span<float> out);

/**
 * CUDA Q8_K-activation matvec (ggml parity, DESIGN.md R16): quantizes
 * x to Q8_K once on the host, uploads the shared quants, and integer-
 * dots them with the device-resident quantized weight -- bit-identical
 * to the scalar matvec_q8k. Ported types run on the GPU; the rest
 * delegate to scalar matvec_q8k. This is the device half of the eventual
 * ggml-parity flip; kept additive so the f32 matvec_cuda parity path
 * stays intact until the flip lands. Scalar-delegating stub on non-CUDA
 * builds.
 */
void matvec_cuda_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out);

/**
 * CUDA batched matvec (R11 Ops::matvec_batch, self_parallel):
 * one kernel launch over all rows x n tokens. Q4_K/Q6_K read each
 * weight block from VRAM once and FMA it into n token accumulators
 * (bit-identical to n matvec_cuda() calls, ~n-fold less VRAM weight
 * traffic, weight shared from the pool); other types fall back to n
 * matvec_cuda() calls. out_batch is row-major (out[r*n + t]); x_batch
 * token-major. Scalar-delegating stub on non-CUDA builds.
 */
void matvec_batch_cuda(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n);

/** @returns true when a usable CUDA device is present. */
bool cuda_backend_usable();

/**
 * @returns Whether the CUDA prefill GEMM (dequantize + cuBLAS SGEMM)
 *     takes weights of `type`; false on non-CUDA builds. The image
 *     server's automatic engine pick asks this (i#1660).
 */
bool cuda_gemm_takes(gguf::TensorType type);

/**
 * @returns The current CUDA device's name (cudaDeviceProp::name), or ""
 *     with no usable device or on a non-CUDA build.
 */
std::string cuda_device_name();

/**
 * Binds this process to CUDA device `ordinal` for all subsequent CUDA
 * work (i#24 inc 4, the device-select seam). Validates the ordinal
 * against the device count and fails LOUDLY -- throws std::out_of_range
 * for an out-of-range ordinal and std::runtime_error when no CUDA
 * device / non-CUDA build -- rather than silently falling back to
 * device 0. Records the ordinal so every CUDA matvec entry re-binds its
 * calling thread to it (CUDA's current device is per-thread, and the
 * stage executor runs forwards on its own worker thread). Must be the
 * first device-selecting CUDA call; cuda_backend_usable()'s
 * cudaGetDeviceCount is safe to call before it (it binds no pool).
 * @param ordinal Zero-based CUDA device index.
 */
void cuda_set_device(int ordinal);

/**
 * Frees every resident page in the CUDA weight pool (test seam). The
 * pool keys weights by host pointer, valid only while that buffer is
 * live; tests reset it between cases so transient weight buffers whose
 * addresses get recycled do not alias a stale device page. No-op on
 * non-CUDA builds. A model file's unmap drops that file's pages on
 * its own (an unmap hook, i#1164), and so does the end of a registered
 * range (cuda_pool_unregister); other weights get no page (i#1837).
 */
void cuda_pool_reset();

/**
 * Frees the GEMM slot of every idle scratch set on the current device
 * (the step free_vram_for_kv takes first); the next GEMM grows one
 * again. Tests use it to start from no GEMM scratch.
 * @returns Whether any slot was freed; false on non-CUDA builds.
 */
bool cuda_scratch_trim();

/**
 * Test seam (i#1751): `hook` runs before each CUDA weight pool upload,
 * on the uploading thread with the pool's lock released; returning
 * false fails that upload. nullptr removes it. No-op on non-CUDA
 * builds.
 * @param hook Called with the weight's host pointer.
 */
void cuda_pool_set_upload_hook(bool (*hook)(const void* host));

/**
 * @returns The CUDA weight pool's resident pages and their bytes
 *     ({0, 0} on non-CUDA builds); for tests.
 */
std::pair<std::size_t, std::size_t> cuda_pool_resident();

/**
 * Sets the CUDA weight pool's byte budget; 0 takes it from free VRAM
 * again (as LOCUS_GPU_POOL_MB unset). For tests; no-op on non-CUDA
 * builds.
 */
void cuda_pool_set_budget(std::size_t bytes);

/** @returns The bytes the CUDA weight pool has uploaded into its pages
 *  (0 on non-CUDA builds); for tests. */
std::uint64_t cuda_pool_uploaded();

/** @returns The CUDA weight pool's refused acquires so far: weights not
 *  in a model file nor a registered range (cuda_pool_register), copied
 *  for each call instead (i#1837); 0 on non-CUDA builds. */
std::uint64_t cuda_pool_unpooled();

/** @returns Free device memory in bytes (cudaMemGetInfo); 0 on
 *  non-CUDA builds or on an error. For tests that fill the card. */
std::size_t cuda_free_bytes();

/**
 * Async weight prefetch (Ops.prefetch): begins a cudaMemcpyAsync of
 * w onto a dedicated stream into the CUDA weight pool, so a later
 * matvec_cuda(w) finds it resident. No-op for weight types the GPU
 * kernels do not handle, and a no-op stub on non-CUDA builds.
 */
void cuda_prefetch(const Mat& w);

/**
 * Frees w's page in the CUDA weight pool now (Ops.evict), unless a
 * matvec holds it. No-op when w is not resident, and on non-CUDA
 * builds. Call it before freeing w's host bytes when that address may
 * hold another weight later: the pool keys pages by host address.
 */
void cuda_evict(const Mat& w);

/**
 * @returns The CUDA weight pool's byte budget (Ops.pool_budget):
 *     LOCUS_GPU_POOL_MB, else about 80% of free VRAM, raised to the
 *     expected weights (cuda_pool_expect) when the card holds them and
 *     a scratch floor; 0 on non-CUDA builds.
 */
std::size_t cuda_pool_budget();

/**
 * Tells the CUDA weight pool the model's weight bytes (Ops.pool_expect,
 * i#1407): the budget rises to them when the free VRAM holds them plus
 * a scratch floor (not when LOCUS_GPU_POOL_MB sets it), and the prefill
 * GEMM grows its scratch only when the expected weights not uploaded yet
 * still fit. Each `owner` (a live model) keeps its own claim, and the
 * pool settles on the largest, so with two models on one card a forward
 * of either moves nothing (i#1436). No-op on non-CUDA builds.
 */
void cuda_pool_expect(const void* owner, std::size_t weight_bytes);

/**
 * Drops `owner`'s claim (cuda_pool_expect) when its model goes, so the
 * budget and the prefill GEMM's switch follow the models left. No-op
 * when it made none, and on non-CUDA builds.
 */
void cuda_pool_forget(const void* owner);

/**
 * @returns Whether the expected weights fit so tightly that the prefill
 *     GEMM is off and its cuBLAS handle freed (i#1407); false on
 *     non-CUDA builds.
 */
bool cuda_gemm_tight();

/** Sets cuda_gemm_tight (a test seam: the disk prefix key holds it,
 *  i#1410); the cuBLAS handle is left as it is. No-op on non-CUDA
 *  builds. */
void cuda_set_gemm_tight(bool on);

/**
 * @returns How many times cuda_gemm_tight changed in this process: at a
 *     model's expect, when a KV mirror took the GEMM's room or gave it
 *     back, or by the seam. A disk prefix store closes when it moves
 *     (i#1410). 0 on non-CUDA builds.
 */
std::uint64_t cuda_gemm_changes();

/**
 * @returns Whether CUDA prefill chunks of 32 tokens or more run as a
 *     dequantize plus cuBLAS GEMM (i#1200): a build with cuBLAS, and
 *     LOCUS_CUDA_GEMM not 0; false on non-CUDA builds.
 */
bool cuda_prefill_gemm_on();

/**
 * @returns Whether CUDA Q8_0 matvecs and prefill tiles run on Q8_0
 *     activations (i#1254): LOCUS_CUDA_Q8_INT8 not 0; false on
 *     non-CUDA builds.
 */
bool cuda_q8_int8_on();

/**
 * While alive, the CUDA Q8_0 kernels take f32 activations on the
 * creating thread, whatever LOCUS_CUDA_Q8_INT8 says (i#1608): the image
 * models' activations have large outliers that 8-bit activation blocks
 * lose (the FLUX.1 Kontext Q8_0 DiT missed its golden with them). The
 * LLM paths, which never create one, keep the 8-bit rule. Nests; on a
 * non-CUDA build it does nothing.
 */
class CudaF32Activations {
  public:
    CudaF32Activations();
    ~CudaF32Activations();
    CudaF32Activations(const CudaF32Activations&) = delete;
    CudaF32Activations& operator=(const CudaF32Activations&) = delete;

  private:
    // Unused by the non-CUDA stub (clang -Wunused-private-field).
    [[maybe_unused]] bool prev_;
};

/**
 * The device Q8_0 activation quantizer on host x (a multiple of 32
 * floats), for tests: the scales into d (x.size() / 32), the quants
 * into q (x.size()); quantize_activation_q8_0's rule.
 * @returns false without a usable device.
 */
bool cuda_quantize_q8_0_act(std::span<const float> x, float* d,
                            std::int8_t* q);

/**
 * Device mirror of a host KV pool (Ops.kv_mirror_*, i#466), of the
 * pool's element type: `elem` bytes, 4 (f32) or 2 (f16, i#1420); offsets
 * and counts below are in elements. cuda_kv_mirror_alloc returns `n`
 * zeroed device elements, outside the weight pool's budget, or nullptr
 * when they do not fit or `elem` is neither (and always on non-CUDA
 * builds). On a device with virtual memory management it reserves the
 * range and backs none of it: cuda_kv_mirror_commit backs each part
 * before use (i#1411).
 */
void* cuda_kv_mirror_alloc(std::size_t n, std::size_t elem);

/**
 * Backs elements [off, off + n) of mirror `dev` with zeroed device memory
 * where not backed yet (Ops.kv_mirror_commit, i#1411). When the device
 * is full, frees the prefill GEMM's idle scratch, then turns the GEMM
 * off and frees its cuBLAS handle, before it gives up: the KV mirror
 * comes before the GEMM.
 * @returns false when the device cannot back them; true for a mirror
 *     allocated whole.
 */
bool cuda_kv_mirror_commit(void* dev, std::size_t off, std::size_t n);

/** @returns The bytes of mirror `dev` backed so far (a test seam);
 *  SIZE_MAX for a mirror allocated whole. */
std::size_t cuda_kv_mirror_backed(const void* dev);

/**
 * Copies n elements from host `src` (of the mirror's type) to mirror
 * `dev` at element offset `off`, as they are; `src` may be reused on
 * return. @returns false on a CUDA error.
 */
bool cuda_kv_mirror_store(void* dev, std::size_t off, const void* src,
                          std::size_t n);

/**
 * Reads n elements of mirror `dev` at element offset `off` into `dst`,
 * as they are (a test seam). @returns false on a CUDA error.
 */
bool cuda_kv_mirror_load(const void* dev, std::size_t off, void* dst,
                         std::size_t n);

/** Frees a cuda_kv_mirror_alloc allocation. */
void cuda_kv_mirror_free(void* dev);

/**
 * GQA attention on the GPU over a cuda_kv_mirror_alloc mirror
 * (Ops.kv_attend): one block per (KV head, query), so a query's output
 * does not depend on how many queries share the launch. Reads K and V
 * as the mirror holds them (f32, or f16 with a.half) and sums in another
 * order than the host's gqa_head, so it matches it closely, not bits.
 * @returns false on a CUDA error or an unsupported shape (always on
 *     non-CUDA builds).
 */
bool cuda_kv_attend(const KvAttend& a);

/** @returns The bytes cuda_kv_attend's two-pass partials scratch holds
 *  (grow-only, one per process); 0 on non-CUDA builds. For tests. */
std::size_t cuda_attend_part_bytes();

/** @returns The bytes cuda_kv_attend's host query and output staging
 *  buffers hold (grow-only; a device_io call does not grow them,
 *  i#1903); 0 on non-CUDA builds. For tests. */
std::size_t cuda_attend_io_bytes();

/** Sets the cap on cuda_kv_attend's two-pass partials (i#1768): the
 *  queries go through the two passes in slices whose partials fit it
 *  (one query at least). 0 restores the default, 64 MB. For tests;
 *  a no-op on non-CUDA builds.
 *  @param bytes The cap in bytes. */
void cuda_attend_set_part_cap(std::size_t bytes);

// ---- Device primitives for a CUDA forward (i#517). Each takes and
// returns device buffers and does not wait: the work is queued in order
// and cuda_dev_finish waits for it and unpins every weight the calls
// pinned. All return false on a CUDA error or a weight the device cannot
// hold (and always on non-CUDA builds), and the caller then runs the
// host path. rmsnorm, RoPE and add round each step as the host ops do,
// so they equal them bit for bit; silu_mul uses the device expf.

/** @returns n device floats, or nullptr. */
float* cuda_dev_alloc(std::size_t n);
/** Frees a cuda_dev_alloc buffer. */
void cuda_dev_free(float* p);
/** Copies n floats to / from the device (these two wait). */
bool cuda_dev_upload(float* d, const float* h, std::size_t n);
bool cuda_dev_download(float* h, const float* d, std::size_t n);
/**
 * @returns A device copy of host vector h (a norm weight, a conv weight
 *     or bias), valid until this thread's cuda_dev_finish; nullptr when
 *     it does not fit. A vector inside one live file mapping is a weight
 *     pool page (uploaded once, pinned until cuda_dev_finish), and so is
 *     one inside a registered range (cuda_pool_register, i#1844), which
 *     falls back to the scratch when the pool has no room; any other
 *     is copied for this forward into a per-thread scratch, as a heap
 *     buffer may be freed and its address reused (i#1830), so the pool's
 *     mapped-or-registered rule (i#1837) never refuses it.
 */
const float* cuda_dev_const(const float* h, std::size_t n);
/** @returns The bytes this thread's cuda_dev_const scratch holds; 0 on
 *  non-CUDA builds. For tests. */
std::size_t cuda_dev_const_arena_bytes();
/** dout = w dx: matvec_cuda's kernel, so the same bits. */
bool cuda_dev_matvec(const Mat& w, const float* dx, float* dout);
/**
 * n token-major rows of x (n x cols) to n token-major rows of out
 * (n x rows): matvec_batch_cuda's kernels, so the same bits as n
 * cuda_dev_matvec calls. scratch holds rows * min(n, 32) floats.
 */
bool cuda_dev_matvec_batch(const Mat& w, const float* dx, float* dout,
                           std::uint32_t n, float* scratch);
/** rmsnorm of `tokens` rows of n floats with weight dw. */
bool cuda_dev_rmsnorm(const float* dx, const float* dw, float eps,
                      float* dout, std::uint32_t n, std::uint32_t tokens);
/**
 * rope_norm on `tokens` rows of n_heads * hd floats, stride floats apart,
 * from host-computed (cos, sin) pairs: hd / 2 per token in dcs.
 * @param neox Rotate rope_neox_yarn's pairs (x[i], x[i + hd/2]) instead
 *     of (x[2i], x[2i + 1]), from rope_neox_table's pairs (i#1196).
 */
bool cuda_dev_rope(float* dx, const float* dcs, std::uint32_t n_heads,
                   std::uint32_t hd, std::size_t stride,
                   std::uint32_t tokens, bool neox = false);
/** dg = silu(dg) * du over n floats. */
bool cuda_dev_silu_mul(float* dg, const float* du, std::size_t n);
/** dx += dy over n floats. */
bool cuda_dev_add(float* dx, const float* dy, std::size_t n);
/** dx[t * width + i] += db[i] for `tokens` rows: a projection's bias. */
bool cuda_dev_add_rows(float* dx, const float* db, std::size_t width,
                       std::uint32_t tokens);
/** Raw device bytes, for the forward's integer tables. */
void* cuda_dev_alloc_bytes(std::size_t bytes);
void cuda_dev_free_bytes(void* p);
/** Copies bytes to the device (waits). */
bool cuda_dev_upload_bytes(void* d, const void* h, std::size_t bytes);
/**
 * Writes token t's K and V rows (dk / dv, n x kv_dim) into the KV
 * mirror (f32, or f16 when `half`, rounded to nearest even as the host
 * stores an f16 row) at element offset drows[t] + layer_off (V v_off
 * further), and into the staging buffer at t * stage_stride + stage_off
 * (V kv_dim further) as floats, for the host pool's copy. drows is a
 * device array of n offsets, uploaded once per forward (it does not
 * depend on the layer).
 */
bool cuda_dev_kv_scatter(const float* dk, const float* dv,
                         std::uint32_t n, std::uint32_t kv_dim,
                         const std::uint64_t* drows, std::size_t layer_off,
                         std::size_t v_off, void* mirror, bool half,
                         float* stage, std::size_t stage_stride,
                         std::size_t stage_off);
/** Waits for the queued work and unpins the weights. @returns false on
 *  a CUDA error. */
bool cuda_dev_finish();

/** GPU profile test hooks (i#1402): opens a CUDA timing scope on the
 *  default stream (null without CUDA); closes it. */
void* cuda_prof_open(const char* name);
void cuda_prof_close(void* scope);
/** @returns The timed CUDA pairs not read back yet (0 without CUDA). */
std::size_t cuda_prof_pending();

/**
 * CUDA 1D convolution (F32), the device half of the conv1d scalar
 * reference (generative-media codec decoders). Same contract and
 * channels-major layout as backend::conv1d: `out_len` comes from
 * conv1d_out_len, weight is [out_ch][in_ch/groups][k], groups == in_ch
 * is depthwise. One thread per output element. Falls back to the scalar
 * reference on any CUDA error; a scalar-delegating stub on non-CUDA
 * builds.
 */
void conv1d_cuda(std::span<const float> in, std::uint32_t in_ch,
                 std::uint32_t in_len, std::span<const float> weight,
                 std::uint32_t out_ch, std::uint32_t k,
                 std::span<const float> bias, std::uint32_t stride,
                 std::uint32_t dilation, std::uint32_t pad,
                 std::uint32_t groups, std::span<float> out);

/**
 * CUDA transposed (upsampling) 1D convolution (F32); device half of
 * backend::conv1d_transpose. `out_len` from conv1d_transpose_out_len,
 * weight is input-channel-first [in_ch][out_ch/groups][k]. Each thread
 * gathers one output element (ix = (ox + pad - t*dilation) / stride
 * when it divides). Scalar fallback on error; stub on non-CUDA builds.
 */
void conv1d_transpose_cuda(std::span<const float> in,
                           std::uint32_t in_ch, std::uint32_t in_len,
                           std::span<const float> weight,
                           std::uint32_t out_ch, std::uint32_t k,
                           std::span<const float> bias,
                           std::uint32_t stride, std::uint32_t dilation,
                           std::uint32_t pad, std::uint32_t groups,
                           std::span<float> out);

/**
 * CUDA Snake activation in place (per-channel), device half of
 * backend::snake1d: x += (1 / (alpha + eps)) * sin(alpha * x)^2, one
 * thread per element. Scalar fallback on error; stub on non-CUDA builds.
 */
void snake1d_cuda(std::span<float> x, std::uint32_t ch,
                  std::uint32_t len, std::span<const float> alpha,
                  float eps = 1e-9f);

/**
 * CUDA 2D convolution (F32), the device half of backend::conv2d (image
 * VQ decoder, i#223). Same arguments and channels-major layout as
 * conv2d. One thread per output element, summed in conv2d's order
 * without fused multiply-add, so it is bit-identical to conv2d when the
 * host compiler does not contract either. The weight and bias are
 * cached in the weight pool by host pointer (i#1610), like the matvec
 * weights, so pass only stable (mmapped) ones. A bad shape throws
 * std::invalid_argument (conv2d_check_args); a CUDA error falls back to
 * the scalar conv2d; the non-CUDA stub checks, then runs conv2d.
 */
void conv2d_cuda(std::span<const float> in, std::uint32_t in_ch,
                 std::uint32_t in_h, std::uint32_t in_w,
                 std::span<const float> weight, std::uint32_t out_ch,
                 std::uint32_t kh, std::uint32_t kw,
                 std::span<const float> bias, std::uint32_t stride,
                 std::uint32_t pad, std::uint32_t groups,
                 std::span<float> out);

}  // namespace locus::backend
