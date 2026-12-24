#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "locus/backend/cpu_ops.hpp"

namespace locus::backend {

/**
 * A sequence of CUDA ops on resident activations, for the image
 * transformers whose whole step runs on the GPU (i#1607): the
 * interface of VulkanSeq and metal::Seq, so the same forward_gpu<Seq>
 * template drives it. The activations live in numbered device scratch
 * slots between calls, so a step uploads its inputs once and reads
 * back only its output; weights go through the CUDA weight pool (a
 * weight it cannot hold is copied for its call).
 *
 * Offsets, strides and sizes count floats; rows are token-major. Ops
 * queue on the device without waiting; flush() waits for them and
 * unpins the weights they used. write() and read() flush first, so
 * they see every op queued before them. Biases and norm weights are
 * copied per batch, so they may live anywhere.
 *
 * Create one per step, on one thread. Every op throws
 * std::runtime_error on a CUDA error.
 */
class CudaSeq {
  public:
    /** A scratch buffer index, below kSlots. */
    using Slot = std::uint32_t;
    static constexpr Slot kSlots = 20;

    /** @returns Whether the CUDA backend is usable. */
    static bool available();

    /** @throws std::runtime_error when CUDA is not usable. */
    CudaSeq();
    /** Waits for queued ops and frees the slots. */
    ~CudaSeq();
    CudaSeq(const CudaSeq&) = delete;
    CudaSeq& operator=(const CudaSeq&) = delete;

    /** Makes slot s hold at least n floats (contents kept only when it
     *  already did). */
    void reserve(Slot s, std::size_t n);
    /** Copies v into slot s at off. */
    void write(Slot s, std::size_t off, std::span<const float> v);
    /** Copies out.size() floats from slot s at off. */
    void read(Slot s, std::size_t off, std::span<float> out);
    /** Waits for the queued ops. */
    void flush();

    /** A token-row operand: rows at off + t * stride in slot. */
    struct Rows {
        Slot slot;
        std::uint32_t off = 0, stride = 0;
    };

    /**
     * out[t] = w x[t] + b for n token rows (b may be empty).
     * @throws std::invalid_argument when b is neither empty nor w.rows
     *     long.
     */
    void linear(const Mat& w, std::span<const float> b, Rows x, Rows out,
                std::uint32_t n);

    /** out[t] += scale * w x[t] for n token rows (a LoRA's B side,
     *  added onto the base layer's output). */
    void linear_add(const Mat& w, Rows x, Rows out, std::uint32_t n,
                    float scale);

    /**
     * LayerNorm without affine over n rows of width d, then
     * out = ln(x) * (1 + scale) + shift, scale and shift read from slot
     * mod at the given offsets.
     */
    void ln_mod(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                Slot mod, std::uint32_t shift_off, std::uint32_t scale_off,
                float eps);

    /**
     * An RMS norm over n rows of width d, times and plus vectors of slot
     * m: out = x / sqrt(mean(x^2) + eps) * m[scale_off + i] +
     * m[shift_off + i].
     */
    void rms_norm(Rows x, Rows out, std::uint32_t n, std::uint32_t d, Slot m,
                  std::uint32_t shift_off, std::uint32_t scale_off,
                  float eps);

    /**
     * Per-head RMS norm (weight norm, hd floats) then RoPE in place on
     * n rows of heads x hd: pair (2 i, 2 i + 1) of token t rotates by
     * the angle whose cosine and sine sit in slots cos_s and sin_s at
     * row rope_row0 + t (hd floats per row); with rotate_half, pair
     * (i, i + hd / 2).
     * @throws std::invalid_argument when norm is not hd long or hd is
     *     odd.
     */
    void head_norm_rope(Rows x, std::uint32_t n, std::uint32_t heads,
                        std::uint32_t hd, std::span<const float> norm,
                        Slot cos_s, Slot sin_s, std::uint32_t rope_row0,
                        float eps, bool rotate_half = false);

    /**
     * Unmasked multi-head attention: n queries over n keys and values,
     * all rows heads x hd, softmax(q k^T / sqrt(hd)) v into out. With
     * cuBLAS, two strided batched GEMMs (one head a batch entry) around
     * a softmax, over blocks of queries whose scores fit slot scores;
     * without it, or with LOCUS_CUDA_ATTN_GEMM=0, one warp per query
     * and head with an online softmax. kh and vt are unused (VulkanSeq
     * builds head planes there).
     * @throws std::invalid_argument when hd is 0 or over 256, or a
     *     count is 0.
     */
    void attention(Rows q, Rows k, Rows v, Rows out, std::uint32_t n,
                   std::uint32_t heads, std::uint32_t hd, Slot kh, Slot vt,
                   Slot scores);

    /**
     * attention() with n_q queries over n_kv keys and values (for
     * example image rows onto text rows); out has n_q rows.
     */
    void cross_attention(Rows q, std::uint32_t n_q, Rows k, Rows v,
                         std::uint32_t n_kv, Rows out, std::uint32_t heads,
                         std::uint32_t hd, Slot kh, Slot vt, Slot scores);

    /** torch's tanh GELU in place on n rows of width d. */
    void gelu_tanh(Rows x, std::uint32_t n, std::uint32_t d);

    /** The exact (erf) GELU in place on n rows of width d. */
    void gelu_erf(Rows x, std::uint32_t n, std::uint32_t d);

    /** silu(x) * y in place on x's n rows of width d. */
    void swiglu(Rows x, Rows y, std::uint32_t n, std::uint32_t d);

    /**
     * LayerNorm with weight and bias (d floats each) over n rows of
     * width d into out.
     * @throws std::invalid_argument when w or b is not d long.
     */
    void layer_norm(Rows x, Rows out, std::uint32_t n, std::uint32_t d,
                    std::span<const float> w, std::span<const float> b,
                    float eps);

    /** x[t][i] += y[t][i] on n rows of width d. */
    void add(Rows x, Rows y, std::uint32_t n, std::uint32_t d);

    /** x[t][i] += gate[i] * y[t][i] on n rows of width d; gate at
     *  gate_off in slot gate_s. */
    void gated_add(Rows x, Rows y, std::uint32_t n, std::uint32_t d,
                   Slot gate_s, std::uint32_t gate_off);

  private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

}  // namespace locus::backend
