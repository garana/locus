#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "locus/backend/cpu_ops.hpp"

namespace locus::backend {

/**
 * A sequence of GPU ops on resident activations, for the image
 * transformers whose whole step runs on the GPU (FLUX, i#372). The
 * activations live in numbered scratch slots between calls, so a step
 * uploads its inputs once and reads back only its output (also the
 * Janus vision tower); weights go
 * through the Vulkan weight pool (imported in place from the GGUF
 * mapping where the device can).
 *
 * Offsets, strides and sizes count floats; rows are token-major. Ops
 * record into an open command batch; flush() submits it and waits.
 * write() and read() flush first, so they see every op recorded before
 * them. Biases and norm weights are copied per batch, so they may live
 * anywhere.
 *
 * Holds the Vulkan backend's lock for its lifetime: create one per
 * step, on one thread, and keep other Vulkan calls out of its scope.
 */
class VulkanSeq {
  public:
    /** A scratch buffer index, below kSlots. */
    using Slot = std::uint32_t;
    static constexpr Slot kSlots = 20;

    /** @returns Whether the Vulkan backend is usable. */
    static bool available();

    /** Takes the backend lock and opens a batch.
     *  @throws std::runtime_error when Vulkan is not usable. */
    VulkanSeq();
    /** Submits nothing: drops an unflushed batch, releases the lock. */
    ~VulkanSeq();
    VulkanSeq(const VulkanSeq&) = delete;
    VulkanSeq& operator=(const VulkanSeq&) = delete;

    /** Makes slot s hold at least n floats (contents kept only when it
     *  already did). */
    void reserve(Slot s, std::size_t n);
    /** Copies v into slot s at off. */
    void write(Slot s, std::size_t off, std::span<const float> v);
    /** Copies out.size() floats from slot s at off. */
    void read(Slot s, std::size_t off, std::span<float> out);
    /** Submits the recorded ops and waits for them. */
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
     * m (i#1556): out = x / sqrt(mean(x^2) + eps) * m[scale_off + i] +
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
     * (i, i + hd / 2) (i#1556).
     */
    void head_norm_rope(Rows x, std::uint32_t n, std::uint32_t heads,
                        std::uint32_t hd, std::span<const float> norm,
                        Slot cos_s, Slot sin_s, std::uint32_t rope_row0,
                        float eps, bool rotate_half = false);

    /**
     * Unmasked multi-head attention: n queries over n keys and values,
     * all rows heads x hd, softmax(q k^T / sqrt(hd)) v into out. With
     * hd a multiple of 4 up to 128 and every offset and stride a
     * multiple of 4, it runs in one pass (flash_attn.comp, i#640) and
     * leaves kh, vt and scores alone. Otherwise, or with
     * LOCUS_VK_FLASH=0, slots kh and vt hold the per-head K and V^T
     * planes it builds and scores the score blocks (queries run in
     * blocks within the attention scratch cap).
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

    /** silu(x) * y in place on x's n rows of width d (FLUX.2's
     *  feed-forward gate, i#1517). */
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
