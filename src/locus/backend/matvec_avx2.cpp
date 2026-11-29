// AVX2 + FMA kernels for x86-64 CPUs that have them (Haswell and
// later); the registry picks them when sys::detect() reports AVX2.
// Where this file has no kernel, the avx2 backend runs the sse4 ones.
//
// Only the functions below get the AVX2 + FMA target (a pragma opened
// after every header is in), so the inline copies of header and
// standard-library functions this TU emits carry no AVX2 instructions
// into code that runs on a CPU without it (the linker keeps one copy of
// each).

#include "locus/backend/variants.hpp"

#if defined(__x86_64__)

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "iq_grids.h"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), \
                             apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

namespace locus::backend {

namespace {

std::uint16_t load_u16(const std::byte* p) {
    std::uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

float dot_f32_avx2(const float* w, const float* x,
                   std::size_t n) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),
                              _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum(acc);
    for (; i < n; ++i) {
        s += w[i] * x[i];
    }
    return s;
}

/** One Q8_0 block: f16 scale + 32 int8 quants (34 bytes). */
float dot_q8_0_block_avx2(const std::byte* blk, const float* x) {
    const float d = f16_to_f32(load_u16(blk));
    const auto* q = reinterpret_cast<const std::int8_t*>(blk + 2);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 32; g += 8) {
        const __m128i q8 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(q + g));
        const __m256 wf = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(q8));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + g), acc);
    }
    return d * hsum(acc);
}

// Block-32 weights (Q8_0, Q4_0, IQ4_NL, Q5_0) against a Q8_0
// activation. A decoder turns one block into its 32 int8 weights in
// one vector, weight j in byte j (the activation's order). Per (row,
// token) the block's exact int dot sits in eight int32 lanes, and one
// FMA per block adds lanes * (w_d * x_d) to that pair's eight float
// sums; a horizontal sum ends the row. Every kernel below does these
// steps for each pair, so a row gets the same bits whatever its tile
// or batch size.

/** Q8_0 (34 B blocks): the int8 weights after the f16 scale. */
struct DecQ8_0 {
    static constexpr std::size_t kBlk = 34;
    __m256i operator()(const std::byte* blk) const {
        return _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(blk + 2));
    }
};

/** Q4_0 and IQ4_NL (18 B blocks): weights 0-15 from the low nibbles,
 *  16-31 from the high ones, minus 8 (Q4_0) or through kvalues_iq4nl
 *  (IQ4_NL), as scalar unpack_block32. */
struct DecNib32 {
    static constexpr std::size_t kBlk = 18;
    bool iq4nl;
    __m256i operator()(const std::byte* blk) const {
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m256i nib = _mm256_and_si256(
            _mm256_set_m128i(_mm_srli_epi16(b, 4), b),
            _mm256_set1_epi8(0x0f));
        if (iq4nl) {
            const __m128i t = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(kvalues_iq4nl));
            return _mm256_shuffle_epi8(_mm256_set_m128i(t, t), nib);
        }
        return _mm256_sub_epi8(nib, _mm256_set1_epi8(8));
    }
};

/** Q5_0 (22 B blocks): nibble j as Q4_0's, bit j of the 32-bit qh as
 *  its fifth bit, minus 16. */
struct DecQ5_0 {
    static constexpr std::size_t kBlk = 22;
    __m256i operator()(const std::byte* blk) const {
        std::uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        // Byte j of rep is byte j / 8 of qh; the mask keeps bit j % 8.
        const __m256i rep = _mm256_shuffle_epi8(
            _mm256_set1_epi32(static_cast<int>(qh)),
            _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202,
                              0x0101010101010101, 0));
        const __m256i bit = _mm256_set1_epi64x(
            static_cast<long long>(0x8040201008040201ull));
        const __m256i high = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit), bit),
            _mm256_set1_epi8(0x10));
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m256i nib = _mm256_and_si256(
            _mm256_set_m128i(_mm_srli_epi16(b, 4), b),
            _mm256_set1_epi8(0x0f));
        return _mm256_sub_epi8(_mm256_or_si256(nib, high),
                               _mm256_set1_epi8(16));
    }
};

/**
 * @returns The eight int32 lane sums of 32 weights w against 32
 *     activations at x: lane l is products 4l..4l+3. maddubs takes |w|
 *     (unsigned) times x with w's sign, two products per int16: at most
 *     2 * 128 * 127, so no saturation, and a Q8_0 activation is never
 *     -128, so the sign flip cannot overflow.
 */
inline __m256i lanes32(__m256i w, __m256i abs_w, const std::int8_t* x) {
    const __m256i xv =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i p = _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(xv, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

/**
 * kR weight rows (row r at row0 + r * row_bytes) against kT tokens'
 * Q8_0 activations (token t: scales xd[t], quants xq[t]): each block
 * decoded once per row, each row's block once per token.
 *
 * @param out Row r, token t goes to out[r * stride + t].
 */
template <int kR, int kT, class Dec>
void tile_block32(const std::byte* row0, std::size_t row_bytes,
                  const float* const* xd, const std::int8_t* const* xq,
                  std::size_t nb, const Dec& dec, float* out,
                  std::size_t stride) {
    __m256 acc[kR][kT];
    for (int r = 0; r < kR; ++r) {
        for (int t = 0; t < kT; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i w[kR], abs_w[kR];
        float wd[kR];
        for (int r = 0; r < kR; ++r) {
            const std::byte* blk = row0 + r * row_bytes + b * Dec::kBlk;
            w[r] = dec(blk);
            abs_w[r] = _mm256_abs_epi8(w[r]);
            wd[r] = f16_to_f32(load_u16(blk));
        }
        for (int t = 0; t < kT; ++t) {
            const std::int8_t* x = xq[t] + b * 32;
            const float xs = xd[t][b];
            for (int r = 0; r < kR; ++r) {
                const __m256 p =
                    _mm256_cvtepi32_ps(lanes32(w[r], abs_w[r], x));
                acc[r][t] = _mm256_fmadd_ps(p, _mm256_set1_ps(wd[r] * xs),
                                            acc[r][t]);
            }
        }
    }
    for (int r = 0; r < kR; ++r) {
        for (int t = 0; t < kT; ++t) {
            out[r * stride + t] = hsum(acc[r][t]);
        }
    }
}

/** @returns Whether w is a block-32 type with whole blocks per row. */
bool block32_type(const Mat& w) {
    using T = gguf::TensorType;
    return w.cols % 32 == 0 &&
           (w.type == T::kQ8_0 || w.type == T::kQ4_0 ||
            w.type == T::kIQ4_NL || w.type == T::kQ5_0);
}

/** Calls f with w's block-32 decoder. */
template <class F>
void with_dec(const Mat& w, const F& f) {
    using T = gguf::TensorType;
    if (w.type == T::kQ8_0) {
        f(DecQ8_0{});
    } else if (w.type == T::kQ5_0) {
        f(DecQ5_0{});
    } else {
        f(DecNib32{w.type == T::kIQ4_NL});
    }
}

/**
 * Rows [0, rows) of a block-32 matrix against tokens [t0, t1) of a
 * batch (token t's scales at xd + t * nb, quants at xq + t * cols):
 * two rows by four tokens a tile, the edges in smaller ones.
 */
template <class Dec>
void block32_rows(const Mat& w, const float* xd, const std::int8_t* xq,
                  std::uint32_t t0, std::uint32_t t1, const Dec& dec,
                  float* out, std::size_t stride) {
    constexpr int kR = 2;
    constexpr int kT = 4;
    const std::size_t nb = w.cols / 32;
    const std::size_t rb = nb * Dec::kBlk;
    const auto run = [&]<int R, int T>(std::uint32_t r, std::uint32_t t) {
        const float* d[T];
        const std::int8_t* q[T];
        for (int k = 0; k < T; ++k) {
            d[k] = xd + (t + k) * nb;
            q[k] = xq + (t + k) * w.cols;
        }
        tile_block32<R, T>(w.data + r * rb, rb, d, q, nb, dec,
                           out + r * stride + t, stride);
    };
    std::uint32_t r = 0;
    for (; r + kR <= w.rows; r += kR) {
        std::uint32_t t = t0;
        for (; t + kT <= t1; t += kT) {
            run.template operator()<kR, kT>(r, t);
        }
        for (; t < t1; ++t) {
            run.template operator()<kR, 1>(r, t);
        }
    }
    for (; r < w.rows; ++r) {
        std::uint32_t t = t0;
        for (; t + kT <= t1; t += kT) {
            run.template operator()<1, kT>(r, t);
        }
        for (; t < t1; ++t) {
            run.template operator()<1, 1>(r, t);
        }
    }
}

}  // namespace

void matvec_avx2(const Mat& w, std::span<const float> x,
                 std::span<float> out) {
    if (w.type == gguf::TensorType::kF32) {
        const auto* rows = reinterpret_cast<const float*>(w.data);
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            out[r] = dot_f32_avx2(
                rows + static_cast<std::size_t>(r) * w.cols,
                x.data(), w.cols);
        }
        return;
    }
    if (w.type == gguf::TensorType::kQ8_0) {
        const std::size_t row_bytes = w.cols / 32ull * 34ull;
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            const std::byte* row = w.data + r * row_bytes;
            float acc = 0.0f;
            for (std::uint32_t b = 0; b < w.cols / 32; ++b) {
                acc += dot_q8_0_block_avx2(row + b * 34,
                                           x.data() + b * 32);
            }
            out[r] = acc;
        }
        return;
    }
    // Other types: the sse4 kernels (their AVX build when there is
    // one; every AVX2 CPU has AVX), not the scalar reference (i#1276).
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
    sse4_avx::matvec_sse4(w, x, out);
#else
    matvec_sse4(w, x, out);
#endif
}

void matvec_avx2_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out) {
    if (!block32_type(w)) {
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
        sse4_avx::matvec_sse4_q8k(w, x, out);
#else
        matvec_sse4_q8k(w, x, out);
#endif
        return;
    }
    thread_local std::vector<float> xd;
    thread_local std::vector<std::int8_t> xq;
    xd.resize(w.cols / 32);
    xq.resize(w.cols);
    quantize_activation_q8_0(x, xd.data(), xq.data());
    with_dec(w, [&](const auto& dec) {
        block32_rows(w, xd.data(), xq.data(), 0, 1, dec, out.data(), 1);
    });
}

void matvec_q8k_batch_pre_avx2(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch,
                               std::uint32_t n) {
    if (!block32_type(w)) {
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
        sse4_avx::matvec_q8k_batch_pre_sse4(w, b, out_batch, n);
#else
        matvec_q8k_batch_pre_sse4(w, b, out_batch, n);
#endif
        return;
    }
    // Tokens in tiles whose quantized activations stay in L2 (about
    // 96 KB), every row over each tile while it is in cache.
    const std::uint32_t tile = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, (std::size_t{96} << 10) / w.cols));
    with_dec(w, [&](const auto& dec) {
        for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
            block32_rows(w, b.d.data(), b.qs.data(), t0,
                         std::min(n, t0 + tile), dec, out_batch.data(), n);
        }
    });
}

void matvec_batch_avx2_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n) {
    if (!block32_type(w)) {
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
        sse4_avx::matvec_batch_sse4_q8k(w, x_batch, out_batch, n);
#else
        matvec_batch_sse4_q8k(w, x_batch, out_batch, n);
#endif
        return;
    }
    // The sse4 batch layout for block-32 types: per token nb scales in
    // d and cols quants in qs.
    thread_local QuantBatch b;
    b.n = n;
    b.d.resize(w.cols / 32 * n);
    b.qs.resize(std::size_t{w.cols} * n);
    for (std::uint32_t t = 0; t < n; ++t) {
        quantize_activation_q8_0(x_batch.subspan(t * w.cols, w.cols),
                                 b.d.data() + t * (w.cols / 32),
                                 b.qs.data() + t * w.cols);
    }
    matvec_q8k_batch_pre_avx2(w, b, out_batch, n);
}

}  // namespace locus::backend

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#endif  // __x86_64__
