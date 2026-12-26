// SSE4.1 kernels for x86-64 CPUs that have it; the registry picks them
// when sys::detect() reports SSE4.1.
//
// Only the functions below get the SSE4.1 target (a pragma opened
// after every header is in), so the inline copies of header and
// standard-library functions this TU emits carry no SSE4.1
// instructions into code that runs on a CPU without it (the linker
// keeps one copy of each). matvec_sse4_avx.cpp includes this file
// inside its own "sse4.1,avx" region, so the pragma here is skipped.

#include "locus/backend/variants.hpp"

#if defined(__x86_64__) && defined(LOCUS_HAS_SSE4_VARIANT)

#include <smmintrin.h>  // SSE4.1
#if defined(LOCUS_SSE4_AVX_VARIANT)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

#include "iq_grids.h"

#if !defined(LOCUS_SSE4_AVX_VARIANT)
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.1"))), \
                             apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("sse4.1")
#endif
#endif

namespace locus::backend {
// matvec_sse4_avx.cpp compiles this file again with AVX enabled, into
// sse4_avx:: (variants.hpp).
#if defined(LOCUS_SSE4_AVX_VARIANT)
namespace sse4_avx {
namespace self = ::locus::backend::sse4_avx;
#else
namespace self = ::locus::backend;
#endif

namespace {

std::uint16_t load_u16(const std::byte* p) {
    std::uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float hsum(__m128 v) {
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}

float dot_f32_sse4(const float* w, const float* x,
                   std::size_t n) {
    __m128 acc = _mm_setzero_ps();
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = _mm_add_ps(
            _mm_mul_ps(_mm_loadu_ps(w + i), _mm_loadu_ps(x + i)),
            acc);
    }
    float s = hsum(acc);
    for (; i < n; ++i) {
        s += w[i] * x[i];
    }
    return s;
}

/** @returns bf16 h as f32 (exact: a bf16 is the top half of an f32). */
float bf16_one(std::uint16_t h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/**
 * BF16 row . f32 x (i#982). Each 8 weights widen exactly (a 16-bit
 * left shift, as an interleave with zeros) into two 4-lane chains,
 * summed at the end, as the NEON kernel does: not the scalar dot's
 * single chain (agrees to float rounding). dot_bf16_tile4 gives the
 * same bits for each of its tokens.
 */
float dot_bf16_sse4(const std::uint16_t* w, const float* x,
                    std::size_t n) {
    const __m128i zero = _mm_setzero_si128();
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m128 lo = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, v));
        const __m128 hi = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, v));
        a0 = _mm_add_ps(_mm_mul_ps(lo, _mm_loadu_ps(x + i)), a0);
        a1 = _mm_add_ps(_mm_mul_ps(hi, _mm_loadu_ps(x + i + 4)), a1);
    }
    float s = hsum(_mm_add_ps(a0, a1));
    for (; i < n; ++i) {
        s += bf16_one(w[i]) * x[i];
    }
    return s;
}

/**
 * dot_bf16_sse4 of one BF16 row against 4 tokens x0..x3 (n floats
 * each) at once, so the row is read once for the 4 (i#982). Each token
 * keeps its own two chains in dot_bf16_sse4's order: out[k] has its
 * bits.
 */
void dot_bf16_tile4(const std::uint16_t* w, const float* const x[4],
                    std::size_t n, float out[4]) {
    const __m128i zero = _mm_setzero_si128();
    __m128 a0[4], a1[4];
    for (int k = 0; k < 4; ++k) {
        a0[k] = _mm_setzero_ps();
        a1[k] = _mm_setzero_ps();
    }
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m128 lo = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, v));
        const __m128 hi = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, v));
        for (int k = 0; k < 4; ++k) {
            a0[k] = _mm_add_ps(_mm_mul_ps(lo, _mm_loadu_ps(x[k] + i)), a0[k]);
            a1[k] =
                _mm_add_ps(_mm_mul_ps(hi, _mm_loadu_ps(x[k] + i + 4)), a1[k]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        float s = hsum(_mm_add_ps(a0[k], a1[k]));
        for (std::size_t j = i; j < n; ++j) {
            s += bf16_one(w[j]) * x[k][j];
        }
        out[k] = s;
    }
}

/** dot_f32_sse4 of one F32 row against 4 tokens at once (i#982), each
 *  token in dot_f32_sse4's order: out[k] has its bits. */
void dot_f32_tile4(const float* w, const float* const x[4], std::size_t n,
                   float out[4]) {
    __m128 acc[4];
    for (int k = 0; k < 4; ++k) {
        acc[k] = _mm_setzero_ps();
    }
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 wv = _mm_loadu_ps(w + i);
        for (int k = 0; k < 4; ++k) {
            acc[k] = _mm_add_ps(_mm_mul_ps(wv, _mm_loadu_ps(x[k] + i)), acc[k]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        float s = hsum(acc[k]);
        for (std::size_t j = i; j < n; ++j) {
            s += w[j] * x[k][j];
        }
        out[k] = s;
    }
}

/** Weight bytes a row block of batch_rows_tile4 holds: half of a
 *  256 KiB L2, so the block stays there while the tokens pass. */
constexpr std::size_t kRowBlockBytes = std::size_t{128} << 10;

/**
 * The F32 / BF16 batch (i#982): rows in blocks of about kRowBlockBytes,
 * and over each block every token, 4 at a time (the last ones one at a
 * time). A row is then read from memory once per call and from L2 once
 * per 4 tokens, where a pass of 4 tokens over every row would read it
 * from L3 or memory each time. out is row-major (out[r * n + t]), and
 * every value has the per-token kernel's bits (the order only changes
 * which row and token come next).
 *
 * @param row_bytes The bytes of one weight row (sets the block's rows).
 */
template <class Row, class Tile, class One>
void batch_rows_tile4(const Mat& w, const float* xb, float* out,
                      std::uint32_t n, std::size_t row_bytes, Row row,
                      Tile tile, One one) {
    const std::size_t cols = w.cols;
    // At least 4 rows; a block past the last row just ends there.
    const std::uint32_t block = static_cast<std::uint32_t>(std::clamp<
        std::size_t>(kRowBlockBytes / std::max<std::size_t>(row_bytes, 1), 4,
                     std::max<std::size_t>(w.rows, 4)));
    for (std::uint32_t r0 = 0; r0 < w.rows; r0 += block) {
        const std::uint32_t r1 = std::min(w.rows, r0 + block);
        std::uint32_t t = 0;
        for (; t + 4 <= n; t += 4) {
            const float* const x[4] = {xb + t * cols, xb + (t + 1) * cols,
                                       xb + (t + 2) * cols,
                                       xb + (t + 3) * cols};
            for (std::uint32_t r = r0; r < r1; ++r) {
                float o[4];
                tile(row(r), x, cols, o);
                for (int k = 0; k < 4; ++k) {
                    out[std::size_t{r} * n + t + k] = o[k];
                }
            }
        }
        for (; t < n; ++t) {
            for (std::uint32_t r = r0; r < r1; ++r) {
                out[std::size_t{r} * n + t] =
                    one(row(r), xb + t * cols, cols);
            }
        }
    }
}

/** One Q8_0 block: f16 scale + 32 int8 quants (34 bytes). */
float dot_q8_0_block_sse4(const std::byte* blk, const float* x) {
    const float d = f16_to_f32(load_u16(blk));
    const auto* q = reinterpret_cast<const std::int8_t*>(blk + 2);
    __m128 acc = _mm_setzero_ps();
    for (int g = 0; g < 32; g += 4) {
        std::int32_t packed;
        std::memcpy(&packed, q + g, sizeof(packed));
        const __m128 wf = _mm_cvtepi32_ps(
            _mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed)));
        acc = _mm_add_ps(_mm_mul_ps(wf, _mm_loadu_ps(x + g)), acc);
    }
    return d * hsum(acc);
}

/** get_scale_min_k4; matches scale_min_k4 in cpu_ops.cpp. */
void scale_min_k4_sse(int j, const std::uint8_t* q,
                      std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0f) |
                                      ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) |
                                      ((q[j] >> 6) << 4));
    }
}

/** One step of accum16_q4k_sse: values K..K+3. K is a template
 * argument because _mm_srli_si128 takes an 8-bit immediate; a loop
 * variable there only compiled where -O3 unrolled the loop. */
template <int K>
__m128 accum4_q4k_sse(__m128 acc, __m128i vals, __m128 dv, __m128 mv,
                      const float* xp) {
    const __m128i v4 = _mm_srli_si128(vals, K);
    __m128 f = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(v4));
    f = _mm_sub_ps(_mm_mul_ps(f, dv), mv);
    return _mm_add_ps(acc, _mm_mul_ps(f, _mm_loadu_ps(xp + K)));
}

/** Accumulates 16 unsigned nibble values (each byte 0..15) as
 * (d*v - m)*x into acc. */
__m128 accum16_q4k_sse(__m128 acc, __m128i vals, float d, float m,
                       const float* xp) {
    const __m128 dv = _mm_set1_ps(d), mv = _mm_set1_ps(m);
    acc = accum4_q4k_sse<0>(acc, vals, dv, mv, xp);
    acc = accum4_q4k_sse<4>(acc, vals, dv, mv, xp);
    acc = accum4_q4k_sse<8>(acc, vals, dv, mv, xp);
    return accum4_q4k_sse<12>(acc, vals, dv, mv, xp);
}

/** One Q4_K super-block (256 elems, 144 bytes): fused dequant +
 * dot, mirroring dequant_block_q4_k. */
float dot_q4_k_block_sse4(const std::byte* blk, const float* x) {
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    const auto* scales =
        reinterpret_cast<const std::uint8_t*>(blk + 4);
    const auto* q =
        reinterpret_cast<const std::uint8_t*>(blk + 16);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128 acc = _mm_setzero_ps();
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc, mn;
        scale_min_k4_sse(is + 0, scales, sc, mn);
        const float d1 = d * sc, m1 = dmin * mn;
        scale_min_k4_sse(is + 1, scales, sc, mn);
        const float d2 = d * sc, m2 = dmin * mn;
        const __m128i qb0 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        const __m128i qb1 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(q + 16));
        acc = accum16_q4k_sse(acc, _mm_and_si128(qb0, mask), d1,
                              m1, x + j);
        acc = accum16_q4k_sse(acc, _mm_and_si128(qb1, mask), d1,
                              m1, x + j + 16);
        acc = accum16_q4k_sse(
            acc, _mm_and_si128(_mm_srli_epi16(qb0, 4), mask), d2,
            m2, x + j + 32);
        acc = accum16_q4k_sse(
            acc, _mm_and_si128(_mm_srli_epi16(qb1, 4), mask), d2,
            m2, x + j + 48);
        q += 32;
        is += 2;
    }
    return hsum(acc);
}

/** One step of accum16_q6k_sse: values K..K+3 (K an immediate, as in
 * accum4_q4k_sse). */
template <int K>
__m128 accum4_q6k_sse(__m128 acc, __m128i sv, __m128 s,
                      const float* xp) {
    const __m128i v4 = _mm_srli_si128(sv, K);
    const __m128 f = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v4));
    return _mm_add_ps(
        acc, _mm_mul_ps(_mm_mul_ps(f, s), _mm_loadu_ps(xp + K)));
}

/** Accumulates 16 Q6_K combined values (each byte 0..63) as
 * (v - 32) * dsc * x into acc. */
__m128 accum16_q6k_sse(__m128 acc, __m128i vals, float dsc,
                       const float* xp) {
    const __m128i sv = _mm_sub_epi8(vals, _mm_set1_epi8(32));
    const __m128 s = _mm_set1_ps(dsc);
    acc = accum4_q6k_sse<0>(acc, sv, s, xp);
    acc = accum4_q6k_sse<4>(acc, sv, s, xp);
    acc = accum4_q6k_sse<8>(acc, sv, s, xp);
    return accum4_q6k_sse<12>(acc, sv, s, xp);
}

/** Reconstructs 16 Q6_K combined values (0..63) from ql (high
 * nibble if HIGH) and qh 2 bits at qh_shift, shifted into place. */
__m128i q6k_vals_sse(__m128i qlb, __m128i qhb, bool high,
                     int qh_shift) {
    const __m128i mask4 = _mm_set1_epi8(0x0f);
    const __m128i low =
        high ? _mm_and_si128(_mm_srli_epi16(qlb, 4), mask4)
             : _mm_and_si128(qlb, mask4);
    const __m128i hbits = _mm_slli_epi16(
        _mm_and_si128(_mm_srli_epi16(qhb, qh_shift),
                      _mm_set1_epi8(3)),
        4);
    return _mm_or_si128(low, hbits);
}

/** One Q6_K super-block (256 elems, 210 bytes): fused dequant +
 * dot, mirroring dequant_block_q6_k. */
float dot_q6_k_block_sse4(const std::byte* blk, const float* x) {
    const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* qh =
        reinterpret_cast<const std::uint8_t*>(blk + 128);
    const auto* sc =
        reinterpret_cast<const std::int8_t*>(blk + 192);
    const float d = f16_to_f32(load_u16(blk + 208));
    __m128 acc = _mm_setzero_ps();
    for (int n = 0; n < 256; n += 128) {
        const __m128i ql0 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(ql));
        const __m128i ql1 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(ql + 16));
        const __m128i ql2 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(ql + 32));
        const __m128i ql3 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(ql + 48));
        const __m128i qh0 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(qh));
        const __m128i qh1 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(qh + 16));
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql0, qh0, false, 0), d * sc[0],
            x + n);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql1, qh1, false, 0), d * sc[1],
            x + n + 16);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql2, qh0, false, 2), d * sc[2],
            x + n + 32);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql3, qh1, false, 2), d * sc[3],
            x + n + 48);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql0, qh0, true, 4), d * sc[4],
            x + n + 64);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql1, qh1, true, 4), d * sc[5],
            x + n + 80);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql2, qh0, true, 6), d * sc[6],
            x + n + 96);
        acc = accum16_q6k_sse(
            acc, q6k_vals_sse(ql3, qh1, true, 6), d * sc[7],
            x + n + 112);
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return hsum(acc);
}

// R11 batched matvec: block-outer / token-inner so each weight block
// is streamed from DRAM once and reused across all n tokens (n-fold
// less weight traffic), with the dequant precomputed once per block.
// Each token's accumulator runs the identical accum16 sequence + hsum
// as the per-token kernel, so the output is byte-identical to n
// matvec_sse4() calls. out is row-major: out[r*n + t].

void batch_q4_k_sse(const Mat& w, const float* xb, float* ob,
                    std::uint32_t n) {
    const std::size_t rb = w.cols / 256ull * 144ull;
    const std::uint32_t nblk = w.cols / 256;
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (std::uint32_t r = 0; r < w.rows; ++r) {
        const std::byte* row = w.data + r * rb;
        float* o = ob + static_cast<std::size_t>(r) * n;
        for (std::uint32_t t = 0; t < n; ++t) {
            o[t] = 0.0f;
        }
        for (std::uint32_t b = 0; b < nblk; ++b) {
            const std::byte* blk = row + b * 144;
            const float d = f16_to_f32(load_u16(blk));
            const float dmin = f16_to_f32(load_u16(blk + 2));
            const auto* scales =
                reinterpret_cast<const std::uint8_t*>(blk + 4);
            const auto* q =
                reinterpret_cast<const std::uint8_t*>(blk + 16);
            __m128i gv[16];
            float gd[16], gm[16];
            std::uint32_t goff[16];
            int gi = 0, is = 0;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, mn;
                scale_min_k4_sse(is + 0, scales, sc, mn);
                const float d1 = d * sc, m1 = dmin * mn;
                scale_min_k4_sse(is + 1, scales, sc, mn);
                const float d2 = d * sc, m2 = dmin * mn;
                const __m128i qb0 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(q));
                const __m128i qb1 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(q + 16));
                const std::uint32_t xb0 = b * 256 + j;
                gv[gi] = _mm_and_si128(qb0, mask);
                gd[gi] = d1, gm[gi] = m1, goff[gi] = xb0, ++gi;
                gv[gi] = _mm_and_si128(qb1, mask);
                gd[gi] = d1, gm[gi] = m1, goff[gi] = xb0 + 16, ++gi;
                gv[gi] = _mm_and_si128(_mm_srli_epi16(qb0, 4), mask);
                gd[gi] = d2, gm[gi] = m2, goff[gi] = xb0 + 32, ++gi;
                gv[gi] = _mm_and_si128(_mm_srli_epi16(qb1, 4), mask);
                gd[gi] = d2, gm[gi] = m2, goff[gi] = xb0 + 48, ++gi;
                q += 32;
                is += 2;
            }
            for (std::uint32_t t = 0; t < n; ++t) {
                const float* xt =
                    xb + static_cast<std::size_t>(t) * w.cols;
                __m128 bacc = _mm_setzero_ps();
                for (int i = 0; i < 16; ++i) {
                    bacc = accum16_q4k_sse(bacc, gv[i], gd[i], gm[i],
                                           xt + goff[i]);
                }
                o[t] += hsum(bacc);
            }
        }
    }
}

void batch_q6_k_sse(const Mat& w, const float* xb, float* ob,
                    std::uint32_t n) {
    const std::size_t rb = w.cols / 256ull * 210ull;
    const std::uint32_t nsb = w.cols / 256;
    for (std::uint32_t r = 0; r < w.rows; ++r) {
        const std::byte* row = w.data + r * rb;
        float* o = ob + static_cast<std::size_t>(r) * n;
        for (std::uint32_t t = 0; t < n; ++t) {
            o[t] = 0.0f;
        }
        for (std::uint32_t b = 0; b < nsb; ++b) {
            const std::byte* blk = row + b * 210;
            const auto* qlp =
                reinterpret_cast<const std::uint8_t*>(blk);
            const auto* qhp =
                reinterpret_cast<const std::uint8_t*>(blk + 128);
            const auto* scp =
                reinterpret_cast<const std::int8_t*>(blk + 192);
            const float d = f16_to_f32(load_u16(blk + 208));
            __m128i gv[16];
            float gdsc[16];
            std::uint32_t goff[16];
            int gi = 0;
            for (int nn = 0; nn < 256; nn += 128) {
                const __m128i q0 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qlp));
                const __m128i q1 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qlp + 16));
                const __m128i q2 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qlp + 32));
                const __m128i q3 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qlp + 48));
                const __m128i h0 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qhp));
                const __m128i h1 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qhp + 16));
                const std::uint32_t base = b * 256 + nn;
                gv[gi] = q6k_vals_sse(q0, h0, false, 0);
                gdsc[gi] = d * scp[0], goff[gi] = base, ++gi;
                gv[gi] = q6k_vals_sse(q1, h1, false, 0);
                gdsc[gi] = d * scp[1], goff[gi] = base + 16, ++gi;
                gv[gi] = q6k_vals_sse(q2, h0, false, 2);
                gdsc[gi] = d * scp[2], goff[gi] = base + 32, ++gi;
                gv[gi] = q6k_vals_sse(q3, h1, false, 2);
                gdsc[gi] = d * scp[3], goff[gi] = base + 48, ++gi;
                gv[gi] = q6k_vals_sse(q0, h0, true, 4);
                gdsc[gi] = d * scp[4], goff[gi] = base + 64, ++gi;
                gv[gi] = q6k_vals_sse(q1, h1, true, 4);
                gdsc[gi] = d * scp[5], goff[gi] = base + 80, ++gi;
                gv[gi] = q6k_vals_sse(q2, h0, true, 6);
                gdsc[gi] = d * scp[6], goff[gi] = base + 96, ++gi;
                gv[gi] = q6k_vals_sse(q3, h1, true, 6);
                gdsc[gi] = d * scp[7], goff[gi] = base + 112, ++gi;
                qlp += 64;
                qhp += 32;
                scp += 8;
            }
            for (std::uint32_t t = 0; t < n; ++t) {
                const float* xt =
                    xb + static_cast<std::size_t>(t) * w.cols;
                __m128 bacc = _mm_setzero_ps();
                for (int i = 0; i < 16; ++i) {
                    bacc = accum16_q6k_sse(bacc, gv[i], gdsc[i],
                                           xt + goff[i]);
                }
                o[t] += hsum(bacc);
            }
        }
    }
}

}  // namespace

void matvec_sse4(const Mat& w, std::span<const float> x,
                 std::span<float> out) {
    if (w.type == gguf::TensorType::kF32) {
        const auto* rows = reinterpret_cast<const float*>(w.data);
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            out[r] = dot_f32_sse4(
                rows + static_cast<std::size_t>(r) * w.cols,
                x.data(), w.cols);
        }
        return;
    }
    if (w.type == gguf::TensorType::kBF16) {
        const auto* rows = reinterpret_cast<const std::uint16_t*>(w.data);
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            out[r] = dot_bf16_sse4(rows + static_cast<std::size_t>(r) * w.cols,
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
                acc += dot_q8_0_block_sse4(row + b * 34,
                                           x.data() + b * 32);
            }
            out[r] = acc;
        }
        return;
    }
    if (w.type == gguf::TensorType::kQ4_K) {
        const std::size_t row_bytes = w.cols / 256ull * 144ull;
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            const std::byte* row = w.data + r * row_bytes;
            float acc = 0.0f;
            for (std::uint32_t b = 0; b < w.cols / 256; ++b) {
                acc += dot_q4_k_block_sse4(row + b * 144,
                                           x.data() + b * 256);
            }
            out[r] = acc;
        }
        return;
    }
    if (w.type == gguf::TensorType::kQ6_K) {
        const std::size_t row_bytes = w.cols / 256ull * 210ull;
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            const std::byte* row = w.data + r * row_bytes;
            float acc = 0.0f;
            for (std::uint32_t b = 0; b < w.cols / 256; ++b) {
                acc += dot_q6_k_block_sse4(row + b * 210,
                                           x.data() + b * 256);
            }
            out[r] = acc;
        }
        return;
    }
    matvec(w, x, out);  // other types: scalar reference
}

namespace {

/** SSE4 Q3_K x Q8_K aux32[8]: 2-bit + hmask 3rd-bit unpack (-4 offset),
 *  6-bit scales unpacked from the packed 12 bytes, 16 groups x 2 with
 *  scale=(scales[j]-32); no min term. Bit-identical to scalar
 *  vec_dot_q3_k_q8_k. */
void q3_k_q8k_aux32_sse4(const std::byte* blk, const std::int8_t* q8,
                         std::int32_t aux32[8]) {
    constexpr std::uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const auto* hm = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* q3 = reinterpret_cast<const std::uint8_t*>(blk + 32);
    std::int8_t aux8[256];
    std::int8_t* a = aux8;
    std::uint8_t m = 1;
    const std::uint8_t* q3p = q3;
    for (int j = 0; j < 256; j += 128) {
        for (int sh = 0; sh < 8; sh += 2) {
            for (int l = 0; l < 32; ++l) {
                a[l] = static_cast<std::int8_t>((q3p[l] >> sh) & 3);
            }
            for (int l = 0; l < 32; ++l) {
                a[l] = static_cast<std::int8_t>(
                    a[l] - ((hm[l] & m) ? 0 : 4));
            }
            a += 32;
            m <<= 1;
        }
        q3p += 32;
    }
    std::uint32_t auxs[4];
    std::memcpy(auxs, blk + 96, 12);
    const std::uint32_t tmp = auxs[2];
    auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const auto* scales = reinterpret_cast<const std::int8_t*>(auxs);
    __m128i acc_lo = _mm_setzero_si128(), acc_hi = _mm_setzero_si128();
    const std::int8_t* ap = aux8;
    const std::int8_t* q8p = q8;
    for (int j = 0; j < 16; ++j) {
        const __m128i scv = _mm_set1_epi32(scales[j] - 32);
        for (int k = 0; k < 2; ++k) {
            const __m128i qv = _mm_cvtepi8_epi16(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q8p)));
            const __m128i av = _mm_cvtepi8_epi16(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ap)));
            const __m128i p = _mm_mullo_epi16(qv, av);
            acc_lo = _mm_add_epi32(
                acc_lo, _mm_mullo_epi32(_mm_cvtepi16_epi32(p), scv));
            acc_hi = _mm_add_epi32(
                acc_hi, _mm_mullo_epi32(
                            _mm_cvtepi16_epi32(_mm_srli_si128(p, 8)),
                            scv));
            q8p += 8;
            ap += 8;
        }
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32), acc_lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32 + 4), acc_hi);
}

/** @returns The sum of the four int32 lanes of v. */
int hsum_epi32_sse4(__m128i v) {
    const __m128i hi = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    const __m128i lo = _mm_add_epi32(hi, _mm_srli_si128(hi, 4));
    return _mm_cvtsi128_si32(lo);
}

/** SSE4 Q2_K x Q8_K: computes isum (the scaled 2-bit dot) and summs
 *  (the bsums min term) for one super-block. isuml over 16 values is a
 *  total, so maddubs pair-collapse is exact here (no overflow: 3*127
 *  per product). Bit-identical to scalar vec_dot_q2_k_q8_k. */
void q2_k_q8k_block_sse4(const std::byte* blk, const std::int8_t* q8,
                         const std::int16_t* bsums, int& isum,
                         int& summs) {
    const auto* sc = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* q2 = reinterpret_cast<const std::uint8_t*>(blk + 16);
    summs = 0;
    for (int j = 0; j < 16; ++j) {
        summs += bsums[j] * (sc[j] >> 4);
    }
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i m3 = _mm_set1_epi8(3);
    isum = 0;
    int is = 0;
    for (int k = 0; k < 2; ++k) {
        const __m128i q2lo = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(q2 + k * 32));
        const __m128i q2hi = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(q2 + k * 32 + 16));
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            const __m128i v0 = _mm_and_si128(
                _mm_srli_epi16(q2lo, shift), m3);  // 16 x 2-bit
            const __m128i v1 =
                _mm_and_si128(_mm_srli_epi16(q2hi, shift), m3);
            const __m128i qa = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8));
            const __m128i qb = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8 + 16));
            const int isum0 = hsum_epi32_sse4(
                _mm_madd_epi16(_mm_maddubs_epi16(v0, qa), ones));
            const int isum1 = hsum_epi32_sse4(
                _mm_madd_epi16(_mm_maddubs_epi16(v1, qb), ones));
            isum += (sc[is++] & 0xF) * isum0;
            isum += (sc[is++] & 0xF) * isum1;
            q8 += 32;
        }
    }
}

/** Byte order (0,8,1,9,...,7,15) inside each 16-byte chunk. Applied to
 *  both weights and q8, it makes each _mm_maddubs_epi16 pair-sum add
 *  elements e and e+8, which share the scalar lane e % 8. */
__m128i lane_pairs_mask() {
    return _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14,
                         7, 15);
}

/** Adds c0 * s0 + c1 * s1 (8 int16 per-lane sums each, signed scales)
 *  to the int32 lanes lo (0..3) and hi (4..7): s0 and s1 interleaved,
 *  one madd by the pair (c0, c1) gives both products of a lane, exactly
 *  (|s| < 2^15, |c| <= 128), one fast instruction where mullo_epi32 is
 *  two slow ones (i#719). */
void add_scaled_two(__m128i s0, __m128i s1, int c0, int c1, __m128i& lo,
                    __m128i& hi) {
    const __m128i scv = _mm_set1_epi32(static_cast<int>(
        (static_cast<std::uint32_t>(c1) << 16) |
        (static_cast<std::uint32_t>(c0) & 0xffffu)));
    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(s0, s1), scv));
    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(s0, s1), scv));
}

/** Adds c0 * s0 + c1 * s1 (8 int16 per-lane sums each, signed scales)
 *  folded into the 4 int32 lanes of acc: lane i takes lanes 2 i and
 *  2 i + 1 of each, by one madd per sum, exactly (|s| < 2^15, |c| <=
 *  128). Two steps fewer than add_scaled_two (no unpacks), in another
 *  lane grouping (i#1244). */
void add_scaled_four(__m128i s0, int c0, __m128i s1, int c1, __m128i& acc) {
    acc = _mm_add_epi32(
        acc, _mm_add_epi32(
                 _mm_madd_epi16(s0, _mm_set1_epi16(static_cast<short>(c0))),
                 _mm_madd_epi16(s1, _mm_set1_epi16(static_cast<short>(c1)))));
}

/** Unpacks a Q4_K / Q5_K block's 12 packed scale bytes (at blk + 4)
 *  as scalar vec_dot_q4_k_q8_k does: afterwards the bytes of utmp[0..1]
 *  are the eight 6-bit scales and those of utmp[2..3] the eight mins. */
void unpack_k_scales(const std::byte* blk, std::uint32_t utmp[4]) {
    constexpr std::uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f,
                            kmask3 = 0x03030303;
    std::memcpy(utmp, blk + 4, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
}

/** The Q4_K / Q5_K min term: bsums[j] * mins[j / 2] over j = 0..15, the
 *  mins being the bytes of utmp[2..3] after the scale unpack; one madd
 *  per 8 bsums (|bsum| <= 32 * 127, mins < 64: exact in int32). */
int k_min_term(const std::uint32_t utmp[4], const std::int16_t* bsums) {
    const auto mins16 = [](std::uint32_t m) {
        const __m128i v = _mm_cvtsi32_si128(static_cast<int>(m));
        return _mm_cvtepu8_epi16(_mm_unpacklo_epi8(v, v));
    };
    return hsum_epi32_sse4(_mm_add_epi32(
        _mm_madd_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums)),
            mins16(utmp[2])),
        _mm_madd_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums + 8)),
            mins16(utmp[3]))));
}

/** SSE4 Q4_K x Q8_K: fills aux32[0..3] (aux32[4..7] zero) and sumi (the
 *  bsums min term). q8il is the block's q8 in lane_pairs_mask order;
 *  the nibbles get the same shuffle, so _mm_maddubs_epi16 (unsigned
 *  nibble x signed q8) sums two products of one lane. Each group's
 *  int16 sums fold into 4 int32 lanes by one madd by its scale
 *  (i#1244), as q4_k_q8k_aux32_sse4_xt does, so a token gets the same
 *  bits alone or in a batch; the scalar kernel keeps 8 lanes, so the
 *  f32 sums may differ from it in the low bits. */
void q4_k_q8k_aux32_sse4(const std::byte* blk, const std::int8_t* q8il,
                         const std::int16_t* bsums, std::int32_t aux32[8],
                         int& sumi) {
    const auto* q4 = reinterpret_cast<const std::uint8_t*>(blk + 16);
    std::uint32_t utmp[4];
    unpack_k_scales(blk, utmp);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(utmp);
    sumi = k_min_term(utmp, bsums);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i il = lane_pairs_mask();
    __m128i acc = _mm_setzero_si128();
    // Sub-blocks 2k (low nibbles) and 2k + 1 (high nibbles) share one
    // 32-byte chunk: load and shuffle it once for both.
    for (int k = 0; k < 4; ++k) {
        const std::uint8_t* q4b = q4 + k * 32;
        const __m128i r0 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b)), il);
        const __m128i r1 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b + 16)),
            il);
        // Sub-block 2k + h's 8 per-lane int16 sums: |pair sum| <= 2 * 15
        // * 128 per maddubs lane (q8 >= -128), two of them <= 7680, exact.
        __m128i s[2];
        for (int h = 0; h < 2; ++h) {
            const std::int8_t* q8g = q8il + (2 * k + h) * 32;
            const __m128i n0 =
                h == 0 ? _mm_and_si128(r0, lo4)
                       : _mm_and_si128(_mm_srli_epi16(r0, 4), lo4);
            const __m128i n1 =
                h == 0 ? _mm_and_si128(r1, lo4)
                       : _mm_and_si128(_mm_srli_epi16(r1, 4), lo4);
            const __m128i a0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8g));
            const __m128i a1 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8g + 16));
            s[h] = _mm_add_epi16(_mm_maddubs_epi16(n0, a0),
                                 _mm_maddubs_epi16(n1, a1));
            acc = _mm_add_epi32(
                acc, _mm_madd_epi16(s[h], _mm_set1_epi16(static_cast<short>(
                                              scales[2 * k + h]))));
        }
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32), acc);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32 + 4),
                     _mm_setzero_si128());
}

/** SSE4 Q5_K x Q8_K: like q4_k_q8k_aux32_sse4, plus the 5th bit from
 *  hm (shuffled the same way) added in-register; the value stays
 *  unsigned [0,31], so maddubs still applies. Bit-identical to scalar
 *  vec_dot_q5_k_q8_k. */
void q5_k_q8k_aux32_sse4(const std::byte* blk, const std::int8_t* q8il,
                         const std::int16_t* bsums, std::int32_t aux32[8],
                         int& sumi) {
    const auto* hm = reinterpret_cast<const std::uint8_t*>(blk + 16);
    const auto* q4 = reinterpret_cast<const std::uint8_t*>(blk + 48);
    std::uint32_t utmp[4];
    unpack_k_scales(blk, utmp);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(utmp);
    sumi = k_min_term(utmp, bsums);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i s16 = _mm_set1_epi8(16);
    const __m128i il = lane_pairs_mask();
    const __m128i hm0 = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm)), il);
    const __m128i hm1 = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm + 16)), il);
    __m128i acc_lo = _mm_setzero_si128(), acc_hi = _mm_setzero_si128();
    // As q4_k_q8k_aux32_sse4: one load and shuffle per nibble chunk for
    // sub-blocks 2k and 2k + 1, one madd pair for both (add_scaled_two).
    for (int k = 0; k < 4; ++k) {
        const std::uint8_t* q4b = q4 + k * 32;
        const __m128i r0 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b)), il);
        const __m128i r1 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b + 16)),
            il);
        // Sub-block 2k + h's 8 per-lane int16 sums: |pair sum| <= 2 * 31
        // * 127 per maddubs lane, two of them <= 15748, exact.
        __m128i s[2];
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * k + h;
            const std::int8_t* q8g = q8il + j * 32;
            __m128i n0 = h == 0
                             ? _mm_and_si128(r0, lo4)
                             : _mm_and_si128(_mm_srli_epi16(r0, 4), lo4);
            __m128i n1 = h == 0
                             ? _mm_and_si128(r1, lo4)
                             : _mm_and_si128(_mm_srli_epi16(r1, 4), lo4);
            // add 16 where the j-th hm bit is set (5th weight bit)
            const __m128i bit = _mm_set1_epi8(static_cast<char>(1 << j));
            n0 = _mm_add_epi8(
                n0, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(hm0, bit), bit), s16));
            n1 = _mm_add_epi8(
                n1, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(hm1, bit), bit), s16));
            const __m128i a0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8g));
            const __m128i a1 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8g + 16));
            s[h] = _mm_add_epi16(_mm_maddubs_epi16(n0, a0),
                                 _mm_maddubs_epi16(n1, a1));
        }
        add_scaled_two(s[0], s[1], scales[2 * k], scales[2 * k + 1], acc_lo,
                       acc_hi);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32), acc_lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32 + 4), acc_hi);
}

/** A Q6_K block's 256 raw 6-bit codes into aux, in scalar's layout. */
void q6_k_raw6_sse4(const std::byte* blk, std::uint8_t aux[256]) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
    std::uint8_t* a = aux;
    for (int n = 0; n < 256; n += 128) {
        for (int h = 0; h < 32; h += 16) {
            const __m128i qlA = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(ql + h));
            const __m128i qlB = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(ql + 32 + h));
            const __m128i qhv = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(qh + h));
            const __m128i hb0 = _mm_slli_epi16(
                _mm_and_si128(qhv, m3), 4);
            const __m128i hb2 = _mm_slli_epi16(
                _mm_and_si128(_mm_srli_epi16(qhv, 2), m3), 4);
            const __m128i hb4 = _mm_slli_epi16(
                _mm_and_si128(_mm_srli_epi16(qhv, 4), m3), 4);
            const __m128i hb6 = _mm_slli_epi16(
                _mm_and_si128(_mm_srli_epi16(qhv, 6), m3), 4);
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(a + h),
                _mm_or_si128(_mm_and_si128(qlA, lo4), hb0));
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(a + 32 + h),
                _mm_or_si128(_mm_and_si128(qlB, lo4), hb2));
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(a + 64 + h),
                _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16(qlA, 4), lo4), hb4));
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(a + 96 + h),
                _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16(qlB, 4), lo4), hb6));
        }
        ql += 64;
        qh += 32;
        a += 128;
    }
}

/**
 * Q6_K's per-row offset terms, which depend on the activation only:
 * for each block of qs (lane_pairs_mask order) and each of its 16
 * groups of 16, the 8 lanes of 32 * (q8 pair sum), as
 * q6_k_q8k_aux32_sse4 computes them (out: nb * 128 int16).
 */
void q6_k_offsets_sse4(const std::int8_t* qs, std::size_t nb,
                       std::int16_t* out) {
    const __m128i u1 = _mm_set1_epi8(1);
    for (std::size_t g = 0; g < nb * 16; ++g) {
        const __m128i qv =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + g * 16));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + g * 8),
                         _mm_slli_epi16(_mm_maddubs_epi16(u1, qv), 5));
    }
}

/** SSE4 Q6_K x Q8_K: fills aux32[0..3] (aux32[4..7] zero; no min
 *  term), each group's int16 sums folded into 4 int32 lanes by one madd
 *  by its scale (add_scaled_four, i#1244), as row_q6_k_q8k_sse4_xt
 *  does: the scalar kernel's integer total in another f32 grouping.
 *  Q6_K values are signed
 *  (raw6-32), so maddubs (unsigned x signed) needs the offset trick
 *  per lane: sum((raw6-32)*q8) = sum(raw6*q8) - 32*sum(q8). raw6 (the
 *  ql-nibble | qh-2bit code, [0,63]) is reconstructed in-register,
 *  then shuffled to lane_pairs_mask order to match q8il. off: the
 *  block's 16 groups of 32 * sum(q8) per lane (q6_k_offsets_sse4), or
 *  null to compute them here; the same integers either way. */
void q6_k_q8k_aux32_sse4(const std::byte* blk, const std::int8_t* q8il,
                         const std::int16_t* off, std::int32_t aux32[8]) {
    const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
    const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
    const __m128i il = lane_pairs_mask();
    const __m128i u1 = _mm_set1_epi8(1);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    __m128i acc = _mm_setzero_si128();
    // Group j's 16 raw codes, as q6_k_raw6_sse4 lays them out, built in
    // a register: in each 128-weight half n, ql[h..h+15] low nibbles
    // with qh bits 0-1 are group 8n + h / 16, ql[32 + h..] low nibbles
    // with bits 2-3 group + 2, the high nibbles of the same with bits
    // 4-5 and 6-7 groups + 4 and + 6.
    // Group j's 8 per-lane int16 sums of (raw6 - 32) * q8.
    const auto group = [&](__m128i rv, int j) {
        rv = _mm_shuffle_epi8(rv, il);
        const __m128i qv = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(q8il + j * 16));
        // per lane: |raw6*q8 pair| <= 2*63*127, 32*|q8 pair| <= 32*254
        const __m128i o =
            off != nullptr
                ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(off + j * 8))
                : _mm_slli_epi16(_mm_maddubs_epi16(u1, qv), 5);
        return _mm_sub_epi16(_mm_maddubs_epi16(rv, qv), o);
    };
    for (int n = 0; n < 2; ++n) {
        for (int h = 0; h < 32; h += 16) {
            const __m128i qlA = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(ql + n * 64 + h));
            const __m128i qlB = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(ql + n * 64 + 32 + h));
            const __m128i qhv = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(qh + n * 32 + h));
            const int j = n * 8 + h / 16;
            const __m128i s0 =
                group(_mm_or_si128(_mm_and_si128(qlA, lo4),
                                   _mm_slli_epi16(_mm_and_si128(qhv, m3), 4)),
                      j);
            const __m128i s2 = group(
                _mm_or_si128(_mm_and_si128(qlB, lo4),
                             _mm_slli_epi16(
                                 _mm_and_si128(_mm_srli_epi16(qhv, 2), m3), 4)),
                j + 2);
            add_scaled_four(s0, sc[j], s2, sc[j + 2], acc);
            const __m128i s4 = group(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlA, 4), lo4),
                             _mm_slli_epi16(
                                 _mm_and_si128(_mm_srli_epi16(qhv, 4), m3), 4)),
                j + 4);
            const __m128i s6 = group(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlB, 4), lo4),
                             _mm_slli_epi16(
                                 _mm_and_si128(_mm_srli_epi16(qhv, 6), m3), 4)),
                j + 6);
            add_scaled_four(s4, sc[j + 4], s6, sc[j + 6], acc);
        }
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32), acc);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32 + 4),
                     _mm_setzero_si128());
}

/**
 * The four lane sums of 16 weights a against 16 activations b: lane l
 * is a[4l..4l+3] . b[4l..4l+3]. maddubs takes |a| (unsigned) times b
 * with a's sign, two products per int16: at most 2 * 128 * 127 =
 * 32512, so no saturation, and b (Q8_0 activations) is never -128, so
 * negating it cannot overflow. madd with ones adds the pairs.
 */
__m128i lanes16_sse4(__m128i abs_a, __m128i a, __m128i b) {
    const __m128i p = _mm_maddubs_epi16(abs_a, _mm_sign_epi8(b, a));
    return _mm_madd_epi16(p, _mm_set1_epi16(1));
}

/**
 * The lane sums of one vec_dot_block32_q8_0 block: lane l is quants
 * 4l..4l+3 of both halves, q (weights) times x (activations). Integer
 * sums are exact, so the SIMD add order matches the scalar loop.
 */
__m128i block32_lanes_sse4(const std::int8_t* q, const std::int8_t* x) {
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
    const __m128i q1 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    const __m128i x1 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));
    return _mm_add_epi32(lanes16_sse4(_mm_abs_epi8(q0), q0, x0),
                         lanes16_sse4(_mm_abs_epi8(q1), q1, x1));
}

/**
 * One row of 32-weight blocks (an f16 scale first, kBlk bytes each)
 * dotted with a Q8_0-quantized activation, in the float order of scalar
 * vec_dot_block32_q8_0 (i#1076): per block the exact int dot, then
 * sum = sum + dot * (w_d * x_d), a multiply then an add.
 *
 * @param lanes `lanes(blk, x)` gives one block's four int32 lane sums
 *     against the activation's 32 int8 at x.
 */
template <std::size_t kBlk, class Lanes>
float row_block32_q8_0_sse4(const std::byte* row, const float* xd,
                            const std::int8_t* xq, std::size_t nb,
                            const Lanes& lanes) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* blk = row + b * kBlk;
        const float d = f16_to_f32(load_u16(blk)) * xd[b];
        const int p = hsum_epi32_sse4(lanes(blk, xq + b * 32));
        const float m = static_cast<float>(p) * d;
        sum = sum + m;
    }
    return sum;
}

/**
 * One Q8_0 weight row dotted with a Q8_0-quantized activation,
 * bit-identical to scalar vec_dot_block32_q8_0.
 */
float row_q8_0_q8_0_sse4(const std::byte* row, const float* xd,
                         const std::int8_t* xq, std::size_t nb) {
    // f16 scale + 32 int8
    return row_block32_q8_0_sse4<34>(
        row, xd, xq, nb, [](const std::byte* blk, const std::int8_t* x) {
            return block32_lanes_sse4(
                reinterpret_cast<const std::int8_t*>(blk + 2), x);
        });
}

/**
 * One Q4_0 or IQ4_NL (18 B blocks) weight row dotted with a Q8_0
 * activation, in row_q8_0_q8_0_sse4's float order (scalar
 * vec_dot_block32_q8_0, which these types share with Q8_0). Each block
 * is decoded to 32 int8 weights in two vectors first: weights 0-15 from
 * the low nibbles, 16-31 from the high ones, minus 8 (Q4_0) or through
 * kvalues_iq4nl (IQ4_NL), as scalar unpack_block32. The lane sums are
 * then block32_lanes_sse4's, so the result is bit-identical.
 */
float row_nibble32_q8_0_sse4(bool iq4nl, const std::byte* row,
                             const float* xd, const std::int8_t* xq,
                             std::size_t nb) {
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i eight = _mm_set1_epi8(8);
    const auto lanes = [&](const std::byte* blk, const std::int8_t* x) {
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        __m128i w0 = _mm_and_si128(b, lo4);
        __m128i w1 = _mm_and_si128(_mm_srli_epi16(b, 4), lo4);
        if (iq4nl) {
            w0 = _mm_shuffle_epi8(table, w0);
            w1 = _mm_shuffle_epi8(table, w1);
        } else {
            w0 = _mm_sub_epi8(w0, eight);
            w1 = _mm_sub_epi8(w1, eight);
        }
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
        const __m128i x1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));
        return _mm_add_epi32(lanes16_sse4(_mm_abs_epi8(w0), w0, x0),
                             lanes16_sse4(_mm_abs_epi8(w1), w1, x1));
    };
    // f16 scale + 16 nibble bytes
    return row_block32_q8_0_sse4<18>(row, xd, xq, nb, lanes);
}

/**
 * One Q5_0 (22 B blocks: f16 scale, 32 high bits, 16 nibble bytes)
 * weight row dotted with a Q8_0 activation, in row_q8_0_q8_0_sse4's
 * float order (i#1077). Weight j is (nibble | high bit j << 4) - 16,
 * as scalar unpack_block32; the 32 high bits become 0x10 bytes the way
 * ggml's bytes_from_bits_32 does, then block32_lanes_sse4's lane sums,
 * so the result is bit-identical to scalar vec_dot_block32_q8_0.
 */
float row_q5_0_q8_0_sse4(const std::byte* row, const float* xd,
                         const std::int8_t* xq, std::size_t nb) {
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i sixteen = _mm_set1_epi8(16);
    const __m128i bit10 = _mm_set1_epi8(0x10);
    // Byte i of a 16-byte group tests bit i % 8 of its source byte.
    const __m128i bits = _mm_set_epi8(
        static_cast<char>(0x80), 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01,
        static_cast<char>(0x80), 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01);
    // Weights 0-15 take high bits 0-15 (qh bytes 0, 1); 16-31 take
    // 16-31 (bytes 2, 3).
    const __m128i rep_lo =
        _mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i rep_hi =
        _mm_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    const auto lanes = [&](const std::byte* blk, const std::int8_t* x) {
        std::uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        const __m128i h = _mm_cvtsi32_si128(static_cast<int>(qh));
        const auto high = [&](const __m128i rep) {
            const __m128i v = _mm_and_si128(_mm_shuffle_epi8(h, rep), bits);
            return _mm_and_si128(_mm_cmpeq_epi8(v, bits), bit10);
        };
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m128i w0 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(b, lo4), high(rep_lo)), sixteen);
        const __m128i w1 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), lo4),
                         high(rep_hi)),
            sixteen);
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
        const __m128i x1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));
        return _mm_add_epi32(lanes16_sse4(_mm_abs_epi8(w0), w0, x0),
                             lanes16_sse4(_mm_abs_epi8(w1), w1, x1));
    };
    return row_block32_q8_0_sse4<22>(row, xd, xq, nb, lanes);
}

/** One block-32 block's 32 int8 weights in two vectors, and their
 *  absolute values (lanes16_sse4 takes both). */
struct Blk32 {
    __m128i q[2], abs_q[2];
};

/** @returns The block's four int32 lane sums against 32 int8 at x, as
 *  block32_lanes_sse4 gives them. */
inline __m128i blk32_lanes(const Blk32& w, const std::int8_t* x) {
    const __m128i xa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    const __m128i xb =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));
    return _mm_add_epi32(lanes16_sse4(w.abs_q[0], w.q[0], xa),
                         lanes16_sse4(w.abs_q[1], w.q[1], xb));
}

/** @returns Blk32 of two weight vectors. */
inline Blk32 blk32_of(__m128i a, __m128i b) {
    return Blk32{{a, b}, {_mm_abs_epi8(a), _mm_abs_epi8(b)}};
}

/** Q8_0 (34 B blocks): the int8 weights after the f16 scale. */
struct DecQ8_0 {
    static constexpr std::size_t kBlk = 34;
    Blk32 operator()(const std::byte* blk) const {
        const auto* q = reinterpret_cast<const __m128i*>(blk + 2);
        return blk32_of(_mm_loadu_si128(q), _mm_loadu_si128(q + 1));
    }
};

/** Q4_0 and IQ4_NL (18 B blocks), as row_nibble32_q8_0_sse4 decodes. */
struct DecNib32 {
    static constexpr std::size_t kBlk = 18;
    bool iq4nl;
    Blk32 operator()(const std::byte* blk) const {
        const __m128i lo4 = _mm_set1_epi8(0x0f);
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        __m128i w0 = _mm_and_si128(b, lo4);
        __m128i w1 = _mm_and_si128(_mm_srli_epi16(b, 4), lo4);
        if (iq4nl) {
            const __m128i table = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(kvalues_iq4nl));
            w0 = _mm_shuffle_epi8(table, w0);
            w1 = _mm_shuffle_epi8(table, w1);
        } else {
            const __m128i eight = _mm_set1_epi8(8);
            w0 = _mm_sub_epi8(w0, eight);
            w1 = _mm_sub_epi8(w1, eight);
        }
        return blk32_of(w0, w1);
    }
};

/** Q5_0 (22 B blocks), as row_q5_0_q8_0_sse4 decodes. */
struct DecQ5_0 {
    static constexpr std::size_t kBlk = 22;
    Blk32 operator()(const std::byte* blk) const {
        const __m128i lo4 = _mm_set1_epi8(0x0f);
        const __m128i sixteen = _mm_set1_epi8(16);
        const __m128i bit10 = _mm_set1_epi8(0x10);
        const __m128i bits = _mm_set_epi8(
            static_cast<char>(0x80), 0x40, 0x20, 0x10, 0x08, 0x04, 0x02,
            0x01, static_cast<char>(0x80), 0x40, 0x20, 0x10, 0x08, 0x04,
            0x02, 0x01);
        const __m128i rep_lo =
            _mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        const __m128i rep_hi =
            _mm_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
        std::uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        const __m128i h = _mm_cvtsi32_si128(static_cast<int>(qh));
        const auto high = [&](const __m128i rep) {
            const __m128i v = _mm_and_si128(_mm_shuffle_epi8(h, rep), bits);
            return _mm_and_si128(_mm_cmpeq_epi8(v, bits), bit10);
        };
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m128i w0 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(b, lo4), high(rep_lo)), sixteen);
        const __m128i w1 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), lo4),
                         high(rep_hi)),
            sixteen);
        return blk32_of(w0, w1);
    }
};

/**
 * Four f16 values (the low 16 bits of each int32 lane) as floats, the
 * bits f16_to_f32 gives for every pattern, in one vector: the exponent
 * and mantissa shifted into a float's place and scaled by 2^112 (exact
 * for normals and subnormals), inf and NaN given the all-ones exponent,
 * then the sign. x86 before F16C has no instruction for this, and the
 * four-row kernels need one scale a row each block.
 *
 * @param h Four binary16 bit patterns, zero-extended to 32 bits.
 * @returns Their four float values.
 */
inline __m128 f16x4_to_f32_sse4(__m128i h) {
    const __m128i em = _mm_and_si128(h, _mm_set1_epi32(0x7fff));
    const __m128i sign =
        _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128 two112 = _mm_castsi128_ps(_mm_set1_epi32(0x77800000));
    const __m128 f =
        _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(em, 13)), two112);
    const __m128i infnan = _mm_and_si128(
        _mm_cmpgt_epi32(em, _mm_set1_epi32(0x7bff)),
        _mm_set1_epi32(0x7f800000));
    return _mm_or_ps(_mm_or_ps(f, _mm_castsi128_ps(infnan)),
                     _mm_castsi128_ps(sign));
}

/**
 * Four rows of block-32 weights (row r at row0 + r * row_bytes) dotted
 * with one Q8_0 activation: per block, the four rows' exact int dots in
 * one vector (an hadd tree of the lane sums), then lane r does row r's
 * multiply and add, d = w_d * x_d as the one-row kernels take it. So
 * out[r] is the bits row_block32_q8_0_sse4 gives, without its serial
 * scalar chain.
 */
template <class Dec>
void rows4_block32_sse4(const std::byte* row0, std::size_t row_bytes,
                        const float* xd, const std::int8_t* xq,
                        std::size_t nb, const Dec& dec, float* out) {
    constexpr std::size_t kBlk = Dec::kBlk;
    __m128 sum = _mm_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* b0 = row0 + b * kBlk;
        const std::byte* b1 = b0 + row_bytes;
        const std::byte* b2 = b1 + row_bytes;
        const std::byte* b3 = b2 + row_bytes;
        // Each row is its own stream; the hardware prefetcher keeps up
        // with them poorly, so each row's block 8 ahead (2 to 4 cache
        // lines, by block size) is asked for now. The address is added
        // as an integer: near a row's end it points past the buffer,
        // which a prefetch allows but pointer arithmetic does not.
        constexpr std::size_t kAhead = 8 * kBlk;
        const auto ahead = [](const std::byte* p) {
            return reinterpret_cast<const char*>(
                reinterpret_cast<std::uintptr_t>(p) + kAhead);
        };
        _mm_prefetch(ahead(b0), _MM_HINT_T0);
        _mm_prefetch(ahead(b1), _MM_HINT_T0);
        _mm_prefetch(ahead(b2), _MM_HINT_T0);
        _mm_prefetch(ahead(b3), _MM_HINT_T0);
        const std::int8_t* x = xq + b * 32;
        const __m128i p = _mm_hadd_epi32(
            _mm_hadd_epi32(blk32_lanes(dec(b0), x), blk32_lanes(dec(b1), x)),
            _mm_hadd_epi32(blk32_lanes(dec(b2), x), blk32_lanes(dec(b3), x)));
        const __m128i h = _mm_setr_epi32(load_u16(b0), load_u16(b1),
                                         load_u16(b2), load_u16(b3));
        const __m128 d = _mm_mul_ps(f16x4_to_f32_sse4(h), _mm_set1_ps(xd[b]));
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_cvtepi32_ps(p), d));
    }
    _mm_storeu_ps(out, sum);
}

/**
 * One row of block-32 weights dotted with four tokens' Q8_0 activations,
 * its scales made ahead: wd[b] is block b's weight scale as a float, and
 * xd4[4 * b + t] token t's activation scale of block b. Each block is
 * decoded once, the four tokens' exact dots go in one vector, then lane
 * t does token t's multiply (by the product wd[b] * xd4[4 * b + t]) and
 * add. out[t] has the one-row kernel's bits.
 */
template <class Dec>
void row_block32_xt4s_sse4(const std::byte* row, const float* wd,
                           const float* xd4, const std::int8_t* const* xq,
                           std::size_t nb, const Dec& dec, float* out) {
    constexpr std::size_t kBlk = Dec::kBlk;
    __m128 sum = _mm_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
        const Blk32 v = dec(row + b * kBlk);
        const std::size_t o = b * 32;
        const __m128i p = _mm_hadd_epi32(
            _mm_hadd_epi32(blk32_lanes(v, xq[0] + o),
                           blk32_lanes(v, xq[1] + o)),
            _mm_hadd_epi32(blk32_lanes(v, xq[2] + o),
                           blk32_lanes(v, xq[3] + o)));
        const __m128 d =
            _mm_mul_ps(_mm_set1_ps(wd[b]), _mm_loadu_ps(xd4 + 4 * b));
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_cvtepi32_ps(p), d));
    }
    _mm_storeu_ps(out, sum);
}

/** A row's Q8_K-quantized activation: one token's d, qs and bsums. */
struct Q8kAct {
    const float* d;
    const std::int8_t* qs;
    const std::int16_t* bsums;
    /** Q6_K's offset terms (q6_k_offsets_sse4), or null to compute them
     *  per row. */
    const std::int16_t* q6off = nullptr;
};

/** One Q2_K row against a Q8_K activation, as matvec_sse4_q8k's rows. */
float row_q2_k_q8k_sse4(const std::byte* row, const Q8kAct& a,
                        std::size_t nb) {
    float sumf = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* blk = row + b * 84;
        const float bd = f16_to_f32(load_u16(blk + 80));
        const float bdmin = f16_to_f32(load_u16(blk + 82));
        int isum = 0, summs = 0;
        q2_k_q8k_block_sse4(blk, a.qs + b * 256, a.bsums + b * 16, isum,
                            summs);
        sumf += a.d[b] * bd * static_cast<float>(isum) -
                a.d[b] * bdmin * static_cast<float>(summs);
    }
    return sumf;
}

/**
 * One Q3_K..Q6_K row against a Q8_K activation (qs in lane_pairs_mask
 * order except for Q3_K), in scalar matvec_q8k's f32 order: 8 lane
 * sums, the min term subtracted from sumf per block, the lanes added
 * last. One instance per type, so each type's code is laid out and
 * inlined on its own.
 */
template <gguf::TensorType kType>
float row_k_q8k_sse4_t(const std::byte* row, const Q8kAct& a,
                       std::size_t nb) {
    using T = gguf::TensorType;
    constexpr std::size_t blk_bytes = kType == T::kQ4_K   ? 144
                                      : kType == T::kQ5_K ? 176
                                      : kType == T::kQ3_K ? 110
                                                          : 210;
    // Lanes 0-3 and 4-7 of the scalar sums[8]: each lane takes the
    // scalar's multiply, then add, so the same bits.
    __m128 s_lo = _mm_setzero_ps(), s_hi = _mm_setzero_ps();
    float sumf = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* blk = row + b * blk_bytes;
        const std::int8_t* q8 = a.qs + b * 256;
        alignas(16) std::int32_t aux32[8];
        float bd = 0.0f;
        if constexpr (kType == T::kQ4_K || kType == T::kQ5_K) {
            bd = f16_to_f32(load_u16(blk));  // and the bsums min term
            const float bdmin = f16_to_f32(load_u16(blk + 2));
            int sumi = 0;
            if constexpr (kType == T::kQ4_K) {
                q4_k_q8k_aux32_sse4(blk, q8, a.bsums + b * 16, aux32, sumi);
            } else {
                q5_k_q8k_aux32_sse4(blk, q8, a.bsums + b * 16, aux32, sumi);
            }
            sumf -= bdmin * a.d[b] * static_cast<float>(sumi);
        } else if constexpr (kType == T::kQ3_K) {  // no min
            bd = f16_to_f32(load_u16(blk + 108));
            q3_k_q8k_aux32_sse4(blk, q8, aux32);
        } else {  // Q6_K, no min
            bd = f16_to_f32(load_u16(blk + 208));
            q6_k_q8k_aux32_sse4(
                blk, q8, a.q6off != nullptr ? a.q6off + b * 128 : nullptr,
                aux32);
        }
        const __m128 d = _mm_set1_ps(bd * a.d[b]);
        const auto* v = reinterpret_cast<const __m128i*>(aux32);
        s_lo = _mm_add_ps(s_lo,
                          _mm_mul_ps(d, _mm_cvtepi32_ps(_mm_load_si128(v))));
        if constexpr (kType != T::kQ4_K && kType != T::kQ6_K) {
            s_hi = _mm_add_ps(
                s_hi, _mm_mul_ps(d, _mm_cvtepi32_ps(_mm_load_si128(v + 1))));
        }
    }
    // Q4_K and Q6_K have 4 lanes (their aux32 helpers), the others 8.
    constexpr int kLanes = kType == T::kQ4_K || kType == T::kQ6_K ? 4 : 8;
    alignas(16) float sums[8];
    _mm_store_ps(sums, s_lo);
    _mm_store_ps(sums + 4, s_hi);
    for (int l = 0; l < kLanes; ++l) {
        sumf += sums[l];
    }
    return sumf;
}

#if defined(LOCUS_SSE4_AVX_VARIANT)
// i#801, LOCUS_CPU_FAST only: one-token Q4_K and Q6_K rows in llama.cpp's
// float order, against qs in their plain order. Ported from ggml
// (ggml/src/ggml-cpu/arch/x86/quants.c at llama.cpp e8e6c7a: the __AVX__
// ggml_vec_dot_q4_K_q8_K and ggml_vec_dot_q6_K_q8_K, and the helpers
// below), MIT License, Copyright (c) 2023-2026 The ggml authors: see
// third_party/ggml/LICENSE. The
// int sums keep maddubs's lane pairing, one float multiply-add per block
// per lane, the Q4_K min term in its own four lanes, then a horizontal
// sum: not the scalar kernel's order, so behind the flag.

/** llama.cpp's hsum_float_8. */
float hsum8_llama(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

/** llama.cpp's MM256_SET_M128I(a, b): b in the low half, a in the high. */
__m256i set_m128i_llama(__m128i a, __m128i b) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(b), a, 1);
}

float row_q4_k_q8k_fast(const std::byte* row, const Q8kAct& a,
                        std::size_t nb) {
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 144;
        const float d = a.d[i] * f16_to_f32(load_u16(blk));
        const float dmin = -a.d[i] * f16_to_f32(load_u16(blk + 2));
        const auto* q4 = reinterpret_cast<const std::uint8_t*>(blk + 16);
        const std::int8_t* q8 = a.qs + i * 256;
        std::uint32_t utmp[4];
        unpack_k_scales(blk, utmp);
        const __m128i utmps = _mm_set_epi32(
            static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
            static_cast<int>(utmp[1]), static_cast<int>(utmp[0]));
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins =
            _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));
        const std::int16_t* bsums = a.bsums + i * 16;
        const __m128i q8sums_0 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums));
        const __m128i q8sums_1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums + 8));
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        acc_m = _mm_add_ps(
            _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);
        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();
        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < 4; ++j) {
            const __m128i scale_l = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            __m128i q4bits =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
            q4 += 16;
            const __m128i q4l_0 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);
            q4bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
            q4 += 16;
            const __m128i q4l_1 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);
            const auto ld = [&q8] {
                const __m128i v =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8));
                q8 += 16;
                return v;
            };
            const __m128i q8l_0 = ld();
            __m128i p16l = _mm_maddubs_epi16(q4l_0, q8l_0);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_0 = _mm_add_epi32(sumi_0, p16l);
            const __m128i q8l_1 = ld();
            p16l = _mm_maddubs_epi16(q4l_1, q8l_1);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_1 = _mm_add_epi32(sumi_1, p16l);
            const __m128i q8h_0 = ld();
            __m128i p16h = _mm_maddubs_epi16(q4h_0, q8h_0);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_0 = _mm_add_epi32(sumi_0, p16h);
            const __m128i q8h_1 = ld();
            p16h = _mm_maddubs_epi16(q4h_1, q8h_1);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_1 = _mm_add_epi32(sumi_1, p16h);
        }
        const __m256 vd = _mm256_set1_ps(d);
        const __m256i sumi = set_m128i_llama(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
    }
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum8_llama(acc) + _mm_cvtss_f32(acc_m);
}

/** llama.cpp's get_scale_shuffle(i). */
__m128i scale_shuffle_llama(int i) {
    alignas(16) static const std::uint8_t k[128] = {
        0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,
        2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,  3,  3,  3,  3,
        4,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,  5,  5,  5,  5,  5,
        6,  6,  6,  6,  6,  6,  6,  6,  7,  7,  7,  7,  7,  7,  7,  7,
        8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9,
        10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
    return _mm_load_si128(reinterpret_cast<const __m128i*>(k) + i);
}

float row_q6_k_q8k_fast(const std::byte* row, const Q8kAct& a,
                        std::size_t nb) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 210;
        const float d = a.d[i] * f16_to_f32(load_u16(blk + 208));
        const auto* q4 = reinterpret_cast<const std::uint8_t*>(blk);
        const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
        const std::int8_t* q8 = a.qs + i * 256;
        const std::int16_t* bsums = a.bsums + i * 16;
        // The q6_k -32 offset through the bsums, as llama.cpp does.
        const __m128i q8sums_0 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums));
        const __m128i q8sums_1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bsums) + 1);
        const __m128i scales =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192));
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 =
            _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));
        const __m128i q8sclsub_0 =
            _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
        const __m128i q8sclsub_1 =
            _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);
        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();
        int is = 0;
        const auto ld = [](const std::uint8_t*& p) {
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            p += 16;
            return v;
        };
        for (int j = 0; j < 2; ++j) {
            const __m128i q4bitsH_0 = ld(qh);
            const __m128i q4bitsH_1 = ld(qh);
            const __m128i q4h_0 =
                _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4);
            const __m128i q4h_1 =
                _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4);
            const __m128i q4h_2 = _mm_slli_epi16(
                _mm_and_si128(q4bitsH_0, _mm_set1_epi8(12)), 2);
            const __m128i q4h_3 = _mm_slli_epi16(
                _mm_and_si128(q4bitsH_1, _mm_set1_epi8(12)), 2);
            const __m128i q4h_4 = _mm_and_si128(q4bitsH_0, _mm_set1_epi8(48));
            const __m128i q4h_5 = _mm_and_si128(q4bitsH_1, _mm_set1_epi8(48));
            const __m128i q4h_6 = _mm_srli_epi16(
                _mm_and_si128(q4bitsH_0, _mm_set1_epi8(-64)), 2);
            const __m128i q4h_7 = _mm_srli_epi16(
                _mm_and_si128(q4bitsH_1, _mm_set1_epi8(-64)), 2);
            const __m128i q4bits1_0 = ld(q4);
            const __m128i q4bits1_1 = ld(q4);
            const __m128i q4bits2_0 = ld(q4);
            const __m128i q4bits2_1 = ld(q4);
            const __m128i q4_0 =
                _mm_or_si128(_mm_and_si128(q4bits1_0, m15), q4h_0);
            const __m128i q4_1 =
                _mm_or_si128(_mm_and_si128(q4bits1_1, m15), q4h_1);
            const __m128i q4_2 =
                _mm_or_si128(_mm_and_si128(q4bits2_0, m15), q4h_2);
            const __m128i q4_3 =
                _mm_or_si128(_mm_and_si128(q4bits2_1, m15), q4h_3);
            const __m128i q4_4 = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), q4h_4);
            const __m128i q4_5 = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), q4h_5);
            const __m128i q4_6 = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), q4h_6);
            const __m128i q4_7 = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), q4h_7);
            __m128i q8v[8];
            for (int k = 0; k < 8; ++k) {
                q8v[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8));
                q8 += 16;
            }
            __m128i p16_0 = _mm_maddubs_epi16(q4_0, q8v[0]);
            __m128i p16_1 = _mm_maddubs_epi16(q4_1, q8v[1]);
            __m128i p16_2 = _mm_maddubs_epi16(q4_2, q8v[2]);
            __m128i p16_3 = _mm_maddubs_epi16(q4_3, q8v[3]);
            __m128i p16_4 = _mm_maddubs_epi16(q4_4, q8v[4]);
            __m128i p16_5 = _mm_maddubs_epi16(q4_5, q8v[5]);
            __m128i p16_6 = _mm_maddubs_epi16(q4_6, q8v[6]);
            __m128i p16_7 = _mm_maddubs_epi16(q4_7, q8v[7]);
            const __m128i scale_0 =
                _mm_shuffle_epi8(scales, scale_shuffle_llama(is + 0));
            const __m128i scale_1 =
                _mm_shuffle_epi8(scales, scale_shuffle_llama(is + 1));
            const __m128i scale_2 =
                _mm_shuffle_epi8(scales, scale_shuffle_llama(is + 2));
            const __m128i scale_3 =
                _mm_shuffle_epi8(scales, scale_shuffle_llama(is + 3));
            is += 4;
            p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm_madd_epi16(
                _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_0, 8)), p16_1);
            p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_1), p16_2);
            p16_3 = _mm_madd_epi16(
                _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_1, 8)), p16_3);
            p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_2), p16_4);
            p16_5 = _mm_madd_epi16(
                _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_2, 8)), p16_5);
            p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_3), p16_6);
            p16_7 = _mm_madd_epi16(
                _mm_cvtepi8_epi16(_mm_bsrli_si128(scale_3, 8)), p16_7);
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_4, p16_6));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_5, p16_7));
        }
        sumi_0 = _mm_sub_epi32(sumi_0, q8sclsub_0);
        sumi_1 = _mm_sub_epi32(sumi_1, q8sclsub_1);
        const __m256i sumi = set_m128i_llama(sumi_1, sumi_0);
        acc = _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc);
    }
    return hsum8_llama(acc);
}
#endif  // LOCUS_SSE4_AVX_VARIANT

float row_k_q8k_sse4(gguf::TensorType type, const std::byte* row,
                     const Q8kAct& a, std::size_t nb) {
    using T = gguf::TensorType;
    switch (type) {
        case T::kQ3_K:
            return row_k_q8k_sse4_t<T::kQ3_K>(row, a, nb);
        case T::kQ4_K:
            return row_k_q8k_sse4_t<T::kQ4_K>(row, a, nb);
        case T::kQ5_K:
            return row_k_q8k_sse4_t<T::kQ5_K>(row, a, nb);
        default:
            return row_k_q8k_sse4_t<T::kQ6_K>(row, a, nb);
    }
}

/**
 * q4_k_q8k_aux32_sse4 for kT tokens at once: the block's nibbles are
 * decoded once and dotted with each token's q8. Per token and group of
 * 32 the two maddubs results add in int16 (each is at most 2 * 15 * 128
 * in size, q8 being as low as -128, so the sum fits) and one madd by the
 * scale folds them into 4 int32 lanes (i#1244), as the one-token kernel
 * does, so a token gets the same bits alone or in a batch.
 *
 * @param aux32 Each token's 4 int32 lane sums.
 * @param sumi Each token's min term (bsums), as the one-token kernel.
 */
template <int kT>
void q4_k_q8k_aux32_sse4_xt(const std::byte* blk, const Q8kAct* a,
                            std::size_t b, std::int32_t (*aux32)[4],
                            int* sumi) {
    const auto* q4 = reinterpret_cast<const std::uint8_t*>(blk + 16);
    std::uint32_t utmp[4];
    unpack_k_scales(blk, utmp);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(utmp);
    for (int t = 0; t < kT; ++t) {
        sumi[t] = k_min_term(utmp, a[t].bsums + b * 16);
    }
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i il = lane_pairs_mask();
    __m128i acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm_setzero_si128();
    }
    for (int k = 0; k < 4; ++k) {
        const std::uint8_t* q4b = q4 + k * 32;
        const __m128i r0 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b)), il);
        const __m128i r1 = _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4b + 16)),
            il);
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * k + h;
            const __m128i n0 =
                h == 0 ? _mm_and_si128(r0, lo4)
                       : _mm_and_si128(_mm_srli_epi16(r0, 4), lo4);
            const __m128i n1 =
                h == 0 ? _mm_and_si128(r1, lo4)
                       : _mm_and_si128(_mm_srli_epi16(r1, 4), lo4);
            const __m128i scv =
                _mm_set1_epi16(static_cast<short>(scales[j]));
            for (int t = 0; t < kT; ++t) {
                const std::int8_t* q8g = a[t].qs + b * 256 + j * 32;
                const __m128i a0 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8g));
                const __m128i a1 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(q8g + 16));
                acc[t] = _mm_add_epi32(
                    acc[t], _mm_madd_epi16(
                                _mm_add_epi16(_mm_maddubs_epi16(n0, a0),
                                              _mm_maddubs_epi16(n1, a1)),
                                scv));
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(aux32[t]), acc[t]);
    }
}

/**
 * row_k_q8k_sse4 for a Q4_K row and kT tokens, the block decoded once
 * for all of them: per block the min term, then 4 f32 lane sums, lanes
 * added last (i#1244: not the one-token kernel's 8-lane order, so the
 * low bits may differ from it).
 */
template <int kT>
void row_q4_k_q8k_sse4_xt(const std::byte* row, const Q8kAct* a,
                          std::size_t nb, float* out) {
    float sums[kT][4] = {};
    float sumf[kT] = {};
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* blk = row + b * 144;
        const float bd = f16_to_f32(load_u16(blk));
        const float bdmin = f16_to_f32(load_u16(blk + 2));
        std::int32_t aux32[kT][4];
        int sumi[kT];
        q4_k_q8k_aux32_sse4_xt<kT>(blk, a, b, aux32, sumi);
        for (int t = 0; t < kT; ++t) {
            sumf[t] -= bdmin * a[t].d[b] * static_cast<float>(sumi[t]);
            const float d = bd * a[t].d[b];
            for (int l = 0; l < 4; ++l) {
                sums[t][l] += d * static_cast<float>(aux32[t][l]);
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        for (int l = 0; l < 4; ++l) {
            sumf[t] += sums[t][l];
        }
        out[t] = sumf[t];
    }
}

/**
 * row_k_q8k_sse4 for a Q6_K row and kT tokens: the block's 6-bit codes
 * decoded and shuffled once, each token's integer lane sums and f32
 * sums in the one-token kernel's order. A token's offset terms come
 * from its q6off when set (q6_k_offsets_sse4), else are computed here:
 * the same integers either way.
 */
template <int kT>
void row_q6_k_q8k_sse4_xt(const std::byte* row, const Q8kAct* a,
                          std::size_t nb, float* out) {
    const __m128i il = lane_pairs_mask();
    const __m128i u1 = _mm_set1_epi8(1);
    bool have_off = true;
    for (int t = 0; t < kT; ++t) {
        have_off = have_off && a[t].q6off != nullptr;
    }
    float sums[kT][4] = {};
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* blk = row + b * 210;
        const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
        alignas(16) std::uint8_t aux[256];
        q6_k_raw6_sse4(blk, aux);
        __m128i acc[kT];
        for (int t = 0; t < kT; ++t) {
            acc[t] = _mm_setzero_si128();
        }
        // Group j's 8 per-lane int16 sums of (raw6 - 32) * q8 for token t.
        const auto group = [&](__m128i rv, int t, int j) {
            const __m128i qv = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(a[t].qs + b * 256 + j * 16));
            const __m128i off =
                have_off
                    ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                          a[t].q6off + b * 128 + j * 8))
                    : _mm_slli_epi16(_mm_maddubs_epi16(u1, qv), 5);
            return _mm_sub_epi16(_mm_maddubs_epi16(rv, qv), off);
        };
        // Two groups a step, each folded into 4 int32 lanes by one madd
        // by its scale (add_scaled_four, exact): the one-token kernel's
        // lanes (i#1244).
        for (int j = 0; j < 16; j += 2) {
            const __m128i rv0 = _mm_shuffle_epi8(
                _mm_load_si128(reinterpret_cast<const __m128i*>(aux + j * 16)),
                il);
            const __m128i rv1 = _mm_shuffle_epi8(
                _mm_load_si128(
                    reinterpret_cast<const __m128i*>(aux + (j + 1) * 16)),
                il);
            for (int t = 0; t < kT; ++t) {
                add_scaled_four(group(rv0, t, j), sc[j], group(rv1, t, j + 1),
                                sc[j + 1], acc[t]);
            }
        }
        const float bd = f16_to_f32(load_u16(blk + 208));
        for (int t = 0; t < kT; ++t) {
            alignas(16) std::int32_t aux32[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(aux32), acc[t]);
            const float d = bd * a[t].d[b];
            for (int l = 0; l < 4; ++l) {
                sums[t][l] += d * static_cast<float>(aux32[l]);
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        float sumf = 0.0f;
        for (int l = 0; l < 4; ++l) {
            sumf += sums[t][l];
        }
        out[t] = sumf;
    }
}

/**
 * Byte mask of two 8-weight sign groups: byte j (0..7) is 0xff when bit
 * j of s0 is set, byte 8 + j when bit j of s1 is.
 */
__m128i iq2_neg_mask(std::uint32_t s0, std::uint32_t s1) {
    const __m128i bits =
        _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                      -128);
    const __m128i v = _mm_set_epi64x(
        static_cast<long long>(std::uint64_t{s1} * 0x0101010101010101ull),
        static_cast<long long>(std::uint64_t{s0} * 0x0101010101010101ull));
    return _mm_cmpeq_epi8(_mm_and_si128(v, bits), bits);
}

/**
 * Adds ls * (sum of the 16 signed products grid * q8) to the int32
 * lanes of acc, exactly: g holds 16 unsigned grid bytes (<= 43), neg
 * the bytes whose sign bit is set, q 16 activations. The signed sum is
 * maddubs(g, q) - 2 maddubs(g & neg, q): the activation is never
 * negated (Q8_K can hold -128), and each int16 lane's true value is at
 * most 2 * 43 * 128 in size, so the wrapping subtract lands on it.
 */
void iq2_group16(__m128i g, __m128i neg, __m128i q, int ls, __m128i& acc) {
    const __m128i all = _mm_maddubs_epi16(g, q);
    const __m128i ng = _mm_maddubs_epi16(_mm_and_si128(g, neg), q);
    const __m128i s = _mm_sub_epi16(all, _mm_add_epi16(ng, ng));
    acc = _mm_add_epi32(
        acc, _mm_madd_epi16(s, _mm_set1_epi16(static_cast<short>(ls))));
}

/**
 * One decoded 32-weight group of an IQ2 or IQ3 block: per 16 weights h,
 * the unsigned grid bytes, the byte mask of the negated ones, and the
 * scale (iq2_group16's operands).
 */
struct IqGroup32 {
    __m128i g[2];
    __m128i neg[2];
    int ls[2];
};

/** Block bytes, and the factor scalar applies to sumf, per IQ type. */
std::size_t iq23_block_bytes(gguf::TensorType type) {
    using T = gguf::TensorType;
    switch (type) {
        case T::kIQ2_XXS: return 66;
        case T::kIQ2_XS: return 74;
        case T::kIQ2_S: return 82;
        case T::kIQ3_XXS: return 98;
        default: return 110;  // kIQ3_S
    }
}
float iq23_factor(gguf::TensorType type) {
    using T = gguf::TensorType;
    return type == T::kIQ3_XXS ? 0.25f : (type == T::kIQ3_S ? 1.0f : 0.125f);
}

/**
 * Decodes group ib32 of the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S
 * block at u, as scalar vec_dot_iq{2,3}_*_q8_k reads it: IQ2 has four
 * 8-byte grid entries and one sign byte per 8 weights; IQ3 eight 4-byte
 * entries and one sign byte per 8 weights.
 */
IqGroup32 iq23_decode(gguf::TensorType type, const std::uint8_t* u,
                      int ib32) {
    using T = gguf::TensorType;
    IqGroup32 r;
    std::uint32_t s[4];
    if (type == T::kIQ3_XXS || type == T::kIQ3_S) {
        std::uint32_t g[8];
        if (type == T::kIQ3_XXS) {
            const std::uint8_t* q3 = u + 2 + 8 * ib32;
            std::uint32_t aux32;
            std::memcpy(&aux32, u + 66 + 4 * ib32, 4);
            for (int k = 0; k < 8; ++k) {
                g[k] = iq3xxs_grid[q3[k]];
            }
            for (int l = 0; l < 4; ++l) {
                s[l] = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            }
            r.ls[0] = r.ls[1] = static_cast<int>(2 * (aux32 >> 28) + 1);
        } else {
            const std::uint8_t* qs = u + 2 + 8 * ib32;
            const std::uint32_t qh = u[66 + ib32];
            for (int l = 0; l < 4; ++l) {
                g[2 * l] = iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
                g[2 * l + 1] =
                    iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
                s[l] = u[74 + 4 * ib32 + l];
            }
            const std::uint32_t sc = u[106 + ib32 / 2];
            r.ls[0] = r.ls[1] = static_cast<int>(
                2 * ((ib32 & 1) == 0 ? (sc & 0xf) : (sc >> 4)) + 1);
        }
        for (int h = 0; h < 2; ++h) {
            r.g[h] = _mm_setr_epi32(
                static_cast<int>(g[4 * h]), static_cast<int>(g[4 * h + 1]),
                static_cast<int>(g[4 * h + 2]), static_cast<int>(g[4 * h + 3]));
        }
    } else {
        std::uint64_t g[4];
        if (type == T::kIQ2_XXS) {
            const std::uint8_t* p = u + 2 + 8 * ib32;
            std::uint32_t aux1;
            std::memcpy(&aux1, p + 4, 4);
            for (int l = 0; l < 4; ++l) {
                g[l] = iq2xxs_grid[p[l]];
                s[l] = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
            }
            r.ls[0] = r.ls[1] = static_cast<int>(2 * (aux1 >> 28) + 1);
        } else if (type == T::kIQ2_XS) {
            // Four 16-bit words: a 9-bit grid index and a 7-bit ksigns
            // index; two 4-bit scales at 66 + ib32.
            for (int l = 0; l < 4; ++l) {
                std::uint16_t q;
                std::memcpy(&q, u + 2 + 2 * (4 * ib32 + l), 2);
                g[l] = iq2xs_grid[q & 511];
                s[l] = ksigns_iq2xs[q >> 9];
            }
            r.ls[0] = 2 * (u[66 + ib32] & 0xf) + 1;
            r.ls[1] = 2 * (u[66 + ib32] >> 4) + 1;
        } else {
            const std::uint8_t* qs = u + 2 + 4 * ib32;
            const std::uint8_t* signs = u + 34 + 4 * ib32;
            const std::uint32_t qh = u[66 + ib32];
            for (int l = 0; l < 4; ++l) {
                g[l] = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
                s[l] = signs[l];
            }
            r.ls[0] = 1 + 2 * (u[74 + ib32] & 0xf);
            r.ls[1] = 1 + 2 * (u[74 + ib32] >> 4);
        }
        for (int h = 0; h < 2; ++h) {
            r.g[h] = _mm_set_epi64x(static_cast<long long>(g[2 * h + 1]),
                                    static_cast<long long>(g[2 * h]));
        }
    }
    r.neg[0] = iq2_neg_mask(s[0], s[1]);
    r.neg[1] = iq2_neg_mask(s[2], s[3]);
    return r;
}

/**
 * kT tokens' IQ2 / IQ3 row dots against Q8_K activations (plain order),
 * each in scalar vec_dot_iq{2,3}_*_q8_k's float order: each block's
 * integer sum (exact, so its add order is free), times f16(d) * d_x,
 * added to sumf, then times the type's factor. Each group is decoded
 * once for all kT tokens; a token's integer ops are the same for any kT,
 * so out[t] is the one-token bits.
 */
template <int kT>
void row_iq23_q8k_sse4(gguf::TensorType type, const std::byte* row,
                       const Q8kAct* a, std::size_t nb, float* out) {
    const std::size_t bytes = iq23_block_bytes(type);
    float sumf[kT];
    for (int t = 0; t < kT; ++t) {
        sumf[t] = 0.0f;
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * bytes;
        const float wd = f16_to_f32(load_u16(blk));
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        __m128i acc[kT];
        for (int t = 0; t < kT; ++t) {
            acc[t] = _mm_setzero_si128();
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const IqGroup32 grp = iq23_decode(type, u, ib32);
            for (int t = 0; t < kT; ++t) {
                const std::int8_t* q8 = a[t].qs + i * 256 + ib32 * 32;
                for (int h = 0; h < 2; ++h) {
                    iq2_group16(grp.g[h], grp.neg[h],
                                _mm_loadu_si128(reinterpret_cast<
                                                const __m128i*>(q8 + 16 * h)),
                                grp.ls[h], acc[t]);
                }
            }
        }
        for (int t = 0; t < kT; ++t) {
            const float d = wd * a[t].d[i];
            sumf[t] += d * static_cast<float>(hsum_epi32_sse4(acc[t]));
        }
    }
    const float f = iq23_factor(type);
    for (int t = 0; t < kT; ++t) {
        out[t] = f * sumf[t];
    }
}

/**
 * kT tokens' IQ1_S (50 B) or IQ1_M (56 B) row dots against Q8_K
 * activations (plain order), each in scalar vec_dot_iq1_s_q8_k /
 * vec_dot_iq1_m_q8_k's float order; each group is decoded once for all
 * kT tokens. The grid values are -1, 0 or 1, so sign(q, grid) is each
 * product exactly (Q8_K activations are never -128); maddubs by ones
 * then madd by the scale gives the scaled sums, and for IQ1_M the
 * per-8 activation sums times delta * scale. Every integer is exact,
 * so the float steps (the scalar kernels') give the same bits.
 */
template <int kT>
void row_iq1_q8k_sse4(bool m_type, const std::byte* row, const Q8kAct* a,
                      std::size_t nb, float* out) {
    constexpr float kDelta = 0.125f;  // IQ1S_DELTA / IQ1M_DELTA
    const __m128i ones8 = _mm_set1_epi8(1);
    // One token's 16 activations against 16 signed grid bytes: pair sums
    // of the products per int16 lane.
    const auto pair_sums = [&](__m128i g, const std::int8_t* q) {
        return _mm_maddubs_epi16(
            ones8,
            _mm_sign_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)), g));
    };
    // int16 multipliers: lo in lanes 0-3, hi in 4-7.
    const auto dv = [](int lo, int hi) {
        return _mm_setr_epi16(
            static_cast<short>(lo), static_cast<short>(lo),
            static_cast<short>(lo), static_cast<short>(lo),
            static_cast<short>(hi), static_cast<short>(hi),
            static_cast<short>(hi), static_cast<short>(hi));
    };
    float sumf[kT];
    for (int t = 0; t < kT; ++t) {
        sumf[t] = 0.0f;
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * (m_type ? 56 : 50);
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        __m128i acc1[kT], acc2[kT];
        std::int32_t sumi1_s[kT];  // IQ1_S: the delta term, from bsums
        for (int t = 0; t < kT; ++t) {
            acc1[t] = _mm_setzero_si128();
            acc2[t] = _mm_setzero_si128();
            sumi1_s[t] = 0;
        }
        std::uint16_t sc[4] = {};
        if (m_type) {
            std::memcpy(sc, u + 48, 8);
        }
        for (int ib = 0; ib < 8; ++ib) {
            // Decode the group once: grid halves, scales and, for IQ1_M,
            // the delta multipliers.
            std::uint64_t g[4];
            int ls1, ls2, delta_s = 1;
            __m128i dm0 = _mm_setzero_si128(), dm1 = _mm_setzero_si128();
            if (!m_type) {
                const std::uint8_t* qs = u + 2 + 4 * ib;
                std::uint16_t qh;
                std::memcpy(&qh, u + 34 + 2 * ib, 2);
                for (int l = 0; l < 4; ++l) {
                    g[l] = iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7) << 8)];
                }
                ls1 = ls2 = 2 * ((qh >> 12) & 7) + 1;
                delta_s = (qh & 0x8000) ? -1 : 1;
            } else {
                const std::uint8_t* qs = u + 4 * ib;
                const std::uint8_t* qh = u + 32 + 2 * ib;
                for (int l = 0; l < 4; ++l) {
                    g[l] = iq1s_grid[qs[l] |
                                     ((static_cast<std::uint32_t>(qh[l / 2])
                                       << (8 - 4 * (l % 2))) &
                                      0x700)];
                }
                ls1 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1;
                ls2 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1;
                const int d0 = (qh[0] & 0x08) ? -1 : 1;
                const int d1 = (qh[0] & 0x80) ? -1 : 1;
                const int d2 = (qh[1] & 0x08) ? -1 : 1;
                const int d3 = (qh[1] & 0x80) ? -1 : 1;
                // Activation pair sums (lanes 0-3: weights 0-7, 4-7:
                // 8-15) times delta[l] * ls.
                dm0 = dv(d0 * ls1, d1 * ls1);
                dm1 = dv(d2 * ls2, d3 * ls2);
            }
            const __m128i g0 = _mm_set_epi64x(static_cast<long long>(g[1]),
                                              static_cast<long long>(g[0]));
            const __m128i g1 = _mm_set_epi64x(static_cast<long long>(g[3]),
                                              static_cast<long long>(g[2]));
            const __m128i ls1v = _mm_set1_epi16(static_cast<short>(ls1));
            const __m128i ls2v = _mm_set1_epi16(static_cast<short>(ls2));
            for (int t = 0; t < kT; ++t) {
                const std::int8_t* q8 = a[t].qs + i * 256 + ib * 32;
                acc1[t] = _mm_add_epi32(
                    acc1[t], _mm_madd_epi16(pair_sums(g0, q8), ls1v));
                acc1[t] = _mm_add_epi32(
                    acc1[t], _mm_madd_epi16(pair_sums(g1, q8 + 16), ls2v));
                if (!m_type) {
                    sumi1_s[t] += ls1 * delta_s *
                                  (a[t].bsums[i * 16 + 2 * ib] +
                                   a[t].bsums[i * 16 + 2 * ib + 1]);
                } else {
                    const __m128i q0 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(q8));
                    const __m128i q1 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(q8 + 16));
                    acc2[t] = _mm_add_epi32(
                        acc2[t],
                        _mm_madd_epi16(_mm_maddubs_epi16(ones8, q0), dm0));
                    acc2[t] = _mm_add_epi32(
                        acc2[t],
                        _mm_madd_epi16(_mm_maddubs_epi16(ones8, q1), dm1));
                }
            }
        }
        for (int t = 0; t < kT; ++t) {
            const std::int32_t sumi1 = hsum_epi32_sse4(acc1[t]);
            if (!m_type) {
                const float d = f16_to_f32(load_u16(blk)) * a[t].d[i];
                sumf[t] += d * (static_cast<float>(sumi1) +
                                kDelta * static_cast<float>(sumi1_s[t]));
            } else {
                const std::uint16_t scale_u16 =
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                    ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                const std::int32_t sumi2 = hsum_epi32_sse4(acc2[t]);
                sumf[t] += f16_to_f32(scale_u16) * a[t].d[i] *
                           (static_cast<float>(sumi1) +
                            kDelta * static_cast<float>(sumi2));
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = sumf[t];
    }
}

/**
 * One TQ1_0 (54 B) or TQ2_0 (66 B) row against a Q8_K activation (plain
 * order), in scalar vec_dot_tq1_0_q8_k / vec_dot_tq2_0_q8_k's float
 * order. Each weight is a digit c in {0, 1, 2} (TQ2_0: up to 3) minus 1,
 * and every activation of the block is used once, so the block's sum is
 * sum(c * q8) - sum(q8): maddubs on the digits, minus the activation's
 * block sums. Both are exact, so the float steps (the scalar's) give the
 * same bits.
 */
float row_tq_q8k_sse4(bool tq1, const std::byte* row, const Q8kAct& a,
                      std::size_t nb) {
    const __m128i ones16 = _mm_set1_epi16(1);
    // c (16 unsigned digits) dotted with 16 activations, into int32 lanes.
    const auto dot = [&](__m128i c, const std::int8_t* q, __m128i& acc) {
        acc = _mm_add_epi32(
            acc, _mm_madd_epi16(
                     _mm_maddubs_epi16(
                         c, _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(q))),
                     ones16));
    };
    // TQ1_0's base-3 digit of 16 bytes b at per-lane multipliers
    // (mlo for bytes 0-7, mhi for 8-15): ((b * m) mod 256 * 3) >> 8.
    const auto digit = [](__m128i b, __m128i mlo, __m128i mhi) {
        const __m128i lo8 = _mm_set1_epi16(0xff);
        const auto one = [&](__m128i w, __m128i m) {
            const __m128i q = _mm_and_si128(_mm_mullo_epi16(w, m), lo8);
            return _mm_srli_epi16(_mm_mullo_epi16(q, _mm_set1_epi16(3)), 8);
        };
        return _mm_packus_epi16(one(_mm_cvtepu8_epi16(b), mlo),
                                one(_mm_cvtepu8_epi16(_mm_srli_si128(b, 8)),
                                    mhi));
    };
    static constexpr short kPow3[5] = {1, 3, 9, 27, 81};
    float sumf = 0.0f;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * (tq1 ? 54 : 66);
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        const std::int8_t* q8 = a.qs + i * 256;
        __m128i acc = _mm_setzero_si128();
        if (tq1) {
            const __m128i b0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u));
            const __m128i b1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u + 16));
            const __m128i b2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u + 32));
            for (int l = 0; l < 5; ++l) {
                const __m128i m = _mm_set1_epi16(kPow3[l]);
                dot(digit(b0, m, m), q8 + l * 32, acc);
                dot(digit(b1, m, m), q8 + l * 32 + 16, acc);
                dot(digit(b2, m, m), q8 + 160 + l * 16, acc);
            }
            // qh[0..3] for l = 0..3 lands at q8[240 + 4 l + j]: one
            // vector of qh repeated four times, multiplier pow3[l].
            std::uint32_t qh;
            std::memcpy(&qh, u + 48, 4);
            const __m128i h = _mm_set1_epi32(static_cast<int>(qh));
            dot(digit(h, _mm_setr_epi16(1, 1, 1, 1, 3, 3, 3, 3),
                      _mm_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27)),
                q8 + 240, acc);
        } else {
            const __m128i m3 = _mm_set1_epi8(3);
            for (int h = 0; h < 2; ++h) {
                const __m128i b0 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(u + 32 * h));
                const __m128i b1 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(u + 32 * h + 16));
                for (int l = 0; l < 4; ++l) {
                    const __m128i s = _mm_cvtsi32_si128(2 * l);
                    dot(_mm_and_si128(_mm_srl_epi16(b0, s), m3),
                        q8 + 128 * h + 32 * l, acc);
                    dot(_mm_and_si128(_mm_srl_epi16(b1, s), m3),
                        q8 + 128 * h + 32 * l + 16, acc);
                }
            }
        }
        // sum(q8) over the block: its 16 block sums.
        const std::int16_t* bs = a.bsums + i * 16;
        const __m128i bsum = _mm_add_epi32(
            _mm_madd_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs)),
                ones16),
            _mm_madd_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs + 8)),
                ones16));
        const std::int32_t sumi =
            hsum_epi32_sse4(acc) - hsum_epi32_sse4(bsum);
        if (tq1) {
            const float bd = f16_to_f32(load_u16(blk + 52));
            sumf += static_cast<float>(sumi) * (bd * a.d[i]);
        } else {
            const float bd = f16_to_f32(load_u16(blk + 64));
            sumf += static_cast<float>(sumi) * (a.d[i] * bd);
        }
    }
    return sumf;
}

/**
 * One IQ4_XS (136 B) row against a Q8_K activation (plain order), in
 * scalar vec_dot_iq4_xs_q8_k's float order: each 32-weight group's
 * integer sum (exact), times d4d8 * (ls - 32), added to sumf in group
 * order. The 4-bit codes map through kvalues_iq4nl with one pshufb;
 * the products go through maddubs(|v|, sign(q, v)), which is exact
 * because Q8_K activations stay in [-127, 127] (never -128).
 */
float row_iq4_xs_q8k_sse4(const std::byte* row, const Q8kAct& a,
                          std::size_t nb) {
    const __m128i table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i lo4 = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    // The signed sum of 16 codes (as values) times 16 activations.
    const auto dot16 = [&](__m128i codes, __m128i q) {
        const __m128i v = _mm_shuffle_epi8(table, codes);
        return _mm_madd_epi16(
            _mm_maddubs_epi16(_mm_abs_epi8(v), _mm_sign_epi8(q, v)), ones);
    };
    float sumf = 0.0f;
    for (std::size_t ibl = 0; ibl < nb; ++ibl) {
        const std::byte* blk = row + ibl * 136;
        const float d4d8 = f16_to_f32(load_u16(blk)) * a.d[ibl];
        std::uint16_t h;
        std::memcpy(&h, blk + 2, 2);
        const auto* scales_l = reinterpret_cast<const std::uint8_t*>(blk + 4);
        const auto* qs = reinterpret_cast<const std::uint8_t*>(blk + 8);
        const std::int8_t* q8 = a.qs + ibl * 256;
        for (int ib = 0; ib < 8; ++ib) {
            // ls: the low nibble (even ib) or high nibble (odd ib) of
            // scales_l[ib / 2], with 2 bits of h on top.
            const int sl = (ib & 1) == 0 ? (scales_l[ib / 2] & 0xf)
                                         : (scales_l[ib / 2] >> 4);
            const int ls = sl | (((h >> (2 * ib)) & 3) << 4);
            const __m128i b = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(qs + ib * 16));
            const __m128i q0 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8 + ib * 32));
            const __m128i q1 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(q8 + ib * 32 + 16));
            const __m128i s = _mm_add_epi32(
                dot16(_mm_and_si128(b, lo4), q0),
                dot16(_mm_and_si128(_mm_srli_epi16(b, 4), lo4), q1));
            sumf += d4d8 * static_cast<float>(ls - 32) *
                    static_cast<float>(hsum_epi32_sse4(s));
        }
    }
    return sumf;
}

/** Which row kernel a weight takes under Q8_K / Q8_0 activations. */
enum class Q8Path {
    kBlock32,      // Q8_0
    kBlock32Nib,   // Q4_0, IQ4_NL: nibbles decoded, then Q8_0's lanes
    kBlock32Q5,    // Q5_0: nibbles and high bits decoded, then the same
    kQ2K,
    kK,
    kIQ1,
    kIQ2,
    kIQ3,
    kIQ4XS,
    kTQ,
    kOther
};

Q8Path q8_path(gguf::TensorType type, std::size_t cols) {
    using T = gguf::TensorType;
    if (type == T::kQ8_0 && cols % 32 == 0) {
        return Q8Path::kBlock32;
    }
    if ((type == T::kQ4_0 || type == T::kIQ4_NL) && cols % 32 == 0) {
        return Q8Path::kBlock32Nib;
    }
    if (type == T::kQ5_0 && cols % 32 == 0) {
        return Q8Path::kBlock32Q5;
    }
    if (cols % 256 != 0) {
        return Q8Path::kOther;
    }
    if (type == T::kQ2_K) {
        return Q8Path::kQ2K;
    }
    if (type == T::kQ3_K || type == T::kQ4_K || type == T::kQ5_K ||
        type == T::kQ6_K) {
        return Q8Path::kK;
    }
    if (type == T::kIQ2_XXS || type == T::kIQ2_XS || type == T::kIQ2_S) {
        return Q8Path::kIQ2;
    }
    if (type == T::kIQ4_XS) {
        return Q8Path::kIQ4XS;
    }
    if (type == T::kIQ3_XXS || type == T::kIQ3_S) {
        return Q8Path::kIQ3;
    }
    if (type == T::kTQ1_0 || type == T::kTQ2_0) {
        return Q8Path::kTQ;
    }
    if (type == T::kIQ1_S || type == T::kIQ1_M) {
        return Q8Path::kIQ1;
    }
    return Q8Path::kOther;
}

/** The per-token row kernel for a kQ2K, kK or IQ (kIQ2, kIQ3, kIQ4XS)
 *  weight. */
float row_q8k_sse4(Q8Path path, gguf::TensorType type, const std::byte* row,
                   const Q8kAct& a, std::size_t nb) {
    if (path == Q8Path::kQ2K) {
        return row_q2_k_q8k_sse4(row, a, nb);
    }
    if (path == Q8Path::kIQ2 || path == Q8Path::kIQ3) {
        float o;
        row_iq23_q8k_sse4<1>(type, row, &a, nb, &o);
        return o;
    }
    if (path == Q8Path::kIQ4XS) {
        return row_iq4_xs_q8k_sse4(row, a, nb);
    }
    if (path == Q8Path::kTQ) {
        return row_tq_q8k_sse4(type == gguf::TensorType::kTQ1_0, row, a, nb);
    }
    if (path == Q8Path::kIQ1) {
        float o;
        row_iq1_q8k_sse4<1>(type == gguf::TensorType::kIQ1_M, row, &a, nb,
                            &o);
        return o;
    }
    return row_k_q8k_sse4(type, row, a, nb);
}

/**
 * Quantizes x to Q8_K into d, qs and bsums, with qs in lane_pairs_mask
 * order unless the weight is Q3_K (its kernel reads the plain order).
 */
void quantize_q8k_sse4(std::span<const float> x, bool shuffle, float* d,
                       std::int8_t* qs, std::int16_t* bsums) {
    // quantize_row_q8_k's arithmetic in SSE4.1 (i#1198: the scalar form
    // was a visible share of a CPU prefill), with its bits:
    // - amax by _mm_max_ps with the running max second, which skips a
    //   NaN as `ax > amax` does; max is then the first x whose |x| is
    //   amax, the value the scalar's strict > keeps;
    // - nearest_int as the same float trick (add 1.5 * 2^23, keep the
    //   mantissa bits, take 2^22 off), so the same int for every p, NaN
    //   masked to 0; min(127, v) by _mm_min_epi32;
    // - the int8 cast keeps the low byte: masked to 0..255 and packed
    //   unsigned, so no saturation.
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 magic = _mm_set1_ps(12582912.0f);
    const __m128i mant = _mm_set1_epi32(0x007fffff);
    const __m128i bias = _mm_set1_epi32(0x00400000);
    const __m128i i127 = _mm_set1_epi32(127);
    const __m128i lowb = _mm_set1_epi32(0xff);
    const std::size_t nb = x.size() / 256;
    for (std::size_t i = 0; i < nb; ++i) {
        const float* xb = x.data() + i * 256;
        std::int8_t* q = qs + i * 256;
        __m128 m = _mm_setzero_ps();
        for (int j = 0; j < 256; j += 4) {
            m = _mm_max_ps(_mm_andnot_ps(sign, _mm_loadu_ps(xb + j)), m);
        }
        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
        const float amax = _mm_cvtss_f32(m);
        if (amax == 0.0f) {
            d[i] = 0.0f;
            std::memset(q, 0, 256);
            std::memset(bsums + i * 16, 0, 16 * sizeof(std::int16_t));
            continue;
        }
        float max = 0.0f;
        for (int j = 0; j < 256; ++j) {
            if (std::fabs(xb[j]) == amax) {
                max = xb[j];
                break;
            }
        }
        const float iscale = -127.0f / max;
        const __m128 vs = _mm_set1_ps(iscale);
        for (int j = 0; j < 256; j += 16) {
            __m128i v[4];
            for (int k = 0; k < 4; ++k) {
                const __m128 p = _mm_mul_ps(vs, _mm_loadu_ps(xb + j + 4 * k));
                const __m128i ok = _mm_castps_si128(_mm_cmpord_ps(p, p));
                __m128i n = _mm_castps_si128(_mm_add_ps(p, magic));
                n = _mm_sub_epi32(_mm_and_si128(n, mant), bias);
                n = _mm_and_si128(_mm_min_epi32(n, i127), ok);
                v[k] = _mm_and_si128(n, lowb);
            }
            const __m128i a = _mm_packus_epi32(v[0], v[1]);
            const __m128i b = _mm_packus_epi32(v[2], v[3]);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q + j),
                             _mm_packus_epi16(a, b));
        }
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) {
                sum += q[g * 16 + k];
            }
            bsums[i * 16 + g] = static_cast<std::int16_t>(sum);
        }
        d[i] = 1.0f / iscale;
    }
    if (shuffle) {
        const __m128i il = lane_pairs_mask();
        for (std::size_t i = 0; i < x.size(); i += 16) {
            auto* p = reinterpret_cast<__m128i*>(qs + i);
            _mm_storeu_si128(p, _mm_shuffle_epi8(_mm_loadu_si128(p), il));
        }
    }
}

}  // namespace

void quantize_activation_q8k_sse4(std::span<const float> x, float* d,
                                  std::int8_t* qs, std::int16_t* bsums) {
    quantize_q8k_sse4(x, false, d, qs, bsums);
}

#if defined(LOCUS_SSE4_AVX_VARIANT)
bool matvec_q8k_llama_avx(const Mat& w, std::span<const float> x,
                          std::span<float> out) {
    const bool q4 = w.type == gguf::TensorType::kQ4_K;
    if ((!q4 && w.type != gguf::TensorType::kQ6_K) || x.size() % 256 != 0) {
        return false;
    }
    const std::size_t nb = x.size() / 256;
    std::vector<float> hd(nb);
    std::vector<std::int8_t> hqs(x.size());
    std::vector<std::int16_t> hbs(nb * 16);
    // qs in the plain order, as llama.cpp's block_q8_K holds them.
    quantize_q8k_sse4(x, false, hd.data(), hqs.data(), hbs.data());
    const Q8kAct a{hd.data(), hqs.data(), hbs.data()};
    const std::size_t rb = mat_row_bytes(w);
    for (std::uint32_t r = 0; r < w.rows; ++r) {
        const std::byte* row = w.data + r * rb;
        out[r] = q4 ? row_q4_k_q8k_fast(row, a, nb)
                    : row_q6_k_q8k_fast(row, a, nb);
    }
    return true;
}
#endif

void matvec_sse4_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out) {
    const std::size_t cols = x.size();
    const Q8Path path = q8_path(w.type, cols);
    if (path == Q8Path::kOther) {
        matvec_q8k(w, x, out);  // other types: scalar Q8_K / Q8_0
        return;
    }
    if (path == Q8Path::kBlock32 || path == Q8Path::kBlock32Nib ||
        path == Q8Path::kBlock32Q5) {
        const std::size_t nb = cols / 32;
        std::vector<float> xd(nb);
        std::vector<std::int8_t> xq(cols);
        quantize_activation_q8_0(x, xd.data(), xq.data());
        const bool iq4nl = w.type == gguf::TensorType::kIQ4_NL;
        // Four rows a step (rows4_block32_sse4), the last 0 to 3 alone.
        const auto rows = [&](const auto& dec, const auto& one) {
            const std::size_t rb = nb * std::decay_t<decltype(dec)>::kBlk;
            std::uint32_t r = 0;
            for (; r + 4 <= w.rows; r += 4) {
                rows4_block32_sse4(w.data + r * rb, rb, xd.data(), xq.data(),
                                   nb, dec, out.data() + r);
            }
            for (; r < w.rows; ++r) {
                out[r] = one(w.data + r * rb);
            }
        };
        if (path == Q8Path::kBlock32) {
            rows(DecQ8_0{}, [&](const std::byte* row) {
                return row_q8_0_q8_0_sse4(row, xd.data(), xq.data(), nb);
            });
        } else if (path == Q8Path::kBlock32Q5) {
            rows(DecQ5_0{}, [&](const std::byte* row) {
                return row_q5_0_q8_0_sse4(row, xd.data(), xq.data(), nb);
            });
        } else {
            rows(DecNib32{iq4nl}, [&](const std::byte* row) {
                return row_nibble32_q8_0_sse4(iq4nl, row, xd.data(),
                                              xq.data(), nb);
            });
        }
        return;
    }
#if defined(LOCUS_SSE4_AVX_VARIANT)
    // i#801, i#1244: one token takes llama.cpp's Q4_K / Q6_K rows (its
    // float order; Llama 3.2 1B Q4_K_M decode 9% faster on an i5-2400),
    // before the default path's buffers are allocated.
    if (self::matvec_q8k_llama_avx(w, x, out)) {
        return;
    }
#endif
    const std::size_t nb = cols / 256;
    std::vector<float> hd(nb);
    std::vector<std::int8_t> hqs(cols);
    std::vector<std::int16_t> hbs(nb * 16);
    const bool q3k = w.type == gguf::TensorType::kQ3_K;
    // Q2_K, Q3_K and the IQ2 types read the plain order; Q4_K..Q6_K the
    // lane_pairs_mask one.
    quantize_q8k_sse4(x, path == Q8Path::kK && !q3k, hd.data(),
                      hqs.data(), hbs.data());
    Q8kAct a{hd.data(), hqs.data(), hbs.data()};
    // Q6_K's offset terms once for all rows, not per row.
    std::vector<std::int16_t> q6off;
    if (w.type == gguf::TensorType::kQ6_K) {
        q6off.resize(nb * 128);
        q6_k_offsets_sse4(hqs.data(), nb, q6off.data());
        a.q6off = q6off.data();
    }
    const std::size_t row_bytes = mat_row_bytes(w);
    for (std::uint32_t r = 0; r < w.rows; ++r) {
        out[r] = row_q8k_sse4(path, w.type, w.data + r * row_bytes, a, nb);
    }
}

namespace {

/** Whether a path quantizes to Q8_0 blocks of 32 (else Q8_K). */
bool block32_path(Q8Path p) {
    return p == Q8Path::kBlock32 || p == Q8Path::kBlock32Nib ||
           p == Q8Path::kBlock32Q5;
}

}  // namespace

bool q8k_batch_size_sse4(const Mat& w, std::uint32_t n, QuantBatch& b) {
    const std::size_t cols = w.cols;
    const Q8Path path = q8_path(w.type, cols);
    if (path == Q8Path::kOther) {
        return false;
    }
    b.n = n;
    if (block32_path(path)) {
        b.d.resize(cols / 32 * n);
        b.qs.resize(cols * n);
        b.bsums.clear();
        b.q6off.clear();
        return true;
    }
    const std::size_t nb = cols / 256;
    b.d.resize(nb * n);
    b.qs.resize(cols * n);
    b.bsums.resize(nb * 16 * n);
    b.q6off.resize(w.type == gguf::TensorType::kQ6_K ? nb * 128 * n : 0);
    return true;
}

void q8k_batch_quantize_sse4(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b) {
    const std::size_t cols = w.cols;
    const Q8Path path = q8_path(w.type, cols);
    if (block32_path(path)) {
        const std::size_t nb = cols / 32;
        for (std::uint32_t t = t0; t < t1; ++t) {
            quantize_activation_q8_0(x_batch.subspan(t * cols, cols),
                                     b.d.data() + t * nb,
                                     b.qs.data() + t * cols);
        }
        return;
    }
    const std::size_t nb = cols / 256;
    // Q2_K, Q3_K and the IQ types read the plain order; Q4_K..Q6_K the
    // lane_pairs_mask one.
    const bool shuffle =
        path == Q8Path::kK && w.type != gguf::TensorType::kQ3_K;
    const bool q6k = w.type == gguf::TensorType::kQ6_K;
    for (std::uint32_t t = t0; t < t1; ++t) {
        quantize_q8k_sse4(x_batch.subspan(t * cols, cols), shuffle,
                          b.d.data() + t * nb, b.qs.data() + t * cols,
                          b.bsums.data() + t * nb * 16);
        // Q6_K's offset terms (32 * the q8 pair sums) depend on the
        // token alone: taken once per token, not once per row and group.
        if (q6k) {
            q6_k_offsets_sse4(b.qs.data() + t * cols, nb,
                              b.q6off.data() + t * nb * 128);
        }
    }
}

void matvec_batch_sse4_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n) {
    const std::size_t cols = w.cols;
    thread_local QuantBatch b;
    if (!self::q8k_batch_size_sse4(w, n, b)) {
        // Other types: n per-token calls, scattered row-major.
        thread_local std::vector<float> tmp;
        tmp.resize(w.rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            self::matvec_sse4_q8k(w, x_batch.subspan(t * cols, cols), tmp);
            for (std::uint32_t r = 0; r < w.rows; ++r) {
                out_batch[std::size_t{r} * n + t] = tmp[r];
            }
        }
        return;
    }
    self::q8k_batch_quantize_sse4(w, x_batch, 0, n, b);
    self::matvec_q8k_batch_pre_sse4(w, b, out_batch, n);
}

void matvec_q8k_batch_pre_sse4(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n) {
    const std::size_t cols = w.cols;
    const Q8Path path = q8_path(w.type, cols);
    // Each weight row is dotted with a tile of tokens while it stays in
    // cache, the tile sized so its quantized activations stay in L2
    // (about 96 KB). Up to four tokens share each decoded block; a lone
    // last token runs the one-token kernel.
    const std::uint32_t tile = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, (std::size_t{96} << 10) / cols));
    const std::size_t row_bytes = mat_row_bytes(w);
    if (path == Q8Path::kBlock32 || path == Q8Path::kBlock32Nib ||
        path == Q8Path::kBlock32Q5) {
        // Q8_0 / Q4_0 / IQ4_NL / Q5_0: each row over a tile of tokens
        // while it is in cache, four tokens a decoded block
        // (row_block32_xt4s_sse4), a lone last token by the one-token
        // kernel. A tail of 2 or 3 (an MoE expert's few tokens) repeats
        // its last token to make four, each lane being one token's own
        // dot. Each group's four activation scales sit side by side
        // (xd4), made once a tile for every row, and a row's weight
        // scales are decoded once (wd) for every group of the tile.
        const bool q5 = path == Q8Path::kBlock32Q5;
        const bool q8 = path == Q8Path::kBlock32;
        const bool iq4nl = w.type == gguf::TensorType::kIQ4_NL;
        const std::size_t blk =
            q8 ? DecQ8_0::kBlk : (q5 ? DecQ5_0::kBlk : DecNib32::kBlk);
        const std::size_t nb = cols / 32;
        const std::vector<float>& xd = b.d;
        const std::vector<std::int8_t>& xq = b.qs;
        constexpr std::uint32_t kT = 4;
        thread_local std::vector<float> xd4, wd;
        wd.resize(nb);
        for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
            const std::uint32_t t1 = std::min(n, t0 + tile);
            std::size_t groups = 0;
            for (std::uint32_t t = t0; t + 2 <= t1; t += kT) {
                ++groups;
            }
            xd4.resize(groups * nb * kT);
            for (std::size_t g = 0; g < groups; ++g) {
                const auto t = static_cast<std::uint32_t>(t0 + g * kT);
                const std::uint32_t m = std::min(kT, t1 - t);
                float* dst = xd4.data() + g * nb * kT;
                for (std::uint32_t k = 0; k < kT; ++k) {
                    const float* src =
                        xd.data() + (t + std::min(k, m - 1)) * nb;
                    for (std::size_t j = 0; j < nb; ++j) {
                        dst[j * kT + k] = src[j];
                    }
                }
            }
            for (std::uint32_t r = 0; r < w.rows; ++r) {
                const std::byte* row = w.data + r * row_bytes;
                float* o = out_batch.data() + std::size_t{r} * n;
                if (groups != 0) {
                    for (std::size_t j = 0; j < nb; ++j) {
                        wd[j] = f16_to_f32(load_u16(row + j * blk));
                    }
                }
                std::uint32_t t = t0;
                for (std::size_t g = 0; t + 2 <= t1; t += kT, ++g) {
                    const std::uint32_t m = std::min(kT, t1 - t);
                    const std::int8_t* q4[kT];
                    for (std::uint32_t k = 0; k < kT; ++k) {
                        const std::uint32_t tk = t + std::min(k, m - 1);
                        q4[k] = xq.data() + tk * cols;
                    }
                    const float* d4 = xd4.data() + g * nb * kT;
                    float o4[kT];
                    if (q8) {
                        row_block32_xt4s_sse4(row, wd.data(), d4, q4, nb,
                                              DecQ8_0{}, o4);
                    } else if (q5) {
                        row_block32_xt4s_sse4(row, wd.data(), d4, q4, nb,
                                              DecQ5_0{}, o4);
                    } else {
                        row_block32_xt4s_sse4(row, wd.data(), d4, q4, nb,
                                              DecNib32{iq4nl}, o4);
                    }
                    std::copy_n(o4, m, o + t);
                }
                t = std::min(t, t1);
                for (; t < t1; ++t) {
                    const float* d1 = xd.data() + t * nb;
                    const std::int8_t* q1 = xq.data() + t * cols;
                    o[t] = q8   ? row_q8_0_q8_0_sse4(row, d1, q1, nb)
                           : q5 ? row_q5_0_q8_0_sse4(row, d1, q1, nb)
                                : row_nibble32_q8_0_sse4(iq4nl, row, d1, q1,
                                                         nb);
                }
            }
        }
        return;
    }
    const std::size_t nb = cols / 256;
    const bool q4k = w.type == gguf::TensorType::kQ4_K;
    const bool q6k = w.type == gguf::TensorType::kQ6_K;
    const auto act = [&](std::uint32_t t) {
        return Q8kAct{b.d.data() + t * nb, b.qs.data() + t * cols,
                      b.bsums.data() + t * nb * 16,
                      q6k ? b.q6off.data() + t * nb * 128 : nullptr};
    };
    for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
        const std::uint32_t t1 = std::min(n, t0 + tile);
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            const std::byte* row = w.data + r * row_bytes;
            float* o = out_batch.data() + std::size_t{r} * n;
            std::uint32_t t = t0;
            if (q4k || q6k) {  // four tokens per decoded block, then the tail
                constexpr int kT = 4;
                for (; t + kT <= t1; t += kT) {
                    const Q8kAct a4[kT] = {act(t), act(t + 1), act(t + 2),
                                           act(t + 3)};
                    if (q4k) {
                        row_q4_k_q8k_sse4_xt<kT>(row, a4, nb, o + t);
                    } else {
                        row_q6_k_q8k_sse4_xt<kT>(row, a4, nb, o + t);
                    }
                }
                // A tail of 2 or 3 tokens (an MoE expert's few) also
                // decodes each block once.
                if (t1 - t == 3) {
                    const Q8kAct a3[3] = {act(t), act(t + 1), act(t + 2)};
                    if (q4k) {
                        row_q4_k_q8k_sse4_xt<3>(row, a3, nb, o + t);
                    } else {
                        row_q6_k_q8k_sse4_xt<3>(row, a3, nb, o + t);
                    }
                    t += 3;
                } else if (t1 - t == 2) {
                    const Q8kAct a2[2] = {act(t), act(t + 1)};
                    if (q4k) {
                        row_q4_k_q8k_sse4_xt<2>(row, a2, nb, o + t);
                    } else {
                        row_q6_k_q8k_sse4_xt<2>(row, a2, nb, o + t);
                    }
                    t += 2;
                }
            }
            if (path == Q8Path::kIQ1 || path == Q8Path::kIQ2 ||
                path == Q8Path::kIQ3) {
                // Each group decoded once for four tokens.
                constexpr int kT = 4;
                for (; t + kT <= t1; t += kT) {
                    const Q8kAct a4[kT] = {act(t), act(t + 1), act(t + 2),
                                           act(t + 3)};
                    if (path == Q8Path::kIQ1) {
                        row_iq1_q8k_sse4<kT>(
                            w.type == gguf::TensorType::kIQ1_M, row, a4, nb,
                            o + t);
                    } else {
                        row_iq23_q8k_sse4<kT>(w.type, row, a4, nb, o + t);
                    }
                }
            }
            for (; t < t1; ++t) {
                o[t] = row_q8k_sse4(path, w.type, row, act(t), nb);
            }
        }
    }
}

void matvec_batch_sse4(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n) {
    if (w.type == gguf::TensorType::kQ4_K) {
        batch_q4_k_sse(w, x_batch.data(), out_batch.data(), n);
        return;
    }
    if (w.type == gguf::TensorType::kQ6_K) {
        batch_q6_k_sse(w, x_batch.data(), out_batch.data(), n);
        return;
    }
    if (w.type == gguf::TensorType::kF32) {
        const auto* rows = reinterpret_cast<const float*>(w.data);
        batch_rows_tile4(
            w, x_batch.data(), out_batch.data(), n,
            std::size_t{w.cols} * sizeof(float),
            [&](std::uint32_t r) { return rows + std::size_t{r} * w.cols; },
            dot_f32_tile4, dot_f32_sse4);
        return;
    }
    if (w.type == gguf::TensorType::kBF16) {
        const auto* rows = reinterpret_cast<const std::uint16_t*>(w.data);
        batch_rows_tile4(
            w, x_batch.data(), out_batch.data(), n,
            std::size_t{w.cols} * sizeof(std::uint16_t),
            [&](std::uint32_t r) { return rows + std::size_t{r} * w.cols; },
            dot_bf16_tile4, dot_bf16_sse4);
        return;
    }
    // Other types (Q8_0, F16, Q4_0, Q5_0, Q2_K, Q3_K, Q5_K, the IQ
    // types), with more than one token (i#1684): dequantize a block of
    // rows (about kRowBlockBytes of f32) once and run the F32 tiles over
    // it for every token, instead of one dot per row per token (scalar
    // for all but Q8_0). The activations stay f32; the sums are the F32
    // kernel's, so close to the per-token bits, not equal.
    if (n > 1) {
        const std::size_t cols = w.cols;
        const auto nr = static_cast<std::uint32_t>(std::clamp<std::size_t>(
            kRowBlockBytes / (cols * sizeof(float)), 1, w.rows));
        thread_local std::vector<float> block;
        block.resize(std::size_t{nr} * cols);
        for (std::uint32_t r0 = 0; r0 < w.rows; r0 += nr) {
            const std::uint32_t m = std::min(nr, w.rows - r0);
            for (std::uint32_t r = 0; r < m; ++r) {
                dequant_row(w, r0 + r, {block.data() + r * cols, cols});
            }
            const Mat view{gguf::TensorType::kF32, nullptr, m, w.cols};
            batch_rows_tile4(
                view, x_batch.data(), out_batch.data() + std::size_t{r0} * n,
                n, cols * sizeof(float),
                [&](std::uint32_t r) -> const float* {
                    return block.data() + r * cols;
                },
                dot_f32_tile4, dot_f32_sse4);
        }
        // A wide weight's one-row block can far exceed kRowBlockBytes;
        // give that memory back.
        if (block.capacity() * sizeof(float) > 2 * kRowBlockBytes) {
            std::vector<float>().swap(block);
        }
        return;
    }
    // One token: matvec_sse4 (its per-token kernels).
    std::vector<float> col(w.rows);
    const std::size_t xc = w.cols;
    for (std::uint32_t t = 0; t < n; ++t) {
        self::matvec_sse4(
            w,
            x_batch.subspan(static_cast<std::size_t>(t) * xc, xc),
            col);
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            out_batch[static_cast<std::size_t>(r) * n + t] = col[r];
        }
    }
}

#if defined(LOCUS_SSE4_AVX_VARIANT)
}  // namespace sse4_avx
#endif
}  // namespace locus::backend

#if !defined(LOCUS_SSE4_AVX_VARIANT)
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif

#endif  // __x86_64__ && LOCUS_HAS_SSE4_VARIANT
