// Q8_0 weights x Q8_0 activations through sdot by lane on four
// interleaved weight rows, the default Q8_0 batch kernel on a CPU with
// dotprod (i#1076; matvec_neon_i8mm.cpp takes Q8_0 instead under
// LOCUS_CPU_FAST on an i8mm CPU). Four rows' blocks are transposed so
// that each 32-bit lane of a vector holds 4 bytes of one row: one
// vdotq_laneq_s32 then dots 4 rows against 4 activation bytes, and one
// convert, one multiply and one add per block serve the 4 rows, where
// the one-row kernels spend them per row.
//
// Q4_0 takes the same shape from a load-time copy only (repack.hpp:
// block_q4_0x4, its nibbles xor 0x88): b << 4 and b & 0xF0 are 16 times
// the signed quants, so the sdot lanes give 16 times the exact integer
// dot and vcvtq_n_f32_s32(., 4) converts it exactly (i#1243). Without a
// copy Q4_0 goes to the dotprod build's kernels as before.
//
// The float order is every CPU kernel's block-32 order (scalar
// vec_dot_block32_q8_0, llama.cpp's repacked one): per block an exact
// integer dot, times d_w * d_x, then added to the sum, a multiply then
// an add. So a token gets the same bits alone (the one-row kernels) or
// in a batch (matvec_batch_neon_q8k here), on a dotprod CPU as on an
// i8mm one.
//
// Like matvec_neon_dotprod.cpp, the file keeps the baseline flags and
// gives only its own functions the dotprod target (a pragma opened
// after the headers).

#include "locus/backend/variants.hpp"

#if defined(__aarch64__) && defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <span>
#include <vector>

#include "iq_grids.h"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/repack.hpp"
#include "locus/sys/features.hpp"

#if defined(__clang__)
#pragma clang attribute push( \
    __attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

namespace locus::backend::neon_dotprod_fast {

namespace {

constexpr std::size_t kBlk = 34;  // f16 scale + 32 int8

/** Block b's f16 scales of 4 rows, through one hardware convert
 *  (exact). */
inline float32x4_t scales4(const std::byte* const rows[4], std::size_t b) {
    std::uint16_t h[4];
    for (int k = 0; k < 4; ++k) {
        std::memcpy(&h[k], rows[k] + b * kBlk, sizeof(h[k]));
    }
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h)));
}

/**
 * The 4 x 4 transpose of 32-bit words: out[k] holds word k of a, b, c
 * and d, in that order.
 */
inline void transpose4(int8x16_t a, int8x16_t b, int8x16_t c, int8x16_t d,
                       int8x16_t out[4]) {
    const int32x4_t t0 =
        vtrn1q_s32(vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b));
    const int32x4_t t1 =
        vtrn2q_s32(vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b));
    const int32x4_t t2 =
        vtrn1q_s32(vreinterpretq_s32_s8(c), vreinterpretq_s32_s8(d));
    const int32x4_t t3 =
        vtrn2q_s32(vreinterpretq_s32_s8(c), vreinterpretq_s32_s8(d));
    const auto lo = [](int32x4_t x, int32x4_t y) {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s32(x),
                                               vreinterpretq_s64_s32(y)));
    };
    const auto hi = [](int32x4_t x, int32x4_t y) {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s32(x),
                                               vreinterpretq_s64_s32(y)));
    };
    out[0] = lo(t0, t2);
    out[1] = lo(t1, t3);
    out[2] = hi(t0, t2);
    out[3] = hi(t1, t3);
}

/** The weight blocks of rows r0 .. r0 + 3 (a row past the last repeats
 *  the last). */
void quad_rows(const Mat& w, std::uint32_t r0, std::size_t nb,
               const std::byte* rows[4]) {
    for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t r = std::min(r0 + k, w.rows - 1);
        rows[k] = w.data + std::size_t{r} * nb * kBlk;
    }
}

/** Block b's 32 quants of row k as two vectors. */
inline void row_quants(const std::byte* const rows[4], int k, std::size_t b,
                       int8x16_t& lo, int8x16_t& hi) {
    const auto* q =
        reinterpret_cast<const std::int8_t*>(rows[k] + b * kBlk + 2);
    lo = vld1q_s8(q);
    hi = vld1q_s8(q + 16);
}

/**
 * Rows r0 .. r0 + 3 of w packed for quad_tokens, in the load-time
 * layout (repack.hpp, i#1243): block b at out + b * 136, its 4 f16
 * scales, then 8 vectors (vector k holding bytes 4k .. 4k + 3 of each
 * row). The run-time pack for a matrix with no load-time copy.
 */
void pack_quad(const Mat& w, std::uint32_t r0, std::size_t nb,
               std::byte* out) {
    const std::byte* rows[4];
    quad_rows(w, r0, nb, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ8_0Block;
        int8x16_t lo[4], hi[4], wv[8];
        for (int k = 0; k < 4; ++k) {
            row_quants(rows, k, b, lo[k], hi[k]);
            std::memcpy(o + 2 * k, rows[k] + b * kBlk, 2);
        }
        transpose4(lo[0], lo[1], lo[2], lo[3], wv);
        transpose4(hi[0], hi[1], hi[2], hi[3], wv + 4);
        for (int k = 0; k < 8; ++k) {
            vst1q_s8(reinterpret_cast<std::int8_t*>(o + 8 + k * 16), wv[k]);
        }
    }
}

/**
 * One block's step of a packed quad for one token: the 4 rows' exact
 * integer dots (wv against activation bytes 4k ..
 * 4k + 3: lane k of x0 for k < 4, lane k - 4 of x1 after), times
 * d_w * d_x per row, then added to sum: a multiply, then an add (no
 * fused multiply-add), per lane.
 */
inline float32x4_t quad_step(float32x4_t sum, const int8x16_t wv[8],
                             float32x4_t ws, int8x16_t x0, int8x16_t x1,
                             float dx) {
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_laneq_s32(s, wv[0], x0, 0);
    s = vdotq_laneq_s32(s, wv[1], x0, 1);
    s = vdotq_laneq_s32(s, wv[2], x0, 2);
    s = vdotq_laneq_s32(s, wv[3], x0, 3);
    s = vdotq_laneq_s32(s, wv[4], x1, 0);
    s = vdotq_laneq_s32(s, wv[5], x1, 1);
    s = vdotq_laneq_s32(s, wv[6], x1, 2);
    s = vdotq_laneq_s32(s, wv[7], x1, 3);
    const float32x4_t sc = vmulq_n_f32(ws, dx);
    return vaddq_f32(sum, vmulq_f32(vcvtq_f32_s32(s), sc));
}

/**
 * Rows r0 .. r0 + 3 against one token, from the weight rows as stored
 * (no transpose): the decode path, where a packed quad would serve one
 * token only. Each row's block dot is two plain sdot, and three
 * pairwise adds fold the 4 rows' lanes into one vector of the 4 exact
 * integer dots; the float steps are quad_step's, so the same bits.
 */
float32x4_t quad_direct(const Mat& w, std::uint32_t r0, std::size_t nb,
                        const float* d, const std::int8_t* q) {
    const std::byte* rows[4];
    quad_rows(w, r0, nb, rows);
    float32x4_t sum = vdupq_n_f32(0.0f);
    for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(q + b * 32);
        const int8x16_t x1 = vld1q_s8(q + b * 32 + 16);
        int32x4_t s[4];
        for (int k = 0; k < 4; ++k) {
            int8x16_t lo, hi;
            row_quants(rows, k, b, lo, hi);
            s[k] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, x0), hi, x1);
        }
        const int32x4_t isum = vpaddq_s32(vpaddq_s32(s[0], s[1]),
                                          vpaddq_s32(s[2], s[3]));
        const float32x4_t sc = vmulq_n_f32(scales4(rows, b), d[b]);
        sum = vaddq_f32(sum, vmulq_f32(vcvtq_f32_s32(isum), sc));
    }
    return sum;
}

/**
 * quad_step for a packed Q4_0 quad block: wv[k] (k 0 .. 3) holds bytes
 * 4k .. 4k + 3 of each row, xor 0x88, so wv[k] << 4 is 16 times the
 * signed quants 4k .. 4k + 3 (dotted with lane k of x0) and wv[k] &
 * 0xF0 16 times quants 16 + 4k .. (lane k of x1). The integer sum is 16
 * times the exact dot, so vcvtq_n_f32_s32(., 4) gives the dot exactly;
 * then d_w * d_x, a multiply and an add, as quad_step.
 */
inline float32x4_t quad4_step(float32x4_t sum, const int8x16_t lo[4],
                              const int8x16_t hi[4], float32x4_t ws,
                              int8x16_t x0, int8x16_t x1, float dx) {
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_laneq_s32(s, lo[0], x0, 0);
    s = vdotq_laneq_s32(s, lo[1], x0, 1);
    s = vdotq_laneq_s32(s, lo[2], x0, 2);
    s = vdotq_laneq_s32(s, lo[3], x0, 3);
    s = vdotq_laneq_s32(s, hi[0], x1, 0);
    s = vdotq_laneq_s32(s, hi[1], x1, 1);
    s = vdotq_laneq_s32(s, hi[2], x1, 2);
    s = vdotq_laneq_s32(s, hi[3], x1, 3);
    const float32x4_t sc = vmulq_n_f32(ws, dx);
    return vaddq_f32(sum, vmulq_f32(vcvtq_n_f32_s32(s, 4), sc));
}

/** A packed quad block's four f16 scales, converted exactly. */
inline float32x4_t packed_scales(const std::byte* o) {
    std::uint16_t h[4];
    std::memcpy(h, o, sizeof(h));
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h)));
}

/** A packed block-32 quad's layout: Q8_0's int8 (136 bytes), Q4_0's
 *  xored nibbles or IQ4_NL's plain ones (72), Q5_0's (88). */
enum class B32 { kInt8, kQ4_0, kIQ4NL, kQ5_0 };

/**
 * Chunk K of a packed Q5_0 quad block (nibble bytes v, high bits h) as
 * quad_step's wv[K] (weights 4K ..) and wv[K + 4] (16 + 4K ..). z =
 * (h >> K) & 0x11 holds the low weight's high bit at bit 0 and the high
 * one's at bit 4: sli puts z's bit 0 over v's low nibble, sri v's high
 * nibble under z's bit 4.
 */
template <int K>
inline void q5_chunk(uint8x16_t v, uint8x16_t h, int8x16_t wv[8]) {
    const int8x16_t k16 = vdupq_n_s8(16);
    uint8x16_t z = h;
    if constexpr (K > 0) {
        z = vshrq_n_u8(h, K);
    }
    z = vandq_u8(z, vdupq_n_u8(0x11));
    wv[K] = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(v, z, 4)), k16);
    wv[K + 4] = vsubq_s8(vreinterpretq_s8_u8(vsriq_n_u8(z, v, 4)), k16);
}

/**
 * A packed quad (nb blocks at pq, laid out as L) against T tokens
 * (token t's scales at d + t * nb, its quants at q + t * cols): lane r
 * of sum[t] is row r's dot with token t. Each (row, token) takes the
 * same steps whatever T is, and whether the quad was packed at load or
 * here.
 */
template <int T, B32 L = B32::kInt8>
void quad_tokens(const std::byte* pq, std::size_t nb, std::size_t cols,
                 const float* d, const std::int8_t* q, float32x4_t sum[T]) {
    for (int t = 0; t < T; ++t) {
        sum[t] = vdupq_n_f32(0.0f);
    }
    for (std::size_t b = 0; b < nb; ++b) {
        if constexpr (L == B32::kQ5_0) {
            const std::byte* o = pq + b * kPackedQ5_0Block;
            const auto* u8 = reinterpret_cast<const std::uint8_t*>(o);
            const uint8x16_t h = vld1q_u8(u8 + 72);
            int8x16_t wv[8];
            q5_chunk<0>(vld1q_u8(u8 + 8), h, wv);
            q5_chunk<1>(vld1q_u8(u8 + 24), h, wv);
            q5_chunk<2>(vld1q_u8(u8 + 40), h, wv);
            q5_chunk<3>(vld1q_u8(u8 + 56), h, wv);
            const float32x4_t ws = packed_scales(o);
            for (int t = 0; t < T; ++t) {
                const std::int8_t* x = q + t * cols + b * 32;
                sum[t] = quad_step(sum[t], wv, ws, vld1q_s8(x),
                                   vld1q_s8(x + 16), d[t * nb + b]);
            }
        } else if constexpr (L == B32::kIQ4NL) {
            // Chunk k's low nibbles are quants 4k .. 4k + 3 (lane k of
            // x0), its high ones 16 more (lane k of x1): quad_step's wv
            // once each maps through the table.
            const std::byte* o = pq + b * kPackedQ4_0Block;
            const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
            const uint8x16_t m4 = vdupq_n_u8(0x0f);
            int8x16_t wv[8];
            for (int k = 0; k < 4; ++k) {
                const uint8x16_t v = vld1q_u8(
                    reinterpret_cast<const std::uint8_t*>(o + 8 + k * 16));
                wv[k] = vqtbl1q_s8(tbl, vandq_u8(v, m4));
                wv[k + 4] = vqtbl1q_s8(tbl, vshrq_n_u8(v, 4));
            }
            const float32x4_t ws = packed_scales(o);
            for (int t = 0; t < T; ++t) {
                const std::int8_t* x = q + t * cols + b * 32;
                sum[t] = quad_step(sum[t], wv, ws, vld1q_s8(x),
                                   vld1q_s8(x + 16), d[t * nb + b]);
            }
        } else if constexpr (L == B32::kQ4_0) {
            const std::byte* o = pq + b * kPackedQ4_0Block;
            const int8x16_t high = vdupq_n_s8(static_cast<std::int8_t>(0xF0));
            int8x16_t lo[4], hi[4];
            for (int k = 0; k < 4; ++k) {
                const int8x16_t v = vld1q_s8(
                    reinterpret_cast<const std::int8_t*>(o + 8 + k * 16));
                lo[k] = vshlq_n_s8(v, 4);
                hi[k] = vandq_s8(v, high);
            }
            const float32x4_t ws = packed_scales(o);
            for (int t = 0; t < T; ++t) {
                const std::int8_t* x = q + t * cols + b * 32;
                sum[t] = quad4_step(sum[t], lo, hi, ws, vld1q_s8(x),
                                    vld1q_s8(x + 16), d[t * nb + b]);
            }
        } else {
            const std::byte* o = pq + b * kPackedQ8_0Block;
            int8x16_t wv[8];
            for (int k = 0; k < 8; ++k) {
                wv[k] = vld1q_s8(
                    reinterpret_cast<const std::int8_t*>(o + 8 + k * 16));
            }
            // f16 to f32 is exact: the same scales as scales4.
            const float32x4_t ws = packed_scales(o);
            for (int t = 0; t < T; ++t) {
                const std::int8_t* x = q + t * cols + b * 32;
                sum[t] = quad_step(sum[t], wv, ws, vld1q_s8(x),
                                   vld1q_s8(x + 16), d[t * nb + b]);
            }
        }
    }
}

/**
 * Block b of a packed quad (laid out as L) as quad_step's eight weight
 * vectors (wv[k] against activation bytes 4k .. 4k + 3), its four row
 * scales in ws. For Q4_0 each weight is 16 times its quant (quad4_step's
 * shift), so its dots are 16 times exact.
 */
template <B32 L>
inline void block_weights(const std::byte* pq, std::size_t b,
                          int8x16_t wv[8], float32x4_t& ws) {
    if constexpr (L == B32::kQ5_0) {
        const std::byte* o = pq + b * kPackedQ5_0Block;
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(o);
        const uint8x16_t h = vld1q_u8(u8 + 72);
        q5_chunk<0>(vld1q_u8(u8 + 8), h, wv);
        q5_chunk<1>(vld1q_u8(u8 + 24), h, wv);
        q5_chunk<2>(vld1q_u8(u8 + 40), h, wv);
        q5_chunk<3>(vld1q_u8(u8 + 56), h, wv);
        ws = packed_scales(o);
    } else if constexpr (L == B32::kIQ4NL) {
        const std::byte* o = pq + b * kPackedQ4_0Block;
        const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
        const uint8x16_t m4 = vdupq_n_u8(0x0f);
        for (int k = 0; k < 4; ++k) {
            const uint8x16_t v = vld1q_u8(
                reinterpret_cast<const std::uint8_t*>(o + 8 + k * 16));
            wv[k] = vqtbl1q_s8(tbl, vandq_u8(v, m4));
            wv[k + 4] = vqtbl1q_s8(tbl, vshrq_n_u8(v, 4));
        }
        ws = packed_scales(o);
    } else if constexpr (L == B32::kQ4_0) {
        const std::byte* o = pq + b * kPackedQ4_0Block;
        const int8x16_t high = vdupq_n_s8(static_cast<std::int8_t>(0xF0));
        for (int k = 0; k < 4; ++k) {
            const int8x16_t v = vld1q_s8(
                reinterpret_cast<const std::int8_t*>(o + 8 + k * 16));
            wv[k] = vshlq_n_s8(v, 4);
            wv[k + 4] = vandq_s8(v, high);
        }
        ws = packed_scales(o);
    } else {
        const std::byte* o = pq + b * kPackedQ8_0Block;
        for (int k = 0; k < 8; ++k) {
            wv[k] = vld1q_s8(
                reinterpret_cast<const std::int8_t*>(o + 8 + k * 16));
        }
        ws = packed_scales(o);
    }
}

/**
 * A packed quad (nb blocks at pq, laid out as L) against G groups of 4
 * tokens whose activations are interleaved (interleave_tokens): group g's
 * block b at xi + (g * nb + b) * 128 (byte 16k + 4j + i is token j's
 * quant 4k + i) with the 4 tokens' scales at xs + (g * nb + b) * 4. Lane
 * r of sum[4g + j] is row r's dot with token j of group g. Each block's
 * weights are decoded once for all 4G tokens, and one 16-byte load feeds
 * the 4 tokens' sdot lanes (llama.cpp's gemm shape). Per (row, token)
 * the exact integer dot, then quad_step's float steps, so the same bits
 * as quad_tokens.
 */
template <int G, B32 L>
void quad_groups(const std::byte* pq, std::size_t nb, const std::int8_t* xi,
                 const float* xs, float32x4_t sum[4 * G]) {
    // Local accumulators, written out once at the end, and loops fully
    // unrolled, so they stay in registers (16 at G = 4, as llama.cpp's
    // hand-scheduled gemm keeps its 16).
    float32x4_t acc[4 * G];
#pragma GCC unroll 16
    for (int t = 0; t < 4 * G; ++t) {
        acc[t] = vdupq_n_f32(0.0f);
    }
    const std::size_t gstride = nb * 128;  // a group's activation bytes
    for (std::size_t b = 0; b < nb; ++b, xi += 128, xs += 4) {
        int8x16_t wv[8];
        float32x4_t ws;
        block_weights<L>(pq, b, wv, ws);
#pragma GCC unroll 4
        for (int g = 0; g < G; ++g) {
            const std::int8_t* a = xi + g * gstride;
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0),
                      s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const int8x16_t av = vld1q_s8(a + 16 * k);
                s0 = vdotq_laneq_s32(s0, wv[k], av, 0);
                s1 = vdotq_laneq_s32(s1, wv[k], av, 1);
                s2 = vdotq_laneq_s32(s2, wv[k], av, 2);
                s3 = vdotq_laneq_s32(s3, wv[k], av, 3);
            }
            // quad_step's steps per token: ws * d_x, then a multiply and
            // an add.
            const float32x4_t dv = vld1q_f32(xs + g * nb * 4);
            const auto cvt = [](int32x4_t v) {
                return L == B32::kQ4_0 ? vcvtq_n_f32_s32(v, 4)
                                       : vcvtq_f32_s32(v);
            };
            float32x4_t* o = acc + 4 * g;
            o[0] = vaddq_f32(o[0],
                             vmulq_f32(cvt(s0), vmulq_laneq_f32(ws, dv, 0)));
            o[1] = vaddq_f32(o[1],
                             vmulq_f32(cvt(s1), vmulq_laneq_f32(ws, dv, 1)));
            o[2] = vaddq_f32(o[2],
                             vmulq_f32(cvt(s2), vmulq_laneq_f32(ws, dv, 2)));
            o[3] = vaddq_f32(o[3],
                             vmulq_f32(cvt(s3), vmulq_laneq_f32(ws, dv, 3)));
        }
    }
#pragma GCC unroll 16
    for (int t = 0; t < 4 * G; ++t) {
        sum[t] = acc[t];
    }
}

#if defined(LOCUS_HAS_NEON_I8MM_VARIANT)
/**
 * quad_groups through smmla (i#1317): G groups of 4 tokens laid out by
 * interleave_tokens_mm (group g's block b at xi + (g * nb + b) * 128:
 * token pair p, 8-column chunk c at 16 (4 p + c), the pair's tokens'
 * columns 8 c .. 8 c + 7 one after the other). The quad's weights are
 * zipped into row pairs (rows 0, 1 and 2, 3; 8 columns each) once per
 * block. One smmla gives a row pair's dots with a token pair over 8
 * columns, so a block takes 16 smmla per 4 tokens where quad_groups
 * takes 32 sdot. The int dots are exact and the float steps per (row,
 * token) are quad_groups', so the bits are the same.
 */
template <int G, B32 L>
[[gnu::target("arch=armv8.2-a+dotprod+i8mm")]] void quad_groups_mm(
    const std::byte* pq, std::size_t nb, const std::int8_t* xi,
    const float* xs, float32x4_t sum[4 * G]) {
    float32x4_t acc[4 * G];
#pragma GCC unroll 16
    for (int t = 0; t < 4 * G; ++t) {
        acc[t] = vdupq_n_f32(0.0f);
    }
    const std::size_t gstride = nb * 128;
    for (std::size_t b = 0; b < nb; ++b, xi += 128, xs += 4) {
        int8x16_t wv[8];
        float32x4_t ws;
        block_weights<L>(pq, b, wv, ws);
        // wv[k] lane j: row j's columns 4k .. 4k + 3. Chunk c (columns
        // 8c .. 8c + 7): rows 0, 1 and rows 2, 3, 8 bytes each.
        int8x16_t w01[4], w23[4];
#pragma GCC unroll 4
        for (int c = 0; c < 4; ++c) {
            const int32x4_t lo = vreinterpretq_s32_s8(wv[2 * c]);
            const int32x4_t hi = vreinterpretq_s32_s8(wv[2 * c + 1]);
            w01[c] = vreinterpretq_s8_s32(vzip1q_s32(lo, hi));
            w23[c] = vreinterpretq_s8_s32(vzip2q_s32(lo, hi));
        }
#pragma GCC unroll 4
        for (int g = 0; g < G; ++g) {
            const std::int8_t* a = xi + g * gstride;
            // Pair p's lanes: (row a, token A), (a, B), (b, A), (b, B).
            int32x4_t p01[2], p23[2];
#pragma GCC unroll 2
            for (int p = 0; p < 2; ++p) {
                int32x4_t s01 = vdupq_n_s32(0), s23 = vdupq_n_s32(0);
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c) {
                    const int8x16_t x = vld1q_s8(a + 16 * (4 * p + c));
                    s01 = vmmlaq_s32(s01, w01[c], x);
                    s23 = vmmlaq_s32(s23, w23[c], x);
                }
                p01[p] = s01;
                p23[p] = s23;
            }
            // Token j's four rows: uzp1 takes token A of a pair, uzp2 B.
            const int32x4_t s0 = vuzp1q_s32(p01[0], p23[0]);
            const int32x4_t s1 = vuzp2q_s32(p01[0], p23[0]);
            const int32x4_t s2 = vuzp1q_s32(p01[1], p23[1]);
            const int32x4_t s3 = vuzp2q_s32(p01[1], p23[1]);
            const float32x4_t dv = vld1q_f32(xs + g * nb * 4);
            const auto cvt = [](int32x4_t v) {
                return L == B32::kQ4_0 ? vcvtq_n_f32_s32(v, 4)
                                       : vcvtq_f32_s32(v);
            };
            float32x4_t* o = acc + 4 * g;
            o[0] = vaddq_f32(o[0],
                             vmulq_f32(cvt(s0), vmulq_laneq_f32(ws, dv, 0)));
            o[1] = vaddq_f32(o[1],
                             vmulq_f32(cvt(s1), vmulq_laneq_f32(ws, dv, 1)));
            o[2] = vaddq_f32(o[2],
                             vmulq_f32(cvt(s2), vmulq_laneq_f32(ws, dv, 2)));
            o[3] = vaddq_f32(o[3],
                             vmulq_f32(cvt(s3), vmulq_laneq_f32(ws, dv, 3)));
        }
    }
#pragma GCC unroll 16
    for (int t = 0; t < 4 * G; ++t) {
        sum[t] = acc[t];
    }
}

/**
 * As interleave_tokens, in quad_groups_mm's layout: per group and block,
 * token pair p (tokens 2p, 2p + 1 of the group) and chunk c at 16 (4 p +
 * c), token 2p's columns 8c .. 8c + 7 then token 2p + 1's.
 */
void interleave_tokens_mm(const float* d, const std::int8_t* q,
                          std::size_t nb, std::size_t cols, std::uint32_t t,
                          std::uint32_t groups, std::int8_t* xi, float* xs) {
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::int8_t* o = xi + (g * nb + b) * 128;
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::size_t u = t + 4 * g + j;
                const std::int8_t* src = q + u * cols + b * 32;
                const std::uint32_t p = j / 2, h = j % 2;
                for (std::size_t c = 0; c < 4; ++c) {
                    std::memcpy(o + 16 * (4 * p + c) + 8 * h, src + 8 * c, 8);
                }
                xs[(g * nb + b) * 4 + j] = d[u * nb + b];
            }
        }
    }
}

/** @returns Whether this CPU runs quad_groups_mm (i8mm); LOCUS_I8MM=0
 *  keeps the sdot kernel (same bits), for measuring both. */
bool use_mm() {
    static const bool on = [] {
        const char* e = std::getenv("LOCUS_I8MM");
        return sys::detect().i8mm && !(e != nullptr && e[0] == '0');
    }();
    return on;
}
#else
bool use_mm() { return false; }
#endif

/**
 * Tokens [t, t + 4 * groups) of a tile's quantized activations (token
 * u's scales at d + u * nb, quants at q + u * cols) interleaved as
 * quad_groups reads them, into xi and xs.
 */
void interleave_tokens(const float* d, const std::int8_t* q, std::size_t nb,
                       std::size_t cols, std::uint32_t t,
                       std::uint32_t groups, std::int8_t* xi, float* xs) {
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::int8_t* o = xi + (g * nb + b) * 128;
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::size_t u = t + 4 * g + j;
                const std::int8_t* src = q + u * cols + b * 32;
                for (std::size_t k = 0; k < 8; ++k) {
                    std::memcpy(o + 16 * k + 4 * j, src + 4 * k, 4);
                }
                xs[(g * nb + b) * 4 + j] = d[u * nb + b];
            }
        }
    }
}

/**
 * Tokens per tile: as many quantized activation rows (cols bytes each)
 * as fit about 64 KiB, at least 16 (quad_groups' widest pass) and at
 * most 64. Tiles of 8 to 512 tokens measured within noise on the Pi 5
 * (i#1320), so the floor costs nothing.
 */
std::uint32_t token_tile(std::size_t cols) {
    return static_cast<std::uint32_t>(
        std::clamp<std::size_t>((std::size_t{64} << 10) / cols, 16, 64));
}

/**
 * Lane k of v4 (row r0 + k's dot with token t) to out[(r0 + k) * rs + t
 * * ts], rows past the last dropped: one 16-byte store when the rows
 * are adjacent (rs 1, token-major output) and all four exist.
 */
inline void store_quad(float* out, std::uint32_t rows, std::uint32_t r0,
                       std::uint32_t t, std::size_t rs, std::size_t ts,
                       float32x4_t v4) {
    if (rs == 1 && r0 + 4 <= rows) {
        vst1q_f32(out + std::size_t{t} * ts + r0, v4);
        return;
    }
    float v[4];
    vst1q_f32(v, v4);
    for (std::uint32_t k = 0; k < 4 && r0 + k < rows; ++k) {
        out[std::size_t{r0 + k} * rs + std::size_t{t} * ts] = v[k];
    }
}

/**
 * out[r * ostride + t * tstride] for every row of w and n tokens (scales
 * d at t * nb, quants q at t * cols). With a load-time copy (pk, i#1243)
 * each quad is read as packed; else, per token tile, each quad of rows
 * is packed once here (one token: dotted as stored, quad_direct). Each
 * quad is dotted against the tile's whole 4-token groups by quad_groups
 * (16, 8, then 4 tokens a weight decode), then the last tokens one by
 * one; every path takes the same steps per (row, token). Only Q8_0
 * packs here: the other types (Q4_0, IQ4_NL, Q5_0) come with their
 * copy, pk never null.
 */
template <B32 L = B32::kInt8>
void block32_rows(const Mat& w, const std::byte* pk, const float* d,
                  const std::int8_t* q, std::uint32_t n, float* out,
                  std::size_t ostride, std::size_t tstride = 1) {
    const std::size_t nb = w.cols / 32;
    constexpr std::size_t kBlock = L == B32::kInt8   ? kPackedQ8_0Block
                                   : L == B32::kQ5_0 ? kPackedQ5_0Block
                                                     : kPackedQ4_0Block;
    thread_local std::vector<std::byte> qp;
    if (pk == nullptr) {
        qp.resize(nb * kPackedQ8_0Block);
    }
    const auto quad = [&](std::uint32_t r0) -> const std::byte* {
        if (pk != nullptr) {
            return pk + std::size_t{r0 / 4} * nb * kBlock;
        }
        pack_quad(w, r0, nb, qp.data());
        return qp.data();
    };
    const auto store = [&](std::uint32_t r0, std::uint32_t t,
                           float32x4_t v4) {
        store_quad(out, w.rows, r0, t, ostride, tstride, v4);
    };
    // One token reads the copy too when there is one: reading the rows
    // as stored while prefill reads the copy keeps both hot, and on the
    // Pi 5 (4 GB) decode then ran 22% slower against 2% (i#1243).
    if (n == 1 && pk == nullptr) {
        for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 4) {
            store(r0, 0, quad_direct(w, r0, nb, d, q));
        }
        return;
    }
    // The tile keeps its tokens' activations in cache across the rows,
    // with or without a load-time copy; its whole 4-token groups are
    // interleaved once for quad_groups, which takes 16 tokens a weight
    // decode (then 8, then 4).
    const std::uint32_t tile = token_tile(w.cols);
    thread_local std::vector<std::int8_t> xi;
    thread_local std::vector<float> xs;
    const bool mm = use_mm();
    for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
        const std::uint32_t t1 = std::min(n, t0 + tile);
        const std::uint32_t groups = (t1 - t0) / 4;
        xi.resize(std::size_t{groups} * nb * 128);
        xs.resize(std::size_t{groups} * nb * 4);
#if defined(LOCUS_HAS_NEON_I8MM_VARIANT)
        if (mm) {
            interleave_tokens_mm(d, q, nb, w.cols, t0, groups, xi.data(),
                                 xs.data());
        } else
#endif
        {
            interleave_tokens(d, q, nb, w.cols, t0, groups, xi.data(),
                              xs.data());
        }
        for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 4) {
            const std::byte* pq = quad(r0);
            std::uint32_t g = 0;
            const auto run = [&](auto gc) {
                constexpr int kGc = decltype(gc)::value;
                for (; g + kGc <= groups; g += kGc) {
                    float32x4_t sum[4 * kGc];
                    const std::int8_t* gx =
                        xi.data() + std::size_t{g} * nb * 128;
                    const float* gs = xs.data() + std::size_t{g} * nb * 4;
#if defined(LOCUS_HAS_NEON_I8MM_VARIANT)
                    if (mm) {
                        quad_groups_mm<kGc, L>(pq, nb, gx, gs, sum);
                    } else
#endif
                    {
                        quad_groups<kGc, L>(pq, nb, gx, gs, sum);
                    }
                    for (int k = 0; k < 4 * kGc; ++k) {
                        store(r0, t0 + 4 * g + k, sum[k]);
                    }
                }
            };
            run(std::integral_constant<int, 4>{});
            run(std::integral_constant<int, 2>{});
            run(std::integral_constant<int, 1>{});
            std::uint32_t t = t0 + 4 * groups;
            for (; t < t1; ++t) {
                float32x4_t sum[1];
                quad_tokens<1, L>(pq, nb, w.cols, d + std::size_t{t} * nb,
                                  q + std::size_t{t} * w.cols, sum);
                store(r0, t, sum[0]);
            }
        }
    }
}

// Other types go to the sdot kernels, as in matvec_neon_i8mm.cpp.
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
namespace base = ::locus::backend::neon_dotprod;
#else
namespace base = ::locus::backend;
#endif

bool takes(const Mat& w) {
    return w.type == gguf::TensorType::kQ8_0 && w.cols % 32 == 0 &&
           w.cols > 0;
}

/** w's load-time copy when w is a Q4_0, IQ4_NL or Q5_0 matrix that has
 *  one (these types read only their copy here), else null. */
const std::byte* nibble_copy(const Mat& w) {
    return w.type == gguf::TensorType::kQ4_0 ||
                   w.type == gguf::TensorType::kIQ4_NL ||
                   w.type == gguf::TensorType::kQ5_0
               ? find_packed(w)
               : nullptr;
}

/** block32_rows for nibble_copy(w) = pk, in the layout of w's type. */
void nibble_rows(const Mat& w, const std::byte* pk, const float* d,
                 const std::int8_t* q, std::uint32_t n, float* out,
                 std::size_t ostride, std::size_t tstride = 1) {
    if (w.type == gguf::TensorType::kQ4_0) {
        block32_rows<B32::kQ4_0>(w, pk, d, q, n, out, ostride, tstride);
    } else if (w.type == gguf::TensorType::kIQ4_NL) {
        block32_rows<B32::kIQ4NL>(w, pk, d, q, n, out, ostride, tstride);
    } else {
        block32_rows<B32::kQ5_0>(w, pk, d, q, n, out, ostride, tstride);
    }
}

/** All n tokens of x_batch quantized (scales at t * nb, quants at t *
 *  cols), then w's rows through block32_rows (Nib: nibble_rows). */
template <bool Nib>
void block32_batch(const Mat& w, const std::byte* pk,
                   std::span<const float> x_batch, std::span<float> out,
                   std::uint32_t n) {
    const std::size_t nb = w.cols / 32;
    thread_local std::vector<float> d;
    thread_local std::vector<std::int8_t> q;
    d.resize(nb * n);
    q.resize(std::size_t{w.cols} * n);
    for (std::uint32_t t = 0; t < n; ++t) {
        quantize_activation_q8_0_neon(
            x_batch.subspan(std::size_t{t} * w.cols, w.cols),
            d.data() + t * nb, q.data() + std::size_t{t} * w.cols);
    }
    if constexpr (Nib) {
        nibble_rows(w, pk, d.data(), q.data(), n, out.data(), n);
    } else {
        block32_rows(w, pk, d.data(), q.data(), n, out.data(), n);
    }
}

/** w's load-time Q4_K or Q6_K copy, or null. */
const std::byte* k_copy(const Mat& w) {
    return w.type == gguf::TensorType::kQ4_K ||
                   w.type == gguf::TensorType::kQ6_K
               ? find_packed(w)
               : nullptr;
}

/** Lane j: row j's integer dot of 16 quants (w[k]: 4 per row) with the
 *  16 activations x (lane k of x meets w[k]). */
inline int32x4_t dot4x16(const int8x16_t w[4], int8x16_t x) {
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_laneq_s32(s, w[0], x, 0);
    s = vdotq_laneq_s32(s, w[1], x, 1);
    s = vdotq_laneq_s32(s, w[2], x, 2);
    s = vdotq_laneq_s32(s, w[3], x, 3);
    return s;
}

/**
 * A packed Q6_K quad (nb blocks of 848 bytes at pq, repack.hpp) against
 * T Q8_K tokens (token t's scales at d + t * nb, quants at q + t *
 * cols): lane j of sum[t] is row j's dot with token t. The codes of a
 * 64-column slice are decoded once for all T tokens. Per (row, token,
 * block) the 16 scaled group dots sum exactly in int32, then sum + (d *
 * dy) * A, no fma: rows_q6_k_q8k_xt's steps per lane, so its bits.
 */
template <int T>
void quad_q6k_tokens(const std::byte* pq, std::size_t nb, std::size_t cols,
                     const float* d, const std::int8_t* q,
                     float32x4_t sum[T]) {
    const uint8x16_t m3f = vdupq_n_u8(0x3f);
    const int8x16_t k32 = vdupq_n_s8(32);
    for (int t = 0; t < T; ++t) {
        sum[t] = vdupq_n_f32(0.0f);
    }
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* o = pq + b * kPackedQ6KBlock;
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(o);
        const auto* sc = reinterpret_cast<const std::int8_t*>(o + 16);
        float bdv[4];
        std::memcpy(bdv, o, sizeof(bdv));
        const float32x4_t bd = vld1q_f32(bdv);
        int32x4_t acc[T];
        for (int t = 0; t < T; ++t) {
            acc[t] = vdupq_n_s32(0);
        }
        // Half n (128 columns), part s: ql chunks 16 n + 8 s + c hold
        // columns 128 n + 32 s + 4 c + i (low nibbles) and 64 more (high
        // ones); their 2-bit tops are qh chunk 8 n + c's bits 2 s + 0..1
        // and 2 s + 4..5.
        for (int n = 0; n < 2; ++n) {
            for (int s = 0; s < 2; ++s) {
                int8x16_t lo[8], hi[8];
                for (int c = 0; c < 8; ++c) {
                    uint8x16_t h = vld1q_u8(u8 + 592 + 16 * (8 * n + c));
                    if (s == 1) {
                        h = vshrq_n_u8(h, 2);
                    }
                    const uint8x16_t l =
                        vld1q_u8(u8 + 80 + 16 * (16 * n + 8 * s + c));
                    // Low code: l's low nibble under h's bits 0..1 (sli
                    // keeps l's low 4 bits); high code: l's high nibble
                    // under h's bits 4..5 (sri keeps h's top 4 bits).
                    lo[c] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(
                                         vsliq_n_u8(l, h, 4), m3f)),
                                     k32);
                    hi[c] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(
                                         vsriq_n_u8(h, l, 4), m3f)),
                                     k32);
                }
                // Groups g, g + 1 (low nibbles), g + 4, g + 5 (high).
                const int g = 8 * n + 2 * s;
                const int16x8_t sa = vmovl_s8(vld1_s8(sc + 4 * g));
                const int16x8_t sb = vmovl_s8(vld1_s8(sc + 4 * (g + 4)));
                const int32x4_t s0 = vmovl_s16(vget_low_s16(sa));
                const int32x4_t s1 = vmovl_high_s16(sa);
                const int32x4_t s2 = vmovl_s16(vget_low_s16(sb));
                const int32x4_t s3 = vmovl_high_s16(sb);
                for (int t = 0; t < T; ++t) {
                    const std::int8_t* x =
                        q + t * cols + b * 256 + 128 * n + 32 * s;
                    acc[t] = vmlaq_s32(acc[t], dot4x16(lo, vld1q_s8(x)), s0);
                    acc[t] = vmlaq_s32(acc[t],
                                       dot4x16(lo + 4, vld1q_s8(x + 16)), s1);
                    acc[t] = vmlaq_s32(acc[t],
                                       dot4x16(hi, vld1q_s8(x + 64)), s2);
                    acc[t] = vmlaq_s32(acc[t],
                                       dot4x16(hi + 4, vld1q_s8(x + 80)), s3);
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const float dy = d[t * nb + b];
            sum[t] = vaddq_f32(
                sum[t], vmulq_f32(vmulq_n_f32(bd, dy), vcvtq_f32_s32(acc[t])));
        }
    }
}

/** One sub-block pair's 8 lane dots: lane j is row j's integer dot of
 *  the 32 quants (lo / hi) with the 32 activations (x0, x1). */
inline int32x4_t q4k_dot(const int8x16_t w[8], int8x16_t x0, int8x16_t x1) {
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_laneq_s32(s, w[0], x0, 0);
    s = vdotq_laneq_s32(s, w[1], x0, 1);
    s = vdotq_laneq_s32(s, w[2], x0, 2);
    s = vdotq_laneq_s32(s, w[3], x0, 3);
    s = vdotq_laneq_s32(s, w[4], x1, 0);
    s = vdotq_laneq_s32(s, w[5], x1, 1);
    s = vdotq_laneq_s32(s, w[6], x1, 2);
    s = vdotq_laneq_s32(s, w[7], x1, 3);
    return s;
}

/**
 * A packed Q4_K quad (nb blocks of 608 bytes at pq, repack.hpp) against
 * T Q8_K tokens (token t's scales at d + t * nb, quants at q + t * cols,
 * 16-sums at ys + t * nb * 16): lane j of sum[t] is row j's dot with
 * token t. Per (row, token, block) the integer sums A (the scaled
 * sub-block dots) and M (the sub-block sums times the mins) are exact,
 * then sum + ((d * dy) * A - (dmin * dy) * M), a multiply, a multiply,
 * a subtract and an add, no fma: rows_q4_k_q8k_xt's steps per lane, so
 * its bits (i#1243).
 */
template <int T>
void quad_q4k_tokens(const std::byte* pq, std::size_t nb, std::size_t cols,
                     const float* d, const std::int8_t* q,
                     const std::int16_t* ys, float32x4_t sum[T]) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    for (int t = 0; t < T; ++t) {
        sum[t] = vdupq_n_f32(0.0f);
    }
    for (std::size_t b = 0; b < nb; ++b) {
        const std::byte* o = pq + b * kPackedQ4KBlock;
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(o);
        float bdv[4], bmv[4];
        std::memcpy(bdv, o, sizeof(bdv));
        std::memcpy(bmv, o + 16, sizeof(bmv));
        const float32x4_t bd = vld1q_f32(bdv), bdmin = vld1q_f32(bmv);
        int32x4_t sc[8], mn[8];
        for (int s = 0; s < 8; s += 2) {
            const uint16x8_t a = vmovl_u8(vld1_u8(u8 + 32 + 4 * s));
            const uint16x8_t m = vmovl_u8(vld1_u8(u8 + 64 + 4 * s));
            sc[s] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a)));
            sc[s + 1] = vreinterpretq_s32_u32(vmovl_high_u16(a));
            mn[s] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m)));
            mn[s + 1] = vreinterpretq_s32_u32(vmovl_high_u16(m));
        }
        int32x4_t acc[T];
        for (int t = 0; t < T; ++t) {
            acc[t] = vdupq_n_s32(0);
        }
        for (int p = 0; p < 4; ++p) {
            int8x16_t lo[8], hi[8];
            for (int v = 0; v < 8; ++v) {
                const uint8x16_t wv = vld1q_u8(u8 + 96 + 16 * (8 * p + v));
                lo[v] = vreinterpretq_s8_u8(vandq_u8(wv, m4b));
                hi[v] = vreinterpretq_s8_u8(vshrq_n_u8(wv, 4));
            }
            for (int t = 0; t < T; ++t) {
                const std::int8_t* x = q + t * cols + b * 256 + 64 * p;
                const int32x4_t dl =
                    q4k_dot(lo, vld1q_s8(x), vld1q_s8(x + 16));
                const int32x4_t dh =
                    q4k_dot(hi, vld1q_s8(x + 32), vld1q_s8(x + 48));
                acc[t] = vmlaq_s32(acc[t], dl, sc[2 * p]);
                acc[t] = vmlaq_s32(acc[t], dh, sc[2 * p + 1]);
            }
        }
        for (int t = 0; t < T; ++t) {
            // Sub-block s's activation sum is bs[2s] + bs[2s + 1].
            const std::int16_t* bs = ys + (t * nb + b) * 16;
            const int16x8_t bsum =
                vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs + 8));
            int32x4_t m = vmulq_n_s32(mn[0], vgetq_lane_s16(bsum, 0));
            m = vmlaq_n_s32(m, mn[1], vgetq_lane_s16(bsum, 1));
            m = vmlaq_n_s32(m, mn[2], vgetq_lane_s16(bsum, 2));
            m = vmlaq_n_s32(m, mn[3], vgetq_lane_s16(bsum, 3));
            m = vmlaq_n_s32(m, mn[4], vgetq_lane_s16(bsum, 4));
            m = vmlaq_n_s32(m, mn[5], vgetq_lane_s16(bsum, 5));
            m = vmlaq_n_s32(m, mn[6], vgetq_lane_s16(bsum, 6));
            m = vmlaq_n_s32(m, mn[7], vgetq_lane_s16(bsum, 7));
            const float dy = d[t * nb + b];
            const float32x4_t a =
                vmulq_f32(vmulq_n_f32(bd, dy), vcvtq_f32_s32(acc[t]));
            const float32x4_t mm =
                vmulq_f32(vmulq_n_f32(bdmin, dy), vcvtq_f32_s32(m));
            sum[t] = vaddq_f32(sum[t], vsubq_f32(a, mm));
        }
    }
}

/** quad_q4k_tokens (Q6 false) or quad_q6k_tokens (Q6 true; ys unused). */
template <bool Q6, int T>
void quad_k_tokens(const std::byte* pq, std::size_t nb, std::size_t cols,
                   const float* d, const std::int8_t* q,
                   const std::int16_t* ys, float32x4_t sum[T]) {
    if constexpr (Q6) {
        quad_q6k_tokens<T>(pq, nb, cols, d, q, sum);
    } else {
        quad_q4k_tokens<T>(pq, nb, cols, d, q, ys, sum);
    }
}

/**
 * out[r * ostride + t * tstride] for every row of a Q4_K (Q6 false) or
 * Q6_K (Q6
 * true) w with a load-time copy pk and n Q8_K tokens (scales d at t *
 * nb, quants q at t * cols, 16-sums ys at t * nb * 16, which Q6_K does
 * not read): per token tile, each quad dotted against the tile's tokens
 * 4 at a time, then one by one.
 */
template <bool Q6>
void k_rows_t(const Mat& w, const std::byte* pk, const float* d,
              const std::int8_t* q, const std::int16_t* ys, std::uint32_t n,
              float* out, std::size_t ostride, std::size_t tstride = 1) {
    const std::size_t nb = w.cols / 256;
    constexpr std::size_t kBlock = Q6 ? kPackedQ6KBlock : kPackedQ4KBlock;
    const auto store = [&](std::uint32_t r0, std::uint32_t t,
                           float32x4_t v4) {
        store_quad(out, w.rows, r0, t, ostride, tstride, v4);
    };
    const std::uint32_t tile = token_tile(w.cols);
    for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
        const std::uint32_t t1 = std::min(n, t0 + tile);
        for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 4) {
            const std::byte* pq = pk + std::size_t{r0 / 4} * nb * kBlock;
            std::uint32_t t = t0;
            for (; t + 4 <= t1; t += 4) {
                float32x4_t sum[4];
                quad_k_tokens<Q6, 4>(pq, nb, w.cols, d + std::size_t{t} * nb,
                                     q + std::size_t{t} * w.cols,
                                     ys + std::size_t{t} * nb * 16, sum);
                for (int k = 0; k < 4; ++k) {
                    store(r0, t + k, sum[k]);
                }
            }
            for (; t < t1; ++t) {
                float32x4_t sum[1];
                quad_k_tokens<Q6, 1>(pq, nb, w.cols, d + std::size_t{t} * nb,
                                     q + std::size_t{t} * w.cols,
                                     ys + std::size_t{t} * nb * 16, sum);
                store(r0, t, sum[0]);
            }
        }
    }
}

/** k_rows_t for w's type (Q4_K or Q6_K). */
void k_rows(const Mat& w, const std::byte* pk, const float* d,
            const std::int8_t* q, const std::int16_t* ys, std::uint32_t n,
            float* out, std::size_t ostride, std::size_t tstride = 1) {
    if (w.type == gguf::TensorType::kQ6_K) {
        k_rows_t<true>(w, pk, d, q, ys, n, out, ostride, tstride);
    } else {
        k_rows_t<false>(w, pk, d, q, ys, n, out, ostride, tstride);
    }
}

/** All n tokens of x_batch quantized to Q8_K, then k_rows. */
void k_batch(const Mat& w, const std::byte* pk,
             std::span<const float> x_batch, std::span<float> out,
             std::uint32_t n) {
    const std::size_t nb = w.cols / 256;
    thread_local std::vector<float> d;
    thread_local std::vector<std::int8_t> q;
    thread_local std::vector<std::int16_t> ys;
    d.resize(nb * n);
    q.resize(std::size_t{w.cols} * n);
    ys.resize(nb * 16 * n);
    for (std::uint32_t t = 0; t < n; ++t) {
        quantize_activation_q8k_neon(
            x_batch.subspan(std::size_t{t} * w.cols, w.cols),
            d.data() + t * nb, q.data() + std::size_t{t} * w.cols,
            ys.data() + t * nb * 16);
    }
    k_rows(w, pk, d.data(), q.data(), ys.data(), n, out.data(), n);
}

}  // namespace

void matvec_neon_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out) {
    // Without a load-time copy one token takes the one-row sdot kernel,
    // the faster there (same bits); with one, the copy (see
    // block32_rows), for every type with one (Q4_K decode on the Pi 5:
    // the copy and the rows as stored level, 5 rounds).
    if (const std::byte* pk = nibble_copy(w)) {
        block32_batch<true>(w, pk, x, out, 1);
        return;
    }
    if (const std::byte* pk = k_copy(w)) {
        k_batch(w, pk, x, out, 1);
        return;
    }
    const std::byte* pk = takes(w) ? find_packed(w) : nullptr;
    if (pk == nullptr) {
        base::matvec_neon_q8k(w, x, out);
        return;
    }
    block32_batch<false>(w, pk, x, out, 1);
}

void matvec_batch_neon_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n) {
    if (const std::byte* pk = nibble_copy(w)) {
        block32_batch<true>(w, pk, x_batch, out_batch, n);
        return;
    }
    if (const std::byte* pk = k_copy(w)) {
        k_batch(w, pk, x_batch, out_batch, n);
        return;
    }
    if (!takes(w)) {
        base::matvec_batch_neon_q8k(w, x_batch, out_batch, n);
        return;
    }
    block32_batch<false>(w, find_packed(w), x_batch, out_batch, n);
}

bool q8k_batch_size_neon(const Mat& w, std::uint32_t n, QuantBatch& b) {
    if (!takes(w)) {
        return base::q8k_batch_size_neon(w, n, b);
    }
    b.n = n;
    b.d.resize(std::size_t{w.cols} / 32 * n);
    b.qs.resize(std::size_t{w.cols} * n);
    b.bsums.clear();
    b.q6off.clear();
    return true;
}

void q8k_batch_quantize_neon(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b) {
    if (!takes(w)) {
        base::q8k_batch_quantize_neon(w, x_batch, t0, t1, b);
        return;
    }
    const std::size_t nb = w.cols / 32;
    for (std::uint32_t t = t0; t < t1; ++t) {
        quantize_activation_q8_0_neon(
            x_batch.subspan(std::size_t{t} * w.cols, w.cols),
            b.d.data() + t * nb, b.qs.data() + std::size_t{t} * w.cols);
    }
}

void matvec_q8k_batch_pre_neon(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch, std::uint32_t n) {
    // The load-time copy where the model made one (i#1243), as the whole
    // batch call: a row slice starts on a multiple of 4 (slice_row), so
    // find_packed finds its quads. Q4_0's, IQ4_NL's and Q5_0's
    // activations are the dotprod build's block-32 layout (d at t * nb,
    // qs at t * cols), which its size and quantize hooks fill, so only
    // the dots differ.
    if (const std::byte* pk = nibble_copy(w)) {
        nibble_rows(w, pk, b.d.data(), b.qs.data(), n, out_batch.data(), n);
        return;
    }
    // Q4_K's and Q6_K's Q8_K activations are the dotprod build's layout
    // too (d at t * nb, qs at t * cols, 16-sums at t * nb * 16).
    if (const std::byte* pk = k_copy(w)) {
        k_rows(w, pk, b.d.data(), b.qs.data(), b.bsums.data(), n,
               out_batch.data(), n);
        return;
    }
    if (!takes(w)) {
        base::matvec_q8k_batch_pre_neon(w, b, out_batch, n);
        return;
    }
    block32_rows(w, find_packed(w), b.d.data(), b.qs.data(), n,
                 out_batch.data(), n);
}

bool matvec_q8k_batch_pre_tm_neon(const Mat& w, const QuantBatch& b,
                                  float* out, std::size_t ldo,
                                  std::uint32_t n) {
    // matvec_q8k_batch_pre_neon's routes with row stride 1 and token
    // stride ldo; the baseline's types are left to the caller.
    if (const std::byte* pk = nibble_copy(w)) {
        nibble_rows(w, pk, b.d.data(), b.qs.data(), n, out, 1, ldo);
        return true;
    }
    if (const std::byte* pk = k_copy(w)) {
        k_rows(w, pk, b.d.data(), b.qs.data(), b.bsums.data(), n, out, 1,
               ldo);
        return true;
    }
    if (!takes(w)) {
        return false;
    }
    block32_rows(w, find_packed(w), b.d.data(), b.qs.data(), n, out, 1,
                 ldo);
    return true;
}

}  // namespace locus::backend::neon_dotprod_fast

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#endif  // __aarch64__ && LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT
