// Q8_0 weights x Q8_0 activations through sdot by lane on four
// interleaved weight rows, the default Q8_0 batch kernel on a CPU with
// dotprod (i#1076), i8mm CPUs included (smmla measured slower, i#1317).
// Four rows' blocks are transposed so that each 32-bit lane of a vector
// holds 4 bytes of one row: one vdotq_laneq_s32 then dots 4 rows
// against 4 activation bytes, and one convert, one multiply and one add
// per block serve the 4 rows, where the one-row kernels spend them per
// row.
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
// in a batch (matvec_batch_neon_q8k here), except in a Q4_0 prefill
// with the asm gemm on, which sums in llama.cpp's fused order
// (LOCUS_CPU_ASM=0 turns it off).
//
// Like matvec_neon_dotprod.cpp, the file keeps the baseline flags and
// gives only its own functions the dotprod target (a pragma opened
// after the headers).

#include "locus/backend/variants.hpp"

#if defined(__aarch64__) && defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <span>
#include <vector>

#include "iq_grids.h"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/repack.hpp"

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

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define LOCUS_HAS_Q4_0_ASM_GEMM 1
/**
 * llama.cpp's Q4_0 4x4 gemm (i#1334): ggml_gemm_q4_0_4x4_q8_0's inline
 * asm, ported from ggml/src/ggml-cpu/arch/arm/repack.cpp at llama.cpp
 * a956a85 (that file's sha256 eb7f06d503adec539f44c7899a3588fcc94c319f
 * 25eb1a5f67aeee63aa1837c2), MIT License, Copyright (c) 2023-2026 The
 * ggml authors: see third_party/ggml/LICENSE. The asm is unchanged; nb,
 * nr and nc are 64-bit here, as its %x operands read them (llama.cpp
 * passes ints). The sdot are .inst words, so no assembler flag is
 * needed; a dotprod CPU runs it (this file's variant).
 *
 * vx: nc / 4 quads of nb packed Q4_0 blocks (kPackedQ4_0Block, the copy
 * as is). vy: nr / 4 groups of nb block_q8_0x4 (136 bytes: the 4
 * tokens' f16 scales, then 128 bytes, byte 16k + 4j + i token j's quant
 * 4k + i). s[t * bs + r] gets row r's dot with token t: 16 tokens a
 * pass with 16 accumulators in registers, then the rest 4 at a time.
 * nr and nc multiples of 4. Per block the exact integer dot (16 times
 * it, then scvtf #4), times d_w * d_x, fused into the sum (fmla).
 */
void gemm_q4_0_4x4_asm(std::int64_t nb, float* s, std::size_t bs,
                       const void* vx, const void* vy, std::int64_t nr,
                       std::int64_t nc) {
    const void* b_ptr = vx;
    const void* a_ptr = vy;
    float* res_ptr = s;
    std::size_t res_stride = bs * sizeof(float);

    __asm__ __volatile__(
        "mov x10, %x[nr]\n"
        "mov x9, #0x88\n"
        "cmp x10, #0x10\n"
        "mul x9, %x[nb], x9\n"
        "blt 4f\n"
        "1:"  // Row loop
        "add x28, %x[b_ptr], #0x8\n"
        "mov x27, %x[nc]\n"
        "add x26, %x[res_ptr], %x[res_stride], LSL #4\n"
        "2:"  // Column loop
        "add x25, %x[a_ptr], #0x8\n"
        "movi v15.16b, #0x0\n"
        "movi v19.16b, #0x0\n"
        "mov x24, %x[nb]\n"
        "add x23, x25, x9\n"
        "movi v18.16b, #0x0\n"
        "movi v14.16b, #0x0\n"
        "add x22, x23, x9\n"
        "movi v11.16b, #0x0\n"
        "movi v13.16b, #0x0\n"
        "add x21, x22, x9\n"
        "movi v23.16b, #0x0\n"
        "movi v16.16b, #0x0\n"
        "movi v25.16b, #0x0\n"
        "movi v7.16b, #0x0\n"
        "movi v0.16b, #0x0\n"
        "movi v4.16b, #0x0\n"
        "movi v5.16b, #0x0\n"
        "movi v21.16b, #0x0\n"
        "movi v8.16b, #0x0\n"
        "movi v1.16b, #0x0\n"
        "3:"  // Block loop
        "ldr q3, [x28, #0x0]\n"
        "ldr q31, [x25, #0x0]\n"
        "movi v28.16b, #0x4\n"
        "movi v10.4s, #0x0\n"
        "ldr q22, [x28, #0x10]\n"
        "ldr q6, [x25, #0x10]\n"
        "movi v29.4s, #0x0\n"
        "movi v9.4s, #0x0\n"
        "ldr q27, [x28, #0x20]\n"
        "ldr q30, [x28, #0x30]\n"
        "movi v20.4s, #0x0\n"
        "movi v24.16b, #0xf0\n"
        "ldr d2, [x25, #-0x8]\n"
        "ldr d26, [x23, #-0x8]\n"
        "sshl v12.16b, v3.16b, v28.16b\n"
        "sub x20, x28, #0x8\n"
        "ldr d17, [x20, #0x0]\n"
        "and v3.16b, v3.16b, v24.16b\n"
        "subs x24, x24, #0x1\n"
        "add x28, x28, #0x48\n"
        ".inst 0x4f9fe18a  // sdot v10.4s, v12.16b, v31.4b[0]\n"
        ".inst 0x4fbfe19d  // sdot v29.4s, v12.16b, v31.4b[1]\n"
        ".inst 0x4f9fe989  // sdot v9.4s, v12.16b, v31.4b[2]\n"
        ".inst 0x4fbfe994  // sdot v20.4s, v12.16b, v31.4b[3]\n"
        "sshl v31.16b, v22.16b, v28.16b\n"
        "and v22.16b, v22.16b, v24.16b\n"
        "fcvtl v17.4s, v17.4h\n"
        "fcvtl v2.4s, v2.4h\n"
        "fcvtl v26.4s, v26.4h\n"
        ".inst 0x4f86e3ea  // sdot v10.4s, v31.16b, v6.4b[0]\n"
        ".inst 0x4fa6e3fd  // sdot v29.4s, v31.16b, v6.4b[1]\n"
        ".inst 0x4f86ebe9  // sdot v9.4s, v31.16b, v6.4b[2]\n"
        ".inst 0x4fa6ebf4  // sdot v20.4s, v31.16b, v6.4b[3]\n"
        "sshl v6.16b, v27.16b, v28.16b\n"
        "sshl v28.16b, v30.16b, v28.16b\n"
        "and v27.16b, v27.16b, v24.16b\n"
        "and v30.16b, v30.16b, v24.16b\n"
        "ldr q24, [x25, #0x20]\n"
        ".inst 0x4f98e0ca  // sdot v10.4s, v6.16b, v24.4b[0]\n"
        ".inst 0x4fb8e0dd  // sdot v29.4s, v6.16b, v24.4b[1]\n"
        ".inst 0x4f98e8c9  // sdot v9.4s, v6.16b, v24.4b[2]\n"
        ".inst 0x4fb8e8d4  // sdot v20.4s, v6.16b, v24.4b[3]\n"
        "ldr q24, [x25, #0x30]\n"
        ".inst 0x4f98e38a  // sdot v10.4s, v28.16b, v24.4b[0]\n"
        ".inst 0x4fb8e39d  // sdot v29.4s, v28.16b, v24.4b[1]\n"
        ".inst 0x4f98eb89  // sdot v9.4s, v28.16b, v24.4b[2]\n"
        ".inst 0x4fb8eb94  // sdot v20.4s, v28.16b, v24.4b[3]\n"
        "ldr q24, [x25, #0x40]\n"
        ".inst 0x4f98e06a  // sdot v10.4s, v3.16b, v24.4b[0]\n"
        ".inst 0x4fb8e07d  // sdot v29.4s, v3.16b, v24.4b[1]\n"
        ".inst 0x4f98e869  // sdot v9.4s, v3.16b, v24.4b[2]\n"
        ".inst 0x4fb8e874  // sdot v20.4s, v3.16b, v24.4b[3]\n"
        "ldr q24, [x25, #0x50]\n"
        ".inst 0x4f98e2ca  // sdot v10.4s, v22.16b, v24.4b[0]\n"
        ".inst 0x4fb8e2dd  // sdot v29.4s, v22.16b, v24.4b[1]\n"
        ".inst 0x4f98eac9  // sdot v9.4s, v22.16b, v24.4b[2]\n"
        ".inst 0x4fb8ead4  // sdot v20.4s, v22.16b, v24.4b[3]\n"
        "ldr q24, [x25, #0x60]\n"
        ".inst 0x4f98e36a  // sdot v10.4s, v27.16b, v24.4b[0]\n"
        ".inst 0x4fb8e37d  // sdot v29.4s, v27.16b, v24.4b[1]\n"
        ".inst 0x4f98eb69  // sdot v9.4s, v27.16b, v24.4b[2]\n"
        ".inst 0x4fb8eb74  // sdot v20.4s, v27.16b, v24.4b[3]\n"
        "ldr q24, [x25, #0x70]\n"
        "add x25, x25, #0x88\n"
        ".inst 0x4f98e3ca  // sdot v10.4s, v30.16b, v24.4b[0]\n"
        ".inst 0x4fb8e3dd  // sdot v29.4s, v30.16b, v24.4b[1]\n"
        ".inst 0x4f98ebc9  // sdot v9.4s, v30.16b, v24.4b[2]\n"
        ".inst 0x4fb8ebd4  // sdot v20.4s, v30.16b, v24.4b[3]\n"
        "fmul v24.4s, v17.4s, v2.s[0]\n"
        "scvtf v10.4s, v10.4s, #0x4\n"
        "scvtf v29.4s, v29.4s, #0x4\n"
        "scvtf v9.4s, v9.4s, #0x4\n"
        "scvtf v20.4s, v20.4s, #0x4\n"
        "fmla v15.4s, v10.4s, v24.4s\n"
        "ldr q24, [x23, #0x0]\n"
        "fmul v10.4s, v17.4s, v2.s[1]\n"
        "fmla v19.4s, v29.4s, v10.4s\n"
        "ldr q10, [x23, #0x10]\n"
        "fmul v29.4s, v17.4s, v2.s[2]\n"
        "fmul v2.4s, v17.4s, v2.s[3]\n"
        "fmla v18.4s, v9.4s, v29.4s\n"
        "movi v9.4s, #0x0\n"
        "movi v29.4s, #0x0\n"
        ".inst 0x4f98e189  // sdot v9.4s, v12.16b, v24.4b[0]\n"
        ".inst 0x4fb8e19d  // sdot v29.4s, v12.16b, v24.4b[1]\n"
        "fmla v14.4s, v20.4s, v2.4s\n"
        "movi v20.4s, #0x0\n"
        "movi v2.4s, #0x0\n"
        ".inst 0x4f98e994  // sdot v20.4s, v12.16b, v24.4b[2]\n"
        ".inst 0x4fb8e982  // sdot v2.4s, v12.16b, v24.4b[3]\n"
        "ldr q24, [x23, #0x20]\n"
        ".inst 0x4f8ae3e9  // sdot v9.4s, v31.16b, v10.4b[0]\n"
        ".inst 0x4faae3fd  // sdot v29.4s, v31.16b, v10.4b[1]\n"
        ".inst 0x4f8aebf4  // sdot v20.4s, v31.16b, v10.4b[2]\n"
        ".inst 0x4faaebe2  // sdot v2.4s, v31.16b, v10.4b[3]\n"
        "ldr q10, [x23, #0x30]\n"
        ".inst 0x4f98e0c9  // sdot v9.4s, v6.16b, v24.4b[0]\n"
        ".inst 0x4fb8e0dd  // sdot v29.4s, v6.16b, v24.4b[1]\n"
        ".inst 0x4f98e8d4  // sdot v20.4s, v6.16b, v24.4b[2]\n"
        ".inst 0x4fb8e8c2  // sdot v2.4s, v6.16b, v24.4b[3]\n"
        "ldr q24, [x23, #0x40]\n"
        ".inst 0x4f8ae389  // sdot v9.4s, v28.16b, v10.4b[0]\n"
        ".inst 0x4faae39d  // sdot v29.4s, v28.16b, v10.4b[1]\n"
        ".inst 0x4f8aeb94  // sdot v20.4s, v28.16b, v10.4b[2]\n"
        ".inst 0x4faaeb82  // sdot v2.4s, v28.16b, v10.4b[3]\n"
        "ldr q10, [x23, #0x50]\n"
        ".inst 0x4f98e069  // sdot v9.4s, v3.16b, v24.4b[0]\n"
        ".inst 0x4fb8e07d  // sdot v29.4s, v3.16b, v24.4b[1]\n"
        ".inst 0x4f98e874  // sdot v20.4s, v3.16b, v24.4b[2]\n"
        ".inst 0x4fb8e862  // sdot v2.4s, v3.16b, v24.4b[3]\n"
        "ldr q24, [x23, #0x60]\n"
        ".inst 0x4f8ae2c9  // sdot v9.4s, v22.16b, v10.4b[0]\n"
        ".inst 0x4faae2dd  // sdot v29.4s, v22.16b, v10.4b[1]\n"
        ".inst 0x4f8aead4  // sdot v20.4s, v22.16b, v10.4b[2]\n"
        ".inst 0x4faaeac2  // sdot v2.4s, v22.16b, v10.4b[3]\n"
        "ldr q10, [x23, #0x70]\n"
        "add x23, x23, #0x88\n"
        ".inst 0x4f98e369  // sdot v9.4s, v27.16b, v24.4b[0]\n"
        ".inst 0x4fb8e37d  // sdot v29.4s, v27.16b, v24.4b[1]\n"
        ".inst 0x4f98eb74  // sdot v20.4s, v27.16b, v24.4b[2]\n"
        ".inst 0x4fb8eb62  // sdot v2.4s, v27.16b, v24.4b[3]\n"
        "ldr q24, [x22, #0x0]\n"
        ".inst 0x4f8ae3c9  // sdot v9.4s, v30.16b, v10.4b[0]\n"
        ".inst 0x4faae3dd  // sdot v29.4s, v30.16b, v10.4b[1]\n"
        ".inst 0x4f8aebd4  // sdot v20.4s, v30.16b, v10.4b[2]\n"
        ".inst 0x4faaebc2  // sdot v2.4s, v30.16b, v10.4b[3]\n"
        "fmul v10.4s, v17.4s, v26.s[0]\n"
        "scvtf v9.4s, v9.4s, #0x4\n"
        "scvtf v29.4s, v29.4s, #0x4\n"
        "scvtf v20.4s, v20.4s, #0x4\n"
        "scvtf v2.4s, v2.4s, #0x4\n"
        "fmla v11.4s, v9.4s, v10.4s\n"
        "ldr q9, [x22, #0x10]\n"
        "fmul v10.4s, v17.4s, v26.s[1]\n"
        "fmla v13.4s, v29.4s, v10.4s\n"
        "ldr d29, [x22, #-0x8]\n"
        "fmul v10.4s, v17.4s, v26.s[2]\n"
        "fmul v26.4s, v17.4s, v26.s[3]\n"
        "fcvtl v29.4s, v29.4h\n"
        "fmla v23.4s, v20.4s, v10.4s\n"
        "movi v20.4s, #0x0\n"
        "movi v10.4s, #0x0\n"
        "fmla v16.4s, v2.4s, v26.4s\n"
        "movi v26.4s, #0x0\n"
        "movi v2.4s, #0x0\n"
        ".inst 0x4f98e194  // sdot v20.4s, v12.16b, v24.4b[0]\n"
        ".inst 0x4fb8e18a  // sdot v10.4s, v12.16b, v24.4b[1]\n"
        ".inst 0x4f98e99a  // sdot v26.4s, v12.16b, v24.4b[2]\n"
        ".inst 0x4fb8e982  // sdot v2.4s, v12.16b, v24.4b[3]\n"
        "ldr q24, [x22, #0x20]\n"
        ".inst 0x4f89e3f4  // sdot v20.4s, v31.16b, v9.4b[0]\n"
        ".inst 0x4fa9e3ea  // sdot v10.4s, v31.16b, v9.4b[1]\n"
        ".inst 0x4f89ebfa  // sdot v26.4s, v31.16b, v9.4b[2]\n"
        ".inst 0x4fa9ebe2  // sdot v2.4s, v31.16b, v9.4b[3]\n"
        "ldr q9, [x22, #0x30]\n"
        ".inst 0x4f98e0d4  // sdot v20.4s, v6.16b, v24.4b[0]\n"
        ".inst 0x4fb8e0ca  // sdot v10.4s, v6.16b, v24.4b[1]\n"
        ".inst 0x4f98e8da  // sdot v26.4s, v6.16b, v24.4b[2]\n"
        ".inst 0x4fb8e8c2  // sdot v2.4s, v6.16b, v24.4b[3]\n"
        "ldr q24, [x22, #0x40]\n"
        ".inst 0x4f89e394  // sdot v20.4s, v28.16b, v9.4b[0]\n"
        ".inst 0x4fa9e38a  // sdot v10.4s, v28.16b, v9.4b[1]\n"
        ".inst 0x4f89eb9a  // sdot v26.4s, v28.16b, v9.4b[2]\n"
        ".inst 0x4fa9eb82  // sdot v2.4s, v28.16b, v9.4b[3]\n"
        "ldr q9, [x22, #0x50]\n"
        ".inst 0x4f98e074  // sdot v20.4s, v3.16b, v24.4b[0]\n"
        ".inst 0x4fb8e06a  // sdot v10.4s, v3.16b, v24.4b[1]\n"
        ".inst 0x4f98e87a  // sdot v26.4s, v3.16b, v24.4b[2]\n"
        ".inst 0x4fb8e862  // sdot v2.4s, v3.16b, v24.4b[3]\n"
        "ldr q24, [x22, #0x60]\n"
        ".inst 0x4f89e2d4  // sdot v20.4s, v22.16b, v9.4b[0]\n"
        ".inst 0x4fa9e2ca  // sdot v10.4s, v22.16b, v9.4b[1]\n"
        ".inst 0x4f89eada  // sdot v26.4s, v22.16b, v9.4b[2]\n"
        ".inst 0x4fa9eac2  // sdot v2.4s, v22.16b, v9.4b[3]\n"
        "ldr q9, [x22, #0x70]\n"
        "add x22, x22, #0x88\n"
        ".inst 0x4f98e374  // sdot v20.4s, v27.16b, v24.4b[0]\n"
        ".inst 0x4fb8e36a  // sdot v10.4s, v27.16b, v24.4b[1]\n"
        ".inst 0x4f98eb7a  // sdot v26.4s, v27.16b, v24.4b[2]\n"
        ".inst 0x4fb8eb62  // sdot v2.4s, v27.16b, v24.4b[3]\n"
        "ldr q24, [x21, #0x0]\n"
        ".inst 0x4f89e3d4  // sdot v20.4s, v30.16b, v9.4b[0]\n"
        ".inst 0x4fa9e3ca  // sdot v10.4s, v30.16b, v9.4b[1]\n"
        ".inst 0x4f89ebda  // sdot v26.4s, v30.16b, v9.4b[2]\n"
        ".inst 0x4fa9ebc2  // sdot v2.4s, v30.16b, v9.4b[3]\n"
        "fmul v9.4s, v17.4s, v29.s[0]\n"
        "scvtf v20.4s, v20.4s, #0x4\n"
        "scvtf v10.4s, v10.4s, #0x4\n"
        "scvtf v26.4s, v26.4s, #0x4\n"
        "scvtf v2.4s, v2.4s, #0x4\n"
        "fmla v25.4s, v20.4s, v9.4s\n"
        "ldr q9, [x21, #0x10]\n"
        "fmul v20.4s, v17.4s, v29.s[1]\n"
        "fmla v7.4s, v10.4s, v20.4s\n"
        "ldr d20, [x21, #-0x8]\n"
        "fmul v10.4s, v17.4s, v29.s[2]\n"
        "fmul v29.4s, v17.4s, v29.s[3]\n"
        "fcvtl v20.4s, v20.4h\n"
        "fmla v0.4s, v26.4s, v10.4s\n"
        "movi v26.4s, #0x0\n"
        "movi v10.4s, #0x0\n"
        "fmla v4.4s, v2.4s, v29.4s\n"
        "movi v2.4s, #0x0\n"
        "movi v29.4s, #0x0\n"
        ".inst 0x4f98e19a  // sdot v26.4s, v12.16b, v24.4b[0]\n"
        ".inst 0x4fb8e18a  // sdot v10.4s, v12.16b, v24.4b[1]\n"
        ".inst 0x4f98e982  // sdot v2.4s, v12.16b, v24.4b[2]\n"
        ".inst 0x4fb8e99d  // sdot v29.4s, v12.16b, v24.4b[3]\n"
        "ldr q12, [x21, #0x20]\n"
        "fmul v24.4s, v17.4s, v20.s[0]\n"
        ".inst 0x4f89e3fa  // sdot v26.4s, v31.16b, v9.4b[0]\n"
        ".inst 0x4fa9e3ea  // sdot v10.4s, v31.16b, v9.4b[1]\n"
        ".inst 0x4f89ebe2  // sdot v2.4s, v31.16b, v9.4b[2]\n"
        ".inst 0x4fa9ebfd  // sdot v29.4s, v31.16b, v9.4b[3]\n"
        "ldr q9, [x21, #0x30]\n"
        "fmul v31.4s, v17.4s, v20.s[1]\n"
        ".inst 0x4f8ce0da  // sdot v26.4s, v6.16b, v12.4b[0]\n"
        ".inst 0x4face0ca  // sdot v10.4s, v6.16b, v12.4b[1]\n"
        ".inst 0x4f8ce8c2  // sdot v2.4s, v6.16b, v12.4b[2]\n"
        ".inst 0x4face8dd  // sdot v29.4s, v6.16b, v12.4b[3]\n"
        "ldr q12, [x21, #0x40]\n"
        "fmul v6.4s, v17.4s, v20.s[2]\n"
        "fmul v20.4s, v17.4s, v20.s[3]\n"
        ".inst 0x4f89e39a  // sdot v26.4s, v28.16b, v9.4b[0]\n"
        ".inst 0x4fa9e38a  // sdot v10.4s, v28.16b, v9.4b[1]\n"
        ".inst 0x4f89eb82  // sdot v2.4s, v28.16b, v9.4b[2]\n"
        ".inst 0x4fa9eb9d  // sdot v29.4s, v28.16b, v9.4b[3]\n"
        "ldr q9, [x21, #0x50]\n"
        ".inst 0x4f8ce07a  // sdot v26.4s, v3.16b, v12.4b[0]\n"
        ".inst 0x4face06a  // sdot v10.4s, v3.16b, v12.4b[1]\n"
        ".inst 0x4f8ce862  // sdot v2.4s, v3.16b, v12.4b[2]\n"
        ".inst 0x4face87d  // sdot v29.4s, v3.16b, v12.4b[3]\n"
        "ldr q12, [x21, #0x60]\n"
        ".inst 0x4f89e2da  // sdot v26.4s, v22.16b, v9.4b[0]\n"
        ".inst 0x4fa9e2ca  // sdot v10.4s, v22.16b, v9.4b[1]\n"
        ".inst 0x4f89eac2  // sdot v2.4s, v22.16b, v9.4b[2]\n"
        ".inst 0x4fa9eadd  // sdot v29.4s, v22.16b, v9.4b[3]\n"
        "ldr q17, [x21, #0x70]\n"
        "add x21, x21, #0x88\n"
        ".inst 0x4f8ce37a  // sdot v26.4s, v27.16b, v12.4b[0]\n"
        ".inst 0x4face36a  // sdot v10.4s, v27.16b, v12.4b[1]\n"
        ".inst 0x4f8ceb62  // sdot v2.4s, v27.16b, v12.4b[2]\n"
        ".inst 0x4faceb7d  // sdot v29.4s, v27.16b, v12.4b[3]\n"
        ".inst 0x4f91e3da  // sdot v26.4s, v30.16b, v17.4b[0]\n"
        ".inst 0x4fb1e3ca  // sdot v10.4s, v30.16b, v17.4b[1]\n"
        ".inst 0x4f91ebc2  // sdot v2.4s, v30.16b, v17.4b[2]\n"
        ".inst 0x4fb1ebdd  // sdot v29.4s, v30.16b, v17.4b[3]\n"
        "scvtf v26.4s, v26.4s, #0x4\n"
        "scvtf v10.4s, v10.4s, #0x4\n"
        "fmla v5.4s, v26.4s, v24.4s\n"
        "scvtf v2.4s, v2.4s, #0x4\n"
        "scvtf v29.4s, v29.4s, #0x4\n"
        "fmla v21.4s, v10.4s, v31.4s\n"
        "fmla v8.4s, v2.4s, v6.4s\n"
        "fmla v1.4s, v29.4s, v20.4s\n"
        "bgt 3b\n"
        "mov x20, %x[res_ptr]\n"
        "subs x27, x27, #0x4\n"
        "add %x[res_ptr], %x[res_ptr], #0x10\n"
        "str q15, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q19, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q18, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q14, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q11, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q13, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q23, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q16, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q25, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q7, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q0, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q4, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q5, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q21, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q8, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "str q1, [x20, #0x0]\n"
        "bne 2b\n"
        "mov x20, #0x4\n"
        "sub x10, x10, #0x10\n"
        "cmp x10, #0x10\n"
        "mov %x[res_ptr], x26\n"
        "madd %x[a_ptr], x20, x9, %x[a_ptr]\n"
        "bge 1b\n"
        "4:"  // Row loop skip
        "cbz x10, 9f\n"
        "5:"  // Row tail: Row loop
        "add x24, %x[b_ptr], #0x8\n"
        "mov x23, %x[nc]\n"
        "add x22, %x[res_ptr], %x[res_stride], LSL #2\n"
        "6:"  // Row tail: Column loop
        "movi v15.16b, #0x0\n"
        "movi v19.16b, #0x0\n"
        "add x25, %x[a_ptr], #0x8\n"
        "mov x21, %x[nb]\n"
        "movi v18.16b, #0x0\n"
        "movi v14.16b, #0x0\n"
        "7:"  // Row tail: Block loop
        "ldr q7, [x24, #0x0]\n"
        "ldr q5, [x25, #0x0]\n"
        "movi v9.16b, #0x4\n"
        "movi v4.4s, #0x0\n"
        "ldr q3, [x24, #0x10]\n"
        "ldr q2, [x25, #0x10]\n"
        "movi v1.4s, #0x0\n"
        "movi v0.4s, #0x0\n"
        "ldr q13, [x24, #0x20]\n"
        "ldr q31, [x25, #0x20]\n"
        "movi v30.4s, #0x0\n"
        "movi v29.16b, #0xf0\n"
        "ldr q28, [x24, #0x30]\n"
        "ldr q27, [x25, #0x30]\n"
        "sshl v20.16b, v7.16b, v9.16b\n"
        "sub x20, x24, #0x8\n"
        "ldr q26, [x25, #0x40]\n"
        "ldr q25, [x25, #0x50]\n"
        "sshl v17.16b, v3.16b, v9.16b\n"
        "and v7.16b, v7.16b, v29.16b\n"
        "ldr q24, [x25, #0x60]\n"
        "ldr q16, [x25, #0x70]\n"
        "sshl v22.16b, v13.16b, v9.16b\n"
        "and v3.16b, v3.16b, v29.16b\n"
        "ldr d21, [x20, #0x0]\n"
        "ldr d12, [x25, #-0x8]\n"
        ".inst 0x4f85e284  // sdot v4.4s, v20.16b, v5.4b[0]\n"
        ".inst 0x4fa5e281  // sdot v1.4s, v20.16b, v5.4b[1]\n"
        ".inst 0x4f85ea80  // sdot v0.4s, v20.16b, v5.4b[2]\n"
        ".inst 0x4fa5ea9e  // sdot v30.4s, v20.16b, v5.4b[3]\n"
        "sshl v9.16b, v28.16b, v9.16b\n"
        "subs x21, x21, #0x1\n"
        "and v13.16b, v13.16b, v29.16b\n"
        "and v28.16b, v28.16b, v29.16b\n"
        "add x25, x25, #0x88\n"
        "add x24, x24, #0x48\n"
        "fcvtl v21.4s, v21.4h\n"
        "fcvtl v12.4s, v12.4h\n"
        ".inst 0x4f82e224  // sdot v4.4s, v17.16b, v2.4b[0]\n"
        ".inst 0x4fa2e221  // sdot v1.4s, v17.16b, v2.4b[1]\n"
        ".inst 0x4f82ea20  // sdot v0.4s, v17.16b, v2.4b[2]\n"
        ".inst 0x4fa2ea3e  // sdot v30.4s, v17.16b, v2.4b[3]\n"
        "fmul v11.4s, v21.4s, v12.s[0]\n"
        "fmul v23.4s, v21.4s, v12.s[1]\n"
        "fmul v17.4s, v21.4s, v12.s[2]\n"
        ".inst 0x4f9fe2c4  // sdot v4.4s, v22.16b, v31.4b[0]\n"
        "fmul v6.4s, v21.4s, v12.s[3]\n"
        ".inst 0x4fbfe2c1  // sdot v1.4s, v22.16b, v31.4b[1]\n"
        ".inst 0x4f9feac0  // sdot v0.4s, v22.16b, v31.4b[2]\n"
        ".inst 0x4fbfeade  // sdot v30.4s, v22.16b, v31.4b[3]\n"
        ".inst 0x4f9be124  // sdot v4.4s, v9.16b, v27.4b[0]\n"
        ".inst 0x4fbbe121  // sdot v1.4s, v9.16b, v27.4b[1]\n"
        ".inst 0x4f9be920  // sdot v0.4s, v9.16b, v27.4b[2]\n"
        ".inst 0x4fbbe93e  // sdot v30.4s, v9.16b, v27.4b[3]\n"
        ".inst 0x4f9ae0e4  // sdot v4.4s, v7.16b, v26.4b[0]\n"
        ".inst 0x4fbae0e1  // sdot v1.4s, v7.16b, v26.4b[1]\n"
        ".inst 0x4f9ae8e0  // sdot v0.4s, v7.16b, v26.4b[2]\n"
        ".inst 0x4fbae8fe  // sdot v30.4s, v7.16b, v26.4b[3]\n"
        ".inst 0x4f99e064  // sdot v4.4s, v3.16b, v25.4b[0]\n"
        ".inst 0x4fb9e061  // sdot v1.4s, v3.16b, v25.4b[1]\n"
        ".inst 0x4f99e860  // sdot v0.4s, v3.16b, v25.4b[2]\n"
        ".inst 0x4fb9e87e  // sdot v30.4s, v3.16b, v25.4b[3]\n"
        ".inst 0x4f98e1a4  // sdot v4.4s, v13.16b, v24.4b[0]\n"
        ".inst 0x4fb8e1a1  // sdot v1.4s, v13.16b, v24.4b[1]\n"
        ".inst 0x4f98e9a0  // sdot v0.4s, v13.16b, v24.4b[2]\n"
        ".inst 0x4fb8e9be  // sdot v30.4s, v13.16b, v24.4b[3]\n"
        ".inst 0x4f90e384  // sdot v4.4s, v28.16b, v16.4b[0]\n"
        ".inst 0x4fb0e381  // sdot v1.4s, v28.16b, v16.4b[1]\n"
        ".inst 0x4f90eb80  // sdot v0.4s, v28.16b, v16.4b[2]\n"
        ".inst 0x4fb0eb9e  // sdot v30.4s, v28.16b, v16.4b[3]\n"
        "scvtf v4.4s, v4.4s, #0x4\n"
        "scvtf v1.4s, v1.4s, #0x4\n"
        "scvtf v0.4s, v0.4s, #0x4\n"
        "fmla v15.4s, v4.4s, v11.4s\n"
        "scvtf v30.4s, v30.4s, #0x4\n"
        "fmla v19.4s, v1.4s, v23.4s\n"
        "fmla v18.4s, v0.4s, v17.4s\n"
        "fmla v14.4s, v30.4s, v6.4s\n"
        "bgt 7b\n"
        "mov x20, %x[res_ptr]\n"
        "cmp x10, #0x1\n"
        "str q15, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "ble 8f\n"
        "cmp x10, #0x2\n"
        "str q19, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "ble 8f\n"
        "cmp x10, #0x3\n"
        "str q18, [x20, #0x0]\n"
        "add x20, x20, %x[res_stride]\n"
        "ble 8f\n"
        "str q14, [x20, #0x0]\n"
        "8:"  // Row tail: Accumulator store skip
        "subs x23, x23, #0x4\n"
        "add %x[res_ptr], %x[res_ptr], #0x10\n"
        "bne 6b\n"
        "subs x10, x10, #0x4\n"
        "add %x[a_ptr], %x[a_ptr], x9\n"
        "mov %x[res_ptr], x22\n"
        "bgt 5b\n"
        "9:"  // Row tail: Row loop skip
        : [a_ptr] "+&r"(a_ptr), [res_ptr] "+&r"(res_ptr)
        : [b_ptr] "r"(b_ptr), [nr] "r"(nr), [nb] "r"(nb),
          [res_stride] "r"(res_stride), [nc] "r"(nc)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
          "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31", "x9", "x10", "x20", "x21",
          "x22", "x23", "x24", "x25", "x26", "x27", "x28");
}

/** gemm_q4_0_4x4_asm's block_q8_0x4 bytes per 32 columns of 4 tokens. */
inline constexpr std::size_t kQ8_0x4Block = 136;

/**
 * Tokens [0, 4 * groups) of quantized activations (token u's scales at
 * d + u * nb, quants at q + u * cols) as gemm_q4_0_4x4_asm's vy: per
 * group and block, the 4 scales as f16 (exact: the quantizer rounds
 * them to f16), then byte 16k + 4j + i token j's quant 4k + i.
 */
void pack_q8_0x4(const float* d, const std::int8_t* q, std::size_t nb,
                 std::size_t cols, std::uint32_t groups, std::byte* out) {
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::byte* o = out + (std::size_t{g} * nb + b) * kQ8_0x4Block;
            const float dv[4] = {d[(4 * g + 0) * nb + b],
                                 d[(4 * g + 1) * nb + b],
                                 d[(4 * g + 2) * nb + b],
                                 d[(4 * g + 3) * nb + b]};
            const float16x4_t h = vcvt_f16_f32(vld1q_f32(dv));
            std::memcpy(o, &h, 8);
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::int8_t* src =
                    q + (std::size_t{4} * g + j) * cols + b * 32;
                for (std::size_t k = 0; k < 8; ++k) {
                    std::memcpy(o + 8 + 16 * k + 4 * j, src + 4 * k, 4);
                }
            }
        }
    }
}

/** Whether the Q4_0 copy's token-major batch takes the asm gemm
 *  (set_q4_0_asm; LOCUS_CPU_ASM=0 turns it off). */
std::atomic<bool>& q4_0_asm_flag() {
    static std::atomic<bool> on{[] {
        const char* e = std::getenv("LOCUS_CPU_ASM");
        return e == nullptr || e[0] != '0';
    }()};
    return on;
}
#endif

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
    for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
        const std::uint32_t t1 = std::min(n, t0 + tile);
        const std::uint32_t groups = (t1 - t0) / 4;
        xi.resize(std::size_t{groups} * nb * 128);
        xs.resize(std::size_t{groups} * nb * 4);
        interleave_tokens(d, q, nb, w.cols, t0, groups, xi.data(), xs.data());
        for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 4) {
            const std::byte* pq = quad(r0);
            std::uint32_t g = 0;
            const auto run = [&](auto gc) {
                constexpr int kGc = decltype(gc)::value;
                for (; g + kGc <= groups; g += kGc) {
                    float32x4_t sum[4 * kGc];
                    quad_groups<kGc, L>(pq, nb,
                                        xi.data() + std::size_t{g} * nb * 128,
                                        xs.data() + std::size_t{g} * nb * 4,
                                        sum);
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

// Other types go to the sdot kernels: where the dot product is a
// variant of its own (GCC's default arm64 target), the baseline build
// would be the slower one.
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
    b.x4_groups = 0;
    b.x4_packed = 0;
    if (!takes(w)) {
        if (!base::q8k_batch_size_neon(w, n, b)) {
            return false;
        }
    } else {
        b.n = n;
        b.d.resize(std::size_t{w.cols} / 32 * n);
        b.qs.resize(std::size_t{w.cols} * n);
        b.bsums.clear();
        b.q6off.clear();
    }
#if defined(LOCUS_HAS_Q4_0_ASM_GEMM)
    // Q4_0 that will take the asm gemm (sized by the base kernels: per
    // token, its scales at d + t * nb and quants at qs + t * cols): room
    // for its activations packed once, shared by every row slice
    // (i#1320).
    if (w.type == gguf::TensorType::kQ4_0 && n >= 4 &&
        q4_0_asm_flag().load(std::memory_order_relaxed) &&
        find_packed(w) != nullptr) {
        b.x4_groups = n / 4;
        b.x4.resize(std::size_t{b.x4_groups} * (w.cols / 32) *
                    kQ8_0x4Block);
    }
#endif
    return true;
}

void q8k_batch_quantize_neon(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b) {
    const std::size_t nb = w.cols / 32;
    if (!takes(w)) {
        base::q8k_batch_quantize_neon(w, x_batch, t0, t1, b);
    } else {
        for (std::uint32_t t = t0; t < t1; ++t) {
            quantize_activation_q8_0_neon(
                x_batch.subspan(std::size_t{t} * w.cols, w.cols),
                b.d.data() + t * nb, b.qs.data() + std::size_t{t} * w.cols);
        }
    }
#if defined(LOCUS_HAS_Q4_0_ASM_GEMM)
    // The 4-token groups wholly in [t0, t1), packed for the asm gemm
    // (i#1320). A group cut by the range's ends is left out and counted
    // missing, so the gemm then packs for itself.
    if (b.x4_groups > 0) {
        const std::uint32_t g0 = (t0 + 3) / 4;
        const std::uint32_t g1 = std::min(t1 / 4, b.x4_groups);
        if (g1 > g0) {
            pack_q8_0x4(b.d.data() + std::size_t{4} * g0 * nb,
                        b.qs.data() + std::size_t{4} * g0 * w.cols, nb,
                        w.cols, g1 - g0,
                        b.x4.data() + std::size_t{g0} * nb * kQ8_0x4Block);
            // Callers may quantize disjoint ranges at once.
            std::atomic_ref<std::uint32_t>(b.x4_packed)
                .fetch_add(g1 - g0, std::memory_order_relaxed);
        }
    }
#endif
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

bool set_q4_0_asm(bool on) {
#if defined(LOCUS_HAS_Q4_0_ASM_GEMM)
    return q4_0_asm_flag().exchange(on);
#else
    (void)on;
    return false;
#endif
}

bool matvec_q8k_batch_pre_tm_neon(const Mat& w, const QuantBatch& b,
                                  float* out, std::size_t ldo,
                                  std::uint32_t n) {
    // matvec_q8k_batch_pre_neon's routes with row stride 1 and token
    // stride ldo; the baseline's types are left to the caller.
#if defined(LOCUS_HAS_Q4_0_ASM_GEMM)
    // Q4_0 with its copy: llama.cpp's asm gemm (i#1334) on the whole
    // 4-token groups and whole quads; the last 1 to 3 tokens and a last
    // quad short of rows take nibble_rows.
    if (w.type == gguf::TensorType::kQ4_0 && n >= 4 && w.rows >= 4 &&
        q4_0_asm_flag().load(std::memory_order_relaxed)) {
        if (const std::byte* pk = find_packed(w)) {
            const std::size_t nb = w.cols / 32;
            const std::uint32_t groups = n / 4, nt = 4 * groups;
            const std::uint32_t rows4 = w.rows & ~std::uint32_t{3};
            // The activations packed once by the quantize calls, shared
            // by every row slice (i#1320: a copy each, 4 copies of a
            // big chunk filled the Pi 5's L3, and the gemm took 18% more
            // cycles on 4 threads than on 1); else packed here.
            const std::byte* xa = b.x4.data();
            if (b.x4_groups != groups || b.x4_packed != groups) {
                thread_local std::vector<std::byte> act;
                act.resize(std::size_t{groups} * nb * kQ8_0x4Block);
                pack_q8_0x4(b.d.data(), b.qs.data(), nb, w.cols, groups,
                            act.data());
                xa = act.data();
            }
            gemm_q4_0_4x4_asm(static_cast<std::int64_t>(nb), out, ldo, pk,
                              xa, nt, rows4);
            const float* d = b.d.data();
            const std::int8_t* q = b.qs.data();
            if (nt < n) {
                const Mat head = mat_rows(w, 0, rows4);
                nibble_rows(head, pk, d + std::size_t{nt} * nb,
                            q + std::size_t{nt} * w.cols, n - nt,
                            out + std::size_t{nt} * ldo, 1, ldo);
            }
            if (rows4 < w.rows) {
                const Mat tail = mat_rows(w, rows4, w.rows - rows4);
                nibble_rows(tail, find_packed(tail), d, q, n, out + rows4, 1,
                            ldo);
            }
            return true;
        }
    }
#endif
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
