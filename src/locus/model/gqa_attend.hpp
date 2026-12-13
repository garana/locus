#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/kv/kv_quant.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/sys/thread_pool.hpp"

namespace locus::model {

/**
 * @returns dot(a, b) over n floats in a fixed order: eight interleaved
 * partial sums (lane j takes elements j, j + 8, ...), added as a fixed
 * tree, then the tail. The lanes are explicit, so the compiler
 * vectorizes the loop without reassociating anything (a plain
 * reduction stays one serial add chain under strict FP, i#206), and
 * the result is the same bits on every CPU and thread count.
 */
/**
 * The eight lanes of dot_f32_8: as two 4-wide vectors (W = 4, any CPU)
 * or one 8-wide vector (W = 8, for code built with AVX). Lane j is
 * the same sum of products either way, so the results are the same
 * bits; only the instructions differ.
 */
template <int W>
struct Lanes8;

template <>
struct Lanes8<4> {
    typedef float f4 __attribute__((vector_size(16)));
    f4 lo = {0.0f, 0.0f, 0.0f, 0.0f};
    f4 hi = {0.0f, 0.0f, 0.0f, 0.0f};
    /** Lanes += a[0..7] * b[0..7]. */
    [[gnu::always_inline]] void add_mul(const float* a, const float* b) {
        f4 a0, a1, b0, b1;
        std::memcpy(&a0, a, sizeof a0);
        std::memcpy(&a1, a + 4, sizeof a1);
        std::memcpy(&b0, b, sizeof b0);
        std::memcpy(&b1, b + 4, sizeof b1);
        lo += a0 * b0;
        hi += a1 * b1;
    }
    [[gnu::always_inline]] float lane(int j) const {
        return j < 4 ? lo[j] : hi[j - 4];
    }
};

template <>
struct Lanes8<8> {
    typedef float f8 __attribute__((vector_size(32)));
    f8 v = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[gnu::always_inline]] void add_mul(const float* a, const float* b) {
        f8 a8, b8;
        std::memcpy(&a8, a, sizeof a8);
        std::memcpy(&b8, b, sizeof b8);
        v += a8 * b8;
    }
    [[gnu::always_inline]] float lane(int j) const { return v[j]; }
};

/** The fixed tree over the eight lanes. */
template <int W>
[[gnu::always_inline]] inline float lanes8_sum(const Lanes8<W>& l) {
    return ((l.lane(0) + l.lane(1)) + (l.lane(2) + l.lane(3))) +
           ((l.lane(4) + l.lane(5)) + (l.lane(6) + l.lane(7)));
}

template <int W = 4>
[[gnu::always_inline]] inline float dot_f32_8(const float* a, const float* b,
                                              std::uint32_t n) {
    // Lanes 0..3 in lo, 4..7 in hi (GCC / Clang vector types: one
    // 4-wide multiply and add per half; the plain 8-lane array loop
    // vectorizes only 2 wide), or all eight in one AVX vector.
    Lanes8<W> l;
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        l.add_mul(a + i, b + i);
    }
    float s = lanes8_sum(l);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

/**
 * dot_f32_8 of four vectors a[0..3] with one b: b is loaded once per
 * step for all four, and each dot keeps dot_f32_8's lanes, tree and
 * tail, so out[r] is the bits dot_f32_8(a[r], b, n) gives.
 */
template <int W = 4>
[[gnu::always_inline]] inline void dot4_f32_8(const float* const a[4],
                                              const float* b,
                                              std::uint32_t n,
                                              float out[4]) {
    Lanes8<W> l[4];
    std::uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int r = 0; r < 4; ++r) {
            l[r].add_mul(a[r] + i, b + i);
        }
    }
    for (int r = 0; r < 4; ++r) {
        float s = lanes8_sum(l[r]);
        for (std::uint32_t k = i; k < n; ++k) {
            s += a[r][k] * b[k];
        }
        out[r] = s;
    }
}

/**
 * One head of gqa_attend: head h of q scores positions 0..pos of KV
 * head h / group (dot_f32_8), softmaxes, and weights the value rows
 * into head h of out.
 */
template <int W, class KRow, class VRow>
[[gnu::always_inline]] inline void gqa_head(
    const float* q, float* out, std::uint32_t h, std::uint32_t hd,
    std::uint32_t group, std::uint32_t pos, float kq_scale,
    const KRow& krow_at, const VRow& vrow_at) {
    thread_local std::vector<float> att_buf;
    att_buf.resize(pos + 1);
    std::span<float> att(att_buf.data(), pos + 1);
    const float* qh = q + static_cast<std::size_t>(h) * hd;
    const std::size_t kvh = static_cast<std::size_t>(h / group) * hd;
    for (std::uint32_t t = 0; t <= pos; ++t) {
        att[t] = dot_f32_8<W>(qh, krow_at(t) + kvh, hd) * kq_scale;
    }
    backend::softmax_inplace(att);
    float* oh = out + static_cast<std::size_t>(h) * hd;
    for (std::uint32_t i = 0; i < hd; ++i) {
        oh[i] = 0.0f;
    }
    // Four positions per pass over oh, their terms still added one
    // position at a time (the same bits as one pass per position), so
    // oh is loaded and stored a quarter as often.
    std::uint32_t t = 0;
    for (; t + 4 <= pos + 1; t += 4) {
        const float* v0 = vrow_at(t) + kvh;
        const float* v1 = vrow_at(t + 1) + kvh;
        const float* v2 = vrow_at(t + 2) + kvh;
        const float* v3 = vrow_at(t + 3) + kvh;
        const float a0 = att[t], a1 = att[t + 1];
        const float a2 = att[t + 2], a3 = att[t + 3];
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] = (((oh[i] + a0 * v0[i]) + a1 * v1[i]) + a2 * v2[i]) +
                    a3 * v3[i];
        }
    }
    for (; t <= pos; ++t) {
        const float* vt = vrow_at(t) + kvh;
        const float a = att[t];
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] += a * vt[i];
        }
    }
}

/** Tests set it to run the 4-wide build on an AVX CPU too. */
inline bool& attend_avx_off() {
    static bool off = false;
    return off;
}

/**
 * @returns Whether the attention kernels take their AVX build: an
 * x86-64 CPU that has AVX (and an OS that saves its registers). The
 * AVX build keeps every lane's sums, so the results are the same bits.
 */
inline bool attend_avx() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool on = __builtin_cpu_supports("avx") != 0;
    return on && !attend_avx_off();
#else
    return false;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// The 8-wide builds, compiled for AVX: only these functions get the
// target (the rest of the binary stays baseline), and the bodies they
// inline run their eight lanes in one register.
template <class KRow, class VRow>
[[gnu::target("avx")]] void gqa_head_avx(
    const float* q, float* out, std::uint32_t h, std::uint32_t hd,
    std::uint32_t group, std::uint32_t pos, float kq_scale,
    const KRow& krow_at, const VRow& vrow_at) {
    gqa_head<8>(q, out, h, hd, group, pos, kq_scale, krow_at, vrow_at);
}
#endif

/**
 * Which build of the attention kernels a call takes. kAuto: the AVX
 * build on an AVX CPU, else the 4-wide one (the same bits). kFma: the
 * FMA build, AVX2 + FMA on x86-64 (i#1311) or NEON on aarch64 (i#1327),
 * its own bits; for head sizes that are a multiple of 8 (others take
 * kAuto's).
 */
enum class AttendIsa { kAuto, kFma };

/** gqa_attend's default min_work: a pool dispatch costs more than it
 *  saves under about 64K multiply-adds. */
inline constexpr std::uint64_t kAttendMinWork = std::uint64_t{1} << 16;

/** @returns Whether this CPU runs the FMA build: x86-64 with AVX2 and
 *  FMA, or any aarch64 CPU (NEON's FMA is in every ARMv8-A core). */
inline bool attend_fma_cpu() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool on = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return on;
#elif defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

/** @returns kFma when op asks for it (Ops::attn_fma: the avx2 and neon
 *  backends) and attend_fma_cpu(); else kAuto. Decode and prefill take it
 *  from the same op, so they keep agreeing bit for bit. */
inline AttendIsa attend_isa(const backend::Ops& op) {
    return op.attn_fma && attend_fma_cpu() ? AttendIsa::kFma
                                           : AttendIsa::kAuto;
}

/** An attention call got f16 rows where its build reads f32 only (the
 *  caller skipped attend_f16_rows): an exception, so the outputs are
 *  never left unwritten in silence. Not a static_assert: the callers
 *  are built on every arch and pick f16 rows at run time. */
[[noreturn]] inline void f16_rows_unsupported() {
    throw std::logic_error(
        "f16 KV rows need the NEON FMA attention (attend_f16_rows)");
}

/** Elements per q8 / q4 block of a KV row. */
inline constexpr std::uint32_t kKvRowBlock = kv::kKvBlock;

/** A q8 KV cache row as a pointer (i#1368): its stored bytes and an
 *  element offset, which + moves; kv_ld4 decodes 4 elements. */
struct KvQ8Row {
    static constexpr std::size_t kBlockBytes = kv::kQ8Block;
    const std::uint8_t* row;
    std::size_t off;
    KvQ8Row operator+(std::size_t n) const { return {row, off + n}; }
};

/** A q4 KV cache row as a pointer, as KvQ8Row. */
struct KvQ4Row {
    static constexpr std::size_t kBlockBytes = kv::kQ4Block;
    const std::uint8_t* row;
    std::size_t off;
    KvQ4Row operator+(std::size_t n) const { return {row, off + n}; }
};

/** @returns Whether the attention can read a non-f32 cache's rows as
 *  they are stored (f16 halves, i#1356; q8 / q4 blocks, i#1368),
 *  decoded in registers: the NEON FMA build, hd a multiple of 8. */
inline bool attend_f16_rows(AttendIsa isa, std::uint32_t hd) {
#if defined(__aarch64__)
    return isa == AttendIsa::kFma && hd % 8 == 0;
#else
    (void)isa;
    (void)hd;
    return false;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// The AVX2 + FMA build (i#1311). Its fixed order, shared by decode and
// prefill so a query gets the same bits either way:
// - a score is one FMA chain per lane over the head (8 floats a step),
//   then the eight lanes summed as ((0+1)+(2+3))+((4+5)+(6+7)) (the
//   same tree for one lane vector, tree8, or eight at once, tree8x8),
//   then times kq_scale;
// - an output element is one FMA chain over positions 0, 1, 2, ...
//   from zero, so any tiling of positions gives the same bits.

/** @returns The lanes8 tree of a's eight lanes. */
[[gnu::target("avx2,fma"), gnu::always_inline]] inline float tree8(
    __m256 a) {
    alignas(32) float l[8];
    _mm256_store_ps(l, a);
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

/** @returns Lane r = tree8(a[r]), by horizontal adds: each lane's adds
 *  pair as tree8's do, so the bits are tree8's. */
// By value: an array passed by address kept the caller's eight
// accumulators in memory.
[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256 tree8x8(
    __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 a4, __m256 a5,
    __m256 a6, __m256 a7) {
    // hadd(a, b) = [a0+a1, a2+a3, b0+b1, b2+b3 | a4+a5, a6+a7, b4+b5,
    // b6+b7]; a second hadd gives each vector's low and high halves.
    const __m256 g0 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1),
                                     _mm256_hadd_ps(a2, a3));
    const __m256 g1 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5),
                                     _mm256_hadd_ps(a6, a7));
    return _mm256_add_ps(_mm256_permute2f128_ps(g0, g1, 0x20),
                         _mm256_permute2f128_ps(g0, g1, 0x31));
}

/** @returns One score's lane vector: q against k over hd floats. */
[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256 dot_lanes_fma(
    const float* q, const float* k, std::uint32_t hd) {
    __m256 a = _mm256_setzero_ps();
    for (std::uint32_t i = 0; i < hd; i += 8) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(k + i), a);
    }
    return a;
}

/** Positions a value tile spans: their rows (64 x 64 floats at head
 *  size 64) stay in L1 while every query of a block runs over them. */
inline constexpr std::uint32_t kVTile = 64;

/**
 * out[0 .. hd) += att[t] * vp[t][0 .. hd) for t in [0, n), each element
 * one FMA chain in position order, continued from out's values (zero
 * before the first run). vp holds the value rows' pointers, looked up
 * once a tile. 64 floats of out at a time in registers.
 */
/** v_run_fma over NV vectors (8 NV floats) from offset c: NV fixed, so
 *  the accumulators stay in registers. */
template <int NV>
[[gnu::target("avx2,fma"), gnu::always_inline]] inline void v_chunk_fma(
    float* out, const float* att, const float* const* vp, std::uint32_t n,
    std::uint32_t c) {
    __m256 o[NV];
#pragma GCC unroll 8
    for (int k = 0; k < NV; ++k) {
        o[k] = _mm256_loadu_ps(out + c + 8 * k);
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        const __m256 a = _mm256_broadcast_ss(att + t);
        const float* v = vp[t] + c;
#pragma GCC unroll 8
        for (int k = 0; k < NV; ++k) {
            o[k] = _mm256_fmadd_ps(a, _mm256_loadu_ps(v + 8 * k), o[k]);
        }
    }
#pragma GCC unroll 8
    for (int k = 0; k < NV; ++k) {
        _mm256_storeu_ps(out + c + 8 * k, o[k]);
    }
}

[[gnu::target("avx2,fma")]] inline void v_run_fma(float* out,
                                                 const float* att,
                                                 const float* const* vp,
                                                 std::uint32_t n,
                                                 std::uint32_t hd) {
    std::uint32_t c = 0;
    for (; c + 64 <= hd; c += 64) {
        v_chunk_fma<8>(out, att, vp, n, c);
    }
    switch ((hd - c) / 8) {
        case 1: v_chunk_fma<1>(out, att, vp, n, c); break;
        case 2: v_chunk_fma<2>(out, att, vp, n, c); break;
        case 3: v_chunk_fma<3>(out, att, vp, n, c); break;
        case 4: v_chunk_fma<4>(out, att, vp, n, c); break;
        case 5: v_chunk_fma<5>(out, att, vp, n, c); break;
        case 6: v_chunk_fma<6>(out, att, vp, n, c); break;
        case 7: v_chunk_fma<7>(out, att, vp, n, c); break;
        default: break;
    }
}

/** gqa_head in the FMA build's order (hd a multiple of 8): eight
 *  positions' scores at a time, then one value run. */
template <class KRow, class VRow>
[[gnu::target("avx2,fma")]] void gqa_head_fma(
    const float* q, float* out, std::uint32_t h, std::uint32_t hd,
    std::uint32_t group, std::uint32_t pos, float kq_scale,
    const KRow& krow_at, const VRow& vrow_at) {
    thread_local std::vector<float> att_buf;
    att_buf.resize(std::size_t{pos} + 8);
    float* att = att_buf.data();
    const float* qh = q + static_cast<std::size_t>(h) * hd;
    const std::size_t kvh = static_cast<std::size_t>(h / group) * hd;
    const __m256 scale = _mm256_set1_ps(kq_scale);
    std::uint32_t t = 0;
    for (; t + 8 <= pos + 1; t += 8) {
        const float* k[8];
        __m256 a[8];
#pragma GCC unroll 8
        for (int r = 0; r < 8; ++r) {
            k[r] = krow_at(t + r) + kvh;
            a[r] = _mm256_setzero_ps();
        }
        for (std::uint32_t i = 0; i < hd; i += 8) {
            const __m256 qv = _mm256_loadu_ps(qh + i);
#pragma GCC unroll 8
            for (int r = 0; r < 8; ++r) {
                a[r] = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k[r] + i), a[r]);
            }
        }
        _mm256_storeu_ps(att + t,
                         _mm256_mul_ps(tree8x8(a[0], a[1], a[2], a[3], a[4],
                                               a[5], a[6], a[7]),
                                       scale));
    }
    for (; t <= pos; ++t) {
        att[t] = tree8(dot_lanes_fma(qh, krow_at(t) + kvh, hd)) * kq_scale;
    }
    backend::softmax_inplace({att, std::size_t{pos} + 1});
    float* oh = out + static_cast<std::size_t>(h) * hd;
    for (std::uint32_t i = 0; i < hd; ++i) {
        oh[i] = 0.0f;
    }
    const float* vp[kVTile];
    for (std::uint32_t tp = 0; tp <= pos; tp += kVTile) {
        const std::uint32_t m = std::min(kVTile, pos + 1 - tp);
        for (std::uint32_t r = 0; r < m; ++r) {
            vp[r] = vrow_at(tp + r) + kvh;
        }
        v_run_fma(oh, att + tp, vp, m, hd);
    }
}
#endif

#if defined(__aarch64__)
// The FMA build on NEON (i#1327), the x86 build's order: an 8-lane
// vector is two float32x4 (lanes 0-3, 4-7); a score is one FMA chain
// per lane, then ((0+1)+(2+3))+((4+5)+(6+7)) by pairwise adds (the same
// pairing for one score, tree8, and eight, tree8x8), times kq_scale; an
// output element is one FMA chain over positions 0, 1, 2, ... from
// zero.

/** Eight lanes as two vectors. */
struct Lanes8x {
    float32x4_t lo, hi;
};

/** @returns The lanes8 tree of a's eight lanes. */
[[gnu::always_inline]] inline float tree8(Lanes8x a) {
    // [0+1, 2+3, 4+5, 6+7], then [(0+1)+(2+3), (4+5)+(6+7), ..].
    const float32x4_t p = vpaddq_f32(a.lo, a.hi);
    const float32x4_t pp = vpaddq_f32(p, p);
    return vgetq_lane_f32(pp, 0) + vgetq_lane_f32(pp, 1);
}

/** Lanes r of the four results: tree8(a_r) for r = 0 .. 3, by pairwise
 *  adds that pair each a_r's lanes as tree8 does. */
[[gnu::always_inline]] inline float32x4_t tree8x4(Lanes8x a0, Lanes8x a1,
                                                  Lanes8x a2, Lanes8x a3) {
    // s_r = [A, B, C, D] = [0+1, 2+3, 4+5, 6+7] of a_r; then
    // [A0+B0, C0+D0, A1+B1, C1+D1] and its pair for a2, a3; then
    // [(A0+B0)+(C0+D0), (A1+B1)+(C1+D1), ...].
    const float32x4_t s0 = vpaddq_f32(a0.lo, a0.hi);
    const float32x4_t s1 = vpaddq_f32(a1.lo, a1.hi);
    const float32x4_t s2 = vpaddq_f32(a2.lo, a2.hi);
    const float32x4_t s3 = vpaddq_f32(a3.lo, a3.hi);
    return vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
}

/** Four K or V elements as floats: an f32 row's as they are, an f16
 *  cache's halves (i#1356) widened in registers, exactly, so both give
 *  the same values. */
[[gnu::always_inline]] inline float32x4_t kv_ld4(const float* p) {
    return vld1q_f32(p);
}
[[gnu::always_inline]] inline float32x4_t kv_ld4(const std::uint16_t* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

/** Four elements of a q8 / q4 cache row (i#1368): the block's f16
 *  scale widened, then each quant (q8: int8; q4: nibble minus 8) as a
 *  float times it, the one multiply kv_dequantize_row does, so the same
 *  values. The 4 never cross a block (offsets are multiples of 4). */
[[gnu::always_inline]] inline float32x4_t kv_ld4(KvQ8Row p) {
    const std::uint8_t* blk =
        p.row + (p.off / kKvRowBlock) * KvQ8Row::kBlockBytes;
    std::uint16_t h;
    std::memcpy(&h, blk, 2);
    const float d = vgetq_lane_f32(
        vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
    std::int32_t q4;
    std::memcpy(&q4, blk + 2 + p.off % kKvRowBlock, 4);
    const int16x8_t q16 = vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(q4)));
    return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), d);
}
[[gnu::always_inline]] inline float32x4_t kv_ld4(KvQ4Row p) {
    const std::uint8_t* blk =
        p.row + (p.off / kKvRowBlock) * KvQ4Row::kBlockBytes;
    std::uint16_t h;
    std::memcpy(&h, blk, 2);
    const float d = vgetq_lane_f32(
        vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
    // Element j < 16 is the low nibble of byte j, j >= 16 the high
    // nibble of byte j - 16.
    const std::uint32_t j = p.off % kKvRowBlock;
    std::uint32_t b4;
    std::memcpy(&b4, blk + 2 + j % (kKvRowBlock / 2), 4);
    uint8x8_t nib = vreinterpret_u8_u32(vdup_n_u32(b4));
    nib = j < kKvRowBlock / 2 ? vand_u8(nib, vdup_n_u8(0x0F))
                              : vshr_n_u8(nib, 4);
    const int16x8_t q16 = vsubq_s16(
        vreinterpretq_s16_u16(vmovl_u8(nib)), vdupq_n_s16(8));
    return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), d);
}

/** A row callback's row pointer: const float*, const std::uint16_t*
 *  (an f16 cache), or KvQ8Row / KvQ4Row (the NEON FMA build only). */
template <class Row>
using kv_ptr_t = std::invoke_result_t<const Row&, std::uint32_t>;

/** Whether a row pointer is an f16, q8 or q4 row, which the batched
 *  block decodes once a tile (i#1368, i#1376) rather than at every read:
 *  a block's queries would widen each element again. */
template <class P>
inline constexpr bool kv_row_decoded_v =
    std::is_same_v<P, const std::uint16_t*> ||
    std::is_same_v<P, KvQ8Row> || std::is_same_v<P, KvQ4Row>;

/** @returns One score's lanes: q against k over hd elements (hd a
 *  multiple of 8). */
template <class P>
[[gnu::always_inline]] inline Lanes8x dot_lanes_fma(const float* q, P k,
                                                    std::uint32_t hd) {
    Lanes8x a{vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (std::uint32_t i = 0; i < hd; i += 8) {
        a.lo = vfmaq_f32(a.lo, vld1q_f32(q + i), kv_ld4(k + i));
        a.hi = vfmaq_f32(a.hi, vld1q_f32(q + i + 4), kv_ld4(k + i + 4));
    }
    return a;
}

/** Positions a value tile spans (as the x86 build). */
inline constexpr std::uint32_t kVTile = 64;

/** out[c .. c + 4 NV) += att[t] * vp[t][c ..] for t in [0, n), each
 *  element one FMA chain in position order; NV fixed, so the
 *  accumulators stay in registers. */
template <int NV, class P>
[[gnu::always_inline]] inline void v_chunk_fma(float* out, const float* att,
                                               const P* vp, std::uint32_t n,
                                               std::uint32_t c) {
    float32x4_t o[NV];
#pragma GCC unroll 16
    for (int k = 0; k < NV; ++k) {
        o[k] = vld1q_f32(out + c + 4 * k);
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        const float a = att[t];
        const P v = vp[t] + c;
#pragma GCC unroll 16
        for (int k = 0; k < NV; ++k) {
            o[k] = vfmaq_n_f32(o[k], kv_ld4(v + 4 * k), a);
        }
    }
#pragma GCC unroll 16
    for (int k = 0; k < NV; ++k) {
        vst1q_f32(out + c + 4 * k, o[k]);
    }
}

/** out[0 .. hd) += att[t] * vp[t][0 .. hd) for t in [0, n), 64 floats
 *  of out at a time in registers (hd a multiple of 8). */
template <class P>
inline void v_run_fma(float* out, const float* att, const P* vp,
                      std::uint32_t n, std::uint32_t hd) {
    std::uint32_t c = 0;
    for (; c + 64 <= hd; c += 64) {
        v_chunk_fma<16>(out, att, vp, n, c);
    }
    switch ((hd - c) / 8) {
        case 1: v_chunk_fma<2>(out, att, vp, n, c); break;
        case 2: v_chunk_fma<4>(out, att, vp, n, c); break;
        case 3: v_chunk_fma<6>(out, att, vp, n, c); break;
        case 4: v_chunk_fma<8>(out, att, vp, n, c); break;
        case 5: v_chunk_fma<10>(out, att, vp, n, c); break;
        case 6: v_chunk_fma<12>(out, att, vp, n, c); break;
        case 7: v_chunk_fma<14>(out, att, vp, n, c); break;
        default: break;
    }
}

/**
 * One tile of the one-pass attention for one query (i#1349): att[0, n)
 * holds its scores at the tile's positions and becomes their exps
 * against the running max mx (softmax_tile); the output oh[0, hd) and
 * the running sum, both relative to the old max, scale to the new one;
 * then oh += att * the tile's value rows (v_run_fma). Decode and the
 * batched block both take this step, so they agree.
 */
template <class P>
[[gnu::always_inline]] inline void attend_tile_step(
    float* oh, float* att, const P* vp, std::uint32_t n,
    std::uint32_t hd, float& mx, float& sum) {
    const backend::SoftmaxTile st = backend::softmax_tile({att, n}, mx);
    if (st.scale != 1.0f) {
        for (std::uint32_t i = 0; i < hd; i += 4) {
            vst1q_f32(oh + i, vmulq_n_f32(vld1q_f32(oh + i), st.scale));
        }
    }
    sum = sum * st.scale + st.sum;
    v_run_fma(oh, att, vp, n, hd);
}

/** The one-pass attention's last step: oh[0, hd) times 1 / sum. */
[[gnu::always_inline]] inline void attend_finish(float* oh,
                                                 std::uint32_t hd,
                                                 float sum) {
    const float inv = 1.0f / sum;
    for (std::uint32_t i = 0; i < hd; i += 4) {
        vst1q_f32(oh + i, vmulq_n_f32(vld1q_f32(oh + i), inv));
    }
}

/** gqa_head in the FMA build's order (hd a multiple of 8): eight
 *  positions' scores at a time, then one value run. */
template <class KRow, class VRow>
void gqa_head_fma(const float* q, float* out, std::uint32_t h,
                  std::uint32_t hd, std::uint32_t group, std::uint32_t pos,
                  float kq_scale, const KRow& krow_at, const VRow& vrow_at) {
    thread_local std::vector<float> att_buf;
    att_buf.resize(std::size_t{pos} + 8);
    float* att = att_buf.data();
    const float* qh = q + static_cast<std::size_t>(h) * hd;
    const std::size_t kvh = static_cast<std::size_t>(h / group) * hd;
    std::uint32_t t = 0;
    for (; t + 8 <= pos + 1; t += 8) {
        kv_ptr_t<KRow> k[8];
        Lanes8x a[8];
#pragma GCC unroll 8
        for (int r = 0; r < 8; ++r) {
            k[r] = krow_at(t + r) + kvh;
            a[r] = Lanes8x{vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        }
        for (std::uint32_t i = 0; i < hd; i += 8) {
            const float32x4_t q0 = vld1q_f32(qh + i);
            const float32x4_t q1 = vld1q_f32(qh + i + 4);
#pragma GCC unroll 8
            for (int r = 0; r < 8; ++r) {
                a[r].lo = vfmaq_f32(a[r].lo, q0, kv_ld4(k[r] + i));
                a[r].hi = vfmaq_f32(a[r].hi, q1, kv_ld4(k[r] + i + 4));
            }
        }
        vst1q_f32(att + t, vmulq_n_f32(tree8x4(a[0], a[1], a[2], a[3]),
                                       kq_scale));
        vst1q_f32(att + t + 4, vmulq_n_f32(tree8x4(a[4], a[5], a[6], a[7]),
                                           kq_scale));
    }
    for (; t <= pos; ++t) {
        att[t] = tree8(dot_lanes_fma(qh, krow_at(t) + kvh, hd)) * kq_scale;
    }
    float* oh = out + static_cast<std::size_t>(h) * hd;
    for (std::uint32_t i = 0; i < hd; ++i) {
        oh[i] = 0.0f;
    }
    // The softmax and values per tile of kVTile positions, in
    // gqa_kv_block_flash's order (so decode and batch agree).
    float mx = -INFINITY, sum = 0.0f;
    kv_ptr_t<VRow> vp[kVTile];
    for (std::uint32_t tp = 0; tp <= pos; tp += kVTile) {
        const std::uint32_t m = std::min(kVTile, pos + 1 - tp);
        for (std::uint32_t r = 0; r < m; ++r) {
            vp[r] = vrow_at(tp + r) + kvh;
        }
        attend_tile_step(oh, att + tp, vp, m, hd, mx, sum);
    }
    attend_finish(oh, hd, sum);
}
#endif

/**
 * Decode attention for one query token over positions 0..pos, GQA:
 * head h of q (hd floats each) scores every position's key row of KV
 * head h / group, softmaxes, and weights the value rows into out.
 * Heads are independent, so they run across the thread pool when the
 * work is large enough; each head's arithmetic is the same either way
 * (bit-identical for every thread count).
 *
 * Call it from the forward's own thread, never from inside a pool task:
 * the pool runs one parallel_for at a time, so a nested one would wait
 * on itself.
 *
 * @param krow_at Position t -> its key row (all KV heads).
 * @param vrow_at Position t -> its value row.
 * @param min_work Multiply-adds below which the heads run inline (a
 *     pool dispatch costs more than it saves under ~64K).
 * @param isa The build (attend_isa(op)); gqa_attend_batch must get the
 *     same one for decode and prefill to agree.
 */
template <class KRow, class VRow>
void gqa_attend(const float* q, float* out, std::uint32_t n_heads,
                std::uint32_t hd, std::uint32_t group, std::uint32_t pos,
                float kq_scale, const KRow& krow_at, const VRow& vrow_at,
                std::uint64_t min_work = kAttendMinWork,
                AttendIsa isa = AttendIsa::kAuto) {
    const bool avx = attend_avx();
    const bool fma = isa == AttendIsa::kFma && hd % 8 == 0;
    // f32 rows, or (attend_f16_rows) an f16 cache's halves.
    constexpr bool f32_rows = std::is_same_v<
        std::remove_cv_t<std::remove_pointer_t<
            std::invoke_result_t<const KRow&, std::uint32_t>>>,
        float>;
    auto head = [&](std::uint32_t h) {
#if defined(__aarch64__)
        if (fma) {
            gqa_head_fma(q, out, h, hd, group, pos, kq_scale, krow_at,
                         vrow_at);
            return;
        }
#endif
        // The other builds read f32 rows only.
        if constexpr (f32_rows) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (fma) {
                gqa_head_fma(q, out, h, hd, group, pos, kq_scale, krow_at,
                             vrow_at);
                return;
            }
            if (avx) {
                gqa_head_avx(q, out, h, hd, group, pos, kq_scale, krow_at,
                             vrow_at);
                return;
            }
#endif
            (void)avx;
            (void)fma;
            gqa_head<4>(q, out, h, hd, group, pos, kq_scale, krow_at,
                        vrow_at);
        } else {
            (void)avx;
            (void)fma;
            f16_rows_unsupported();
        }
    };
    const std::size_t t = std::min<std::size_t>(mt_fanout(), n_heads);
    if (t <= 1 ||
        std::uint64_t{n_heads} * (pos + 1) * hd < min_work) {
        for (std::uint32_t h = 0; h < n_heads; ++h) {
            head(h);
        }
        return;
    }
    sys::ThreadPool::instance().parallel_for(t, [&](std::size_t c) {
        for (auto h = static_cast<std::uint32_t>(c); h < n_heads;
             h += static_cast<std::uint32_t>(t)) {
            head(h);
        }
    });
}

/**
 * gqa_head for every head of KV head g and query tokens t0 .. t1 - 1
 * (token t sees positions 0..base + t), sharing the key and value row
 * reads: each key row is loaded once and scored against every query
 * that sees it, and each group of four value rows is loaded once and
 * added into every such query's output. Each query's arithmetic is
 * gqa_head's, in its order (the same dot, softmax and four-position
 * groups from 0, then the tail one position at a time), so the result
 * is bit-identical.
 */
template <int W, class KRow, class VRow>
[[gnu::always_inline]] inline void gqa_kv_block(
    const float* q, float* out, std::size_t q_stride, std::uint32_t t0,
    std::uint32_t t1, std::uint32_t base, std::uint32_t g, std::uint32_t hd,
    std::uint32_t group, float kq_scale, const KRow& krow_at,
    const VRow& vrow_at, std::uint32_t horizon = 0) {
    const std::uint32_t nq = (t1 - t0) * group;
    // The furthest position: the block's last token's, or the horizon
    // every query sees (gqa_attend_batch).
    const std::uint32_t last = horizon != 0 ? horizon : base + t1 - 1;
    const std::size_t stride = std::size_t{last} + 1;
    thread_local std::vector<float> att_buf;
    att_buf.resize(nq * stride);
    const std::size_t kvh = std::size_t{g} * hd;
    // Query j: token t0 + j / group, head g * group + j % group; its q
    // row offset and position looked up once here, not per step (group
    // is a run-time value, so each lookup would be a division).
    thread_local std::vector<std::size_t> qoff_buf;
    thread_local std::vector<std::uint32_t> pos_buf;
    qoff_buf.resize(nq);
    pos_buf.resize(nq);
    for (std::uint32_t j = 0; j < nq; ++j) {
        qoff_buf[j] = std::size_t{t0 + j / group} * q_stride +
                      std::size_t{g * group + j % group} * hd;
        pos_buf[j] = horizon != 0 ? horizon : base + t0 + j / group;
    }
    const std::size_t* qoff = qoff_buf.data();
    const std::uint32_t* qpos = pos_buf.data();
    const auto qrow = [&](std::uint32_t j) { return qoff[j]; };
    const auto pos_of = [&](std::uint32_t j) { return qpos[j]; };
    std::uint32_t first = 0;  // the first query that sees p
    for (std::uint32_t p = 0; p <= last; ++p) {
        const float* k = krow_at(p) + kvh;
        // pos_of grows with j, so the queries that see p are a suffix,
        // and it only shrinks as p grows: from the first one on, four at
        // a time through dot4_f32_8 (the key row loaded once for four),
        // then one at a time.
        while (first < nq && p > pos_of(first)) {
            ++first;
        }
        std::uint32_t j = first;
        for (; j + 4 <= nq; j += 4) {
            const float* qs[4] = {q + qrow(j), q + qrow(j + 1),
                                  q + qrow(j + 2), q + qrow(j + 3)};
            float d[4];
            dot4_f32_8<W>(qs, k, hd, d);
            for (std::uint32_t r = 0; r < 4; ++r) {
                att_buf[(j + r) * stride + p] = d[r] * kq_scale;
            }
        }
        for (; j < nq; ++j) {
            att_buf[j * stride + p] =
                dot_f32_8<W>(q + qrow(j), k, hd) * kq_scale;
        }
    }
    for (std::uint32_t j = 0; j < nq; ++j) {
        backend::softmax_inplace(
            {att_buf.data() + j * stride, std::size_t{pos_of(j)} + 1});
        float* oh = out + qrow(j);
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] = 0.0f;
        }
    }
    for (std::uint32_t t = 0; t <= last; t += 4) {
        const float* v[4] = {};
        for (std::uint32_t s = 0; s < 4 && t + s <= last; ++s) {
            v[s] = vrow_at(t + s) + kvh;
        }
        for (std::uint32_t j = 0; j < nq; ++j) {
            const std::uint32_t pos = pos_of(j);
            if (t > pos) continue;
            const float* att = att_buf.data() + j * stride;
            float* oh = out + qrow(j);
            if (t + 4 <= pos + 1) {
                const float* v0 = v[0];
                const float* v1 = v[1];
                const float* v2 = v[2];
                const float* v3 = v[3];
                const float a0 = att[t], a1 = att[t + 1];
                const float a2 = att[t + 2], a3 = att[t + 3];
                for (std::uint32_t i = 0; i < hd; ++i) {
                    oh[i] = (((oh[i] + a0 * v0[i]) + a1 * v1[i]) +
                             a2 * v2[i]) +
                            a3 * v3[i];
                }
                continue;
            }
            // The tail: positions t .. pos, one at a time.
            for (std::uint32_t s = t; s <= pos; ++s) {
                const float* vt = v[s - t];
                const float a = att[s];
                for (std::uint32_t i = 0; i < hd; ++i) {
                    oh[i] += a * vt[i];
                }
            }
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/** @returns Lane r = lanes8_sum of a_r's lanes, by horizontal adds that
 *  pair each a_r's lanes as lanes8_sum does, so the same bits. */
[[gnu::target("avx"), gnu::always_inline]] inline __m256 tree8x8_avx(
    __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 a4, __m256 a5,
    __m256 a6, __m256 a7) {
    const __m256 g0 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1),
                                     _mm256_hadd_ps(a2, a3));
    const __m256 g1 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5),
                                     _mm256_hadd_ps(a6, a7));
    return _mm256_add_ps(_mm256_permute2f128_ps(g0, g1, 0x20),
                         _mm256_permute2f128_ps(g0, g1, 0x31));
}

/**
 * out[c .. c + 8 NV) += att[t] * vp[t][c ..] for t in [0, n), each
 * element a multiply then an add per position in position order (the
 * order gqa_kv_block's four-position groups and tail give), with the
 * NV output vectors held in registers over the n positions.
 */
template <int NV>
[[gnu::target("avx"), gnu::always_inline]] inline void v_chunk_avx(
    float* out, const float* att, const float* const* vp, std::uint32_t n,
    std::uint32_t c) {
    __m256 o[NV];
#pragma GCC unroll 8
    for (int k = 0; k < NV; ++k) {
        o[k] = _mm256_loadu_ps(out + c + 8 * k);
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        const __m256 a = _mm256_broadcast_ss(att + t);
        const float* v = vp[t] + c;
#pragma GCC unroll 8
        for (int k = 0; k < NV; ++k) {
            o[k] = _mm256_add_ps(o[k],
                                 _mm256_mul_ps(a, _mm256_loadu_ps(v + 8 * k)));
        }
    }
#pragma GCC unroll 8
    for (int k = 0; k < NV; ++k) {
        _mm256_storeu_ps(out + c + 8 * k, o[k]);
    }
}

/** v_chunk_avx over a head of hd floats (a multiple of 8). */
[[gnu::target("avx")]] inline void v_run_avx(float* out, const float* att,
                                             const float* const* vp,
                                             std::uint32_t n,
                                             std::uint32_t hd) {
    std::uint32_t c = 0;
    for (; c + 64 <= hd; c += 64) {
        v_chunk_avx<8>(out, att, vp, n, c);
    }
    switch ((hd - c) / 8) {
        case 1: v_chunk_avx<1>(out, att, vp, n, c); break;
        case 2: v_chunk_avx<2>(out, att, vp, n, c); break;
        case 3: v_chunk_avx<3>(out, att, vp, n, c); break;
        case 4: v_chunk_avx<4>(out, att, vp, n, c); break;
        case 5: v_chunk_avx<5>(out, att, vp, n, c); break;
        case 6: v_chunk_avx<6>(out, att, vp, n, c); break;
        case 7: v_chunk_avx<7>(out, att, vp, n, c); break;
        default: break;
    }
}

/**
 * gqa_kv_block's 8-wide build, compiled for AVX (see gqa_head_avx), with
 * gqa_kv_block<8>'s bits. For hd a multiple of 8 it takes the FMA
 * build's layout with a multiply and an add in place of each FMA: per
 * key row, eight queries' scores at a time (the row loaded once for the
 * eight; each lane's chain and the lanes8_sum tree as dot_f32_8's), then
 * the value rows in tiles of kVTile positions, each query's output in
 * registers over a tile (the same per-position adds in order). Other
 * head sizes run gqa_kv_block<8>.
 */
template <class KRow, class VRow>
[[gnu::target("avx")]] void gqa_kv_block_avx(
    const float* q, float* out, std::size_t q_stride, std::uint32_t t0,
    std::uint32_t t1, std::uint32_t base, std::uint32_t g, std::uint32_t hd,
    std::uint32_t group, float kq_scale, const KRow& krow_at,
    const VRow& vrow_at, std::uint32_t horizon = 0) {
    if (hd % 8 != 0) {
        gqa_kv_block<8>(q, out, q_stride, t0, t1, base, g, hd, group,
                        kq_scale, krow_at, vrow_at, horizon);
        return;
    }
    const std::uint32_t nq = (t1 - t0) * group;
    const std::uint32_t last = horizon != 0 ? horizon : base + t1 - 1;
    const std::size_t stride = std::size_t{last} + 1;
    thread_local std::vector<float> att_buf;
    att_buf.resize(nq * stride);
    const std::size_t kvh = std::size_t{g} * hd;
    // Query j: token t0 + j / group, head g * group + j % group; its q
    // row and position looked up once here, not per step (a division).
    thread_local std::vector<const float*> qp_buf;
    thread_local std::vector<std::uint32_t> pos_buf;
    qp_buf.resize(nq);
    pos_buf.resize(nq);
    for (std::uint32_t j = 0; j < nq; ++j) {
        qp_buf[j] = q + std::size_t{t0 + j / group} * q_stride +
                    std::size_t{g * group + j % group} * hd;
        pos_buf[j] = horizon != 0 ? horizon : base + t0 + j / group;
    }
    const float* const* qp = qp_buf.data();
    const std::uint32_t* qpos = pos_buf.data();
    std::uint32_t first = 0;  // the first query that sees p
    for (std::uint32_t p = 0; p <= last; ++p) {
        const float* k = krow_at(p) + kvh;
        // The queries that see p are a suffix (qpos grows with j), and
        // it only shrinks as p grows.
        while (first < nq && p > qpos[first]) {
            ++first;
        }
        std::uint32_t j = first;
        for (; j + 8 <= nq; j += 8) {
            // Unrolled, so the eight accumulators stay in registers.
            const float* const* qj = qp + j;
            __m256 a[8];
#pragma GCC unroll 8
            for (int r = 0; r < 8; ++r) {
                a[r] = _mm256_setzero_ps();
            }
            for (std::uint32_t i = 0; i < hd; i += 8) {
                const __m256 kv = _mm256_loadu_ps(k + i);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r) {
                    a[r] = _mm256_add_ps(
                        a[r], _mm256_mul_ps(_mm256_loadu_ps(qj[r] + i), kv));
                }
            }
            alignas(32) float d[8];
            _mm256_store_ps(d, tree8x8_avx(a[0], a[1], a[2], a[3], a[4],
                                           a[5], a[6], a[7]));
            for (int r = 0; r < 8; ++r) {
                att_buf[(j + r) * stride + p] = d[r] * kq_scale;
            }
        }
        for (; j < nq; ++j) {
            att_buf[j * stride + p] = dot_f32_8<8>(qp[j], k, hd) * kq_scale;
        }
    }
    for (std::uint32_t j = 0; j < nq; ++j) {
        backend::softmax_inplace(
            {att_buf.data() + j * stride, std::size_t{qpos[j]} + 1});
        float* oh = out + (qp[j] - q);
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] = 0.0f;
        }
    }
    const float* vp[kVTile];
    for (std::uint32_t tp = 0; tp <= last; tp += kVTile) {
        const std::uint32_t m = std::min(kVTile, last + 1 - tp);
        for (std::uint32_t r = 0; r < m; ++r) {
            vp[r] = vrow_at(tp + r) + kvh;
        }
        for (std::uint32_t j = 0; j < nq; ++j) {
            const std::uint32_t pos = qpos[j];
            if (tp > pos) {
                continue;
            }
            v_run_avx(out + (qp[j] - q), att_buf.data() + j * stride + tp, vp,
                      std::min(m, pos + 1 - tp), hd);
        }
    }
}

/**
 * gqa_kv_block in the FMA build's order (hd a multiple of 8), so each
 * query gets gqa_head_fma's bits: per key row, eight queries' scores
 * at a time (the row loaded once for the eight); then the value runs
 * in tiles of 64 positions, every query of the block over a tile while
 * its value rows stay in L1.
 */
template <class KRow, class VRow>
[[gnu::target("avx2,fma")]] void gqa_kv_block_fma(
    const float* q, float* out, std::size_t q_stride, std::uint32_t t0,
    std::uint32_t t1, std::uint32_t base, std::uint32_t g, std::uint32_t hd,
    std::uint32_t group, float kq_scale, const KRow& krow_at,
    const VRow& vrow_at, std::uint32_t horizon = 0) {
    const std::uint32_t nq = (t1 - t0) * group;
    const std::uint32_t last = horizon != 0 ? horizon : base + t1 - 1;
    const std::size_t stride = std::size_t{last} + 1;
    thread_local std::vector<float> att_buf;
    att_buf.resize(nq * stride);
    const std::size_t kvh = std::size_t{g} * hd;
    // Query j: token t0 + j / group, head g * group + j % group; its q
    // row and position looked up once here, not per step (a division).
    thread_local std::vector<const float*> qp_buf;
    thread_local std::vector<std::uint32_t> pos_buf;
    qp_buf.resize(nq);
    pos_buf.resize(nq);
    for (std::uint32_t j = 0; j < nq; ++j) {
        qp_buf[j] = q + std::size_t{t0 + j / group} * q_stride +
                    std::size_t{g * group + j % group} * hd;
        pos_buf[j] = horizon != 0 ? horizon : base + t0 + j / group;
    }
    const float* const* qp = qp_buf.data();
    const auto qrow = [&](std::uint32_t j) { return qp[j]; };
    const auto pos_of = [&](std::uint32_t j) { return pos_buf[j]; };
    const __m256 scale = _mm256_set1_ps(kq_scale);
    std::uint32_t first = 0;  // the first query that sees p
    for (std::uint32_t p = 0; p <= last; ++p) {
        const float* k = krow_at(p) + kvh;
        // The queries that see p are a suffix (pos_of grows with j), and
        // it only shrinks as p grows.
        while (first < nq && p > pos_of(first)) {
            ++first;
        }
        std::uint32_t j = first;
        for (; j + 8 <= nq; j += 8) {
            // Unrolled, so the eight accumulators stay in registers (a
            // rolled loop indexes the array in memory).
            const float* const* qj = qp + j;
            __m256 a[8];
#pragma GCC unroll 8
            for (int r = 0; r < 8; ++r) {
                a[r] = _mm256_setzero_ps();
            }
            for (std::uint32_t i = 0; i < hd; i += 8) {
                const __m256 kv = _mm256_loadu_ps(k + i);
#pragma GCC unroll 8
                for (int r = 0; r < 8; ++r) {
                    a[r] = _mm256_fmadd_ps(_mm256_loadu_ps(qj[r] + i), kv,
                                           a[r]);
                }
            }
            alignas(32) float d[8];
            _mm256_store_ps(d, _mm256_mul_ps(tree8x8(a[0], a[1], a[2], a[3],
                                                     a[4], a[5], a[6], a[7]),
                                             scale));
            for (int r = 0; r < 8; ++r) {
                att_buf[(j + r) * stride + p] = d[r];
            }
        }
        for (; j < nq; ++j) {
            att_buf[j * stride + p] =
                tree8(dot_lanes_fma(qrow(j), k, hd)) * kq_scale;
        }
    }
    for (std::uint32_t j = 0; j < nq; ++j) {
        backend::softmax_inplace(
            {att_buf.data() + j * stride, std::size_t{pos_of(j)} + 1});
        float* oh = out + (qrow(j) - q);
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] = 0.0f;
        }
    }
    const float* vp[kVTile];
    for (std::uint32_t tp = 0; tp <= last; tp += kVTile) {
        const std::uint32_t m = std::min(kVTile, last + 1 - tp);
        for (std::uint32_t r = 0; r < m; ++r) {
            vp[r] = vrow_at(tp + r) + kvh;
        }
        for (std::uint32_t j = 0; j < nq; ++j) {
            const std::uint32_t pos = pos_of(j);
            if (tp > pos) {
                continue;
            }
            v_run_fma(out + (qrow(j) - q), att_buf.data() + j * stride + tp,
                      vp, std::min(m, pos + 1 - tp), hd);
        }
    }
}
#endif

#if defined(__aarch64__)
/**
 * gqa_kv_block in the NEON FMA build's order (hd a multiple of 8), in
 * one pass over the positions (i#1349), so each query gets
 * gqa_head_fma's bits: per tile of kVTile positions, the block's scores
 * into a tile buffer (each key row loaded once for eight queries), then
 * per query attend_tile_step (the online softmax and the tile's values,
 * while its value rows are in L1); attend_finish divides by the sum. No
 * scores buffer over all positions and no separate softmax pass.
 */
template <class KRow, class VRow>
void gqa_kv_block_fma(const float* q, float* out, std::size_t q_stride,
                      std::uint32_t t0, std::uint32_t t1, std::uint32_t base,
                      std::uint32_t g, std::uint32_t hd, std::uint32_t group,
                      float kq_scale, const KRow& krow_at,
                      const VRow& vrow_at, std::uint32_t horizon = 0) {
    const std::uint32_t nq = (t1 - t0) * group;
    const std::uint32_t last = horizon != 0 ? horizon : base + t1 - 1;
    const std::size_t kvh = std::size_t{g} * hd;
    thread_local std::vector<float> att_buf;  // [nq][kVTile]
    thread_local std::vector<const float*> qp_buf;
    thread_local std::vector<std::uint32_t> pos_buf;
    thread_local std::vector<float> mx_buf, sum_buf;
    att_buf.resize(std::size_t{nq} * kVTile);
    qp_buf.resize(nq);
    pos_buf.resize(nq);
    mx_buf.assign(nq, -INFINITY);
    sum_buf.assign(nq, 0.0f);
    for (std::uint32_t j = 0; j < nq; ++j) {
        qp_buf[j] = q + std::size_t{t0 + j / group} * q_stride +
                    std::size_t{g * group + j % group} * hd;
        pos_buf[j] = horizon != 0 ? horizon : base + t0 + j / group;
        float* oh = out + (qp_buf[j] - q);
        for (std::uint32_t i = 0; i < hd; ++i) {
            oh[i] = 0.0f;
        }
    }
    const float* const* qp = qp_buf.data();
    float* const att = att_buf.data();
    std::uint32_t first = 0;  // the first query that sees p
    // f16, q8 and q4 rows (i#1368, i#1376) are decoded once a tile into
    // kt / vt, this KV head's slice only, and read as floats: a block's
    // queries would decode each element again otherwise. The same
    // values, so the same bits; f32 rows are read in place.
    constexpr bool tile_decode = kv_row_decoded_v<kv_ptr_t<KRow>>;
    using KP = std::conditional_t<tile_decode, const float*,
                                  kv_ptr_t<KRow>>;
    using VP = std::conditional_t<tile_decode, const float*,
                                  kv_ptr_t<VRow>>;
    thread_local std::vector<float> kt_buf, vt_buf;
    if constexpr (tile_decode) {
        kt_buf.resize(std::size_t{kVTile} * hd);
        vt_buf.resize(kt_buf.size());
    }
    VP vp[kVTile];
    for (std::uint32_t tp = 0; tp <= last; tp += kVTile) {
        const std::uint32_t m = std::min(kVTile, last + 1 - tp);
        // The tile's key and value rows, and per position the first query
        // that sees it.
        KP kr[kVTile];
        std::uint32_t fr[kVTile];
        for (std::uint32_t r = 0; r < m; ++r) {
            const std::uint32_t p = tp + r;
            if constexpr (tile_decode) {
                float* const kd = kt_buf.data() + std::size_t{r} * hd;
                float* const vd = vt_buf.data() + std::size_t{r} * hd;
                const auto ks = krow_at(p) + kvh;
                const auto vs = vrow_at(p) + kvh;
                for (std::uint32_t i = 0; i < hd; i += 4) {
                    vst1q_f32(kd + i, kv_ld4(ks + i));
                    vst1q_f32(vd + i, kv_ld4(vs + i));
                }
                kr[r] = kd;
                vp[r] = vd;
            } else {
                kr[r] = krow_at(p) + kvh;
                vp[r] = vrow_at(p) + kvh;
            }
            // The queries that see p are a suffix, which only shrinks
            // as p grows.
            while (first < nq && p > pos_buf[first]) {
                ++first;
            }
            fr[r] = first;
        }
        // Scores two positions at a time for 4 queries (i#1413): each q
        // and k load feeds two FMAs (8 queries x 1 position loaded about
        // as many vectors as it multiplied). Per (query, position) the
        // same lanes and tree, so the same bits. A query that does not
        // see the second position gets a score there that nothing reads:
        // its softmax step stops at its own position.
        std::uint32_t r = 0;
        for (; r + 2 <= m; r += 2) {
            const KP ka = kr[r];
            const KP kb = kr[r + 1];
            std::uint32_t j = fr[r];
            for (; j + 4 <= nq; j += 4) {
                const float* const* qj = qp + j;
                Lanes8x a[4];
                Lanes8x b[4];
#pragma GCC unroll 4
                for (int s = 0; s < 4; ++s) {
                    a[s] = Lanes8x{vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                    b[s] = a[s];
                }
                for (std::uint32_t i = 0; i < hd; i += 8) {
                    const float32x4_t ka0 = kv_ld4(ka + i);
                    const float32x4_t ka1 = kv_ld4(ka + i + 4);
                    const float32x4_t kb0 = kv_ld4(kb + i);
                    const float32x4_t kb1 = kv_ld4(kb + i + 4);
#pragma GCC unroll 4
                    for (int s = 0; s < 4; ++s) {
                        const float32x4_t q0 = vld1q_f32(qj[s] + i);
                        const float32x4_t q1 = vld1q_f32(qj[s] + i + 4);
                        a[s].lo = vfmaq_f32(a[s].lo, q0, ka0);
                        a[s].hi = vfmaq_f32(a[s].hi, q1, ka1);
                        b[s].lo = vfmaq_f32(b[s].lo, q0, kb0);
                        b[s].hi = vfmaq_f32(b[s].hi, q1, kb1);
                    }
                }
                float da[4];
                float db[4];
                vst1q_f32(da, vmulq_n_f32(tree8x4(a[0], a[1], a[2], a[3]),
                                          kq_scale));
                vst1q_f32(db, vmulq_n_f32(tree8x4(b[0], b[1], b[2], b[3]),
                                          kq_scale));
                for (int s = 0; s < 4; ++s) {
                    att[(j + s) * std::size_t{kVTile} + r] = da[s];
                    att[(j + s) * std::size_t{kVTile} + r + 1] = db[s];
                }
            }
            for (; j < nq; ++j) {
                att[j * std::size_t{kVTile} + r] =
                    tree8(dot_lanes_fma(qp[j], ka, hd)) * kq_scale;
                att[j * std::size_t{kVTile} + r + 1] =
                    tree8(dot_lanes_fma(qp[j], kb, hd)) * kq_scale;
            }
        }
        // An odd last position: 8 queries at a time, as before.
        for (; r < m; ++r) {
            const KP k = kr[r];
            std::uint32_t j = fr[r];
            for (; j + 8 <= nq; j += 8) {
                const float* const* qj = qp + j;
                Lanes8x a[8];
#pragma GCC unroll 8
                for (int s = 0; s < 8; ++s) {
                    a[s] = Lanes8x{vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                }
                for (std::uint32_t i = 0; i < hd; i += 8) {
                    const float32x4_t k0 = kv_ld4(k + i);
                    const float32x4_t k1 = kv_ld4(k + i + 4);
#pragma GCC unroll 8
                    for (int s = 0; s < 8; ++s) {
                        a[s].lo =
                            vfmaq_f32(a[s].lo, vld1q_f32(qj[s] + i), k0);
                        a[s].hi =
                            vfmaq_f32(a[s].hi, vld1q_f32(qj[s] + i + 4), k1);
                    }
                }
                float d[8];
                vst1q_f32(d, vmulq_n_f32(tree8x4(a[0], a[1], a[2], a[3]),
                                         kq_scale));
                vst1q_f32(d + 4, vmulq_n_f32(
                                     tree8x4(a[4], a[5], a[6], a[7]),
                                     kq_scale));
                for (int s = 0; s < 8; ++s) {
                    att[(j + s) * std::size_t{kVTile} + r] = d[s];
                }
            }
            for (; j < nq; ++j) {
                att[j * std::size_t{kVTile} + r] =
                    tree8(dot_lanes_fma(qp[j], k, hd)) * kq_scale;
            }
        }
        // Each query that sees the tile: its softmax step over the
        // positions it sees, then their values.
        for (std::uint32_t j = 0; j < nq; ++j) {
            const std::uint32_t pos = pos_buf[j];
            if (tp > pos) {
                continue;
            }
            attend_tile_step(out + (qp[j] - q), att + j * std::size_t{kVTile},
                             vp, std::min(m, pos + 1 - tp), hd, mx_buf[j],
                             sum_buf[j]);
        }
    }
    for (std::uint32_t j = 0; j < nq; ++j) {
        attend_finish(out + (qp[j] - q), hd, sum_buf[j]);
    }
}
#endif

/**
 * gqa_attend for n query tokens at positions base .. base + n - 1 in
 * one pool dispatch: token t's q row is q + t * q_stride, its output
 * row out + t * q_stride, and it sees positions 0..base + t, whose key
 * and value rows must all be stored. Each task is one KV head and a
 * block of tokens (gqa_kv_block), so a key or value row is read once
 * for all the block's queries of that head, not once per query. The
 * result is bit-identical to n gqa_attend calls with the same isa.
 * Same threading rule as gqa_attend.
 *
 * @param horizon 0: causal, as above. Otherwise every token sees
 *     positions 0..horizon (a bidirectional chunk, i#1494), the same
 *     bits as n calls with n = 1 and base = horizon.
 */
template <class KRow, class VRow>
void gqa_attend_batch(const float* q, float* out, std::size_t q_stride,
                      std::uint32_t n, std::uint32_t base,
                      std::uint32_t n_heads, std::uint32_t hd,
                      std::uint32_t group, float kq_scale,
                      const KRow& krow_at, const VRow& vrow_at,
                      AttendIsa isa = AttendIsa::kAuto,
                      std::uint32_t horizon = 0) {
    // f32 rows, or (attend_f16_rows) an f16 cache's halves.
    constexpr bool f32_rows = std::is_same_v<
        std::remove_cv_t<std::remove_pointer_t<
            std::invoke_result_t<const KRow&, std::uint32_t>>>,
        float>;
    // Query tokens per task: at most kMaxBlock, few enough that every
    // pool thread gets a task (a short chunk, a speculative verify), and
    // few enough at long context that a task's scores (tokens x group x
    // positions floats, thread_local) stay under about 4 MB. Each task
    // reads its KV head's whole K and V history, so larger blocks read
    // it fewer times (i#701: 8 to 32 tokens). The block size changes no
    // query's arithmetic.
    constexpr std::uint64_t kMaxBlock = 32;
    constexpr std::uint64_t kMaxScores = std::uint64_t{1} << 20;
    const std::uint32_t n_kv = n_heads / group;
    const std::uint64_t per_token = std::uint64_t{group} * (base + n);
    const std::uint64_t fan = std::max<std::size_t>(mt_fanout(), 1);
    // ceil(fan / n_kv) blocks per KV head give every thread a task.
    const std::uint64_t by_threads =
        std::uint64_t{n} / ((fan + n_kv - 1) / n_kv);
    const std::uint64_t by_memory =
        kMaxScores / std::max<std::uint64_t>(per_token, 1);
    const auto block = static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(std::min(by_threads, by_memory), 1,
                                  kMaxBlock));
    const std::uint32_t n_blocks = (n + block - 1) / block;
    const std::size_t items = std::size_t{n_kv} * n_blocks;
    const std::size_t t = std::min<std::size_t>(mt_fanout(), items);
    const bool avx = attend_avx();
    const bool fma = isa == AttendIsa::kFma && hd % 8 == 0;
    auto item = [&](std::size_t i) {
        const auto g = static_cast<std::uint32_t>(i % n_kv);
        const auto b = static_cast<std::uint32_t>(i / n_kv);
        const std::uint32_t t0 = b * block;
#if defined(__aarch64__)
        if (fma) {
            gqa_kv_block_fma(q, out, q_stride, t0, std::min(n, t0 + block),
                             base, g, hd, group, kq_scale, krow_at, vrow_at,
                             horizon);
            return;
        }
#endif
        // The other builds read f32 rows only; f16 rows come only with
        // the NEON FMA build (attend_f16_rows).
        if constexpr (f32_rows) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (fma) {
                gqa_kv_block_fma(q, out, q_stride, t0,
                                 std::min(n, t0 + block), base, g, hd, group,
                                 kq_scale, krow_at, vrow_at, horizon);
                return;
            }
            if (avx) {
                gqa_kv_block_avx(q, out, q_stride, t0,
                                 std::min(n, t0 + block), base, g, hd, group,
                                 kq_scale, krow_at, vrow_at, horizon);
                return;
            }
#endif
            (void)avx;
            (void)fma;
            gqa_kv_block<4>(q, out, q_stride, t0, std::min(n, t0 + block),
                            base, g, hd, group, kq_scale, krow_at, vrow_at,
                            horizon);
        } else {
            (void)avx;
            (void)fma;
            f16_rows_unsupported();
        }
    };
    if (t <= 1) {
        for (std::size_t i = 0; i < items; ++i) {
            item(i);
        }
        return;
    }
    sys::ThreadPool::instance().parallel_for(t, [&](std::size_t c) {
        for (std::size_t i = c; i < items; i += t) {
            item(i);
        }
    });
}

/**
 * GQA attention on the backend's device KV mirror (i#466) for n queries
 * of seq at positions base .. base + n - 1, laid out as gqa_attend_batch
 * lays them out. Their K and V rows must be synced to the mirror first.
 *
 * @returns false when the cache has no mirror, the backend no kv_attend,
 *     or the device call fails; the caller then attends on the host.
 */
inline bool device_gqa_attend(const backend::Ops& op,
                              const kv::PagedKvCache& cache,
                              const kv::PagedKvCache::Seq& seq,
                              std::uint32_t layer, const Hparams& hp,
                              std::uint32_t base, std::uint32_t n,
                              const float* q, float* out,
                              std::size_t q_stride) {
    if (op.kv_attend == nullptr || cache.mirror_data() == nullptr) {
        return false;
    }
    backend::KvAttend a;
    a.mirror = cache.mirror_data();
    a.half = cache.mirror_half();
    a.blocks = seq.blocks.data();
    a.n_blocks = static_cast<std::uint32_t>(seq.blocks.size());
    a.block_stride = cache.block_floats();
    a.layer_off = cache.layer_offset(layer);
    a.v_off = cache.layer_floats() / 2;
    a.block_tokens = cache.geometry().block_tokens;
    a.n_heads = hp.n_heads;
    a.n_kv_heads = hp.n_kv_heads;
    a.head_dim = hp.head_dim;
    a.kq_scale = hp.kq_scale;
    a.n_q = n;
    a.base = base;
    a.q = q;
    a.out = out;
    a.q_stride = q_stride;
    return op.kv_attend(a);
}

/**
 * device_gqa_attend for n queries of n DIFFERENT sequences (batch
 * decode): query t is at position pos[t] of *seqs[t], with its q row at
 * q + t * q_stride and its output at out + t * q_stride. Gives each query
 * the same bits as a device_gqa_attend call of its own.
 *
 * @returns false as device_gqa_attend does; the caller then attends on
 *     the host.
 */
inline bool device_gqa_attend_seqs(
    const backend::Ops& op, const kv::PagedKvCache& cache,
    std::span<kv::PagedKvCache::Seq* const> seqs, std::uint32_t layer,
    const Hparams& hp, std::span<const std::uint32_t> pos, const float* q,
    float* out, std::size_t q_stride) {
    if (op.kv_attend == nullptr || cache.mirror_data() == nullptr) {
        return false;
    }
    const auto n = static_cast<std::uint32_t>(seqs.size());
    // The sequences' block tables, one after another.
    std::vector<std::uint32_t> blocks, table(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        table[t] = static_cast<std::uint32_t>(blocks.size());
        blocks.insert(blocks.end(), seqs[t]->blocks.begin(),
                      seqs[t]->blocks.end());
    }
    backend::KvAttend a;
    a.mirror = cache.mirror_data();
    a.half = cache.mirror_half();
    a.blocks = blocks.data();
    a.n_blocks = static_cast<std::uint32_t>(blocks.size());
    a.block_stride = cache.block_floats();
    a.layer_off = cache.layer_offset(layer);
    a.v_off = cache.layer_floats() / 2;
    a.block_tokens = cache.geometry().block_tokens;
    a.n_heads = hp.n_heads;
    a.n_kv_heads = hp.n_kv_heads;
    a.head_dim = hp.head_dim;
    a.kq_scale = hp.kq_scale;
    a.n_q = n;
    a.q_pos = pos.data();
    a.q_table = table.data();
    a.q = q;
    a.out = out;
    a.q_stride = q_stride;
    return op.kv_attend(a);
}

}  // namespace locus::model
