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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "iq_grids.h"
#include "locus/backend/mxfp4.hpp"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), \
                             apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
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

/** @returns The sum of the eight int32 lanes of v. */
inline std::int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// F32 and BF16 rows against f32 activations (i#1276). One kernel per
// type for kT tokens: per 8 weights one FMA into each token's eight
// float sums, a horizontal sum, then the tail in index order. kT = 1 is
// the one-token matvec and the batch runs kT = 4 over the same steps,
// so a batch gives the one-token bits.

/** F32 weights w[i..i+7]. */
struct F32Row {
    const float* w;
    __m256 at(std::size_t i) const { return _mm256_loadu_ps(w + i); }
    float one(std::size_t i) const { return w[i]; }
};

/** BF16 weights w[i..i+7], widened exactly (a bf16 is the top half of
 *  an f32). */
struct BF16Row {
    const std::uint16_t* w;
    __m256 at(std::size_t i) const {
        const __m128i v =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
    }
    float one(std::size_t i) const {
        const std::uint32_t u = static_cast<std::uint32_t>(w[i]) << 16;
        float f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }
};

/** F16 weights w[i..i+7], widened by F16C (exact, as f16_to_f32 is for
 *  the tail: every f16 is an f32, subnormals and inf / NaN included;
 *  i#1277). */
struct F16Row {
    const std::uint16_t* w;
    __m256 at(std::size_t i) const {
        return _mm256_cvtph_ps(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    }
    float one(std::size_t i) const { return f16_to_f32(w[i]); }
};

/**
 * One row against kT tokens x[0..kT-1] (n floats each): out[k]. Each
 * token keeps two FMA chains (weights 16j..16j+7 in one, 16j+8..16j+15
 * in the other; a last group of 8 in the first), so one token does not
 * wait on a single chain's FMA latency.
 */
template <int kT, class Row>
void dot_rows(const Row& row, const float* const* x, std::size_t n,
              float* out) {
    __m256 acc[kT], acc2[kT];
    for (int k = 0; k < kT; ++k) {
        acc[k] = _mm256_setzero_ps();
        acc2[k] = _mm256_setzero_ps();
    }
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = row.at(i);
        const __m256 w1 = row.at(i + 8);
        for (int k = 0; k < kT; ++k) {
            acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[k] + i), acc[k]);
            acc2[k] =
                _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[k] + i + 8), acc2[k]);
        }
    }
    if (i + 8 <= n) {
        const __m256 wv = row.at(i);
        for (int k = 0; k < kT; ++k) {
            acc[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x[k] + i), acc[k]);
        }
        i += 8;
    }
    for (int k = 0; k < kT; ++k) {
        float s = hsum(_mm256_add_ps(acc[k], acc2[k]));
        for (std::size_t j = i; j < n; ++j) {
            s += row.one(j) * x[k][j];
        }
        out[k] = s;
    }
}

/** The row at r of an F32 or BF16 matrix. */
template <class Row>
Row row_at(const Mat& w, std::uint32_t r) {
    using T = std::remove_cvref_t<decltype(*Row{}.w)>;
    return Row{reinterpret_cast<const T*>(w.data) +
               std::size_t{r} * w.cols};
}

/** Weight bytes a row block of the batch holds: half of a 256 KiB L2,
 *  so the block stays there while the tokens pass (as sse4's). */
constexpr std::size_t kRowBlockBytes = std::size_t{128} << 10;

/**
 * The F32 / BF16 batch: rows in blocks of about kRowBlockBytes, and over
 * each block every token, 4 at a time (the last ones one at a time).
 * out is row-major (out[r * n + t]).
 */
template <class Row>
void batch_rows(const Mat& w, const float* xb, float* out,
                std::uint32_t n) {
    const std::size_t cols = w.cols;
    const std::size_t row_bytes = cols * sizeof(*Row{}.w);
    const auto block = static_cast<std::uint32_t>(std::clamp<std::size_t>(
        kRowBlockBytes / std::max<std::size_t>(row_bytes, 1), 4,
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
                dot_rows<4>(row_at<Row>(w, r), x, cols, o);
                for (int k = 0; k < 4; ++k) {
                    out[std::size_t{r} * n + t + k] = o[k];
                }
            }
        }
        for (; t < n; ++t) {
            const float* const x[1] = {xb + t * cols};
            for (std::uint32_t r = r0; r < r1; ++r) {
                dot_rows<1>(row_at<Row>(w, r), x, cols,
                            out + std::size_t{r} * n + t);
            }
        }
    }
}

// Block-32 weights (Q8_0, Q4_0, IQ4_NL, Q5_0) against a Q8_0
// activation. A decoder turns one block into its 32 weights in one
// vector, weight k in byte k (the activation's order): signed int8
// (kOff 0), or unsigned with the type's offset kOff not yet taken off
// (Q4_0, Q5_0). The kernels below take eight rows a group, row l in
// int32 lane l, so one convert and one FMA per (group, token, block)
// serve eight rows and no horizontal sum ends a row. Each lane takes
// the same steps whatever its group, tile or batch size, so a row gets
// the same bits alone or in a batch.

/** Q8_0 (34 B blocks): the int8 weights after the f16 scale. */
struct DecQ8_0 {
    static constexpr std::size_t kBlk = 34;
    static constexpr int kOff = 0;
    __m256i operator()(const std::byte* blk) const {
        return _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(blk + 2));
    }
};

/** @returns The 32 nibbles of an 18 B block's quants at blk + 2:
 *  weights 0-15 the low nibbles, 16-31 the high ones. */
inline __m256i nibbles32(const std::byte* blk) {
    const __m128i b =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(b, 4), b),
                            _mm256_set1_epi8(0x0f));
}

/** Q4_0 (18 B blocks): the nibbles, unsigned; the weight is q - 8. */
struct DecQ4_0 {
    static constexpr std::size_t kBlk = 18;
    static constexpr int kOff = 8;
    /** Products a maddubs pair sum may add in int16: 8 * 2 * 15 * 127
     *  = 30480. */
    static constexpr int kGroup = 8;
    __m256i operator()(const std::byte* blk) const {
        return nibbles32(blk);
    }
};

/** IQ4_NL (18 B blocks): the nibbles through kvalues_iq4nl, as scalar
 *  unpack_block32. */
struct DecIQ4NL {
    static constexpr std::size_t kBlk = 18;
    static constexpr int kOff = 0;
    __m256i operator()(const std::byte* blk) const {
        const __m128i t = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(kvalues_iq4nl));
        return _mm256_shuffle_epi8(_mm256_set_m128i(t, t), nibbles32(blk));
    }
};

/** MXFP4 (17 B blocks, mxfp4.hpp): the codes at blk + 1 through the
 *  doubled E2M1 table, as scalar unpack_block32; the scale is the E8M0
 *  byte at blk (kE8M0), not an f16. */
struct DecMXFP4 {
    static constexpr std::size_t kBlk = kMxfp4BlockBytes;
    static constexpr int kOff = 0;
    static constexpr bool kE8M0 = true;
    __m256i operator()(const std::byte* blk) const {
        const __m128i b =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m256i nib =
            _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(b, 4), b),
                             _mm256_set1_epi8(0x0f));
        const __m128i t = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(kMxfp4Values));
        return _mm256_shuffle_epi8(_mm256_set_m128i(t, t), nib);
    }
};

/** Whether Dec's scale is an E8M0 byte (MXFP4) rather than an f16. */
template <class Dec>
constexpr bool kE8M0Scale = requires { Dec::kE8M0; };

/** Q5_0 (22 B blocks): nibble k as Q4_0's, bit k of the 32-bit qh as
 *  its fifth bit, unsigned; the weight is q - 16. */
struct DecQ5_0 {
    static constexpr std::size_t kBlk = 22;
    static constexpr int kOff = 16;
    /** 4 * 2 * 31 * 127 = 31496 fits int16. */
    static constexpr int kGroup = 4;
    __m256i operator()(const std::byte* blk) const {
        std::uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        // Byte k of rep is byte k / 8 of qh; the mask keeps bit k % 8.
        const __m256i rep = _mm256_shuffle_epi8(
            _mm256_set1_epi32(static_cast<int>(qh)),
            _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202,
                              0x0101010101010101, 0));
        const __m256i bit = _mm256_set1_epi64x(
            static_cast<long long>(0x8040201008040201ull));
        const __m256i high = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit), bit),
            _mm256_set1_epi8(0x10));
        return _mm256_or_si256(nibbles32(blk + 4), high);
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
 * One block of an eight-row group, as packed: w[j] holds word j
 * (weights 4 j .. 4 j + 3) of row l in int32 lane l, d row l's scale
 * in lane l (llama.cpp's block_q4_0x8 order, built per call here).
 */
struct Grp32 {
    __m256i w[8];
    __m256 d;
};

/** Transposes eight vectors of eight int32 words: o[j] lane l = u[l]
 *  lane j. */
inline void transpose8x32(const __m256i* u, __m256i* o) {
    const __m256i t0 = _mm256_unpacklo_epi32(u[0], u[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(u[0], u[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(u[2], u[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(u[2], u[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(u[4], u[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(u[4], u[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(u[6], u[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(u[6], u[7]);
    // s[j] (j < 4) holds word j of rows 0-3 in its low half and word
    // j + 4 of rows 0-3 in its high half; s[j + 4] the same of rows 4-7.
    const __m256i s[8] = {
        _mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2),
        _mm256_unpacklo_epi64(t1, t3), _mm256_unpackhi_epi64(t1, t3),
        _mm256_unpacklo_epi64(t4, t6), _mm256_unpackhi_epi64(t4, t6),
        _mm256_unpacklo_epi64(t5, t7), _mm256_unpackhi_epi64(t5, t7),
    };
    for (int j = 0; j < 4; ++j) {
        o[j] = _mm256_permute2x128_si256(s[j], s[j + 4], 0x20);
        o[j + 4] = _mm256_permute2x128_si256(s[j], s[j + 4], 0x31);
    }
}

/**
 * Packs rows r0 .. r0 + 7 of a block-32 w into g[0 .. nb): a row past
 * the last repeats the last (its lane is never stored).
 */
template <class Dec>
void pack_group32(const Mat& w, std::uint32_t r0, const Dec& dec,
                  Grp32* g) {
    const std::size_t nb = w.cols / 32;
    const std::size_t rb = nb * Dec::kBlk;
    const std::byte* row[8];
    for (std::uint32_t l = 0; l < 8; ++l) {
        row[l] = w.data + std::min(r0 + l, w.rows - 1) * rb;
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i u[8];
        alignas(32) float e[8];
        alignas(16) std::uint16_t h[8];
        for (int l = 0; l < 8; ++l) {
            const std::byte* blk = row[l] + b * Dec::kBlk;
            u[l] = dec(blk);
            if constexpr (kE8M0Scale<Dec>) {
                e[l] = mxfp4_scale(static_cast<std::uint8_t>(blk[0]));
            } else {
                h[l] = load_u16(blk);
            }
        }
        transpose8x32(u, g[b].w);
        if constexpr (kE8M0Scale<Dec>) {
            g[b].d = _mm256_load_ps(e);
        } else {
            // F16C: exact, as f16_to_f32.
            g[b].d = _mm256_cvtph_ps(
                _mm_load_si128(reinterpret_cast<const __m128i*>(h)));
        }
    }
}

/** @returns The int32 word at p in all eight lanes. */
inline __m256i bcast_word(const std::int8_t* p) {
    std::int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

/**
 * A packed eight-row group (g, nb blocks) against kT tokens' Q8_0
 * activations (token t: scales xd[t], quants xq[t]). Per block, token
 * t's word j goes to every lane against g[b].w[j]: lane l sums row l's
 * products. Unsigned weights (kOff > 0) add their maddubs int16 sums
 * kGroup words at a time and take kOff * sum(x) off (corr[t][b]), the
 * int dot staying exact; signed ones take the sign trick per word (a
 * Q8_0 activation is never -128).
 *
 * @param out Row l, token t goes to out[l * stride + t], l < lanes.
 */
template <int kT, class Dec>
void group32_tokens(const Grp32* g, std::size_t nb,
                    const float* const* xd, const std::int8_t* const* xq,
                    const std::int32_t* const* corr, float* out,
                    std::size_t stride, std::uint32_t lanes) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i isum[kT];
        for (int t = 0; t < kT; ++t) {
            isum[t] = _mm256_setzero_si256();
        }
        if constexpr (Dec::kOff != 0) {
            for (int j0 = 0; j0 < 8; j0 += Dec::kGroup) {
                __m256i p[kT];
                for (int t = 0; t < kT; ++t) {
                    p[t] = _mm256_setzero_si256();
                }
                for (int j = j0; j < j0 + Dec::kGroup; ++j) {
                    const __m256i wj = g[b].w[j];
                    for (int t = 0; t < kT; ++t) {
                        p[t] = _mm256_add_epi16(
                            p[t], _mm256_maddubs_epi16(
                                      wj, bcast_word(xq[t] + b * 32 + j * 4)));
                    }
                }
                for (int t = 0; t < kT; ++t) {
                    isum[t] = _mm256_add_epi32(
                        isum[t], _mm256_madd_epi16(p[t], ones));
                }
            }
            for (int t = 0; t < kT; ++t) {
                isum[t] = _mm256_sub_epi32(isum[t],
                                           _mm256_set1_epi32(corr[t][b]));
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                const __m256i wj = g[b].w[j];
                const __m256i aw = _mm256_abs_epi8(wj);
                for (int t = 0; t < kT; ++t) {
                    const __m256i x = _mm256_sign_epi8(
                        bcast_word(xq[t] + b * 32 + j * 4), wj);
                    isum[t] = _mm256_add_epi32(
                        isum[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ones));
                }
            }
        }
        const __m256 d = g[b].d;
        for (int t = 0; t < kT; ++t) {
            acc[t] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(isum[t]),
                _mm256_mul_ps(d, _mm256_set1_ps(xd[t][b])), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v, acc[t]);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            out[l * stride + t] = v[l];
        }
    }
}

/** @returns Whether w is a block-32 type with whole blocks per row. */
bool block32_type(const Mat& w) {
    using T = gguf::TensorType;
    return w.cols % 32 == 0 &&
           (w.type == T::kQ8_0 || w.type == T::kQ4_0 ||
            w.type == T::kIQ4_NL || w.type == T::kQ5_0 ||
            w.type == T::kMXFP4);
}

/** Calls f with w's block-32 decoder. */
template <class F>
void with_dec(const Mat& w, const F& f) {
    using T = gguf::TensorType;
    if (w.type == T::kQ8_0) {
        f(DecQ8_0{});
    } else if (w.type == T::kQ5_0) {
        f(DecQ5_0{});
    } else if (w.type == T::kIQ4_NL) {
        f(DecIQ4NL{});
    } else if (w.type == T::kMXFP4) {
        f(DecMXFP4{});
    } else {
        f(DecQ4_0{});
    }
}

/**
 * Rows [0, rows) of a block-32 matrix against tokens [t0, t1) of a
 * batch (token t's scales at xd + t * nb, quants at xq + t * cols):
 * eight rows a group, packed once per call (pack_group32), then two
 * tokens a pass over it, the last token alone. On an i5-7400 two was
 * up to 8% faster than three, four or six on Q4_0 and within 2% of
 * them on Q8_0.
 */
template <class Dec>
void block32_rows(const Mat& w, const float* xd, const std::int8_t* xq,
                  std::uint32_t t0, std::uint32_t t1, const Dec& dec,
                  float* out, std::size_t stride) {
    constexpr int kT = 2;
    const std::size_t nb = w.cols / 32;
    // Grp32 needs 32 B alignment. Under this file's target pragma,
    // GCC 15's std::allocator calls the plain operator new for it (16
    // B), not the aligned one it takes under -mavx2, so align by hand.
    thread_local std::vector<std::byte> grp_bytes;
    thread_local std::vector<std::int32_t> corr;
    grp_bytes.resize((nb + 1) * sizeof(Grp32));
    void* grp_p = grp_bytes.data();
    std::size_t grp_space = grp_bytes.size();
    Grp32* const grp = static_cast<Grp32*>(
        std::align(alignof(Grp32), nb * sizeof(Grp32), grp_p, grp_space));
    if constexpr (Dec::kOff != 0) {
        // kOff * sum(x) per (token, block), for the unsigned weights.
        corr.resize((t1 - t0) * nb);
        const __m256i one = _mm256_set1_epi8(1);
        const __m256i ones = _mm256_set1_epi16(1);
        for (std::uint32_t t = t0; t < t1; ++t) {
            for (std::size_t b = 0; b < nb; ++b) {
                const __m256i x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xq + t * w.cols +
                                                     b * 32));
                corr[(t - t0) * nb + b] =
                    Dec::kOff *
                    hsum_i32(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(one, x), ones));
            }
        }
    }
    const auto run = [&]<int T>(std::uint32_t r0, std::uint32_t t,
                                std::uint32_t lanes) {
        const float* d[T];
        const std::int8_t* q[T];
        const std::int32_t* c[T];
        for (int k = 0; k < T; ++k) {
            d[k] = xd + (t + k) * nb;
            q[k] = xq + (t + k) * w.cols;
            c[k] = Dec::kOff != 0 ? corr.data() + (t + k - t0) * nb
                                  : nullptr;
        }
        group32_tokens<T, Dec>(grp, nb, d, q, c,
                               out + r0 * stride + t, stride, lanes);
    };
    for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 8) {
        const std::uint32_t lanes = std::min<std::uint32_t>(8, w.rows - r0);
        pack_group32(w, r0, dec, grp);
        std::uint32_t t = t0;
        for (; t + kT <= t1; t += kT) {
            run.template operator()<kT>(r0, t, lanes);
        }
        for (; t < t1; ++t) {
            run.template operator()<1>(r0, t, lanes);
        }
    }
}

// K-quant rows against Q8_K activations in their plain order
// (quantize_activation_q8k_sse4), ported from ggml's __AVX2__
// ggml_vec_dot_q4_K_q8_K and ggml_vec_dot_q6_K_q8_K (their int parts
// in row_q4k_exact, q6_k_chunks and row_q6k_exact) and the others below
// (ggml/src/ggml-cpu/arch/x86/quants.c at llama.cpp e8e6c7a), MIT
// License, Copyright (c) 2023-2026 The ggml authors: see
// third_party/ggml/LICENSE. Per block the exact int sums in eight
// int32 lanes, one FMA of them into eight float sums (Q5_K's min term
// in four more), then a horizontal sum: llama.cpp's float order, not
// the scalar kernel's. Each row is decoded once for kT tokens, and
// every (row, token) takes the one-token steps, so a batch gives the
// one-token bits. Q4_K and Q6_K take the eight-row kernels further
// down.

/** One token's Q8_K activation: per 256-block scale, int8 quants
 *  (plain order) and 16-wide sums. */
struct ActK {
    const float* d;
    const std::int8_t* qs;
    const std::int16_t* bsums;
};

/** @returns Q4_K's eight 6-bit scales (bytes 0-7) and mins (8-15)
 *  from the block's 12 packed bytes, as ggml unpacks them. */
inline __m128i q4_k_scales_mins(const std::byte* blk) {
    constexpr std::uint32_t kmask1 = 0x3f3f3f3f;
    constexpr std::uint32_t kmask2 = 0x0f0f0f0f;
    constexpr std::uint32_t kmask3 = 0x03030303;
    std::uint32_t u[4];
    std::memcpy(u, blk + 4, 12);
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
    return _mm_set_epi32(static_cast<int>(u[3]), static_cast<int>(u[2]),
                         static_cast<int>(u[1]), static_cast<int>(u[0]));
}

/** @returns The sum of a's four lanes, llama.cpp's order. */
inline float hsum4(__m128 a) {
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

/**
 * One Q5_K row (176 B blocks: d, dmin, 12 scale bytes, 32 bytes of
 * high bits, 128 of nibbles) against kT tokens; out[t] per token. As
 * Q4_K, plus each weight's fifth bit: bit 2j of qh byte l is weight l
 * of sub-block 2j, bit 2j + 1 weight l of sub-block 2j + 1 (ggml's
 * __AVX2__ ggml_vec_dot_q5_K_q8_K; the min term in four float lanes).
 */
template <int kT>
void row_q5_k_avx2(const std::byte* row, const ActK* a, std::size_t nb,
                   float* out) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[kT];
    __m128 acc_m[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 176;
        const float wd = f16_to_f32(load_u16(blk));
        const float wmin = f16_to_f32(load_u16(blk + 2));
        const __m128i sm8 = q4_k_scales_mins(blk);
        alignas(16) std::uint8_t sm[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(sm), sm8);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(sm8, 8));
        __m256i sumi[kT];
        for (int t = 0; t < kT; ++t) {
            const __m256i bs = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(a[t].bsums + i * 16));
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bs),
                                               _mm256_extracti128_si256(bs, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const float dmin = -a[t].d[i] * wmin;
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod),
                                    acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i hbits =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
        const auto* q5 = reinterpret_cast<const __m256i*>(blk + 48);
        for (int j = 0; j < 4; ++j) {
            const __m256i sc_l = _mm256_set1_epi16(sm[2 * j]);
            const __m256i sc_h = _mm256_set1_epi16(sm[2 * j + 1]);
            const __m256i q5bits = _mm256_loadu_si256(q5 + j);
            // Bit 2j (low nibbles) and 2j + 1 (high) of each qh byte, to
            // bit 4 of the weight.
            const __m256i h_l = _mm256_and_si256(
                _mm256_slli_epi16(_mm256_srli_epi16(hbits, 2 * j), 4),
                _mm256_set1_epi8(0x10));
            const __m256i h_h = _mm256_and_si256(
                _mm256_slli_epi16(_mm256_srli_epi16(hbits, 2 * j + 1), 4),
                _mm256_set1_epi8(0x10));
            const __m256i q5l =
                _mm256_or_si256(_mm256_and_si256(q5bits, m4), h_l);
            const __m256i q5h = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), h_h);
            for (int t = 0; t < kT; ++t) {
                const auto* q8 = reinterpret_cast<const __m256i*>(
                    a[t].qs + i * 256 + j * 64);
                const __m256i pl = _mm256_madd_epi16(
                    sc_l, _mm256_maddubs_epi16(q5l, _mm256_loadu_si256(q8)));
                const __m256i ph = _mm256_madd_epi16(
                    sc_h,
                    _mm256_maddubs_epi16(q5h, _mm256_loadu_si256(q8 + 1)));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(pl, ph));
            }
        }
        for (int t = 0; t < kT; ++t) {
            const float d = a[t].d[i] * wd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = hsum(acc[t]) + hsum4(acc_m[t]);
    }
}

/** @returns The 32-byte vector whose low 16 bytes hold int16 lo and
 *  whose high 16 hold int16 hi: one scale per 16 weights of a 32-byte
 *  product. */
inline __m256i scale_pair(int lo, int hi) {
    return _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(hi)),
                            _mm_set1_epi16(static_cast<short>(lo)));
}

/**
 * One Q3_K row (110 B blocks: 32 bytes of high-bit mask, 64 of 2-bit
 * quants, 12 scale bytes, d) against kT tokens; out[t] per token
 * (ggml's __AVX2__ ggml_vec_dot_q3_K_q8_K). A weight is its 2 low bits,
 * less 4 when its mask bit is clear: maddubs takes the 2 low bits and,
 * apart, 4 where the bit is clear, and subtracts. Each 16 weights take
 * a 6-bit scale less 32.
 */
template <int kT>
void row_q3_k_avx2(const std::byte* row, const ActK* a, std::size_t nb,
                   float* out) {
    constexpr std::uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 110;
        const float wd = f16_to_f32(load_u16(blk + 108));
        std::uint32_t aux[3];
        std::memcpy(aux, blk + 96, 12);
        const std::uint32_t s[4] = {
            (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4),
            (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
            ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
            ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)};
        std::uint8_t sc[16];
        std::memcpy(sc, s, 16);
        const __m256i hbits =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const auto* q3 = reinterpret_cast<const __m256i*>(blk + 32);
        __m256i sumi[kT];
        for (int t = 0; t < kT; ++t) {
            sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 2; ++j) {
            const __m256i q3bits = _mm256_loadu_si256(q3 + j);
            __m256i ql[4], qh[4], scv[4];
            for (int k = 0; k < 4; ++k) {
                const int bit = 4 * j + k;
                ql[k] = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2 * k), m3);
                // 4 where mask bit `bit` of the byte is clear, else 0.
                qh[k] = _mm256_slli_epi16(
                    _mm256_srli_epi16(
                        _mm256_andnot_si256(
                            hbits, _mm256_set1_epi8(
                                       static_cast<char>(1 << bit))),
                        bit),
                    2);
                scv[k] = scale_pair(sc[8 * j + 2 * k] - 32,
                                    sc[8 * j + 2 * k + 1] - 32);
            }
            for (int t = 0; t < kT; ++t) {
                const auto* q8 = reinterpret_cast<const __m256i*>(
                    a[t].qs + i * 256 + j * 128);
                __m256i sj = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i x = _mm256_loadu_si256(q8 + k);
                    const __m256i p = _mm256_sub_epi16(
                        _mm256_maddubs_epi16(ql[k], x),
                        _mm256_maddubs_epi16(qh[k], x));
                    sj = _mm256_add_epi32(sj, _mm256_madd_epi16(scv[k], p));
                }
                sumi[t] = _mm256_add_epi32(sumi[t], sj);
            }
        }
        for (int t = 0; t < kT; ++t) {
            const float d = a[t].d[i] * wd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = hsum(acc[t]);
    }
}

/**
 * One Q2_K row (84 B blocks: 16 bytes of 4-bit scale and min pairs, 64
 * of 2-bit quants, d, dmin) against kT tokens; out[t] per token (ggml's
 * __AVX2__ ggml_vec_dot_q2_K_q8_K: the min term, -x_d * dmin * the 16
 * mins against the token's 16-wide sums, FMA'd into the same eight
 * float sums before the block's scaled dot).
 */
template <int kT>
void row_q2_k_avx2(const std::byte* row, const ActK* a, std::size_t nb,
                   float* out) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 84;
        const float wd = f16_to_f32(load_u16(blk + 80));
        const float wmin = f16_to_f32(load_u16(blk + 82));
        const auto* scb = reinterpret_cast<const std::uint8_t*>(blk);
        const __m128i ms =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
        const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(
            _mm_srli_epi16(ms, 4), _mm_set1_epi8(0x0f)));
        const auto* q2 = reinterpret_cast<const __m256i*>(blk + 16);
        __m256i sumi[kT];
        for (int t = 0; t < kT; ++t) {
            const __m256i prod = _mm256_madd_epi16(
                mins, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                          a[t].bsums + i * 16)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(-a[t].d[i] * wmin),
                                     _mm256_cvtepi32_ps(prod), acc[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 2; ++j) {
            const __m256i q2bits = _mm256_loadu_si256(q2 + j);
            __m256i qv[4], scv[4];
            for (int k = 0; k < 4; ++k) {
                qv[k] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2 * k), m3);
                scv[k] = scale_pair(scb[8 * j + 2 * k] & 0x0f,
                                    scb[8 * j + 2 * k + 1] & 0x0f);
            }
            for (int t = 0; t < kT; ++t) {
                const auto* q8 = reinterpret_cast<const __m256i*>(
                    a[t].qs + i * 256 + j * 128);
                __m256i sj = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i p = _mm256_maddubs_epi16(
                        qv[k], _mm256_loadu_si256(q8 + k));
                    sj = _mm256_add_epi32(sj, _mm256_madd_epi16(scv[k], p));
                }
                sumi[t] = _mm256_add_epi32(sumi[t], sj);
            }
        }
        for (int t = 0; t < kT; ++t) {
            const float d = a[t].d[i] * wd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = hsum(acc[t]);
    }
}

/**
 * One IQ4_XS row (136 B blocks: d, 2 bytes of high scale bits, 4 of low
 * scale nibbles, 128 of 4-bit codes) against kT tokens; out[t] per
 * token. Each 32 weights: 16 bytes of codes through kvalues_iq4nl
 * (weights 0-15 the low nibbles, 16-31 the high, as DecIQ4NL), their
 * exact int dot in eight lanes (lanes32), then one FMA by
 * d * x_d * (ls - 32), ls the group's 6-bit scale. Not the scalar float
 * order (it sums each group's int dot before its scale): tolerance.
 */
template <int kT>
void row_iq4_xs_avx2(const std::byte* row, const ActK* a, std::size_t nb,
                     float* out) {
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    const __m128i t128 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m256i table = _mm256_set_m128i(t128, t128);
    const __m256i lo4 = _mm256_set1_epi8(0x0f);
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 136;
        const float wd = f16_to_f32(load_u16(blk));
        std::uint16_t h;
        std::memcpy(&h, blk + 2, 2);
        const auto* sl = reinterpret_cast<const std::uint8_t*>(blk + 4);
        const std::byte* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int lo =
                (ib & 1) == 0 ? (sl[ib / 2] & 0xf) : (sl[ib / 2] >> 4);
            const int ls = lo | (((h >> (2 * ib)) & 3) << 4);
            const __m128i b = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(qs + ib * 16));
            const __m256i w = _mm256_shuffle_epi8(
                table,
                _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(b, 4), b),
                                 lo4));
            const __m256i abs_w = _mm256_abs_epi8(w);
            for (int t = 0; t < kT; ++t) {
                const __m256 p = _mm256_cvtepi32_ps(
                    lanes32(w, abs_w, a[t].qs + i * 256 + ib * 32));
                acc[t] = _mm256_fmadd_ps(
                    p,
                    _mm256_set1_ps(wd * a[t].d[i] *
                                   static_cast<float>(ls - 32)),
                    acc[t]);
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = hsum(acc[t]);
    }
}

/**
 * One TQ1_0 (54 B: 48 bytes of five base-3 digits each, 4 bytes of four,
 * d) or TQ2_0 (66 B: 64 bytes of four 2-bit digits each, d) row against
 * kT tokens; out[t] per token. A weight is its digit less 1 and every
 * activation of a block meets one weight, so the block's dot is
 * sum(digit * x) - sum(x): the digits' int dot, less the 16-wide sums,
 * exact, then one FMA by x_d * d. The layout is the sse4 kernel's.
 * TQ2_0's 32-byte rows of digits go through maddubs; TQ1_0's digits come
 * from 16-bit products ((b * 3^l) mod 256 * 3) >> 8, 16 at a time, so
 * they stay in int16 lanes and meet the widened activations in madd.
 */
template <int kT>
void row_tq_avx2(bool tq1, const std::byte* row, const ActK* a,
                 std::size_t nb, float* out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lo8 = _mm256_set1_epi16(0xff);
    const __m256i three = _mm256_set1_epi16(3);
    // TQ1_0's 16 digits of bytes b at per-lane multipliers m (int16).
    const auto digit16 = [&](__m128i b, __m256i m) {
        const __m256i q = _mm256_and_si256(
            _mm256_mullo_epi16(_mm256_cvtepu8_epi16(b), m), lo8);
        return _mm256_srli_epi16(_mm256_mullo_epi16(q, three), 8);
    };
    static constexpr short kPow3[5] = {1, 3, 9, 27, 81};
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * (tq1 ? 54 : 66);
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        const float wd = f16_to_f32(load_u16(blk + (tq1 ? 52 : 64)));
        // The block's digits, decoded once for all kT tokens: TQ2_0 as
        // 8 rows of 32 bytes (activation offset 32 j), TQ1_0 as 16 rows
        // of 16 int16 at the offsets in d16_off.
        __m256i d8[8];
        __m256i d16[16];
        int d16_off[16];
        if (tq1) {
            const auto ld = [&](int off) {
                return _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(u + off));
            };
            int k = 0;
            for (int l = 0; l < 5; ++l) {
                const __m256i m = _mm256_set1_epi16(kPow3[l]);
                d16[k] = digit16(ld(0), m);
                d16_off[k++] = l * 32;
                d16[k] = digit16(ld(16), m);
                d16_off[k++] = l * 32 + 16;
                d16[k] = digit16(ld(32), m);
                d16_off[k++] = 160 + l * 16;
            }
            // The 4 qh bytes, repeated 4 times, at multipliers 3^l for
            // l = 0..3 land at activations 240 + 4 l + j.
            std::uint32_t qh;
            std::memcpy(&qh, u + 48, 4);
            d16[k] = digit16(_mm_set1_epi32(static_cast<int>(qh)),
                             _mm256_setr_epi16(1, 1, 1, 1, 3, 3, 3, 3, 9, 9,
                                               9, 9, 27, 27, 27, 27));
            d16_off[k] = 240;
        } else {
            const __m256i m3 = _mm256_set1_epi8(3);
            for (int h = 0; h < 2; ++h) {
                const __m256i b = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(u + 32 * h));
                for (int l = 0; l < 4; ++l) {
                    d8[4 * h + l] =
                        _mm256_and_si256(_mm256_srli_epi16(b, 2 * l), m3);
                }
            }
        }
        for (int t = 0; t < kT; ++t) {
            const std::int8_t* q8 = a[t].qs + i * 256;
            __m256i s = _mm256_setzero_si256();
            if (tq1) {
                for (int k = 0; k < 16; ++k) {
                    const __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(q8 + d16_off[k])));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(d16[k], x));
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    const __m256i x = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(q8 + 32 * j));
                    s = _mm256_add_epi32(
                        s, _mm256_madd_epi16(_mm256_maddubs_epi16(d8[j], x),
                                             ones16));
                }
            }
            // Less sum(x): the 16 block sums, in eight lanes.
            const __m256i bs = _mm256_madd_epi16(
                _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(a[t].bsums + i * 16)),
                ones16);
            acc[t] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(s, bs)),
                _mm256_set1_ps(a[t].d[i] * wd), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = hsum(acc[t]);
    }
}

/** One decoded 32-weight group of an IQ2 / IQ3 block: the unsigned grid
 *  bytes (weight j in byte j), the byte mask of the negated weights, and
 *  the scales of weights 0-15 and 16-31. */
struct IqGroup {
    __m256i g;
    __m256i neg;
    int ls0, ls1;
};

/**
 * Decodes group ib32 of the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S
 * block at u, as the scalar and sse4 kernels read it: IQ2 has four
 * 8-byte grid entries and one sign byte per 8 weights, IQ3 eight 4-byte
 * entries and one sign byte per 8 weights. The 4 sign bytes become a
 * 32-byte mask by one shuffle (byte j takes sign byte j / 8) and a
 * per-byte bit test (bit j % 8).
 */
IqGroup iq23_decode(gguf::TensorType type, const std::uint8_t* u,
                    int ib32) {
    using T = gguf::TensorType;
    IqGroup r;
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
            r.ls0 = r.ls1 = static_cast<int>(2 * (aux32 >> 28) + 1);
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
            r.ls0 = r.ls1 = static_cast<int>(
                2 * ((ib32 & 1) == 0 ? (sc & 0xf) : (sc >> 4)) + 1);
        }
        r.g = _mm256_setr_epi32(
            static_cast<int>(g[0]), static_cast<int>(g[1]),
            static_cast<int>(g[2]), static_cast<int>(g[3]),
            static_cast<int>(g[4]), static_cast<int>(g[5]),
            static_cast<int>(g[6]), static_cast<int>(g[7]));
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
            r.ls0 = r.ls1 = static_cast<int>(2 * (aux1 >> 28) + 1);
        } else if (type == T::kIQ2_XS) {
            // Four 16-bit words: a 9-bit grid index and a 7-bit ksigns
            // index; two 4-bit scales at 66 + ib32.
            for (int l = 0; l < 4; ++l) {
                std::uint16_t q;
                std::memcpy(&q, u + 2 + 2 * (4 * ib32 + l), 2);
                g[l] = iq2xs_grid[q & 511];
                s[l] = ksigns_iq2xs[q >> 9];
            }
            r.ls0 = 2 * (u[66 + ib32] & 0xf) + 1;
            r.ls1 = 2 * (u[66 + ib32] >> 4) + 1;
        } else {
            const std::uint8_t* qs = u + 2 + 4 * ib32;
            const std::uint8_t* signs = u + 34 + 4 * ib32;
            const std::uint32_t qh = u[66 + ib32];
            for (int l = 0; l < 4; ++l) {
                g[l] = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
                s[l] = signs[l];
            }
            r.ls0 = 1 + 2 * (u[74 + ib32] & 0xf);
            r.ls1 = 1 + 2 * (u[74 + ib32] >> 4);
        }
        r.g = _mm256_set_epi64x(
            static_cast<long long>(g[3]), static_cast<long long>(g[2]),
            static_cast<long long>(g[1]), static_cast<long long>(g[0]));
    }
    const std::uint32_t packed = (s[0] & 0xff) | ((s[1] & 0xff) << 8) |
                                 ((s[2] & 0xff) << 16) | ((s[3] & 0xff) << 24);
    const __m256i rep = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(packed)),
        _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202,
                          0x0101010101010101, 0));
    const __m256i bit = _mm256_set1_epi64x(
        static_cast<long long>(0x8040201008040201ull));
    r.neg = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit), bit);
    return r;
}

/** @returns The bytes of one IQ2 / IQ3 block. */
constexpr std::size_t iq23_bytes(gguf::TensorType type) {
    using T = gguf::TensorType;
    return type == T::kIQ2_XXS  ? 66
           : type == T::kIQ2_XS  ? 74
           : type == T::kIQ2_S   ? 82
           : type == T::kIQ3_XXS ? 98
                                 : 110;  // kIQ3_S
}

/**
 * One IQ2 / IQ3 row against kT tokens; out[t] per token. Each 32-weight
 * group (decoded once for the kT tokens) against 32 activations in one
 * register: maddubs(g, x) - 2 maddubs(g & neg, x), which never negates
 * an activation (the sse4 kernel's form; grid bytes reach 43 for IQ2
 * and 62 for IQ3_XXS, so a lane's true value is at most 2 * 62 * 127 =
 * 15748 in size and the doubled term 31496: both fit int16, and the
 * wrapping subtract lands on it), then madd by the two 16-weight
 * scales. One FMA per block by
 * d * x_d, and the type's factor (1/8 for IQ2, 1/4 IQ3_XXS, 1 IQ3_S)
 * at the end.
 */
template <int kT>
void row_iq23_avx2(gguf::TensorType type, const std::byte* row,
                   const ActK* a, std::size_t nb, float* out) {
    using T = gguf::TensorType;
    const std::size_t bytes = iq23_bytes(type);
    const float f =
        type == T::kIQ3_XXS ? 0.25f : (type == T::kIQ3_S ? 1.0f : 0.125f);
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * bytes;
        const float wd = f16_to_f32(load_u16(blk));
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        __m256i sumi[kT];
        for (int t = 0; t < kT; ++t) {
            sumi[t] = _mm256_setzero_si256();
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const IqGroup grp = iq23_decode(type, u, ib32);
            const __m256i gn = _mm256_and_si256(grp.g, grp.neg);
            const __m256i scv = scale_pair(grp.ls0, grp.ls1);
            for (int t = 0; t < kT; ++t) {
                const __m256i x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(a[t].qs + i * 256 +
                                                     ib32 * 32));
                const __m256i ng = _mm256_maddubs_epi16(gn, x);
                const __m256i sv = _mm256_sub_epi16(
                    _mm256_maddubs_epi16(grp.g, x), _mm256_add_epi16(ng, ng));
                sumi[t] = _mm256_add_epi32(sumi[t],
                                           _mm256_madd_epi16(sv, scv));
            }
        }
        for (int t = 0; t < kT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[t]),
                                     _mm256_set1_ps(wd * a[t].d[i]), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = f * hsum(acc[t]);
    }
}

/**
 * One IQ1_S (50 B) or IQ1_M (56 B) row against kT tokens; out[t] per
 * token, in the scalar kernels' float steps per block (each integer sum
 * is exact). Each 32-weight group (decoded once for the kT tokens, as
 * the sse4 kernel reads it) in one register: the grid values are -1, 0
 * or 1, so sign(x, grid) is each product exactly (a Q8_K activation is
 * never -128); maddubs by ones gives the pair sums and madd by the two
 * 16-weight scales the scaled sums. The delta term: IQ1_S's from the
 * 16-wide activation sums, IQ1_M's from the activation pair sums times
 * delta * scale per 8 weights.
 */
template <int kT>
void row_iq1_avx2(bool m_type, const std::byte* row, const ActK* a,
                  std::size_t nb, float* out) {
    constexpr float kDelta = 0.125f;  // IQ1S_DELTA / IQ1M_DELTA
    const __m256i ones8 = _mm256_set1_epi8(1);
    float sumf[kT];
    for (int t = 0; t < kT; ++t) {
        sumf[t] = 0.0f;
    }
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * (m_type ? 56 : 50);
        const auto* u = reinterpret_cast<const std::uint8_t*>(blk);
        __m256i acc1[kT], acc2[kT];
        std::int32_t sumi1_s[kT];  // IQ1_S: the delta term, from bsums
        for (int t = 0; t < kT; ++t) {
            acc1[t] = _mm256_setzero_si256();
            acc2[t] = _mm256_setzero_si256();
            sumi1_s[t] = 0;
        }
        std::uint16_t sc[4] = {};
        if (m_type) {
            std::memcpy(sc, u + 48, 8);
        }
        for (int ib = 0; ib < 8; ++ib) {
            std::uint64_t g[4];
            int ls1, ls2, delta_s = 1;
            __m256i dm = _mm256_setzero_si256();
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
                const auto d = [](std::uint8_t b, std::uint8_t bit, int ls) {
                    return static_cast<short>(((b & bit) ? -1 : 1) * ls);
                };
                // Pair sums of weights 0-7 / 8-15 / 16-23 / 24-31 (int16
                // lanes 0-3 / 4-7 / 8-11 / 12-15) times delta * scale.
                const short m0 = d(qh[0], 0x08, ls1), m1 = d(qh[0], 0x80, ls1);
                const short m2 = d(qh[1], 0x08, ls2), m3 = d(qh[1], 0x80, ls2);
                dm = _mm256_setr_epi16(m0, m0, m0, m0, m1, m1, m1, m1, m2, m2,
                                       m2, m2, m3, m3, m3, m3);
            }
            const __m256i gv = _mm256_set_epi64x(
                static_cast<long long>(g[3]), static_cast<long long>(g[2]),
                static_cast<long long>(g[1]), static_cast<long long>(g[0]));
            const __m256i scv = scale_pair(ls1, ls2);
            for (int t = 0; t < kT; ++t) {
                const std::int8_t* q8 = a[t].qs + i * 256 + ib * 32;
                const __m256i x =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
                acc1[t] = _mm256_add_epi32(
                    acc1[t],
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x, gv)),
                        scv));
                if (!m_type) {
                    sumi1_s[t] += ls1 * delta_s *
                                  (a[t].bsums[i * 16 + 2 * ib] +
                                   a[t].bsums[i * 16 + 2 * ib + 1]);
                } else {
                    acc2[t] = _mm256_add_epi32(
                        acc2[t],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), dm));
                }
            }
        }
        for (int t = 0; t < kT; ++t) {
            const std::int32_t sumi1 = hsum_i32(acc1[t]);
            if (!m_type) {
                const float d = f16_to_f32(load_u16(blk)) * a[t].d[i];
                sumf[t] += d * (static_cast<float>(sumi1) +
                                kDelta * static_cast<float>(sumi1_s[t]));
            } else {
                const std::uint16_t scale_u16 =
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                    ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                sumf[t] += f16_to_f32(scale_u16) * a[t].d[i] *
                           (static_cast<float>(sumi1) +
                            kDelta * static_cast<float>(hsum_i32(acc2[t])));
            }
        }
    }
    for (int t = 0; t < kT; ++t) {
        out[t] = sumf[t];
    }
}

/** @returns The bytes of one 256-weight block of a type that takes the
 *  plain-order Q8_K activation here (plain_q8k). */
constexpr std::size_t k_block_bytes(gguf::TensorType type) {
    using T = gguf::TensorType;
    if (type == T::kIQ2_XXS || type == T::kIQ2_XS || type == T::kIQ2_S ||
        type == T::kIQ3_XXS || type == T::kIQ3_S) {
        return iq23_bytes(type);
    }
    return type == T::kQ2_K    ? 84
           : type == T::kQ3_K  ? 110
           : type == T::kQ4_K  ? 144
           : type == T::kQ5_K  ? 176
           : type == T::kIQ4_XS ? 136
           : type == T::kTQ1_0  ? 54
           : type == T::kTQ2_0  ? 66
           : type == T::kIQ1_S  ? 50
           : type == T::kIQ1_M  ? 56
                               : 210;
}

/** @returns Whether type is IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S. */
constexpr bool iq23_type(gguf::TensorType type) {
    using T = gguf::TensorType;
    return type == T::kIQ2_XXS || type == T::kIQ2_XS || type == T::kIQ2_S ||
           type == T::kIQ3_XXS || type == T::kIQ3_S;
}

/** @returns Whether w takes a plain-order Q8_K kernel here (Q2_K..Q6_K,
 *  IQ1 / IQ2 / IQ3, IQ4_XS, TQ1_0, TQ2_0) with whole 256-blocks per
 *  row. */
bool k_type(const Mat& w) {
    using T = gguf::TensorType;
    return w.cols % 256 == 0 &&
           (w.type == T::kQ2_K || w.type == T::kQ3_K ||
            w.type == T::kQ4_K || w.type == T::kQ5_K ||
            w.type == T::kQ6_K || w.type == T::kIQ4_XS ||
            w.type == T::kTQ1_0 || w.type == T::kTQ2_0 ||
            w.type == T::kIQ1_S || w.type == T::kIQ1_M ||
            iq23_type(w.type));
}

/** Row r of a plain-order Q8_K matrix against kT tokens, by its type. */
template <int kT>
void row_k_avx2(gguf::TensorType type, const std::byte* row,
                const ActK* a, std::size_t nb, float* out) {
    using T = gguf::TensorType;
    if (type == T::kIQ1_S || type == T::kIQ1_M) {
        row_iq1_avx2<kT>(type == T::kIQ1_M, row, a, nb, out);
    } else if (iq23_type(type)) {
        row_iq23_avx2<kT>(type, row, a, nb, out);
    } else if (type == T::kTQ1_0 || type == T::kTQ2_0) {
        row_tq_avx2<kT>(type == T::kTQ1_0, row, a, nb, out);
    } else if (type == T::kIQ4_XS) {
        row_iq4_xs_avx2<kT>(row, a, nb, out);
    } else if (type == T::kQ2_K) {
        row_q2_k_avx2<kT>(row, a, nb, out);
    } else if (type == T::kQ3_K) {
        row_q3_k_avx2<kT>(row, a, nb, out);
    } else if (type == T::kQ5_K) {
        row_q5_k_avx2<kT>(row, a, nb, out);
    } else {
        // Q4_K and Q6_K take kgroup_rows; any type here would decode
        // wrong.
        throw std::logic_error("row_k_avx2: no row kernel for this type");
    }
}

/**
 * Rows of a plain-order Q8_K matrix (every k_type but Q4_K and Q6_K,
 * which take kgroup_rows) against tokens [t0, t1) of act(t): four
 * tokens per decoded row block, the rest one by one.
 */
template <class Act>
void k_rows(const Mat& w, std::uint32_t t0, std::uint32_t t1,
            const Act& act, float* out, std::size_t stride) {
    constexpr int kT = 4;
    const std::size_t nb = w.cols / 256;
    const std::size_t rb = nb * k_block_bytes(w.type);
    for (std::uint32_t r = 0; r < w.rows; ++r) {
        const std::byte* row = w.data + r * rb;
        float* o = out + r * stride;
        std::uint32_t t = t0;
        for (; t + kT <= t1; t += kT) {
            const ActK a[kT] = {act(t), act(t + 1), act(t + 2), act(t + 3)};
            row_k_avx2<kT>(w.type, row, a, nb, o + t);
        }
        for (; t < t1; ++t) {
            const ActK a = act(t);
            row_k_avx2<1>(w.type, row, &a, nb, o + t);
        }
    }
}

// Q4_K eight rows a group, row l in int32 lane l, as the block-32
// kernels above. A sub-block's 32 nibbles go four a word against the
// token's words broadcast; eight words add in int16 (at most 8 * 2 *
// 15 * 127 = 30480), and one madd by the sub-block's scale (both int16
// halves of a lane hold it) takes them to int32: sum_s sc_s dot_s,
// exact. The min term sum_s mn_s bs_s (bs_s the token's 32-wide sums)
// takes four madds of (mn_2q, mn_2q+1) pairs. Then per (group, token,
// block) one FMA by d * x_d and one by -dmin * x_d. Each lane takes
// the same steps whatever its group, pass or batch size.

/** One Q4_K block of an eight-row group, as packed. */
struct GrpQ4K {
    __m256i w[8][8];  // sub-block s, word j (weights 32 s + 4 j ..)
    __m256i sc[8];    // sub-block s's scale, in both int16 halves
    __m256i mn[4];    // mins of sub-blocks 2 q (low int16), 2 q + 1
    __m256 d;
    __m256 dmin;
};

/** Packs rows r0 .. r0 + 7 of a Q4_K w into g[0 .. nb); a row past the
 *  last repeats the last (its lane is never stored). */
void pack_group_q4k(const Mat& w, std::uint32_t r0, GrpQ4K* g) {
    const std::size_t nb = w.cols / 256;
    const std::size_t rb = nb * 144;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const std::byte* row[8];
    for (std::uint32_t l = 0; l < 8; ++l) {
        row[l] = w.data + std::min(r0 + l, w.rows - 1) * rb;
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i u[8][8];  // row l, sub-block s: its 32 nibbles
        alignas(32) std::int32_t sc[8][8], mn[4][8];
        alignas(16) std::uint16_t hd[8], hm[8];
        for (int l = 0; l < 8; ++l) {
            const std::byte* blk = row[l] + b * 144;
            hd[l] = load_u16(blk);
            hm[l] = load_u16(blk + 2);
            alignas(16) std::uint8_t sm[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(sm),
                            q4_k_scales_mins(blk));
            for (int s = 0; s < 8; ++s) {
                sc[s][l] = sm[s] | (sm[s] << 16);
            }
            for (int q = 0; q < 4; ++q) {
                mn[q][l] = sm[8 + 2 * q] | (sm[9 + 2 * q] << 16);
            }
            // Bytes 32 c .. 32 c + 31 of qs: sub-block 2 c in the low
            // nibbles, 2 c + 1 in the high ones.
            for (int c = 0; c < 4; ++c) {
                const __m256i q = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blk + 16 + 32 * c));
                u[2 * c][l] = _mm256_and_si256(q, m4);
                u[2 * c + 1][l] =
                    _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            }
        }
        for (int s = 0; s < 8; ++s) {
            transpose8x32(u[s], g[b].w[s]);
            g[b].sc[s] = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(sc[s]));
        }
        for (int q = 0; q < 4; ++q) {
            g[b].mn[q] = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(mn[q]));
        }
        g[b].d = _mm256_cvtph_ps(
            _mm_load_si128(reinterpret_cast<const __m128i*>(hd)));
        g[b].dmin = _mm256_cvtph_ps(
            _mm_load_si128(reinterpret_cast<const __m128i*>(hm)));
    }
}

/**
 * A packed Q4_K group (g, nb blocks) against kT tokens (token t: a[t],
 * and bsp[t]: its sub-block sums in int16 pairs, word 4 b + q holding
 * sub-blocks 2 q and 2 q + 1 of block b).
 *
 * @param out Row l, token t goes to out[l * stride + t], l < lanes.
 */
template <int kT>
void group_q4k_tokens(const GrpQ4K* g, std::size_t nb, const ActK* a,
                      const std::int32_t* const* bsp, float* out,
                      std::size_t stride, std::uint32_t lanes) {
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i isum[kT], msum[kT];
        for (int t = 0; t < kT; ++t) {
            isum[t] = _mm256_setzero_si256();
            msum[t] = _mm256_setzero_si256();
        }
        for (int s = 0; s < 8; ++s) {
            __m256i p[kT];
            for (int t = 0; t < kT; ++t) {
                p[t] = _mm256_setzero_si256();
            }
            for (int j = 0; j < 8; ++j) {
                const __m256i wj = g[b].w[s][j];
                for (int t = 0; t < kT; ++t) {
                    p[t] = _mm256_add_epi16(
                        p[t], _mm256_maddubs_epi16(
                                  wj, bcast_word(a[t].qs + b * 256 +
                                                 s * 32 + j * 4)));
                }
            }
            for (int t = 0; t < kT; ++t) {
                isum[t] = _mm256_add_epi32(
                    isum[t], _mm256_madd_epi16(p[t], g[b].sc[s]));
            }
        }
        for (int q = 0; q < 4; ++q) {
            for (int t = 0; t < kT; ++t) {
                msum[t] = _mm256_add_epi32(
                    msum[t],
                    _mm256_madd_epi16(g[b].mn[q],
                                      _mm256_set1_epi32(bsp[t][b * 4 + q])));
            }
        }
        for (int t = 0; t < kT; ++t) {
            const __m256 xd = _mm256_set1_ps(a[t].d[b]);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[t]),
                                     _mm256_mul_ps(g[b].d, xd), acc[t]);
            acc[t] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(msum[t]),
                                      _mm256_mul_ps(g[b].dmin, xd), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v, acc[t]);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            out[l * stride + t] = v[l];
        }
    }
}

/**
 * One Q4_K row against one token with group_q4k_tokens' bits, without
 * the packing (which costs more than it saves for one to three
 * tokens): per block the same exact sum_s sc_s dot_s and sum_s mn_s
 * bs_s, here by a horizontal int sum, then the same float steps (one
 * convert, d * x_d, an FMA, and one negated FMA by dmin * x_d) on a
 * scalar, which rounds as a vector lane does.
 */
float row_q4k_exact(const std::byte* row, const ActK& a, std::size_t nb) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float acc = 0.0f;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 144;
        alignas(16) std::uint8_t sm[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(sm),
                        q4_k_scales_mins(blk));
        // sum_s mn_s bs_s: the mins as int16 against the 16-wide sums
        // added in pairs (bs_s), as ggml.
        const __m256i bs = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a.bsums + i * 16));
        const __m128i ms = _mm_madd_epi16(
            _mm_cvtepu8_epi16(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(sm + 8))),
            _mm_hadd_epi16(_mm256_castsi256_si128(bs),
                           _mm256_extracti128_si256(bs, 1)));
        const auto* q4 = reinterpret_cast<const __m256i*>(blk + 16);
        __m256i sumi = _mm256_setzero_si256();
        for (int c = 0; c < 4; ++c) {
            const __m256i bits = _mm256_loadu_si256(q4 + c);
            const auto* q8 =
                reinterpret_cast<const __m256i*>(a.qs + i * 256 + c * 64);
            const __m256i pl = _mm256_madd_epi16(
                _mm256_set1_epi16(sm[2 * c]),
                _mm256_maddubs_epi16(_mm256_and_si256(bits, m4),
                                     _mm256_loadu_si256(q8)));
            const __m256i ph = _mm256_madd_epi16(
                _mm256_set1_epi16(sm[2 * c + 1]),
                _mm256_maddubs_epi16(
                    _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4),
                    _mm256_loadu_si256(q8 + 1)));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
        }
        // Both horizontal sums at once (exact ints, so the order does not
        // matter): lane 0 ends with the int dot, lane 1 the min sum.
        const __m128i si = _mm_add_epi32(_mm256_castsi256_si128(sumi),
                                         _mm256_extracti128_si256(sumi, 1));
        __m128i h = _mm_hadd_epi32(si, ms);
        h = _mm_hadd_epi32(h, h);
        const std::int32_t isum = _mm_cvtsi128_si32(h);
        const std::int32_t msum = _mm_extract_epi32(h, 1);
        const float xd = a.d[i];
        acc = std::fma(static_cast<float>(isum),
                       f16_to_f32(load_u16(blk)) * xd, acc);
        acc = std::fma(-static_cast<float>(msum),
                       f16_to_f32(load_u16(blk + 2)) * xd, acc);
    }
    return acc;
}

// Q6_K eight rows a group, row l in int32 lane l, as Q4_K above. The
// 6-bit codes q stay unsigned (0..63; the weight is q - 32): two words
// add in int16 (at most 2 * 2 * 63 * 127 = 32004), and one madd by the
// 16-weight sub-block's int8 scale, held in both int16 halves of a
// lane, takes them to int32. The offset term 32 sum_s sc_s bs_s (bs_s
// the token's 16-wide sums, already int16 pairs in Q8_K's bsums) takes
// eight madds of (sc_2q, sc_2q+1) pairs. Then one FMA by d * x_d per
// (group, token, block). Every sum is an exact int: |sum_s sc_s q.x| is
// at most 16 * 128 * 16 * 63 * 127, |32 sum_s sc_s bs_s| at most
// 32 * 16 * 128 * 2032, both inside int32.

/** One Q6_K block of an eight-row group, as packed. */
struct GrpQ6K {
    __m256i w[8][8];  // 32-weight chunk c, word j (weights 32 c + 4 j ..)
    __m256i sc[16];   // sub-block s's scale, in both int16 halves
    __m256i scp[8];   // scales of sub-blocks 2 q (low int16), 2 q + 1
    __m256 d;
};

/** Writes a Q6_K block's eight 32-weight chunks of codes (0..63, the
 *  weight plus 32) to u, in weight order, as ggml unpacks them. */
inline void q6_k_chunks(const std::byte* blk, __m256i* u) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    for (int n = 0; n < 2; ++n) {
        const auto* ql = reinterpret_cast<const __m256i*>(blk + 64 * n);
        const __m256i b1 = _mm256_loadu_si256(ql);
        const __m256i b2 = _mm256_loadu_si256(ql + 1);
        const __m256i bh = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(blk + 128 + 32 * n));
        const auto hi = [&](int shift) {
            return _mm256_slli_epi16(
                _mm256_and_si256(_mm256_srli_epi16(bh, shift), m2), 4);
        };
        u[4 * n] = _mm256_or_si256(_mm256_and_si256(b1, m4), hi(0));
        u[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(b2, m4), hi(2));
        u[4 * n + 2] = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), hi(4));
        u[4 * n + 3] = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), hi(6));
    }
}

/** @returns The int16 bit pattern of v in the low half of a word, and
 *  of hi in the high half. */
inline std::int32_t int16_pair(int v, int hi) {
    return static_cast<std::int32_t>(
        static_cast<std::uint32_t>(static_cast<std::uint16_t>(v)) |
        (static_cast<std::uint32_t>(static_cast<std::uint16_t>(hi)) << 16));
}

/** Packs rows r0 .. r0 + 7 of a Q6_K w into g[0 .. nb); a row past the
 *  last repeats the last (its lane is never stored). */
void pack_group_q6k(const Mat& w, std::uint32_t r0, GrpQ6K* g) {
    const std::size_t nb = w.cols / 256;
    const std::size_t rb = nb * 210;
    const std::byte* row[8];
    for (std::uint32_t l = 0; l < 8; ++l) {
        row[l] = w.data + std::min(r0 + l, w.rows - 1) * rb;
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i u[8][8];  // chunk c, row l: its 32 codes
        alignas(32) std::int32_t sc[16][8], scp[8][8];
        alignas(16) std::uint16_t hd[8];
        for (int l = 0; l < 8; ++l) {
            const std::byte* blk = row[l] + b * 210;
            hd[l] = load_u16(blk + 208);
            std::int8_t s8[16];
            std::memcpy(s8, blk + 192, 16);
            for (int s = 0; s < 16; ++s) {
                sc[s][l] = int16_pair(s8[s], s8[s]);
            }
            for (int q = 0; q < 8; ++q) {
                scp[q][l] = int16_pair(s8[2 * q], s8[2 * q + 1]);
            }
            __m256i c8[8];
            q6_k_chunks(blk, c8);
            for (int c = 0; c < 8; ++c) {
                u[c][l] = c8[c];
            }
        }
        for (int c = 0; c < 8; ++c) {
            transpose8x32(u[c], g[b].w[c]);
        }
        for (int s = 0; s < 16; ++s) {
            g[b].sc[s] = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(sc[s]));
        }
        for (int q = 0; q < 8; ++q) {
            g[b].scp[q] = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(scp[q]));
        }
        g[b].d = _mm256_cvtph_ps(
            _mm_load_si128(reinterpret_cast<const __m128i*>(hd)));
    }
}

/**
 * A packed Q6_K group (g, nb blocks) against kT tokens a[t]; aux is
 * unused (Q4_K's sub-block sums).
 *
 * @param out Row l, token t goes to out[l * stride + t], l < lanes.
 */
template <int kT>
void group_q6k_tokens(const GrpQ6K* g, std::size_t nb, const ActK* a,
                      const std::int32_t* const* /*aux*/, float* out,
                      std::size_t stride, std::uint32_t lanes) {
    __m256 acc[kT];
    for (int t = 0; t < kT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (std::size_t b = 0; b < nb; ++b) {
        __m256i isum[kT], corr[kT];
        for (int t = 0; t < kT; ++t) {
            isum[t] = _mm256_setzero_si256();
            corr[t] = _mm256_setzero_si256();
        }
        for (int c = 0; c < 8; ++c) {
            // Words 0-3 are sub-block 2c, 4-7 sub-block 2c + 1; two
            // words a madd.
            for (int j = 0; j < 8; j += 2) {
                const __m256i w0 = g[b].w[c][j];
                const __m256i w1 = g[b].w[c][j + 1];
                const __m256i s = g[b].sc[2 * c + j / 4];
                for (int t = 0; t < kT; ++t) {
                    const std::int8_t* x = a[t].qs + b * 256 + c * 32 + j * 4;
                    const __m256i p = _mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, bcast_word(x)),
                        _mm256_maddubs_epi16(w1, bcast_word(x + 4)));
                    isum[t] = _mm256_add_epi32(isum[t],
                                               _mm256_madd_epi16(p, s));
                }
            }
        }
        for (int q = 0; q < 8; ++q) {
            for (int t = 0; t < kT; ++t) {
                // bsums 2q and 2q + 1 of the block: one int16 pair.
                corr[t] = _mm256_add_epi32(
                    corr[t],
                    _mm256_madd_epi16(
                        g[b].scp[q],
                        bcast_word(reinterpret_cast<const std::int8_t*>(
                            a[t].bsums + b * 16 + q * 2))));
            }
        }
        for (int t = 0; t < kT; ++t) {
            const __m256i dot =
                _mm256_sub_epi32(isum[t], _mm256_slli_epi32(corr[t], 5));
            acc[t] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(dot),
                _mm256_mul_ps(g[b].d, _mm256_set1_ps(a[t].d[b])), acc[t]);
        }
    }
    for (int t = 0; t < kT; ++t) {
        alignas(32) float v[8];
        _mm256_store_ps(v, acc[t]);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            out[l * stride + t] = v[l];
        }
    }
}

/**
 * One Q6_K row against one token with group_q6k_tokens' bits, without
 * the packing: per block the same exact sum_s sc_s (q - 32) . x, here
 * as ggml's q . x - 32 . x per 32 codes and a horizontal int sum, then
 * the same float steps (one convert, d * x_d, an FMA) on a scalar.
 */
float row_q6k_exact(const std::byte* row, const ActK& a, std::size_t nb) {
    const __m256i m32s = _mm256_set1_epi8(32);
    float acc = 0.0f;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::byte* blk = row + i * 210;
        std::int8_t s8[16];
        std::memcpy(s8, blk + 192, 16);
        __m256i u[8];
        q6_k_chunks(blk, u);
        __m256i sumi = _mm256_setzero_si256();
        for (int c = 0; c < 8; ++c) {
            const __m256i x = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(a.qs + i * 256 + c * 32));
            const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(u[c], x),
                                               _mm256_maddubs_epi16(m32s, x));
            // Int16 lanes 0-7 hold weights 0-15 (sub-block 2c), 8-15
            // weights 16-31 (2c + 1).
            const __m256i s = _mm256_set_m128i(_mm_set1_epi16(s8[2 * c + 1]),
                                               _mm_set1_epi16(s8[2 * c]));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s));
        }
        acc = std::fma(static_cast<float>(hsum_i32(sumi)),
                       f16_to_f32(load_u16(blk + 208)) * a.d[i], acc);
    }
    return acc;
}

/** Q4_K's eight-row group kernels for kgroup_rows. */
struct KQ4K {
    using Grp = GrpQ4K;
    static constexpr std::size_t kBlk = 144;
    /** Aux words per block: each token's sub-block sums (two 16-wide
     *  sums each, at most 32 * 127 = 4064), two to a word. */
    static constexpr std::size_t kAux = 4;
    static void pack(const Mat& w, std::uint32_t r0, Grp* g) {
        pack_group_q4k(w, r0, g);
    }
    template <int T>
    static void tokens(const Grp* g, std::size_t nb, const ActK* a,
                       const std::int32_t* const* aux, float* out,
                       std::size_t stride, std::uint32_t lanes) {
        group_q4k_tokens<T>(g, nb, a, aux, out, stride, lanes);
    }
    static float exact(const std::byte* row, const ActK& a, std::size_t nb) {
        return row_q4k_exact(row, a, nb);
    }
    static void aux(const ActK& a, std::size_t nb, std::int32_t* dst) {
        for (std::size_t k = 0; k < nb * 4; ++k) {
            const std::int16_t* s = a.bsums + k * 4;
            dst[k] = int16_pair(s[0] + s[1], s[2] + s[3]);
        }
    }
};

/** Q6_K's eight-row group kernels for kgroup_rows. */
struct KQ6K {
    using Grp = GrpQ6K;
    static constexpr std::size_t kBlk = 210;
    static constexpr std::size_t kAux = 0;  // reads the bsums as they are
    static void pack(const Mat& w, std::uint32_t r0, Grp* g) {
        pack_group_q6k(w, r0, g);
    }
    template <int T>
    static void tokens(const Grp* g, std::size_t nb, const ActK* a,
                       const std::int32_t* const* aux, float* out,
                       std::size_t stride, std::uint32_t lanes) {
        group_q6k_tokens<T>(g, nb, a, aux, out, stride, lanes);
    }
    static float exact(const std::byte* row, const ActK& a, std::size_t nb) {
        return row_q6k_exact(row, a, nb);
    }
    static void aux(const ActK&, std::size_t, std::int32_t*) {}
};

/**
 * Rows [0, rows) of a Q4_K (K = KQ4K) or Q6_K (KQ6K) matrix against
 * tokens [t0, t1) of act(t): from four tokens, eight rows a group,
 * packed once per call (K::pack), two tokens a pass, the last token
 * alone; under four, K::exact per (row, token), whose packing would
 * cost more than it saves. Both give the same bits.
 */
template <class K, class Act>
void kgroup_rows(const Mat& w, std::uint32_t t0, std::uint32_t t1,
                 const Act& act, float* out, std::size_t stride) {
    using Grp = typename K::Grp;
    constexpr int kT = 2;
    const std::size_t nb = w.cols / 256;
    if (t1 - t0 < 4) {
        const std::size_t rb = nb * K::kBlk;
        for (std::uint32_t t = t0; t < t1; ++t) {
            const ActK a = act(t);
            for (std::uint32_t r = 0; r < w.rows; ++r) {
                out[r * stride + t] = K::exact(w.data + r * rb, a, nb);
            }
        }
        return;
    }
    // Hand-aligned, as block32_rows' scratch (GCC's allocator under the
    // target pragma gives 16 B).
    thread_local std::vector<std::byte> grp_bytes;
    thread_local std::vector<std::int32_t> aux;
    grp_bytes.resize((nb + 1) * sizeof(Grp));
    void* grp_p = grp_bytes.data();
    std::size_t grp_space = grp_bytes.size();
    Grp* const grp = static_cast<Grp*>(
        std::align(alignof(Grp), nb * sizeof(Grp), grp_p, grp_space));
    if constexpr (K::kAux > 0) {
        aux.resize((t1 - t0) * nb * K::kAux);
        for (std::uint32_t t = t0; t < t1; ++t) {
            K::aux(act(t), nb, aux.data() + (t - t0) * nb * K::kAux);
        }
    }
    const auto run = [&]<int T>(std::uint32_t r0, std::uint32_t t,
                                std::uint32_t lanes) {
        ActK a[T];
        const std::int32_t* c[T];
        for (int k = 0; k < T; ++k) {
            a[k] = act(t + k);
            c[k] = K::kAux > 0 ? aux.data() + (t + k - t0) * nb * K::kAux
                               : nullptr;
        }
        K::template tokens<T>(grp, nb, a, c, out + r0 * stride + t, stride,
                              lanes);
    };
    for (std::uint32_t r0 = 0; r0 < w.rows; r0 += 8) {
        const std::uint32_t lanes = std::min<std::uint32_t>(8, w.rows - r0);
        K::pack(w, r0, grp);
        std::uint32_t t = t0;
        for (; t + kT <= t1; t += kT) {
            run.template operator()<kT>(r0, t, lanes);
        }
        for (; t < t1; ++t) {
            run.template operator()<1>(r0, t, lanes);
        }
    }
}

/** Calls kgroup_rows for w's type and returns true, or returns false
 *  for a type that takes k_rows. */
template <class Act>
bool kgroup_rows_for(const Mat& w, std::uint32_t t0, std::uint32_t t1,
                     const Act& act, float* out, std::size_t stride) {
    if (w.type == gguf::TensorType::kQ4_K) {
        kgroup_rows<KQ4K>(w, t0, t1, act, out, stride);
        return true;
    }
    if (w.type == gguf::TensorType::kQ6_K) {
        kgroup_rows<KQ6K>(w, t0, t1, act, out, stride);
        return true;
    }
    return false;
}

}  // namespace

// The sse4 kernels (their AVX build when there is one; every AVX2 CPU
// has AVX) for what this file has no kernel of (i#1276).
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
namespace sse4k = sse4_avx;
#else
namespace sse4k = ::locus::backend;
#endif

void matvec_avx2(const Mat& w, std::span<const float> x,
                 std::span<float> out) {
    const float* const xs[1] = {x.data()};
    if (w.type == gguf::TensorType::kF32) {
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            dot_rows<1>(row_at<F32Row>(w, r), xs, w.cols, &out[r]);
        }
        return;
    }
    if (w.type == gguf::TensorType::kBF16) {
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            dot_rows<1>(row_at<BF16Row>(w, r), xs, w.cols, &out[r]);
        }
        return;
    }
    if (w.type == gguf::TensorType::kF16) {
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            dot_rows<1>(row_at<F16Row>(w, r), xs, w.cols, &out[r]);
        }
        return;
    }
    sse4k::matvec_sse4(w, x, out);
}

void matvec_batch_avx2(const Mat& w, std::span<const float> x_batch,
                       std::span<float> out_batch, std::uint32_t n) {
    if (w.type == gguf::TensorType::kF32) {
        batch_rows<F32Row>(w, x_batch.data(), out_batch.data(), n);
        return;
    }
    if (w.type == gguf::TensorType::kBF16) {
        batch_rows<BF16Row>(w, x_batch.data(), out_batch.data(), n);
        return;
    }
    if (w.type == gguf::TensorType::kF16) {
        batch_rows<F16Row>(w, x_batch.data(), out_batch.data(), n);
        return;
    }
    // Types with no AVX2 batch kernel but Q4_K / Q6_K (sse4 has theirs),
    // with more than one token (i#1684): dequantize a block of rows
    // (about kRowBlockBytes of f32) once, then the F32 batch over it.
    if (n > 1 && w.type != gguf::TensorType::kQ4_K &&
        w.type != gguf::TensorType::kQ6_K) {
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
            const Mat view{gguf::TensorType::kF32,
                           reinterpret_cast<const std::byte*>(block.data()),
                           m, w.cols};
            batch_rows<F32Row>(view, x_batch.data(),
                               out_batch.data() + std::size_t{r0} * n, n);
        }
        // A wide weight's one-row block can far exceed kRowBlockBytes;
        // give that memory back.
        if (block.capacity() * sizeof(float) > 2 * kRowBlockBytes) {
            std::vector<float>().swap(block);
        }
        return;
    }
    sse4k::matvec_batch_sse4(w, x_batch, out_batch, n);
}

void matvec_avx2_q8k(const Mat& w, std::span<const float> x,
                     std::span<float> out) {
    if (block32_type(w)) {
        thread_local std::vector<float> xd;
        thread_local std::vector<std::int8_t> xq;
        xd.resize(w.cols / 32);
        xq.resize(w.cols);
        quantize_activation_q8_0(x, xd.data(), xq.data());
        with_dec(w, [&](const auto& dec) {
            block32_rows(w, xd.data(), xq.data(), 0, 1, dec, out.data(), 1);
        });
        return;
    }
    if (k_type(w)) {
        const std::size_t nb = w.cols / 256;
        thread_local std::vector<float> hd;
        thread_local std::vector<std::int8_t> hqs;
        thread_local std::vector<std::int16_t> hbs;
        hd.resize(nb);
        hqs.resize(w.cols);
        hbs.resize(nb * 16);
        quantize_activation_q8k_sse4(x, hd.data(), hqs.data(), hbs.data());
        const ActK a{hd.data(), hqs.data(), hbs.data()};
        const auto act = [&](std::uint32_t) { return a; };
        if (!kgroup_rows_for(w, 0, 1, act, out.data(), 1)) {
            k_rows(w, 0, 1, act, out.data(), 1);
        }
        return;
    }
    sse4k::matvec_sse4_q8k(w, x, out);
}

bool q8k_batch_size_avx2(const Mat& w, std::uint32_t n, QuantBatch& b) {
    if (block32_type(w)) {
        // Q8_0 activations per token, as the sse4 block-32 layout; sized
        // here, as sse4 has no MXFP4 path.
        b.n = n;
        b.d.resize(std::size_t{w.cols} / 32 * n);
        b.qs.resize(std::size_t{w.cols} * n);
        b.bsums.clear();
        b.q6off.clear();
        return true;
    }
    if (!k_type(w)) {
        return sse4k::q8k_batch_size_sse4(w, n, b);
    }
    const std::size_t nb = w.cols / 256;
    b.n = n;
    b.d.resize(nb * n);
    b.qs.resize(std::size_t{w.cols} * n);
    b.bsums.resize(nb * 16 * n);
    b.q6off.clear();
    return true;
}

void q8k_batch_quantize_avx2(const Mat& w, std::span<const float> x_batch,
                             std::uint32_t t0, std::uint32_t t1,
                             QuantBatch& b) {
    if (block32_type(w)) {
        const std::size_t nb = w.cols / 32;
        for (std::uint32_t t = t0; t < t1; ++t) {
            quantize_activation_q8_0(x_batch.subspan(t * w.cols, w.cols),
                                     b.d.data() + t * nb,
                                     b.qs.data() + t * w.cols);
        }
        return;
    }
    if (!k_type(w)) {
        sse4k::q8k_batch_quantize_sse4(w, x_batch, t0, t1, b);
        return;
    }
    // Q2_K..Q6_K, IQ4_XS: per token the Q8_K quants in their plain
    // order.
    const std::size_t nb = w.cols / 256;
    for (std::uint32_t t = t0; t < t1; ++t) {
        quantize_activation_q8k_sse4(x_batch.subspan(t * w.cols, w.cols),
                                     b.d.data() + t * nb,
                                     b.qs.data() + t * w.cols,
                                     b.bsums.data() + t * nb * 16);
    }
}

void matvec_q8k_batch_pre_avx2(const Mat& w, const QuantBatch& b,
                               std::span<float> out_batch,
                               std::uint32_t n) {
    const bool kq = k_type(w);
    if (!block32_type(w) && !kq) {
        sse4k::matvec_q8k_batch_pre_sse4(w, b, out_batch, n);
        return;
    }
    // Tokens in tiles whose quantized activations stay in L2 (about
    // 96 KB), every row over each tile while it is in cache.
    const std::uint32_t tile = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, (std::size_t{96} << 10) / w.cols));
    if (kq) {
        const std::size_t nb = w.cols / 256;
        const auto act = [&](std::uint32_t t) {
            return ActK{b.d.data() + t * nb, b.qs.data() + t * w.cols,
                        b.bsums.data() + t * nb * 16};
        };
        for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
            if (!kgroup_rows_for(w, t0, std::min(n, t0 + tile), act,
                                 out_batch.data(), n)) {
                k_rows(w, t0, std::min(n, t0 + tile), act,
                       out_batch.data(), n);
            }
        }
        return;
    }
    with_dec(w, [&](const auto& dec) {
        for (std::uint32_t t0 = 0; t0 < n; t0 += tile) {
            block32_rows(w, b.d.data(), b.qs.data(), t0,
                         std::min(n, t0 + tile), dec, out_batch.data(), n);
        }
    });
}

void matvec_batch_avx2_q8k(const Mat& w, std::span<const float> x_batch,
                           std::span<float> out_batch, std::uint32_t n) {
    if (!block32_type(w) && !k_type(w)) {
        sse4k::matvec_batch_sse4_q8k(w, x_batch, out_batch, n);
        return;
    }
    thread_local QuantBatch b;
    if (!q8k_batch_size_avx2(w, n, b)) {
        // Not sized: n per-token calls, scattered row-major, so b is
        // never read in a layout another type left in it.
        thread_local std::vector<float> tmp;
        tmp.resize(w.rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            matvec_avx2_q8k(w, x_batch.subspan(t * w.cols, w.cols), tmp);
            for (std::uint32_t r = 0; r < w.rows; ++r) {
                out_batch[std::size_t{r} * n + t] = tmp[r];
            }
        }
        return;
    }
    q8k_batch_quantize_avx2(w, x_batch, 0, n, b);
    matvec_q8k_batch_pre_avx2(w, b, out_batch, n);
}

}  // namespace locus::backend

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#endif  // __x86_64__
