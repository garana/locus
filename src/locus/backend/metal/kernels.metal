// The Metal backend's kernels (i#865). Compiled from this source when
// the context opens (no prebuilt metallib): CMake embeds the file into
// the binary as a string.

#include <metal_stdlib>
using namespace metal;

struct AddParams {
    uint n;
};

// out[i] = a[i] + b[i] for i < n: the smoke-test kernel.
kernel void add_f32(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant AddParams& p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        out[i] = a[i] + b[i];
    }
}

// ---------------------------------------------------------------------
// Matvec (i#866): out[out_off + r] (+)= scale * dot(row r of W, x).
//
// A threadgroup of 128 threads (4 simdgroups) takes 8 rows, 16 lanes
// per row (two rows per simdgroup); lanes stride over the row's units
// and the 16 partial sums are added with simd shuffles within each
// half of the simdgroup. W starts w_off bytes into its buffer, a multiple
// of 8 for Q4_K (8-byte loads) and 16 for F32 (float4); Q8_0 and Q6_K
// read bytes. x_off is a multiple of 4 (float4 loads).

struct MvParams {
    ulong w_off;    // bytes into the weight buffer
    ulong out_off;  // floats into the output buffer
    ulong expert_bytes;  // routed: w_off + route[route_slot] * this
    uint rows;
    uint cols;
    uint accumulate;
    uint x_off;
    float scale;
    uint route_slot;  // kNoRoute: w_off as is
    // Several slots in one dispatch (MoE's k experts, i#868): slot s
    // takes threadgroups [s, s + 1) * groups-a-slot, the expert at
    // route[route_slot + s], x at + s * x_slot_stride and out at
    // + s * out_slot_stride. 1 slot otherwise.
    uint n_slots;
    uint x_slot_stride;
    uint out_slot_stride;
    uint slot_div;  // x of slot s is at + (s / slot_div) * x_slot_stride
    // Q4_K only, rows not accumulated (i#1064): rows 2 i and 2 i + 1 of
    // each rope_hd-wide head rotate by cs[(2 i) % rope_hd ..] (cos, sin)
    // before the store, as rope_norm would after it. 0: none.
    uint rope_hd;
    // The _pn kernels (i#1064, F32 and Q8_0): x is the residual before
    // its RMSNorm, read as x * nw (buffer 9), its x^2 summed over the
    // row, the dot scaled by 1 / sqrt(mean + eps) (rmsnorm_f32's formula).
    float eps;
};

constant constexpr uint kNoRoute = 0xFFFFFFFFu;

// The weight's byte offset: w_off, plus a routed expert's (MoE on the
// GPU, i#868: the expert id read from the route buffer at buffer 7).
inline ulong mv_w_off(constant MvParams& p, device const uint* route,
                      uint slot) {
    return p.route_slot == kNoRoute
               ? p.w_off
               : p.w_off + ulong(route[p.route_slot + slot]) * p.expert_bytes;
}

constant constexpr uint kMvLanes = 16;
constant constexpr uint kMvRows = 8;

// The sum of v over the 16 lanes of this half of the simdgroup.
inline float half_simd_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline void mv_store(device float* out, constant MvParams& p, uint slot,
                     uint r, uint lane, float acc) {
    const float s = half_simd_sum(acc);
    if (lane == 0 && r < p.rows) {
        device float* o =
            out + p.out_off + ulong(slot) * p.out_slot_stride + r;
        const float v = p.scale * s;
        *o = p.accumulate != 0 ? *o + v : v;
    }
}

inline float hsum(float4 v) { return v.x + v.y + v.z + v.w; }

// The _pn kernels' scale from the row's sum of squares.
inline float mv_inv_rms(float ss, constant MvParams& p) {
    return 1.0f / sqrt(ss / float(p.cols) + p.eps);
}

inline float f16_at(device const uchar* b) {
    return float(as_type<half>(ushort(b[0] | (b[1] << 8))));
}

// F32: units of 4 columns.
// mv_f32 with the RMSNorm prologue compiled in (PN) or out, so the
// plain kernel is the code it was (i#1064).
template <bool PN>
inline void mv_f32_impl(device const uchar* w,
    device const float* xb,
    device float* out,
    constant MvParams& p,
    device const uint* route,
    device const float* nw,
    uint tg,
    uint tid) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f, ss = 0.0f;  // ss: prenorm's sum of x^2
    if (r < p.rows) {
        device const float4* row =
            (device const float4*)(w + wo +
                                      (ulong)r * p.cols * 4);
        device const float4* x = (device const float4*)(xs);
        device const float4* g = (device const float4*)(nw);
        for (uint u = lane; u < p.cols / 4; u += kMvLanes) {
            float4 xv = x[u];
            if (PN) {
                ss += dot(xv, xv);
                xv *= g[u];
            }
            acc += dot(row[u], xv);
        }
    }
    if (PN) {
        acc *= mv_inv_rms(half_simd_sum(ss), p);
    }
    mv_store(out, p, slot, r, lane, acc);
}

kernel void mv_f32(device const uchar* w [[buffer(0)]],
                   device const float* xb [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   constant MvParams& p [[buffer(3)]],
                   device const uint* route [[buffer(7)]],
                   device const float* nw [[buffer(9)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    mv_f32_impl<false>(w, xb, out, p, route, nw, tg, tid);
}

kernel void mv_f32_pn(device const uchar* w [[buffer(0)]],
                   device const float* xb [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   constant MvParams& p [[buffer(3)]],
                   device const uint* route [[buffer(7)]],
                   device const float* nw [[buffer(9)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    mv_f32_impl<true>(w, xb, out, p, route, nw, tg, tid);
}

// Q8_0: 34-byte blocks (f16 d, 32 int8). Units are blocks; the block
// stride is not a multiple of 4, so the quants load as bytes.
// mv_q8_0 with the RMSNorm prologue compiled in (PN) or out, so the
// plain kernel is the code it was (i#1064).
template <bool PN>
inline void mv_q8_0_impl(device const uchar* w,
    device const float* xb,
    device float* out,
    constant MvParams& p,
    device const uint* route,
    device const float* nw,
    uint tg,
    uint tid) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f, ss = 0.0f;  // ss: prenorm's sum of x^2
    if (r < p.rows) {
        const uint nb = p.cols / 32;
        device const uchar* row = w + wo + (ulong)r * nb * 34;
        device const float* x = xs;
        for (uint b = lane; b < nb; b += kMvLanes) {
            device const uchar* blk = row + b * 34;
            device const char* q = (device const char*)(blk + 2);
            device const float4* xv = (device const float4*)(x + b * 32);
            device const float4* gv = (device const float4*)(nw + b * 32);
            float s = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                const float4 qv(q[4 * k], q[4 * k + 1], q[4 * k + 2],
                                q[4 * k + 3]);
                float4 xk = xv[k];
                if (PN) {
                    ss += dot(xk, xk);
                    xk *= gv[k];
                }
                s += dot(qv, xk);
            }
            acc += f16_at(blk) * s;
        }
    }
    if (PN) {
        acc *= mv_inv_rms(half_simd_sum(ss), p);
    }
    mv_store(out, p, slot, r, lane, acc);
}

kernel void mv_q8_0(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    device const float* nw [[buffer(9)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    mv_q8_0_impl<false>(w, xb, out, p, route, nw, tg, tid);
}

// Q8_0 over several activation columns (i#1184: one decode token from
// each of N sequences): each weight block is read once and dotted with
// every column's x, so N sequences cost about one matvec's weight
// traffic. n_slots columns (at most kMvCols), column c's x at x_off +
// c * x_slot_stride and its output at out_off + c * out_slot_stride.
// A lane takes kMvColRpl rows of a 16-lane group, so each x float4 it
// loads serves that many rows: the column loads, not the weights, bound
// this kernel (each lane reads N x float4 per weight float4).
constant constexpr uint kMvColRpl = 4;
constant constexpr uint kMvColRows = kMvRows * kMvColRpl;  // a group
// PN: the RMSNorm prologue, as mv_q8_0_pn's: each column's x^2 summed
// over the row in the lane's own block order, whatever N is, so a
// column's bits do not depend on the columns beside it.
template <uint N, bool PN>
inline void mv_q8_0_cols_impl(device const uchar* w, device const float* xb,
                              device float* out, constant MvParams& p,
                              device const float* nw, uint tg, uint tid) {
    const uint lane = tid % kMvLanes;
    // Rows r0, r0 + kMvRows, ... (kMvColRpl of them) for this lane.
    const uint r0 = tg * kMvColRows + tid / kMvLanes;
    // Columns past n_slots (N rounds it up) read column 0 and are not
    // stored.
    device const float* xc[N];
    for (uint c = 0; c < N; ++c) {
        xc[c] = xb + p.x_off +
                ulong(c < p.n_slots ? c : 0) * p.x_slot_stride;
    }
    float acc[kMvColRpl][N];
    for (uint i = 0; i < kMvColRpl; ++i)
        for (uint c = 0; c < N; ++c) acc[i][c] = 0.0f;
    float ss[N];  // PN: each column's sum of x^2
    for (uint c = 0; c < N; ++c) ss[c] = 0.0f;
    const uint nb = p.cols / 32;
    device const uchar* rows[kMvColRpl];
    for (uint i = 0; i < kMvColRpl; ++i) {
        const uint r = r0 + i * kMvRows;
        rows[i] = w + p.w_off + ulong(r < p.rows ? r : 0) * nb * 34;
    }
    for (uint b = lane; b < nb; b += kMvLanes) {
        float sum[kMvColRpl][N];
        for (uint i = 0; i < kMvColRpl; ++i)
            for (uint c = 0; c < N; ++c) sum[i][c] = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            float4 xv[N];
            for (uint c = 0; c < N; ++c) {
                xv[c] = ((device const float4*)(xc[c] + b * 32))[k];
            }
            if (PN) {
                const float4 g = ((device const float4*)(nw + b * 32))[k];
                for (uint c = 0; c < N; ++c) {
                    ss[c] += dot(xv[c], xv[c]);
                    xv[c] *= g;
                }
            }
            for (uint i = 0; i < kMvColRpl; ++i) {
                device const char* q =
                    (device const char*)(rows[i] + b * 34 + 2) + 4 * k;
                const float4 qv(q[0], q[1], q[2], q[3]);
                for (uint c = 0; c < N; ++c) sum[i][c] += dot(qv, xv[c]);
            }
        }
        for (uint i = 0; i < kMvColRpl; ++i) {
            const float d = f16_at(rows[i] + b * 34);
            for (uint c = 0; c < N; ++c) acc[i][c] += d * sum[i][c];
        }
    }
    float inv[N];
    for (uint c = 0; c < N; ++c) {
        inv[c] = PN ? mv_inv_rms(half_simd_sum(ss[c]), p) : 1.0f;
    }
    for (uint i = 0; i < kMvColRpl; ++i) {
        const uint r = r0 + i * kMvRows;
        for (uint c = 0; c < N; ++c) {
            // Scaled a lane before the sum, as mv_q8_0_pn: a column then
            // gets the bits a matvec of it gives, so one column can run
            // mv_q8_0 itself.
            const float t = half_simd_sum(PN ? acc[i][c] * inv[c]
                                             : acc[i][c]);
            if (lane == 0 && r < p.rows && c < p.n_slots) {
                device float* o = out + p.out_off +
                                  ulong(c) * p.out_slot_stride + r;
                const float v = p.scale * t;
                *o = p.accumulate != 0 ? *o + v : v;
            }
        }
    }
}

#define MV_Q8_0_COLS(N, PN, SUF)                                          \
    kernel void mv_q8_0_cols##N##SUF(                                     \
        device const uchar* w [[buffer(0)]],                              \
        device const float* xb [[buffer(1)]],                             \
        device float* out [[buffer(2)]],                                  \
        constant MvParams& p [[buffer(3)]],                               \
        device const float* nw [[buffer(9)]],                             \
        uint tg [[threadgroup_position_in_grid]],                         \
        uint tid [[thread_index_in_threadgroup]]) {                       \
        mv_q8_0_cols_impl<N, PN>(w, xb, out, p, nw, tg, tid);             \
    }
MV_Q8_0_COLS(2, false, )
MV_Q8_0_COLS(4, false, )
MV_Q8_0_COLS(2, true, _pn)
MV_Q8_0_COLS(4, true, _pn)

kernel void mv_q8_0_pn(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    device const float* nw [[buffer(9)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    mv_q8_0_impl<true>(w, xb, out, p, route, nw, tg, tid);
}

// F16: units of 4 columns (8-byte loads: w_off a multiple of 8).
kernel void mv_f16(device const uchar* w [[buffer(0)]],
                   device const float* xb [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   constant MvParams& p [[buffer(3)]],
                   device const uint* route [[buffer(7)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        device const half4* row =
            (device const half4*)(w + wo +
                                      (ulong)r * p.cols * 2);
        device const float4* x = (device const float4*)(xs);
        for (uint u = lane; u < p.cols / 4; u += kMvLanes) {
            acc += dot(float4(row[u]), x[u]);
        }
    }
    mv_store(out, p, slot, r, lane, acc);
}

// BF16: units of 4 columns (8-byte loads), widened by a shift.
kernel void mv_bf16(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        device const ushort4* row =
            (device const ushort4*)(w + wo +
                                      (ulong)r * p.cols * 2);
        device const float4* x = (device const float4*)(xs);
        for (uint u = lane; u < p.cols / 4; u += kMvLanes) {
            const uint4 v = uint4(row[u]) << 16;
            acc += dot(as_type<float4>(v), x[u]);
        }
    }
    mv_store(out, p, slot, r, lane, acc);
}

// Q4_0: 18-byte blocks of 32 (f16 d, 16 bytes): element j is the low
// nibble of byte j minus 8, element j + 16 the high one.
kernel void mv_q4_0(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        const uint nb = p.cols / 32;
        device const uchar* row = w + wo + (ulong)r * nb * 18;
        device const float* x = xs;
        for (uint b = lane; b < nb; b += kMvLanes) {
            device const uchar* blk = row + b * 18;
            device const uchar* q = blk + 2;
            device const float4* xv = (device const float4*)(x + b * 32);
            float s = 0.0f;
            for (uint k = 0; k < 4; ++k) {
                const uchar4 v(q[4 * k], q[4 * k + 1], q[4 * k + 2],
                               q[4 * k + 3]);
                s += dot(float4(v & uchar4(0xF)) - 8.0f, xv[k]);
                s += dot(float4(v >> 4) - 8.0f, xv[k + 4]);
            }
            acc += f16_at(blk) * s;
        }
    }
    mv_store(out, p, slot, r, lane, acc);
}

// Q5_0: 22-byte blocks of 32 (f16 d, 32-bit qh, 16 bytes): element j
// is (low nibble of byte j | bit j of qh << 4) - 16, element j + 16
// (high nibble | bit j + 16 << 4) - 16.
kernel void mv_q5_0(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        const uint nb = p.cols / 32;
        device const uchar* row = w + wo + (ulong)r * nb * 22;
        device const float* x = xs;
        for (uint b = lane; b < nb; b += kMvLanes) {
            device const uchar* blk = row + b * 22;
            const uint qh = uint(blk[2]) | (uint(blk[3]) << 8) |
                            (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
            device const uchar* q = blk + 6;
            device const float* xv = x + b * 32;
            float s = 0.0f;
            for (uint j = 0; j < 16; ++j) {
                const int lo = int((q[j] & 0xF) | (((qh >> j) & 1) << 4));
                const int hi =
                    int((q[j] >> 4) | (((qh >> (j + 16)) & 1) << 4));
                s += float(lo - 16) * xv[j] + float(hi - 16) * xv[j + 16];
            }
            acc += f16_at(blk) * s;
        }
    }
    mv_store(out, p, slot, r, lane, acc);
}

// Q4_K: 144-byte super-blocks of 256 (f16 d and dmin, 12 packed 6-bit
// scale / min pairs, 128 nibble bytes). A unit is one pair of
// sub-blocks 2j, 2j + 1, which share 32 nibble bytes (low, high).

// ggml's get_scale_min_k4 for sub-block j.
inline void q4k_scale_min(uint j, device const uchar* q, thread float& sc,
                          thread float& mn) {
    if (j < 4) {
        sc = float(q[j] & 63);
        mn = float(q[j + 4] & 63);
    } else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        mn = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// The threadgroup is 2 simdgroups of 2 rows each (kQ4Rows a group).
// Lane l works on blocks l / 8, + 4, ...: in each it takes 8 elements
// from four sub-blocks, those at 8 (l % 4) of sub-blocks 2 jq, 2 jq + 1,
// 2 jq + 4 and 2 jq + 5 (jq = l % 8 / 4): two 8-byte runs of nibbles.
// The 32 activations and their four sums are loaded once and serve
// both rows. (The layout of ggml's Metal Q4_K matvec.)
constant constexpr uint kQ4Rows = 4;

// Four nibbles of v at shift sh as floats: two at a time land in the
// mantissas of f16 1024 + n (exact), as Vulkan's matvec_q4_k.comp
// decodes them (i#1064: the uchar4 -> float4 conversion bounded this
// kernel on the M4).
inline float4 nib4(uint v, uint sh) {
    const half2 n02 =
        as_type<half2>(((v >> sh) & 0x000f000fu) | 0x64006400u);
    const half2 n13 =
        as_type<half2>(((v >> (sh + 8)) & 0x000f000fu) | 0x64006400u);
    return float4(float(n02.x), float(n13.x), float(n02.y), float(n13.y)) -
           1024.0f;
}

inline float dot8(float4 a, float4 b, uint2 q, uint sh) {
    return dot(nib4(q.x, sh), a) + dot(nib4(q.y, sh), b);
}

kernel void mv_q4_k(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    device const float* cs [[buffer(8)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint gps = (p.rows + kQ4Rows - 1) / kQ4Rows;  // groups a slot
    const uint slot = tg / gps;
    const uint r0 = tg % gps * kQ4Rows + sg * 2;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    const uint nb = p.cols / 256;
    const ulong row_bytes = ulong(nb) * 144;
    const uint ix = lane / 8, jq = (lane % 8) / 4, ir = lane % 4;
    device const uchar* w0 = w + wo + ulong(r0) * row_bytes;
    device const float* x = xs + 64 * jq + 8 * ir;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = ix; b < nb; b += 4) {
        device const float4* y = (device const float4*)(x + b * 256);
        // Elements of sub-blocks 2 jq, 2 jq + 1, 2 jq + 4, 2 jq + 5.
        const float4 a0 = y[0], a1 = y[1], b0 = y[8], b1 = y[9];
        const float4 c0 = y[32], c1 = y[33], e0 = y[40], e1 = y[41];
        const float s0 = hsum(a0 + a1), s1 = hsum(b0 + b1);
        const float s2 = hsum(c0 + c1), s3 = hsum(e0 + e1);
        for (uint i = 0; i < 2; ++i) {
            if (r0 + i >= p.rows) {
                break;
            }
            device const uchar* blk = w0 + i * row_bytes + b * 144;
            const half2 dm = *(device const half2*)blk;
            float sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3;
            q4k_scale_min(2 * jq, blk + 4, sc0, mn0);
            q4k_scale_min(2 * jq + 1, blk + 4, sc1, mn1);
            q4k_scale_min(2 * jq + 4, blk + 4, sc2, mn2);
            q4k_scale_min(2 * jq + 5, blk + 4, sc3, mn3);
            device const uchar* q = blk + 16 + 32 * jq + 8 * ir;
            const uint2 lo = *(device const uint2*)q;
            const uint2 hi = *(device const uint2*)(q + 64);
            const float v = float(dm.x) * (sc0 * dot8(a0, a1, lo, 0) +
                                           sc1 * dot8(b0, b1, lo, 4) +
                                           sc2 * dot8(c0, c1, hi, 0) +
                                           sc3 * dot8(e0, e1, hi, 4)) -
                            float(dm.y) * (mn0 * s0 + mn1 * s1 + mn2 * s2 +
                                           mn3 * s3);
            if (i == 0) {
                acc0 += v;
            } else {
                acc1 += v;
            }
        }
    }
    const float t0 = simd_sum(acc0), t1 = simd_sum(acc1);
    if (lane == 0 && p.rope_hd != 0 && r0 + 1 < p.rows) {
        // The pair (r0, r0 + 1), r0 even: rope_norm's rotation, on the
        // values it would read back.
        device float* o = out + p.out_off + ulong(slot) * p.out_slot_stride;
        const uint e = r0 % p.rope_hd;
        const float c = cs[e], s = cs[e + 1];
        const float a = p.scale * t0, b = p.scale * t1;
        o[r0] = a * c - b * s;
        o[r0 + 1] = a * s + b * c;
        return;
    }
    if (lane == 0) {
        for (uint i = 0; i < 2 && r0 + i < p.rows; ++i) {
            device float* o =
                out + p.out_off + ulong(slot) * p.out_slot_stride + r0 + i;
            const float v = p.scale * (i == 0 ? t0 : t1);
            *o = p.accumulate != 0 ? *o + v : v;
        }
    }
}

// K-quants over several activation columns (i#1184): 8 lanes a row,
// 4 rows a simdgroup, 2 simdgroups. A lane takes one unit of a block at
// a time, the elements a run of bytes holds, dequantizes it once and
// dots it with every column's x, read straight from memory (each
// column's x is read once per row either way). A row's sum runs in the
// same order whatever the column count, so a column's bits do not
// depend on N or on the columns beside it.
// Q6_K unit u (4 a block): half n = u / 2, l0 = 16 (u & 1). Its four
// runs (quarters v = 0..3) are elements 128 n + 32 v + l0 + 0..15: low
// 4 bits from ql[64 n + 32 (v & 1) + l0 ..] (the high nibble for
// v >= 2), high 2 from qh[32 n + l0 ..] >> 2 v, scale
// sc[8 n + (u & 1) + 2 v]. Byte loads: the stride is 210.
struct KColQ6 {
    static constant constexpr uint kBlockBytes = 210;
    static constant constexpr uint kUnits = 4;
    static constant constexpr uint kRuns = 4;
    static uint run_at(uint u, uint r) {
        return 32 * (u / 2) + 8 * r + 4 * (u & 1);
    }
    static void deq(device const uchar* blk, uint u, thread float4* lx) {
        const uint n = u / 2, l0 = 16 * (u & 1);
        device const uchar* ql = blk + 64 * n + l0;
        device const uchar* qh = blk + 128 + 32 * n + l0;
        device const char* sc = (device const char*)(blk + 192 + 8 * n +
                                                     (u & 1));
        const float d = f16_at(blk + 208);
        const float dv[4] = {d * float(sc[0]), d * float(sc[2]),
                             d * float(sc[4]), d * float(sc[6])};
        for (uint k = 0; k < 4; ++k) {
            float4 v[4];
            for (uint e = 0; e < 4; ++e) {
                const uint i = 4 * k + e;
                const uint lo = ql[i], hi = ql[32 + i], h = qh[i];
                v[0][e] = float(int((lo & 0xF) | ((h & 3) << 4)) - 32);
                v[1][e] = float(int((hi & 0xF) | (((h >> 2) & 3) << 4)) - 32);
                v[2][e] = float(int((lo >> 4) | (((h >> 4) & 3) << 4)) - 32);
                v[3][e] = float(int((hi >> 4) | ((h >> 6) << 4)) - 32);
            }
            for (uint r = 0; r < 4; ++r) lx[4 * r + k] = dv[r] * v[r];
        }
    }
};
// K::kUnits lanes a row, so a lane takes unit tx of every block in
// turn; kKColSg simdgroups a threadgroup share each block's x for all
// N columns, staged in threadgroup memory (each lane loading its own
// x from memory bounded these at 8 columns: x reads grew with rows x
// N). The staging does not change the values, so a row's sum is the
// same at any N.
constant constexpr uint kKColSg = 8;
template <uint N, typename K>
inline void mv_k_cols_impl(device const uchar* w, device const float* xb,
                           device float* out, constant MvParams& p,
                           threadgroup float4* xs, uint tg, uint sg,
                           uint lane) {
    constexpr uint LPR = K::kUnits;
    const uint tx = lane % LPR, ty = lane / LPR;
    const uint r = tg * (kKColSg * 32 / LPR) + sg * (32 / LPR) + ty;
    const uint tid = sg * 32 + lane;
    const uint nb = p.cols / 256;
    device const uchar* row =
        w + p.w_off + ulong(r < p.rows ? r : 0) * nb * K::kBlockBytes;
    float acc[N];
    for (uint c = 0; c < N; ++c) acc[c] = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        // Block b's 64 float4 of x for each column (0 past n_slots).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < N * 64; i += kKColSg * 32) {
            const uint c = i / 64, k = i % 64;
            xs[i] = c < p.n_slots
                        ? ((device const float4*)(xb + p.x_off +
                                                  ulong(c) *
                                                      p.x_slot_stride))
                              [64 * b + k]
                        : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 lx[4 * K::kRuns];
        K::deq(row + b * K::kBlockBytes, tx, lx);
        for (uint c = 0; c < N; ++c) {
            threadgroup const float4* y = xs + 64 * c;
            float sum = 0.0f;
            for (uint rn = 0; rn < K::kRuns; ++rn) {
                threadgroup const float4* yr = y + K::run_at(tx, rn);
                sum += dot(lx[4 * rn], yr[0]) + dot(lx[4 * rn + 1], yr[1]) +
                       dot(lx[4 * rn + 2], yr[2]) + dot(lx[4 * rn + 3], yr[3]);
            }
            acc[c] += sum;
        }
    }
    for (uint c = 0; c < N; ++c) {
        float t = acc[c];
        if (LPR >= 8) {
            t += simd_shuffle_down(t, 4);
        }
        t += simd_shuffle_down(t, 2);
        t += simd_shuffle_down(t, 1);
        if (tx == 0 && r < p.rows && c < p.n_slots) {
            device float* o = out + p.out_off + ulong(c) * p.out_slot_stride + r;
            const float v = p.scale * t;
            *o = p.accumulate != 0 ? *o + v : v;
        }
    }
}

#define MV_K_COLS(NAME, N, K)                                             \
    kernel void NAME(device const uchar* w [[buffer(0)]],                 \
                     device const float* xb [[buffer(1)]],                \
                     device float* out [[buffer(2)]],                     \
                     constant MvParams& p [[buffer(3)]],                  \
                     uint tg [[threadgroup_position_in_grid]],            \
                     uint sg [[simdgroup_index_in_threadgroup]],          \
                     uint lane [[thread_index_in_simdgroup]]) {           \
        threadgroup float4 xs[N * 64];                                    \
        mv_k_cols_impl<N, K>(w, xb, out, p, xs, tg, sg, lane);            \
    }
MV_K_COLS(mv_q6_k_cols4, 4, KColQ6)
MV_K_COLS(mv_q6_k_cols8, 8, KColQ6)

// Q5_K: 176-byte super-blocks of 256 (f16 d and dmin, 12 packed
// scale / min bytes as Q4_K's, 32 qh bytes, 128 nibble bytes). Pair j
// (sub-blocks 2 j and 2 j + 1) takes nibble bytes 32 j ..: element
// 64 j + l is (low nibble of byte l | bit 2 j of qh[l] << 4), element
// 64 j + 32 + l (high nibble | bit 2 j + 1 << 4). A unit is one pair.
kernel void mv_q5_k(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        const uint nb = p.cols / 256;
        device const uchar* row = w + wo + (ulong)r * nb * 176;
        device const float* x = xs;
        for (uint u = lane; u < nb * 4; u += kMvLanes) {
            const uint b = u >> 2, j = u & 3;
            device const uchar* blk = row + b * 176;
            float sc0, mn0, sc1, mn1;
            q4k_scale_min(2 * j, blk + 4, sc0, mn0);
            q4k_scale_min(2 * j + 1, blk + 4, sc1, mn1);
            device const uchar* qh = blk + 16;
            device const uchar* q = blk + 48 + 32 * j;
            device const float* xl = x + b * 256 + 64 * j;
            float sq0 = 0.0f, sx0 = 0.0f, sq1 = 0.0f, sx1 = 0.0f;
            for (uint l = 0; l < 32; ++l) {
                const uint h = qh[l] >> (2 * j);
                const float a = xl[l], c = xl[l + 32];
                sq0 += float((q[l] & 0xF) | ((h & 1) << 4)) * a;
                sq1 += float((q[l] >> 4) | ((h & 2) << 3)) * c;
                sx0 += a;
                sx1 += c;
            }
            const float d = f16_at(blk), dmin = f16_at(blk + 2);
            acc += d * sc0 * sq0 - dmin * mn0 * sx0;
            acc += d * sc1 * sq1 - dmin * mn1 * sx1;
        }
    }
    mv_store(out, p, slot, r, lane, acc);
}

// Q6_K: 210-byte super-blocks of 256 (128 ql, 64 qh, 16 int8 scales,
// f16 d at 208). Half n (0, 1) of a block holds elements 128 n ..; its
// l in [0, 32) gives elements l, l + 32, l + 64 and l + 96 with scales
// sc[8 n + l / 16 + {0, 2, 4, 6}]. The block stride is not a multiple
// of 4, so the bytes load one at a time.
//
// One row's dot over its kMvLanes lanes, in one of two layouts (i#1058),
// picked by the GPU: Halves, ggml's, gives each lane 4 l of one half of
// one block (lanes 0-7 the first half, 8-15 the second), so neighbouring
// lanes read neighbouring bytes; the other gives each lane a unit (n, i)
// of 16 l, 4 units a block, so a lane's loads walk 16 bytes on its own.
// The M2 (Apple family 8) reads Q6_K at about twice the bandwidth with
// Halves; the M4 (family 9) is a few percent faster with units.
// Halves's 16 lanes (2 halves x 8 lanes x 4 l) cover a block exactly.
static_assert(kMvLanes == 16, "q6k_row_dot: Halves needs 16 lanes a row");
template <bool Halves>
inline float q6k_row_dot(device const uchar* row, device const float* x,
                         uint nb, uint lane) {
    float acc = 0.0f;
    const uint per_block = Halves ? 1 : 4;
    const uint first = Halves ? 0 : lane;
    const uint step = Halves ? 1 : kMvLanes;
    for (uint u = first; u < nb * per_block; u += step) {
        // The (block, half, first l) this lane takes now.
        const uint b = Halves ? u : u >> 2;
        const uint n = Halves ? lane / 8 : (u >> 1) & 1;
        const uint l0 = Halves ? 4 * (lane % 8) : 16 * (u & 1);
        const uint len = Halves ? 4 : 16;
        device const uchar* blk = row + b * 210;
        device const uchar* ql = blk + 64 * n + l0;
        device const uchar* qh = blk + 128 + 32 * n + l0;
        device const char* sc =
            (device const char*)(blk + 192) + 8 * n + l0 / 16;
        device const float* xs = x + b * 256 + 128 * n + l0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint l = 0; l < len; ++l) {
            const uint a = ql[l], c = ql[l + 32], h = qh[l];
            const int q0 = int((a & 0xF) | ((h & 3) << 4)) - 32;
            const int q1 = int((c & 0xF) | (((h >> 2) & 3) << 4)) - 32;
            const int q2 = int((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
            const int q3 = int((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
            s0 += float(q0) * xs[l];
            s1 += float(q1) * xs[l + 32];
            s2 += float(q2) * xs[l + 64];
            s3 += float(q3) * xs[l + 96];
        }
        acc += f16_at(blk + 208) *
               (float(sc[0]) * s0 + float(sc[2]) * s1 + float(sc[4]) * s2 +
                float(sc[6]) * s3);
    }
    return acc;
}

template <bool Halves>
inline void mv_q6_k_impl(device const uchar* w, device const float* xb,
                         device float* out, constant MvParams& p,
                         device const uint* route, uint tg, uint tid) {
    const uint lane = tid % kMvLanes;
    const uint gps = (p.rows + kMvRows - 1) / kMvRows;  // groups a slot
    const uint slot = tg / gps;
    const uint r = tg % gps * kMvRows + tid / kMvLanes;
    const ulong wo = mv_w_off(p, route, slot);  // the weight's bytes
    device const float* xs =
        xb + p.x_off + ulong(slot / p.slot_div) * p.x_slot_stride;
    float acc = 0.0f;
    if (r < p.rows) {
        const uint nb = p.cols / 256;
        acc = q6k_row_dot<Halves>(w + wo + (ulong)r * nb * 210, xs, nb,
                                  lane);
    }
    mv_store(out, p, slot, r, lane, acc);
}

kernel void mv_q6_k(device const uchar* w [[buffer(0)]],
                    device const float* xb [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant MvParams& p [[buffer(3)]],
                    device const uint* route [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    mv_q6_k_impl<false>(w, xb, out, p, route, tg, tid);
}

kernel void mv_q6_k_halves(device const uchar* w [[buffer(0)]],
                           device const float* xb [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant MvParams& p [[buffer(3)]],
                           device const uint* route [[buffer(7)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    mv_q6_k_impl<true>(w, xb, out, p, route, tg, tid);
}

// ---------------------------------------------------------------------
// The text forward's other steps (i#866). Offsets count floats.

// The sum of v over a threadgroup of up to 1024 threads (32
// simdgroups); every thread gets it. `part` holds 32 floats.
inline float group_sum(float v, threadgroup float* part, uint tid,
                       uint n_threads) {
    v = simd_sum(v);
    const uint sg = tid / 32, n_sg = (n_threads + 31) / 32;
    if (tid % 32 == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < n_sg; ++i) {
        s += part[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float group_max(float v, threadgroup float* part, uint tid,
                       uint n_threads) {
    v = simd_max(v);
    const uint sg = tid / 32, n_sg = (n_threads + 31) / 32;
    if (tid % 32 == 0) {
        part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (uint i = 0; i < n_sg; ++i) {
        m = max(m, part[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

struct NormParams {
    uint n;
    float eps;
};

// out = x / sqrt(mean(x^2) + eps) * w, one threadgroup.
kernel void rmsnorm_f32(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant NormParams& p [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += nt) {
        s += x[i] * x[i];
    }
    s = group_sum(s, part, tid, nt);
    const float inv = 1.0f / sqrt(s / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += nt) {
        out[i] = x[i] * inv * w[i];
    }
}

struct RopeParams {
    ulong off;      // the first head's first float
    uint n_heads;
    uint head_dim;
    uint neox;      // NEOX pairs (i, i + head_dim / 2), else (2 i, 2 i + 1)
};

// In place, pair i of each head rotated by cs[2 i] (cos) and
// cs[2 i + 1] (sin): elements (2 i, 2 i + 1) (rope_norm), or (i,
// i + head_dim / 2) with neox (the same angle per pair): one thread a
// pair.
kernel void rope_norm(device float* v [[buffer(0)]],
                      device const float* cs [[buffer(1)]],
                      constant RopeParams& p [[buffer(2)]],
                      uint g [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim / 2;
    if (g >= p.n_heads * half_d) {
        return;
    }
    const uint h = g / half_d, i = g % half_d;
    device float* hv = v + p.off + h * p.head_dim;
    device float* e0 = p.neox != 0 ? hv + i : hv + 2 * i;
    device float* e1 = p.neox != 0 ? hv + i + half_d : hv + 2 * i + 1;
    const float c = cs[2 * i], s = cs[2 * i + 1];
    const float a = *e0, b = *e1;
    *e0 = a * c - b * s;
    *e1 = a * s + b * c;
}

// Paged attention for one query over positions [0, n_pos): position t
// of the sequence is at blocks[t / bt] * block_floats + layer_off +
// (t % bt) * kv_dim (K), and v_off past it (V); head h reads KV head
// h / (n_heads / n_kv_heads).
struct AttnParams {
    ulong block_floats;
    ulong layer_off;
    ulong v_off;
    uint n_pos;
    uint block_tokens;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float kq_scale;
};

inline ulong kv_row(constant AttnParams& p, device const uint* blocks,
                    uint t) {
    return ulong(blocks[t / p.block_tokens]) * p.block_floats +
           p.layer_off + ulong(t % p.block_tokens) * p.n_kv_heads *
                             p.head_dim;
}

// The KV pool holds float (kv-type f32) or half (f16) elements at the
// same offsets; the attention kernels take either as KT and read it as
// float. kv4(pool, off, i) is the i-th float4 of the row at off (off a
// multiple of 4); kvp4 the four at off, any alignment.
inline float4 kv4(device const float* p, ulong off, uint i) {
    return ((device const float4*)(p + off))[i];
}
inline float4 kv4(device const half* p, ulong off, uint i) {
    return float4(((device const half4*)(p + off))[i]);
}
inline float4 kvp4(device const float* p, ulong off) {
    return float4(*(device const packed_float4*)(p + off));
}
inline float4 kvp4(device const half* p, ulong off) {
    return float4(*(device const packed_half4*)(p + off));
}

// scores[h * n_pos + t] = kq_scale * dot(q_h, k_t): one thread each.
template <typename KT>
inline void attn_scores_t(device const float* q, device const KT* pool,
                          device const uint* blocks, device float* scores,
                          constant AttnParams& p, uint g) {
    if (g >= p.n_heads * p.n_pos) {
        return;
    }
    const uint h = g / p.n_pos, t = g % p.n_pos;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const ulong kr = kv_row(p, blocks, t) + kvh * p.head_dim;
    device const float4* qh = (device const float4*)(q + h * p.head_dim);
    float s = 0.0f;
    for (uint i = 0; i < p.head_dim / 4; ++i) {
        s += dot(qh[i], kv4(pool, kr, i));
    }
    scores[g] = s * p.kq_scale;
}

kernel void attn_scores(device const float* q [[buffer(0)]],
                        device const float* pool [[buffer(1)]],
                        device const uint* blocks [[buffer(2)]],
                        device float* scores [[buffer(3)]],
                        constant AttnParams& p [[buffer(4)]],
                        uint g [[thread_position_in_grid]]) {
    attn_scores_t(q, pool, blocks, scores, p, g);
}

kernel void attn_scores_f16(device const float* q [[buffer(0)]],
                            device const half* pool [[buffer(1)]],
                            device const uint* blocks [[buffer(2)]],
                            device float* scores [[buffer(3)]],
                            constant AttnParams& p [[buffer(4)]],
                            uint g [[thread_position_in_grid]]) {
    attn_scores_t(q, pool, blocks, scores, p, g);
}

// Softmax of each head's n_pos scores in place: one threadgroup a head.
kernel void attn_softmax(device float* scores [[buffer(0)]],
                         constant AttnParams& p [[buffer(1)]],
                         uint h [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    device float* s = scores + h * p.n_pos;
    float m = -INFINITY;
    for (uint t = tid; t < p.n_pos; t += nt) {
        m = max(m, s[t]);
    }
    m = group_max(m, part, tid, nt);
    float sum = 0.0f;
    for (uint t = tid; t < p.n_pos; t += nt) {
        const float e = exp(s[t] - m);
        s[t] = e;
        sum += e;
    }
    sum = group_sum(sum, part, tid, nt);
    const float inv = 1.0f / sum;
    for (uint t = tid; t < p.n_pos; t += nt) {
        s[t] *= inv;
    }
}

// out[h * head_dim + d] = sum_t p[h, t] * v_t[kvh * head_dim + d]: one
// thread each.
template <typename KT>
inline void attn_values_t(device const float* scores, device const KT* pool,
                          device const uint* blocks, device float* out,
                          constant AttnParams& p, uint g) {
    if (g >= p.n_heads * p.head_dim) {
        return;
    }
    const uint h = g / p.head_dim, d = g % p.head_dim;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    device const float* s = scores + h * p.n_pos;
    float acc = 0.0f;
    for (uint t = 0; t < p.n_pos; ++t) {
        acc += s[t] * float(pool[kv_row(p, blocks, t) + p.v_off +
                                 kvh * p.head_dim + d]);
    }
    out[g] = acc;
}

kernel void attn_values(device const float* scores [[buffer(0)]],
                        device const float* pool [[buffer(1)]],
                        device const uint* blocks [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        constant AttnParams& p [[buffer(4)]],
                        uint g [[thread_position_in_grid]]) {
    attn_values_t(scores, pool, blocks, out, p, g);
}

kernel void attn_values_f16(device const float* scores [[buffer(0)]],
                            device const half* pool [[buffer(1)]],
                            device const uint* blocks [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant AttnParams& p [[buffer(4)]],
                            uint g [[thread_position_in_grid]]) {
    attn_values_t(scores, pool, blocks, out, p, g);
}

struct SiluParams {
    uint n;
};

// gate[i] = silu(gate[i]) * up[i].
kernel void silu_mul(device float* gate [[buffer(0)]],
                     device const float* up [[buffer(1)]],
                     constant SiluParams& p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        const float g = gate[i];
        gate[i] = g / (1.0f + exp(-g)) * up[i];
    }
}

// The three attention passes in one kernel for up to kAttnMaxPos
// positions: one threadgroup a head computes its scores into
// threadgroup memory, takes their softmax, then sums the values (each
// thread a slice of positions for its dimension, the slices added
// through threadgroup memory). Same AttnParams and buffers as
// attn_scores, with the output at index 3.
constant constexpr uint kAttnMaxPos = 4096;
constant constexpr uint kAttnGroup = 256;

template <typename KT>
inline void attn_fused_t(device const float* q, device const KT* pool,
                         device const uint* blocks, device float* out,
                         constant AttnParams& p, uint h, uint tid,
                         threadgroup float* s, threadgroup float* part,
                         threadgroup float4* red) {
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    device const float4* qh = (device const float4*)(q + h * p.head_dim);
    float m = -INFINITY;
    for (uint t = tid; t < p.n_pos; t += kAttnGroup) {
        const ulong kr = kv_row(p, blocks, t) + kvh * p.head_dim;
        float d = 0.0f;
        for (uint i = 0; i < p.head_dim / 4; ++i) {
            d += dot(qh[i], kv4(pool, kr, i));
        }
        d *= p.kq_scale;
        s[t] = d;
        m = max(m, d);
    }
    m = group_max(m, part, tid, kAttnGroup);
    float sum = 0.0f;
    for (uint t = tid; t < p.n_pos; t += kAttnGroup) {
        const float e = exp(s[t] - m);
        s[t] = e;
        sum += e;
    }
    sum = group_sum(sum, part, tid, kAttnGroup);
    const float inv = 1.0f / sum;
    // Values: head_dim / 4 threads a position (a float4 each), each
    // slice of them over every (kAttnGroup / (head_dim / 4))-th one.
    const uint n4 = p.head_dim / 4, per = kAttnGroup / n4;
    const uint c = tid % n4, slice = tid / n4;
    float4 acc = 0.0f;
    if (slice < per) {
        for (uint t = slice; t < p.n_pos; t += per) {
            acc += s[t] * kv4(pool,
                              kv_row(p, blocks, t) + p.v_off +
                                  kvh * p.head_dim,
                              c);
        }
    }
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
        float4 v = 0.0f;
        for (uint j = 0; j < per; ++j) {
            v += red[j * n4 + c];
        }
        ((device float4*)(out + h * p.head_dim))[c] = v * inv;
    }
}

kernel void attn_fused(device const float* q [[buffer(0)]],
                       device const float* pool [[buffer(1)]],
                       device const uint* blocks [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       constant AttnParams& p [[buffer(4)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnMaxPos];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_fused_t(q, pool, blocks, out, p, h, tid, s, part, red);
}

kernel void attn_fused_f16(device const float* q [[buffer(0)]],
                           device const half* pool [[buffer(1)]],
                           device const uint* blocks [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant AttnParams& p [[buffer(4)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnMaxPos];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_fused_t(q, pool, blocks, out, p, h, tid, s, part, red);
}

struct AttnSplitParams {
    AttnParams a;
    uint n_parts;  // kAttnGroup positions a part
};

// Split-K decode attention, pass 1: threadgroup g is head g / n_parts
// over part g % n_parts's kAttnGroup positions (a thread a position).
// It writes the part's max score m, its exp sum l and its unnormalized
// value sums into part[g * (head_dim + 4) ..]: head_dim sums, m, l
// (the stride a float4 multiple).
// Rows: the score pass reads each K row with adjacent lanes (the
// attn_split_rows kernels, picked per GPU family by the host).
template <typename KT, bool Rows>
inline void attn_split_t(device const float* q, device const KT* pool,
                         device const uint* blocks, device float* part_out,
                         constant AttnSplitParams& sp, uint g, uint tid,
                         threadgroup float* s, threadgroup ulong* rows,
                         threadgroup float* part, threadgroup float4* red) {
    constant AttnParams& p = sp.a;
    const uint h = g / sp.n_parts, pi = g % sp.n_parts;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint t0 = pi * kAttnGroup;
    const uint cnt = min(kAttnGroup, p.n_pos - t0);
    device const float4* qh = (device const float4*)(q + h * p.head_dim);
    float d = -INFINITY;
    const uint n4k = p.head_dim / 4;
    if (Rows && 32 % n4k == 0) {
        // Scores with each K row read by n4k adjacent lanes, one float4
        // each (coalesced), summed across them (i#1074): 32 / n4k
        // positions a simdgroup step, where a thread a position read 32
        // rows at once.
        if (tid < cnt) {
            rows[tid] = kv_row(p, blocks, t0 + tid) + kvh * p.head_dim;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = tid % 32, sg = tid / 32;
        const uint pps = 32 / n4k, sub = lane / n4k, i = lane % n4k;
        const uint step = (kAttnGroup / 32) * pps;
        const float4 qv = qh[i];
        for (uint tb = sg * pps; tb < kAttnGroup; tb += step) {
            const uint t = tb + sub;
            float x = t < cnt ? dot(qv, kv4(pool, rows[t], i)) : 0.0f;
            for (uint o = n4k / 2; o > 0; o >>= 1) {
                x += simd_shuffle_xor(x, o);
            }
            if (i == 0 && t < cnt) {
                s[t] = x * p.kq_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < cnt) {
            d = s[tid];
        }
    } else if (tid < cnt) {
        const ulong row = kv_row(p, blocks, t0 + tid) + kvh * p.head_dim;
        rows[tid] = row;
        d = 0.0f;
        for (uint i = 0; i < p.head_dim / 4; ++i) {
            d += dot(qh[i], kv4(pool, row, i));
        }
        d *= p.kq_scale;
    }
    const float m = group_max(d, part, tid, kAttnGroup);
    const float e = tid < cnt ? exp(d - m) : 0.0f;
    s[tid] = e;
    const float l = group_sum(e, part, tid, kAttnGroup);
    // Values: n4 = head_dim / 4 threads a position (a float4 each),
    // kAttnGroup / n4 slices of the positions.
    const uint n4 = p.head_dim / 4, per = kAttnGroup / n4;
    const uint c = tid % n4, slice = tid / n4;
    float4 acc = 0.0f;
    if (slice < per) {
        for (uint t = slice; t < cnt; t += per) {
            acc += s[t] * kv4(pool, rows[t] + p.v_off, c);
        }
    }
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = part_out + ulong(g) * (p.head_dim + 4);
    if (slice == 0) {
        float4 v = 0.0f;
        for (uint j = 0; j < per; ++j) {
            v += red[j * n4 + c];
        }
        ((device float4*)o)[c] = v;
    }
    if (tid == 0) {
        o[p.head_dim] = m;
        o[p.head_dim + 1] = l;
    }
}

kernel void attn_split(device const float* q [[buffer(0)]],
                       device const float* pool [[buffer(1)]],
                       device const uint* blocks [[buffer(2)]],
                       device float* part_out [[buffer(3)]],
                       constant AttnSplitParams& sp [[buffer(4)]],
                       uint g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnGroup];
    threadgroup ulong rows[kAttnGroup];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_split_t<float, false>(q, pool, blocks, part_out, sp, g, tid, s, rows,
                               part, red);
}

kernel void attn_split_f16(device const float* q [[buffer(0)]],
                           device const half* pool [[buffer(1)]],
                           device const uint* blocks [[buffer(2)]],
                           device float* part_out [[buffer(3)]],
                           constant AttnSplitParams& sp [[buffer(4)]],
                           uint g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnGroup];
    threadgroup ulong rows[kAttnGroup];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_split_t<half, false>(q, pool, blocks, part_out, sp, g, tid, s, rows,
                              part, red);
}

kernel void attn_split_rows(device const float* q [[buffer(0)]],
                            device const float* pool [[buffer(1)]],
                            device const uint* blocks [[buffer(2)]],
                            device float* part_out [[buffer(3)]],
                            constant AttnSplitParams& sp [[buffer(4)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnGroup];
    threadgroup ulong rows[kAttnGroup];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_split_t<float, true>(q, pool, blocks, part_out, sp, g, tid, s, rows,
                              part, red);
}

kernel void attn_split_rows_f16(device const float* q [[buffer(0)]],
                                device const half* pool [[buffer(1)]],
                                device const uint* blocks [[buffer(2)]],
                                device float* part_out [[buffer(3)]],
                                constant AttnSplitParams& sp [[buffer(4)]],
                                uint g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnGroup];
    threadgroup ulong rows[kAttnGroup];
    threadgroup float part[32];
    threadgroup float4 red[kAttnGroup];
    attn_split_t<half, true>(q, pool, blocks, part_out, sp, g, tid, s, rows,
                             part, red);
}

// Pass 2, a thread a (head, dimension): the parts rescaled to the
// head's max, out = sum exp(m_p - M) acc_p / sum exp(m_p - M) l_p.
kernel void attn_merge(device const float* part_out [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant AttnSplitParams& sp [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    constant AttnParams& p = sp.a;
    if (i >= p.n_heads * p.head_dim) {
        return;
    }
    const uint h = i / p.head_dim, c = i % p.head_dim;
    const uint w = p.head_dim + 4;
    device const float* b = part_out + ulong(h) * sp.n_parts * w;
    float mx = -INFINITY;
    for (uint j = 0; j < sp.n_parts; ++j) {
        mx = max(mx, b[j * w + p.head_dim]);
    }
    float num = 0.0f, den = 0.0f;
    for (uint j = 0; j < sp.n_parts; ++j) {
        const float f = exp(b[j * w + p.head_dim] - mx);
        num += f * b[j * w + c];
        den += f * b[j * w + p.head_dim + 1];
    }
    out[i] = num / den;
}

// ---------------------------------------------------------------------
// Prefill matmul (i#866, from #799): Y[t][r] = scale * (W X)[r][t] (+ Y)
// for Q4_K W rows and f32 token rows of X and Y. A threadgroup of 128
// (4 simdgroups) takes 64 weight rows x 32 tokens and walks k in stages
// of 32 (one sub-block): the threads dequantize the weight tile and
// stage it with the activations in threadgroup memory (float, as whole
// 8 x 8 blocks), then each simdgroup runs a 32 x 16 piece as eight
// 8 x 8 simdgroup_matrix tiles (mm_tile). Rows and tokens past the
// matrix load as zero and are not stored.


struct MmBlockQ4K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct MmParams {
    ulong w_off;     // bytes
    ulong x_off;     // floats
    ulong out_off;   // floats
    uint rows, cols, n_tok;
    uint x_stride, out_stride;
    uint accumulate;
    float scale;
    uint row_tiles;  // threadgroup t is tile (t % row_tiles, t / row_tiles)
    // mm_id_*: x of slot s is row s / slot_div; expert e's matrix at
    // w_off + e * expert_bytes.
    uint slot_div;
    ulong expert_bytes;
};

constant constexpr uint kMmTM = 64;
constant constexpr uint kMmTN = 32;
constant constexpr uint kMmTK = 32;
// A threadgroup holds A (8 KB) and B (4 KB); the output tile, when it
// is staged, reuses A's memory after the K loop, so more threadgroups
// fit a core at once (i#1063).
static_assert(kMmTN * kMmTM <= kMmTM * kMmTK, "mm_tile: so fits in sa");

// Sub-block j's 6-bit scale and min (ggml's get_scale_min_k4).
inline void mm_scale_min(uint j, device const uchar* q, thread uint& sc,
                      thread uint& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The weight loaders: each fills the thread array da[0 .. 16) with the
// dequantized weights k0 + ah .. k0 + ah + 15 of a row (ah 0 or 16; a k
// stage of 32 lies in one sub-block or block), and gives a row's bytes.
struct MmLoadQ4K {
    static ulong row_bytes(uint cols) { return ulong(cols / 256) * 144; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const MmBlockQ4K& blk =
            ((device const MmBlockQ4K*)row)[k0 / 256];
        const uint j = (k0 % 256) / 32;
        uint sc, mn;
        mm_scale_min(j, blk.scales, sc, mn);
        const float d = float(blk.d) * float(sc);
        const float mm = float(blk.dmin) * float(mn);
        device const uchar* q = blk.qs + 32 * (j / 2) + ah;
        const uint sh = (j & 1) * 4;
        // The 16 nibble bytes in one load, decoded four at a time
        // through an f16 mantissa (nib4; the same values).
        const uint4 v = uint4(*(device const packed_uint4*)q);
        for (uint c = 0; c < 4; ++c) {
            const float4 n = nib4(v[c], sh);
            for (uint e = 0; e < 4; ++e) {
                da[4 * c + e] = d * n[e] - mm;
            }
        }
    }
};

struct MmLoadQ6K {
    static ulong row_bytes(uint cols) { return ulong(cols / 256) * 210; }
    // Stage k0 is quarter qq of half hn of its block: l = ah + i (the
    // layout as mv_q6_k; 210-byte blocks).
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const uchar* blk = row + (k0 / 256) * 210;
        const uint e0 = k0 % 256, hn = e0 / 128, qq = (e0 % 128) / 32;
        device const uchar* ql = blk + 64 * hn + 32 * (qq & 1) + ah;
        device const uchar* qh = blk + 128 + 32 * hn + ah;
        const float d =
            f16_at(blk + 208) *
            float(((device const char*)(blk + 192))[8 * hn + ah / 16 +
                                                   2 * qq]);
        const uint lsh = (qq >> 1) * 4, hsh = 2 * qq;
        // Four quants a step from 16-bit loads (as llama.cpp's
        // dequantize_q6_K; the block is only 2-byte aligned): the low
        // nibbles and the 2 high bits of four bytes at once, then the
        // same integer q - 32 times d per lane, so the same values.
        device const ushort* l16 = (device const ushort*)ql;
        device const ushort* h16 = (device const ushort*)qh;
        for (uint j = 0; j < 4; ++j) {
            const uint lw = uint(l16[2 * j]) | (uint(l16[2 * j + 1]) << 16);
            const uint hw = uint(h16[2 * j]) | (uint(h16[2 * j + 1]) << 16);
            const uint q = ((lw >> lsh) & 0x0F0F0F0Fu) |
                           (((hw >> hsh) & 0x03030303u) << 4);
            const float4 v = (float4(as_type<uchar4>(q)) - 32.0f) * d;
            for (uint i = 0; i < 4; ++i) {
                da[4 * j + i] = v[i];
            }
        }
    }
};

struct MmLoadQ8_0 {
    static ulong row_bytes(uint cols) { return ulong(cols / 32) * 34; }
    // Stage k0 is block k0 / 32: d, then 32 int8.
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const uchar* blk = row + (k0 / 32) * 34;
        const float d = f16_at(blk);
        device const char* qv = (device const char*)(blk + 2) + ah;
        for (uint i = 0; i < 16; ++i) {
            da[i] = d * float(qv[i]);
        }
    }
};

// Q4_0: 18-byte blocks (f16 d, 16 bytes): element j is the low nibble
// of byte j less 8, element j + 16 its high nibble less 8.
struct MmLoadQ4_0 {
    static ulong row_bytes(uint cols) { return ulong(cols / 32) * 18; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const uchar* blk = row + (k0 / 32) * 18;
        const float d = f16_at(blk);
        device const uchar* q = blk + 2;
        const uint sh = ah == 0 ? 0 : 4;
        for (uint i = 0; i < 16; ++i) {
            da[i] = d * (float((q[i] >> sh) & 0xF) - 8.0f);
        }
    }
};

// Q5_0: 22-byte blocks (f16 d, 32-bit qh, 16 bytes): as Q4_0 with bit
// j of qh the fifth bit of element j, less 16.
struct MmLoadQ5_0 {
    static ulong row_bytes(uint cols) { return ulong(cols / 32) * 22; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const uchar* blk = row + (k0 / 32) * 22;
        const float d = f16_at(blk);
        const uint qh = uint(blk[2]) | (uint(blk[3]) << 8) |
                        (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
        device const uchar* q = blk + 6;
        const uint sh = ah == 0 ? 0 : 4;
        for (uint i = 0; i < 16; ++i) {
            const uint v = ((q[i] >> sh) & 0xF) | (((qh >> (ah + i)) & 1) << 4);
            da[i] = d * (float(v) - 16.0f);
        }
    }
};

// The float weights (the image and encoder models carry them): 16
// consecutive values of a row, F32 as is, F16 and BF16 widened.
struct MmLoadF32 {
    static ulong row_bytes(uint cols) { return ulong(cols) * 4; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const float* v = (device const float*)row + k0 + ah;
        for (uint i = 0; i < 16; ++i) {
            da[i] = v[i];
        }
    }
};

struct MmLoadF16 {
    static ulong row_bytes(uint cols) { return ulong(cols) * 2; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const half* v = (device const half*)row + k0 + ah;
        for (uint i = 0; i < 16; ++i) {
            da[i] = float(v[i]);
        }
    }
};

struct MmLoadBF16 {
    static ulong row_bytes(uint cols) { return ulong(cols) * 2; }
    static void load(device const uchar* row, uint k0, uint ah,
                     thread float* da) {
        device const ushort* v = (device const ushort*)row + k0 + ah;
        for (uint i = 0; i < 16; ++i) {
            da[i] = as_type<float>(uint(v[i]) << 16);
        }
    }
};

// The tile shared by every weight type, its loader L the one difference.
// With G (mm_id_*, n_tok the slot count n), column tile tg.y is
// moe_tiles' entry idx[n + 3 tg.y ..] = (expert, first, count): its
// columns are the slots idx[first ..] (sorted by expert), their x rows
// slot / slot_div, their outputs at row slot.
template <typename L, bool G>
inline void mm_tile(device const uchar* wbase, device const float* xbase,
                    device float* ybase, constant MmParams& p, uint tgi,
                    uint tid, uint sg, threadgroup float* sa,
                    threadgroup float* sb, threadgroup float* so,
                    device const uint* idx) {
    const uint2 tg = uint2(tgi % p.row_tiles, tgi / p.row_tiles);
    device const uchar* w = wbase + p.w_off;
    device const float* x = xbase + p.x_off;
    device float* y = ybase + p.out_off;
    const uint m0 = tg.x * kMmTM;
    uint n0 = tg.y * kMmTN;
    uint n_tok = p.n_tok;
    device const uint* perm = idx;
    if (G) {
        device const uint* tile = idx + p.n_tok + 3 * tg.y;
        n_tok = tile[2];
        if (n_tok == 0) {
            return;  // past the last tile: the whole threadgroup
        }
        w += ulong(tile[0]) * p.expert_bytes;
        perm = idx + tile[1];
        n0 = 0;
    }
    // The tile is computed transposed, C = X W^T as [token][row] 8 x 8
    // blocks, so it lands in the output's own layout (i#1074, as
    // llama.cpp's kernel_mul_mm). A and B are staged as whole 8 x 8
    // blocks, 64 contiguous floats each, so each simdgroup_load reads
    // one run: A (64 rows x 32 k) as [k][row] blocks, block (kb, rb) at
    // sa + 64 (8 kb + rb); B (32 tokens x 32 k) as [token][k] blocks,
    // block (kb, tb) at sb + 64 (4 kb + tb). Simdgroup sg takes rows
    // 32 (sg & 1) .. + 32 and tokens 16 (sg >> 1) .. + 16: mc[i] is
    // token block i / 4 and row block i % 4 of that.
    const bool full = m0 + kMmTM <= p.rows && n0 + kMmTN <= n_tok;
    // A full tile goes to the output directly; adding to it starts the
    // sums from what is there. Others (a partial tile, a scale, routed
    // rows) are staged and stored element by element.
    const bool direct = !G && full && p.scale == 1.0f;
    device float* yt = y + ulong(n0 + 16 * (sg >> 1)) * p.out_stride + m0 +
                       32 * (sg & 1);
    simdgroup_float8x8 mc[8];
    for (uint i = 0; i < 8; ++i) {
        if (direct && p.accumulate != 0) {
            simdgroup_load(mc[i], yt + 8 * (i % 4) + 8 * p.out_stride * (i / 4),
                           p.out_stride);
        } else {
            mc[i] = simdgroup_float8x8(0.0f);
        }
    }

    // Loaders: A, row tid / 2, 16 k at (tid & 1) * 16; B, token tid / 4,
    // 8 k at (tid & 3) * 8.
    const uint ar = tid >> 1;
    const uint ah = (tid & 1) * 16;
    const uint bt = tid >> 2;
    const uint bk = (tid & 3) * 8;
    // A thread past the last row or token loads the last one instead (as
    // llama.cpp's kernel_mul_mm): the loop has no bounds branches, and
    // those rows' and tokens' sums are never stored.
    const uint arc = min(m0 + ar, p.rows - 1);
    // n_tok is all the tokens (n0 the tile's first) or, routed, the
    // tile's own count (n0 = 0): either way n_tok - 1 is the last one.
    const uint btc = min(n0 + bt, n_tok - 1) - n0;
    device const uchar* wrow = w + ulong(arc) * L::row_bytes(p.cols);
    const uint xr = G ? perm[btc] / p.slot_div : n0 + btc;
    device const float* xrow = x + ulong(xr) * p.x_stride;
    // Where this thread's values go: A's k = ah + i is row ar of block
    // (ah / 8 + i / 8, ar / 8) at [k % 8][ar % 8]; B's 8 k are row bt % 8
    // of block (bk / 8, bt / 8).
    threadgroup float* da = sa + 64 * (8 * (ah / 8) + ar / 8) + ar % 8;
    threadgroup float* db = sb + 64 * (4 * (bk / 8) + bt / 8) + 8 * (bt % 8);
    threadgroup const float* lsa0 = sa + 4 * 64 * (sg & 1);
    threadgroup const float* lsb0 = sb + 2 * 64 * (sg >> 1);

    for (uint k0 = 0; k0 < p.cols; k0 += kMmTK) {
        float va[16];
        L::load(wrow, k0, ah, va);
        // packed: a token row's offset need not be 16-byte aligned.
        device const packed_float4* src =
            (device const packed_float4*)(xrow + k0 + bk);
        const float4 vb0 = float4(src[0]);
        const float4 vb1 = float4(src[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8; ++i) da[8 * i] = va[i];
        for (uint i = 0; i < 8; ++i) da[64 * 8 + 8 * i] = va[8 + i];
        ((threadgroup float4*)db)[0] = vb0;
        ((threadgroup float4*)db)[1] = vb1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* lsa = lsa0;
        threadgroup const float* lsb = lsb0;
        for (uint kk = 0; kk < kMmTK / 8; ++kk) {
            simdgroup_float8x8 ma[4], mb[2];
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsa + 64 * i, 8);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0; i < 2; ++i) simdgroup_load(mb[i], lsb + 64 * i, 8);
            for (uint i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4],
                                              mc[i]);
            }
            lsa += 8 * 64;
            lsb += 4 * 64;
        }
    }
    if (direct) {
        for (uint i = 0; i < 8; ++i) {
            simdgroup_store(mc[i],
                            yt + 8 * (i % 4) + 8 * p.out_stride * (i / 4),
                            p.out_stride);
        }
        return;
    }
    // The tile as [token][row] (stride kMmTM) in threadgroup memory,
    // then each thread stores its share inside the matrix.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* st = so + 16 * (sg >> 1) * kMmTM + 32 * (sg & 1);
    for (uint i = 0; i < 8; ++i) {
        simdgroup_store(mc[i], st + 8 * (i % 4) + 8 * kMmTM * (i / 4), kMmTM);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < kMmTM * kMmTN; e += 128) {
        const uint t = e / kMmTM, r = e % kMmTM;
        if (n0 + t < n_tok && m0 + r < p.rows) {
            const uint orow = G ? perm[t] : n0 + t;
            device float* o = y + ulong(orow) * p.out_stride + m0 + r;
            const float v = p.scale * so[t * kMmTM + r];
            *o = p.accumulate != 0 ? *o + v : v;
        }
    }
}

#define MM_KERNEL(name, loader)                                          \
    kernel void name(device const uchar* wbase [[buffer(0)]],           \
                     device const float* xbase [[buffer(1)]],           \
                     device float* ybase [[buffer(2)]],                 \
                     constant MmParams& p [[buffer(3)]],                \
                     uint tgi [[threadgroup_position_in_grid]],         \
                     uint tid [[thread_index_in_threadgroup]],          \
                     uint sg [[simdgroup_index_in_threadgroup]]) {      \
        threadgroup float sa[kMmTM * kMmTK];                            \
        threadgroup float sb[kMmTN * kMmTK];                            \
        threadgroup float* so = sa;                                     \
        mm_tile<loader, false>(wbase, xbase, ybase, p, tgi, tid, sg,    \
                               sa, sb, so, nullptr);                    \
    }                                                                   \
    kernel void name##_id(device const uchar* wbase [[buffer(0)]],      \
                          device const float* xbase [[buffer(1)]],      \
                          device float* ybase [[buffer(2)]],            \
                          constant MmParams& p [[buffer(3)]],           \
                          device const uint* idx [[buffer(4)]],         \
                          uint tgi [[threadgroup_position_in_grid]],    \
                          uint tid [[thread_index_in_threadgroup]],     \
                          uint sg [[simdgroup_index_in_threadgroup]]) { \
        threadgroup float sa[kMmTM * kMmTK];                            \
        threadgroup float sb[kMmTN * kMmTK];                            \
        threadgroup float* so = sa;                                     \
        mm_tile<loader, true>(wbase, xbase, ybase, p, tgi, tid, sg, sa, \
                              sb, so, idx);                             \
    }

MM_KERNEL(mm_q4_k, MmLoadQ4K)
MM_KERNEL(mm_q6_k, MmLoadQ6K)
MM_KERNEL(mm_q8_0, MmLoadQ8_0)
MM_KERNEL(mm_q4_0, MmLoadQ4_0)
MM_KERNEL(mm_q5_0, MmLoadQ5_0)
MM_KERNEL(mm_f32, MmLoadF32)
MM_KERNEL(mm_f16, MmLoadF16)
MM_KERNEL(mm_bf16, MmLoadBF16)

// The Q8_0 prefill matmul (i#1379): llama.cpp's kernel_mul_mm for Q8_0
// x f32 (ggml/src/ggml-metal/kernels/mul_mm.metal at llama.cpp b12774,
// commit 17152752, that file's sha256
// 627a0b9c50b4f334dc55e6a6a3006751d94fd873e889d6c9c562b58e0419c0bc;
// MIT, Copyright (c) 2023-2026 The ggml authors: see
// third_party/ggml/LICENSE), ported in i#1074, with A and B staged in
// half as llama.cpp does before the M5 (the owner's choice: outputs
// within about 2e-3 of their RMS, against 1e-5 staged in float), plus
// MmParams' accumulate. 64 rows x 32 tokens a threadgroup of 128;
// threadgroup tgi takes token tile tgi % tok_tiles of row tile tgi /
// tok_tiles. Its 8 KB (A 64 x 32 and B 32 x 32 in half, then the 64 x
// 32 float output stage) come at dispatch, not as a static array (on
// the M2, family 8, a static one compiled to 704 threads). ACC is
// MmParams' accumulate, fixed at compile time (i#1385): loading the
// output into the sums costs registers, so on the M2 the kernel with
// it compiles to 832 threads and the one without to 896, llama.cpp's.
struct MmQ8_0Block {
    half d;
    char qs[32];
};

template <bool ACC>
inline void mm_q8_0_half_impl(device const uchar* wbase,
                              device const float* xbase,
                              device float* ybase, constant MmParams& p,
                              threadgroup char* shmem, uint tgi,
                              ushort tiitg, ushort sgitg) {
    constexpr short NR0 = 64, NR1 = 32, NK = 32;
    constexpr short NL0 = NK / 16, NL1 = NK / 8;
    threadgroup float* temp = (threadgroup float*)shmem;
    threadgroup half* sa = (threadgroup half*)shmem;
    threadgroup half* sb = sa + NR0 * NK;
    const uint tok_tiles = (p.n_tok + NR1 - 1) / NR1;
    const int r0 = (tgi / tok_tiles) * NR0;
    const int r1 = (tgi % tok_tiles) * NR1;
    const short nr0 = (int(p.rows) - r0 < NR0) ? short(int(p.rows) - r0) : NR0;
    const short nr1 =
        (int(p.n_tok) - r1 < NR1) ? short(int(p.n_tok) - r1) : NR1;
    // A thread past the last row or token loads the last one instead:
    // the loop has no bounds branches, those sums are never stored.
    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0)
                                                 : short(nr0 - 1);
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1)
                                                 : short(nr1 - 1);
    const short il0 = short(tiitg) % NL0;
    short il = il0;
    const ulong nb01 = ulong(p.cols / 32) * 34;
    device const MmQ8_0Block* x =
        (device const MmQ8_0Block*)(wbase + p.w_off + nb01 * (r0 + lr0));
    const short iy = 8 * (short(tiitg) % NL1);
    device const float* y =
        xbase + p.x_off + ulong(r1 + lr1) * p.x_stride + iy;
    device float* yo = ybase + p.out_off;
    const bool full = r0 + NR0 <= int(p.rows) && r1 + NR1 <= int(p.n_tok);
    // A full tile is stored straight into the output; adding to it
    // starts the sums from what is there.
    device float* C = yo + (r0 + 32 * (sgitg & 1)) +
                      ulong(r1 + 16 * (sgitg >> 1)) * p.out_stride;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        if (ACC && full) {
            simdgroup_load(mc[i],
                           C + 8 * (i % 4) + ulong(8 * p.out_stride) * (i / 4),
                           p.out_stride, 0, false);
        } else {
            mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint loop_k = 0; loop_k < p.cols; loop_k += NK) {
        // This thread's 16 weights of its row, dequantized, as halves.
        half4x4 temp_a;
        {
            device const packed_char4* qs =
                (device const packed_char4*)x->qs;
            const float d = x->d;
            float4x4 reg_f;
            for (int i = 0; i < 4; ++i) {
                reg_f[i] = float4(char4(qs[4 * il + i])) * d;
            }
            temp_a = (half4x4)reg_f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];
        }
        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            // packed: a token row's offset need not be 16-byte aligned
            // (as mm_tile reads it).
            device const packed_float4* src = (device const packed_float4*)y;
            threadgroup half4* dst =
                (threadgroup half4*)(sb + 64 * ib + 8 * ly);
            dst[0] = half4(float4(src[0]));
            dst[1] = half4(float4(src[1]));
        }
        il = (il + 2 < 2) ? il + 2 : il % 2;
        x = (il < 2) ? x + 1 : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);
#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4],
                                              mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    if (full) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i],
                            C + 8 * (i % 4) + ulong(8 * p.out_stride) * (i / 4),
                            p.out_stride, 0, false);
        }
        return;
    }
    // A partial tile: through threadgroup memory, then the rows and
    // tokens inside the matrix.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* temp_str =
        temp + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4),
                        NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (int j = tiitg; j < nr1; j += NR1) {
            device float* D = yo + r0 + ulong(r1 + j) * p.out_stride;
            threadgroup float* Cs = temp + j * NR0;
            for (int i = 0; i < nr0; i++) {
                D[i] = ACC ? D[i] + Cs[i] : Cs[i];
            }
        }
    }
}

// Each half matmul twice: NAME adds onto the output, NAME_st stores.
#define MM_HALF_PAIR(name, impl, ...)                                    \
    kernel void name(device const uchar* wbase [[buffer(0)]],           \
                     device const float* xbase [[buffer(1)]],           \
                     device float* ybase [[buffer(2)]],                 \
                     constant MmParams& p [[buffer(3)]],                \
                     threadgroup char* shmem [[threadgroup(0)]],        \
                     uint tgi [[threadgroup_position_in_grid]],         \
                     ushort tiitg [[thread_index_in_threadgroup]],      \
                     ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
        impl<__VA_ARGS__ true>(wbase, xbase, ybase, p, shmem, tgi,      \
                               tiitg, sgitg);                           \
    }                                                                   \
    kernel void name##_st(device const uchar* wbase [[buffer(0)]],      \
                          device const float* xbase [[buffer(1)]],      \
                          device float* ybase [[buffer(2)]],            \
                          constant MmParams& p [[buffer(3)]],           \
                          threadgroup char* shmem [[threadgroup(0)]],   \
                          uint tgi [[threadgroup_position_in_grid]],    \
                          ushort tiitg [[thread_index_in_threadgroup]], \
                          ushort sgitg                                  \
                          [[simdgroup_index_in_threadgroup]]) {         \
        impl<__VA_ARGS__ false>(wbase, xbase, ybase, p, shmem, tgi,     \
                                tiitg, sgitg);                          \
    }
MM_HALF_PAIR(mm_q8_0_half, mm_q8_0_half_impl, )

// mm_q8_0_half for the other types with an mm_tile loader L (i#1379:
// Q4_K, Q6_K, Q4_0, Q5_0): each thread's 16 weights of its row at k0 +
// 16 il0 through L::load, then the same staging in half, the same
// runtime-sized 8 KB and the same stores.
template <typename L, bool ACC>
inline void mm_half(device const uchar* wbase, device const float* xbase,
                    device float* ybase, constant MmParams& p,
                    threadgroup char* shmem, uint tgi, ushort tiitg,
                    ushort sgitg) {
    constexpr short NR0 = 64, NR1 = 32, NK = 32;
    constexpr short NL0 = NK / 16, NL1 = NK / 8;
    threadgroup float* temp = (threadgroup float*)shmem;
    threadgroup half* sa = (threadgroup half*)shmem;
    threadgroup half* sb = sa + NR0 * NK;
    const uint tok_tiles = (p.n_tok + NR1 - 1) / NR1;
    const int r0 = (tgi / tok_tiles) * NR0;
    const int r1 = (tgi % tok_tiles) * NR1;
    const short nr0 = (int(p.rows) - r0 < NR0) ? short(int(p.rows) - r0) : NR0;
    const short nr1 =
        (int(p.n_tok) - r1 < NR1) ? short(int(p.n_tok) - r1) : NR1;
    // A thread past the last row or token loads the last one instead:
    // the loop has no bounds branches, those sums are never stored.
    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0)
                                                 : short(nr0 - 1);
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1)
                                                 : short(nr1 - 1);
    const short il0 = short(tiitg) % NL0;
    device const uchar* wrow =
        wbase + p.w_off + L::row_bytes(p.cols) * ulong(r0 + lr0);
    const short iy = 8 * (short(tiitg) % NL1);
    device const float* y =
        xbase + p.x_off + ulong(r1 + lr1) * p.x_stride + iy;
    device float* yo = ybase + p.out_off;
    const bool full = r0 + NR0 <= int(p.rows) && r1 + NR1 <= int(p.n_tok);
    device float* C = yo + (r0 + 32 * (sgitg & 1)) +
                      ulong(r1 + 16 * (sgitg >> 1)) * p.out_stride;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        if (ACC && full) {
            simdgroup_load(mc[i],
                           C + 8 * (i % 4) + ulong(8 * p.out_stride) * (i / 4),
                           p.out_stride, 0, false);
        } else {
            mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    for (uint loop_k = 0; loop_k < p.cols; loop_k += NK) {
        float va[16];
        L::load(wrow, loop_k, 16 * il0, va);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = half(va[i]);
        }
        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            device const packed_float4* src = (device const packed_float4*)y;
            threadgroup half4* dst =
                (threadgroup half4*)(sb + 64 * ib + 8 * ly);
            dst[0] = half4(float4(src[0]));
            dst[1] = half4(float4(src[1]));
        }
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);
#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4],
                                              mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    if (full) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i],
                            C + 8 * (i % 4) + ulong(8 * p.out_stride) * (i / 4),
                            p.out_stride, 0, false);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* temp_str =
        temp + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4),
                        NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (int j = tiitg; j < nr1; j += NR1) {
            device float* D = yo + r0 + ulong(r1 + j) * p.out_stride;
            threadgroup float* Cs = temp + j * NR0;
            for (int i = 0; i < nr0; i++) {
                D[i] = ACC ? D[i] + Cs[i] : Cs[i];
            }
        }
    }
}

MM_HALF_PAIR(mm_q4_k_half, mm_half, MmLoadQ4K, )
MM_HALF_PAIR(mm_q6_k_half, mm_half, MmLoadQ6K, )
MM_HALF_PAIR(mm_q4_0_half, mm_half, MmLoadQ4_0, )
MM_HALF_PAIR(mm_q5_0_half, mm_half, MmLoadQ5_0, )

// mm_tile 128 rows tall (i#1074): 128 weight rows x 32 tokens, a
// threadgroup of 256 (8 simdgroups), so each staged token tile serves
// 128 rows instead of 64. On the M2 (Apple family 8) it runs Llama 1B's
// prefill matmuls about 5% faster than mm_tile, and the 512-row k / v
// shapes about 6%. Simdgroup sg takes rows 32 (sg & 3) .. + 32 and
// tokens 16 (sg >> 2) .. + 16, mc[i] token block i / 4 and row block
// i % 4, as many sums a simdgroup as mm_tile. A: row tid / 2, 16 k at
// (tid & 1) * 16, [k][row] blocks, block (kb, rb) at 64 (16 kb + rb);
// B: token tid / 8, 4 k at (tid & 7) * 4, [token][k] blocks, block
// (kb, tb) at 64 (4 kb + tb). The output tile reuses A's memory. Not
// grouped (mm_*_id keeps mm_tile).
constant constexpr uint kMmTM128 = 128;

template <typename L>
inline void mm_tile128(device const uchar* wbase, device const float* xbase,
                       device float* ybase, constant MmParams& p, uint tgi,
                       uint tid, uint sg, threadgroup float* sa,
                       threadgroup float* sb) {
    const uint2 tg = uint2(tgi % p.row_tiles, tgi / p.row_tiles);
    device const uchar* w = wbase + p.w_off;
    device const float* x = xbase + p.x_off;
    device float* y = ybase + p.out_off;
    const uint m0 = tg.x * kMmTM128, n0 = tg.y * kMmTN;
    const bool full = m0 + kMmTM128 <= p.rows && n0 + kMmTN <= p.n_tok;
    const bool direct = full && p.scale == 1.0f;
    device float* yt = y + ulong(n0 + 16 * (sg >> 2)) * p.out_stride + m0 +
                       32 * (sg & 3);
    simdgroup_float8x8 mc[8];
    for (uint i = 0; i < 8; ++i) {
        if (direct && p.accumulate != 0) {
            simdgroup_load(mc[i], yt + 8 * (i % 4) + 8 * p.out_stride * (i / 4),
                           p.out_stride);
        } else {
            mc[i] = simdgroup_float8x8(0.0f);
        }
    }
    const uint ar = tid >> 1, ah = (tid & 1) * 16;
    const uint bt = tid >> 3, bk = (tid & 7) * 4;
    // As mm_tile: a thread past the last row or token loads the last one,
    // whose sums are never stored, so the loop has no bounds branches.
    device const uchar* wrow =
        w + ulong(min(m0 + ar, p.rows - 1)) * L::row_bytes(p.cols);
    device const float* xrow =
        x + ulong(min(n0 + bt, p.n_tok - 1)) * p.x_stride;
    threadgroup float* da = sa + 64 * (16 * (ah / 8) + ar / 8) + ar % 8;
    threadgroup float* db =
        sb + 64 * (4 * (bk / 8) + bt / 8) + 8 * (bt % 8) + bk % 8;
    threadgroup const float* lsa0 = sa + 4 * 64 * (sg & 3);
    threadgroup const float* lsb0 = sb + 2 * 64 * (sg >> 2);
    for (uint k0 = 0; k0 < p.cols; k0 += kMmTK) {
        float va[16];
        L::load(wrow, k0, ah, va);
        const float4 vb =
            float4(*(device const packed_float4*)(xrow + k0 + bk));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8; ++i) da[8 * i] = va[i];
        for (uint i = 0; i < 8; ++i) da[64 * 16 + 8 * i] = va[8 + i];
        *((threadgroup float4*)db) = vb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* lsa = lsa0;
        threadgroup const float* lsb = lsb0;
        for (uint kk = 0; kk < kMmTK / 8; ++kk) {
            simdgroup_float8x8 ma[4], mb[2];
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsa + 64 * i, 8);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0; i < 2; ++i) simdgroup_load(mb[i], lsb + 64 * i, 8);
            for (uint i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4],
                                              mc[i]);
            }
            lsa += 16 * 64;
            lsb += 4 * 64;
        }
    }
    if (direct) {
        for (uint i = 0; i < 8; ++i) {
            simdgroup_store(mc[i],
                            yt + 8 * (i % 4) + 8 * p.out_stride * (i / 4),
                            p.out_stride);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* so = sa;
    threadgroup float* st = so + 16 * (sg >> 2) * kMmTM128 + 32 * (sg & 3);
    for (uint i = 0; i < 8; ++i) {
        simdgroup_store(mc[i], st + 8 * (i % 4) + 8 * kMmTM128 * (i / 4),
                        kMmTM128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < kMmTM128 * kMmTN; e += 256) {
        const uint t = e / kMmTM128, r = e % kMmTM128;
        if (n0 + t < p.n_tok && m0 + r < p.rows) {
            device float* o = y + ulong(n0 + t) * p.out_stride + m0 + r;
            const float v = p.scale * so[t * kMmTM128 + r];
            *o = p.accumulate != 0 ? *o + v : v;
        }
    }
}

#define MM128_KERNEL(name, loader)                                       \
    kernel void name##_r128(device const uchar* wbase [[buffer(0)]],    \
                            device const float* xbase [[buffer(1)]],    \
                            device float* ybase [[buffer(2)]],          \
                            constant MmParams& p [[buffer(3)]],         \
                            uint tgi [[threadgroup_position_in_grid]],  \
                            uint tid [[thread_index_in_threadgroup]],   \
                            uint sg [[simdgroup_index_in_threadgroup]]) { \
        threadgroup float sa[kMmTM128 * kMmTK];                         \
        threadgroup float sb[kMmTN * kMmTK];                            \
        mm_tile128<loader>(wbase, xbase, ybase, p, tgi, tid, sg, sa, sb); \
    }

MM128_KERNEL(mm_q4_k, MmLoadQ4K)
MM128_KERNEL(mm_q6_k, MmLoadQ6K)
MM128_KERNEL(mm_q8_0, MmLoadQ8_0)
MM128_KERNEL(mm_q4_0, MmLoadQ4_0)
MM128_KERNEL(mm_q5_0, MmLoadQ5_0)
MM128_KERNEL(mm_f32, MmLoadF32)
MM128_KERNEL(mm_f16, MmLoadF16)
MM128_KERNEL(mm_bf16, MmLoadBF16)

// mm_tile 8 tokens wide (i#1191): 2 to 8 activation columns (decode
// sequences, or a short prefill chunk) without the 32-token tile's 24
// empty ones. A threadgroup of 128 takes 64 weight rows x 8 tokens: the
// weight tile is dequantized and staged as mm_tile does (each block read
// once for the 8 columns), the 8 tokens' activations staged beside it,
// and simdgroup sg runs rows 16 sg .. + 16 as two 8 x 8 MMAs a k step.
// Not grouped (no mm_id form).
constant constexpr uint kMmTN8 = 8;

template <typename L>
inline void mm_tile_n8(device const uchar* wbase, device const float* xbase,
                       device float* ybase, constant MmParams& p, uint tgi,
                       uint tid, uint sg, threadgroup float* sa,
                       threadgroup float* sb) {
    const uint2 tg = uint2(tgi % p.row_tiles, tgi / p.row_tiles);
    device const uchar* w = wbase + p.w_off;
    device const float* x = xbase + p.x_off;
    device float* y = ybase + p.out_off;
    const uint m0 = tg.x * kMmTM, n0 = tg.y * kMmTN8;
    simdgroup_float8x8 mc[2] = {simdgroup_float8x8(0.0f),
                                simdgroup_float8x8(0.0f)};
    // A as mm_tile stages it: row tid / 2, 16 k at (tid & 1) * 16, as
    // [k][row] blocks, block (kb, rb) at sa + 64 (8 kb + rb). B: the
    // first 32 threads, token tid / 4, 8 k at (tid & 3) * 8, as [token][k]
    // blocks, block kb at sb + 64 kb.
    const uint ar = tid >> 1, ah = (tid & 1) * 16;
    const uint bt = tid >> 2, bk = (tid & 3) * 8;
    const bool a_in = m0 + ar < p.rows;
    const bool b_load = tid < 32;
    const bool b_in = b_load && n0 + bt < p.n_tok;
    device const uchar* wrow =
        w + (a_in ? ulong(m0 + ar) * L::row_bytes(p.cols) : 0);
    device const float* xrow = x + ulong(b_in ? n0 + bt : 0) * p.x_stride;
    threadgroup float* da = sa + 64 * (8 * (ah / 8) + ar / 8) + ar % 8;
    threadgroup float* db = sb + 64 * (bk / 8) + 8 * (bt % 8);
    threadgroup const float* lsa0 = sa + 2 * 64 * sg;
    for (uint k0 = 0; k0 < p.cols; k0 += kMmTK) {
        float va[16];
        if (a_in) {
            L::load(wrow, k0, ah, va);
        } else {
            for (uint i = 0; i < 16; ++i) va[i] = 0.0f;
        }
        float4 vb0 = float4(0.0f), vb1 = float4(0.0f);
        if (b_in) {
            device const packed_float4* src =
                (device const packed_float4*)(xrow + k0 + bk);
            vb0 = float4(src[0]);
            vb1 = float4(src[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8; ++i) da[8 * i] = va[i];
        for (uint i = 0; i < 8; ++i) da[64 * 8 + 8 * i] = va[8 + i];
        if (b_load) {
            ((threadgroup float4*)db)[0] = vb0;
            ((threadgroup float4*)db)[1] = vb1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* lsa = lsa0;
        for (uint kk = 0; kk < kMmTK / 8; ++kk) {
            simdgroup_float8x8 ma0, ma1, mb;
            simdgroup_load(ma0, lsa, 8);
            simdgroup_load(ma1, lsa + 64, 8);
            simdgroup_load(mb, sb + 64 * kk, 8);
            simdgroup_multiply_accumulate(mc[0], mb, ma0, mc[0]);
            simdgroup_multiply_accumulate(mc[1], mb, ma1, mc[1]);
            lsa += 8 * 64;
        }
    }
    // The 8 x 64 tile as [token][row] in sa, then a thread an output.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(mc[0], sa + 16 * sg, kMmTM);
    simdgroup_store(mc[1], sa + 16 * sg + 8, kMmTM);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < kMmTM * kMmTN8; e += 128) {
        const uint t = e / kMmTM, r = e % kMmTM;
        if (n0 + t < p.n_tok && m0 + r < p.rows) {
            device float* o = y + ulong(n0 + t) * p.out_stride + m0 + r;
            const float v = p.scale * sa[t * kMmTM + r];
            *o = p.accumulate != 0 ? *o + v : v;
        }
    }
}

#define MM_N8_KERNEL(name, loader)                                      \
    kernel void name(device const uchar* wbase [[buffer(0)]],           \
                     device const float* xbase [[buffer(1)]],           \
                     device float* ybase [[buffer(2)]],                 \
                     constant MmParams& p [[buffer(3)]],                \
                     uint tgi [[threadgroup_position_in_grid]],         \
                     uint tid [[thread_index_in_threadgroup]],          \
                     uint sg [[simdgroup_index_in_threadgroup]]) {      \
        threadgroup float sa[kMmTM * kMmTK];                            \
        threadgroup float sb[kMmTN8 * kMmTK];                           \
        mm_tile_n8<loader>(wbase, xbase, ybase, p, tgi, tid, sg, sa,    \
                           sb);                                         \
    }
MM_N8_KERNEL(mm8_q4_k, MmLoadQ4K)
MM_N8_KERNEL(mm8_q6_k, MmLoadQ6K)
MM_N8_KERNEL(mm8_q8_0, MmLoadQ8_0)

struct MoeTilesParams {
    uint n_slots;    // m k: the route's ids at route[0 .. n_slots)
    uint n_expert;
    uint max_tiles;  // n_slots / kMmTN + n_expert
};

// The slots grouped by expert for mm_id_*: idx[0 .. n) the slots in
// expert order (each expert's in slot order), then from idx[n] 3 uints
// a tile: (expert, its first slot's index into idx, count up to kMmTN),
// zero counts past the last. One threadgroup, a thread an expert at a
// time; deterministic.
kernel void moe_tiles(device const uint* route [[buffer(0)]],
                      device uint* idx [[buffer(1)]],
                      constant MoeTilesParams& p [[buffer(2)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    threadgroup uint cnt[1024];
    threadgroup uint tiles_at[1024];
    const uint n = p.n_slots;
    for (uint e = tid; e < p.n_expert; e += nt) {
        uint c = 0;
        for (uint s = 0; s < n; ++s) {
            c += route[s] == e ? 1u : 0u;
        }
        cnt[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint first = 0, tl = 0;
        for (uint e = 0; e < p.n_expert; ++e) {
            const uint c = cnt[e];
            cnt[e] = first;
            tiles_at[e] = tl;
            first += c;
            tl += (c + kMmTN - 1) / kMmTN;
        }
        for (uint i = tl; i < p.max_tiles; ++i) {
            idx[n + 3 * i + 2] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.n_expert; e += nt) {
        const uint first = cnt[e];
        uint c = 0;
        for (uint s = 0; s < n; ++s) {
            if (route[s] == e) {
                idx[first + c] = s;
                ++c;
            }
        }
        for (uint j = 0; j * kMmTN < c; ++j) {
            device uint* tile = idx + n + 3 * (tiles_at[e] + j);
            tile[0] = e;
            tile[1] = first + j * kMmTN;
            tile[2] = min(c - j * kMmTN, kMmTN);
        }
    }
}

// ---------------------------------------------------------------------
// The prefill forward's row kernels (i#866): n token rows at once.

struct RowNormParams {
    uint n;       // row width
    uint stride;  // floats between rows (in and out)
    float eps;
};

// rmsnorm_f32 on row t = threadgroup t: out[t] = x[t] / rms * w.
kernel void rmsnorm_rows(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant RowNormParams& p [[buffer(3)]],
                         uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    device const float* xr = x + ulong(t) * p.stride;
    device float* o = out + ulong(t) * p.stride;
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += nt) {
        s += xr[i] * xr[i];
    }
    s = group_sum(s, part, tid, nt);
    const float inv = 1.0f / sqrt(s / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += nt) {
        o[i] = xr[i] * inv * w[i];
    }
}

struct RopeRowsParams {
    ulong off;    // token 0's first float
    uint n_tok;
    uint n_heads;
    uint head_dim;
    uint stride;  // floats between token rows
    uint neox;    // NEOX pairs, as rope_norm
};

// rope_norm on n token rows: token t's heads at off + t * stride, its
// (cos, sin) table at cs + t * head_dim. One thread a pair.
kernel void rope_rows(device float* v [[buffer(0)]],
                      device const float* cs [[buffer(1)]],
                      constant RopeRowsParams& p [[buffer(2)]],
                      uint g [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim / 2, per = p.n_heads * half_d;
    if (g >= p.n_tok * per) {
        return;
    }
    const uint t = g / per, j = g % per;
    const uint h = j / half_d, i = j % half_d;
    device float* hv = v + p.off + ulong(t) * p.stride + h * p.head_dim;
    device float* e0 = p.neox != 0 ? hv + i : hv + 2 * i;
    device float* e1 = p.neox != 0 ? hv + i + half_d : hv + 2 * i + 1;
    device const float* c = cs + t * p.head_dim + 2 * i;
    const float a = *e0, b = *e1;
    *e0 = a * c[0] - b * c[1];
    *e1 = a * c[1] + b * c[0];
}

struct BiasParams {
    ulong off;     // token 0's first float
    uint n;        // the bias's length
    uint n_tok;
    uint stride;   // floats between token rows
};

// v[off + t * stride + i] += b[i] for n_tok rows: the q / k / v
// projection biases (qwen2).
kernel void add_bias(device float* v [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     constant BiasParams& p [[buffer(2)]],
                     uint g [[thread_position_in_grid]]) {
    if (g >= p.n_tok * p.n) {
        return;
    }
    const uint t = g / p.n, i = g % p.n;
    v[p.off + ulong(t) * p.stride + i] += b[i];
}

struct ScatterParams {
    ulong v_off;  // V's offset past K in a pool row
    uint n_tok;
    uint kv_dim;
};

// The chunk's K and V rows (n_tok rows of kv_dim) into the KV pool:
// token t's K row at rows[t], its V row v_off past it.
kernel void kv_scatter(device const float* k [[buffer(0)]],
                       device const float* v [[buffer(1)]],
                       device float* pool [[buffer(2)]],
                       device const ulong* rows [[buffer(3)]],
                       constant ScatterParams& p [[buffer(4)]],
                       uint g [[thread_position_in_grid]]) {
    if (g >= p.n_tok * p.kv_dim) {
        return;
    }
    const uint t = g / p.kv_dim, i = g % p.kv_dim;
    pool[rows[t] + i] = k[g];
    pool[rows[t] + p.v_off + i] = v[g];
}

// kv_scatter into a half pool (kv-type f16): each value rounded to the
// nearest half, as the CPU codec stores it.
kernel void kv_scatter_f16(device const float* k [[buffer(0)]],
                           device const float* v [[buffer(1)]],
                           device half* pool [[buffer(2)]],
                           device const ulong* rows [[buffer(3)]],
                           constant ScatterParams& p [[buffer(4)]],
                           uint g [[thread_position_in_grid]]) {
    if (g >= p.n_tok * p.kv_dim) {
        return;
    }
    const uint t = g / p.kv_dim, i = g % p.kv_dim;
    pool[rows[t] + i] = half(k[g]);
    pool[rows[t] + p.v_off + i] = half(v[g]);
}

struct AttnRowsParams {
    AttnParams a;    // n_pos unused: query t sees base + t + 1
    uint base;       // the chunk's first position
    uint q_stride;   // floats between the queries' (and outputs') rows
};

// Causal attention for a chunk: threadgroup g is query t = g / n_heads,
// head h = g % n_heads, over positions [0, base + t]; as attn_fused,
// up to kAttnMaxPos positions.
template <typename KT>
inline void attn_rows_t(device const float* q, device const KT* pool,
                        device const uint* blocks, device float* out,
                        constant AttnRowsParams& pr, uint g, uint tid,
                        threadgroup float* s, threadgroup float* part,
                        threadgroup float* red) {
    constant AttnParams& p = pr.a;
    const uint t = g / p.n_heads, h = g % p.n_heads;
    const uint n_pos = pr.base + t + 1;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    device const float4* qh =
        (device const float4*)(q + ulong(t) * pr.q_stride + h * p.head_dim);
    float m = -INFINITY;
    for (uint j = tid; j < n_pos; j += kAttnGroup) {
        const ulong kr = kv_row(p, blocks, j) + kvh * p.head_dim;
        float d = 0.0f;
        for (uint i = 0; i < p.head_dim / 4; ++i) {
            d += dot(qh[i], kv4(pool, kr, i));
        }
        d *= p.kq_scale;
        s[j] = d;
        m = max(m, d);
    }
    m = group_max(m, part, tid, kAttnGroup);
    float sum = 0.0f;
    for (uint j = tid; j < n_pos; j += kAttnGroup) {
        const float e = exp(s[j] - m);
        s[j] = e;
        sum += e;
    }
    sum = group_sum(sum, part, tid, kAttnGroup);
    const float inv = 1.0f / sum;
    const uint per = kAttnGroup / p.head_dim;
    const uint d = tid % p.head_dim, slice = tid / p.head_dim;
    float acc = 0.0f;
    if (slice < per) {
        for (uint j = slice; j < n_pos; j += per) {
            acc += s[j] * float(pool[kv_row(p, blocks, j) + p.v_off +
                                     kvh * p.head_dim + d]);
        }
    }
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
        float v = 0.0f;
        for (uint j = 0; j < per; ++j) {
            v += red[j * p.head_dim + d];
        }
        out[ulong(t) * pr.q_stride + h * p.head_dim + d] = v * inv;
    }
}

kernel void attn_rows(device const float* q [[buffer(0)]],
                      device const float* pool [[buffer(1)]],
                      device const uint* blocks [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant AttnRowsParams& pr [[buffer(4)]],
                      uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnMaxPos];
    threadgroup float part[32];
    threadgroup float red[kAttnGroup];
    attn_rows_t(q, pool, blocks, out, pr, g, tid, s, part, red);
}

kernel void attn_rows_f16(device const float* q [[buffer(0)]],
                          device const half* pool [[buffer(1)]],
                          device const uint* blocks [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant AttnRowsParams& pr [[buffer(4)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[kAttnMaxPos];
    threadgroup float part[32];
    threadgroup float red[kAttnGroup];
    attn_rows_t(q, pool, blocks, out, pr, g, tid, s, part, red);
}


// Causal attention for a chunk, tiled: threadgroup g takes queries
// 8 (g / n_heads) .. + 8 of head g % n_heads, one simdgroup a query.
// The positions go by in chunks of min(kTileFloats / head_dim, 32), a
// position a lane, whose K and V rows are staged in threadgroup memory
// once for all 8 queries; each query keeps an online softmax (running
// max m, sum l, and its output dims d = lane + 32 i in registers).
// head_dim is at most 128 and a multiple of 32. Same parameters and
// buffers as attn_rows.
constant constexpr uint kTileQ = 8;
constant constexpr uint kTileFloats = 2048;

template <typename KT>
inline void attn_rows_tiled_t(device const float* q, device const KT* pool,
                              device const uint* blocks, device float* out,
                              constant AttnRowsParams& pr, uint g, uint tid,
                              uint sg, uint lane, threadgroup float* kt,
                              threadgroup float* vt, threadgroup float* qs) {
    constant AttnParams& p = pr.a;
    // A chunk is at most 32 positions: lane j scores position c + j.
    const uint hd = p.head_dim, ch = min(kTileFloats / hd, 32u);
    const uint h = g % p.n_heads, t0 = (g / p.n_heads) * kTileQ;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint t = t0 + sg;  // this simdgroup's query
    const bool live = t < p.n_pos;  // n_pos: the chunk's token count
    // The 8 queries' rows, staged once.
    for (uint i = tid; i < kTileQ * hd; i += kTileQ * 32) {
        const uint qi = i / hd;
        qs[i] = t0 + qi < p.n_pos
                    ? q[ulong(t0 + qi) * pr.q_stride + h * hd + i % hd]
                    : 0.0f;
    }
    const uint last = pr.base + min(t0 + kTileQ, p.n_pos);  // positions
    const uint mine = pr.base + t + 1;  // this query sees [0, mine)
    float m = -INFINITY, l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint nd = hd / 32;
    for (uint c = 0; c < last; c += ch) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < ch * hd; i += kTileQ * 32) {
            const uint j = c + i / hd;
            if (j < last) {
                const ulong r = kv_row(p, blocks, j) + kvh * hd + i % hd;
                kt[i] = float(pool[r]);
                vt[i] = float(pool[r + p.v_off]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live || c >= mine) {
            continue;
        }
        // Lane j scores position c + j.
        const uint j = c + lane;
        float sc = -INFINITY;
        if (lane < ch && j < mine) {
            threadgroup const float4* kr =
                (threadgroup const float4*)(kt + lane * hd);
            threadgroup const float4* qr =
                (threadgroup const float4*)(qs + sg * hd);
            float d = 0.0f;
            for (uint i = 0; i < hd / 4; ++i) {
                d += dot(qr[i], kr[i]);
            }
            sc = d * p.kq_scale;
        }
        const float cm = simd_max(sc);
        const float mn = max(m, cm);
        const float e = sc == -INFINITY ? 0.0f : exp(sc - mn);
        const float scale = m == -INFINITY ? 0.0f : exp(m - mn);
        l = l * scale + simd_sum(e);
        for (uint i = 0; i < nd; ++i) {
            o[i] *= scale;
        }
        const uint nj = min(ch, mine - c);
        for (uint jj = 0; jj < nj; ++jj) {
            const float pj = simd_shuffle(e, jj);
            for (uint i = 0; i < nd; ++i) {
                o[i] += pj * vt[jj * hd + lane + 32 * i];
            }
        }
        m = mn;
    }
    if (live) {
        const float inv = 1.0f / l;
        for (uint i = 0; i < nd; ++i) {
            out[ulong(t) * pr.q_stride + h * hd + lane + 32 * i] = o[i] * inv;
        }
    }
}

kernel void attn_rows_tiled(device const float* q [[buffer(0)]],
                            device const float* pool [[buffer(1)]],
                            device const uint* blocks [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant AttnRowsParams& pr [[buffer(4)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kt[kTileFloats];
    threadgroup float vt[kTileFloats];
    threadgroup float qs[kTileQ * 128];
    attn_rows_tiled_t(q, pool, blocks, out, pr, g, tid, sg, lane, kt, vt, qs);
}

kernel void attn_rows_tiled_f16(device const float* q [[buffer(0)]],
                                device const half* pool [[buffer(1)]],
                                device const uint* blocks [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant AttnRowsParams& pr [[buffer(4)]],
                                uint g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kt[kTileFloats];
    threadgroup float vt[kTileFloats];
    threadgroup float qs[kTileQ * 128];
    attn_rows_tiled_t(q, pool, blocks, out, pr, g, tid, sg, lane, kt, vt, qs);
}


// Causal attention for a chunk on the simdgroup matrices: threadgroup
// g takes queries 32 (g / n_heads) .. + 32 of head g % n_heads, a
// simdgroup (of 4) 8 of them, over 32-position chunks. A chunk's K
// rows are staged, each simdgroup takes its 8 x 32 scores Q K^T (Q,
// pre-scaled by kq_scale, kept in registers), the rows' online softmax
// turns them into P and rescales the output O (8 x head_dim, in
// registers) by a diagonal matrix, then the V rows replace K in the
// same threadgroup memory and O += P V. head_dim is a multiple of 8,
// at most 128. Same parameters and buffers as attn_rows.
constant constexpr uint kFaC = 32;  // positions a chunk
// attn_mma's K staging (a lane a position) and its softmax (four lanes
// a row of 8 scores each) take a chunk of exactly one simdgroup.
static_assert(kFaC == 32, "attn_mma: a chunk is one simdgroup wide");

// The operands attn_mma reads: the paged, causal prefill (AttnRowsParams)
// or the image transformers' contiguous, unmasked rows (SeqAttnParams).
template <typename KT>
struct MmaPagedT {
    device const float* q;
    device const KT* pool;
    device const uint* blocks;
    device float* out;
    constant AttnRowsParams* pp;
    uint n_q() const { return pp->a.n_pos; }
    uint heads() const { return pp->a.n_heads; }
    uint hd() const { return pp->a.head_dim; }
    float scale() const { return pp->a.kq_scale; }
    // Positions [0, end) are seen by queries below q_end.
    uint kv_end(uint q_end) const { return pp->base + q_end; }
    bool sees(uint qi, uint j) const { return j <= pp->base + qi; }
    float qv(uint t, uint h, uint i) const {
        return q[ulong(t) * pp->q_stride + h * pp->a.head_dim + i];
    }
    // Query t's row of head h, and the stride between rows (attn_mma's
    // QDEV reads; both structs carry them, as the template compiles both
    // branches).
    device const float* qp(uint t, uint h) const {
        return q + ulong(t) * pp->q_stride + h * pp->a.head_dim;
    }
    ulong qs() const { return pp->q_stride; }
    ulong k_at(uint j, uint h) const {
        const uint kvh = h / (pp->a.n_heads / pp->a.n_kv_heads);
        return kv_row(pp->a, blocks, j) + kvh * pp->a.head_dim;
    }
    ulong v_at(uint j, uint h) const { return k_at(j, h) + pp->a.v_off; }
    // Elements between two positions' rows inside a page.
    ulong row_stride() const {
        return ulong(pp->a.n_kv_heads) * pp->a.head_dim;
    }
    device const KT* kbuf() const { return pool; }
    device const KT* vbuf() const { return pool; }
    device float* o_at(uint t, uint h) const {
        return out + ulong(t) * pp->q_stride + h * pp->a.head_dim;
    }
};

struct SeqAttnParams {
    uint n_q, n_kv, heads, head_dim;
    uint q_off, q_stride, k_off, k_stride;
    uint v_off, v_stride, o_off, o_stride;
    float scale;
};

struct MmaRows {
    device const float* q;
    device const float* k;
    device const float* v;
    device float* out;
    constant SeqAttnParams* pp;
    uint n_q() const { return pp->n_q; }
    uint heads() const { return pp->heads; }
    uint hd() const { return pp->head_dim; }
    float scale() const { return pp->scale; }
    uint kv_end(uint) const { return pp->n_kv; }
    bool sees(uint, uint) const { return true; }
    float qv(uint t, uint h, uint i) const {
        return q[pp->q_off + ulong(t) * pp->q_stride + h * pp->head_dim + i];
    }
    device const float* qp(uint t, uint h) const {
        return q + pp->q_off + ulong(t) * pp->q_stride + h * pp->head_dim;
    }
    ulong qs() const { return pp->q_stride; }
    ulong k_at(uint j, uint h) const {
        return pp->k_off + ulong(j) * pp->k_stride + h * pp->head_dim;
    }
    ulong v_at(uint j, uint h) const {
        return pp->v_off + ulong(j) * pp->v_stride + h * pp->head_dim;
    }
    device const float* kbuf() const { return k; }
    device const float* vbuf() const { return v; }
    device float* o_at(uint t, uint h) const {
        return out + pp->o_off + ulong(t) * pp->o_stride + h * pp->head_dim;
    }
};

// NSG simdgroups a threadgroup, 8 queries each. C positions a chunk (16
// or 32), heads up to 8 ND wide, kv holding KV floats (C x the widest
// head, so K and V share one pass when both fit): the defaults are the
// heads up to 128 of every caller but seq_attn_mma_h256 (i#1542).
// QDEV: Q's 8 x 8 tiles are read from device memory at each chunk, and
// the scale goes on the scores, instead of all nd tiles held in
// registers (heads of 256: 64 floats a lane fewer; i#1639).
template <typename S, uint NSG, uint C = kFaC, uint ND = 16,
          uint KV = kFaC * 128, bool QDEV = false>
inline void attn_mma(thread const S& src, uint g, uint sg,
                     uint lane, threadgroup float* kv,
                     threadgroup float* spall, threadgroup float* dgall) {
    static_assert(C == 16 || C == 32, "a chunk of 16 or 32 positions");
    constexpr uint kQ = 8 * NSG;
    constexpr uint kE = C / 4;    // scores a lane holds of its row
    constexpr uint kG = 32 / C;   // lanes a position (K staging)
    const uint hd = src.hd(), nd = hd / 8, n_q = src.n_q();
    const uint h = g % src.heads(), t0 = (g / src.heads()) * kQ;
    const uint q0 = t0 + sg * 8;  // this simdgroup's first query
    threadgroup float* sp = spall + sg * 8 * C;
    threadgroup float* dg = dgall + sg * 64;

    // Q, scaled, as nd 8 x 8 matrices through dg (rows past the queries
    // as zero), unless QDEV.
    simdgroup_float8x8 qm[QDEV ? 1 : ND], om[ND];
    for (uint k = 0; k < nd; ++k) {
        om[k] = simdgroup_float8x8(0.0f);
        if (QDEV) continue;
        for (uint e = lane; e < 64; e += 32) {
            const uint r = e / 8, c = e % 8;
            dg[e] = q0 + r < n_q ? src.qv(q0 + r, h, k * 8 + c) * src.scale()
                                 : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(qm[k], dg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        om[k] = simdgroup_float8x8(0.0f);
    }
    // Lane L keeps row L / 4's running max and sum (the 4 lanes of a
    // row hold the same values), and takes its kE scores at (L % 4) kE.
    const uint my_r = lane / 4, my_c = (lane % 4) * kE;
    float m = -INFINITY, l = 0.0f;
    // Positions [0, last) are seen by some query of the block.
    const uint last = src.kv_end(min(t0 + kQ, n_q));
    const uint mine_end = src.kv_end(min(q0 + 8, n_q));  // this sg's
    // K and V of a chunk in one staging pass when both fit the buffer
    // (head width up to 64 by default): one barrier pair a chunk, not
    // two (i#1074).
    const bool both = 2 * hd * C <= KV;
    threadgroup float* vs = both ? kv + hd * C : kv;
    for (uint c = 0; c < last; c += C) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (both) {
            for (uint r = sg; r < C; r += NSG) {
                const uint j = c + r;
                const ulong at = j < last ? src.v_at(j, h) : 0;
                for (uint i = lane * 4; i < hd; i += 128) {
                    *(threadgroup float4*)(vs + r * hd + i) =
                        j < last ? kvp4(src.vbuf(), at + i) : float4(0.0f);
                }
            }
        }
        // K transposed (hd x C): lane L takes position c + L % C, the
        // kG lanes of a position and the simdgroups its dims, so the
        // writes are contiguous (C = 32: one lane a position).
        {
            // Four dims a load (hd is a multiple of 8; packed, so any
            // row offset is fine).
            const uint pr = lane % C, j = c + pr;
            const ulong at = j < last ? src.k_at(j, h) : 0;
            for (uint i = (sg * kG + lane / C) * 4; i < hd;
                 i += NSG * kG * 4) {
                const float4 v =
                    j < last ? kvp4(src.kbuf(), at + i) : float4(0.0f);
                kv[i * C + pr] = v.x;
                kv[(i + 1) * C + pr] = v.y;
                kv[(i + 2) * C + pr] = v.z;
                kv[(i + 3) * C + pr] = v.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool act = q0 < n_q && c < mine_end;
        if (act) {
            // S = Q K^T, 8 x C, into sp: its C / 8 blocks of 8 x 8 are
            // independent chains, interleaved so the multiplies overlap
            // (one chain at a time waits on each step's latency).
            simdgroup_float8x8 acc[C / 8];
            for (uint cb = 0; cb < C / 8; ++cb) {
                acc[cb] = simdgroup_float8x8(0.0f);
            }
            for (uint k = 0; k < nd; ++k) {
                // QDEV: the tile from Q's rows, or through dg (rows past
                // the queries as zero) in the last, partial simdgroup.
                simdgroup_float8x8 qk;
                if (QDEV && q0 + 8 <= n_q) {
                    simdgroup_load(qk, src.qp(q0, h) + k * 8, src.qs());
                } else if (QDEV) {
                    for (uint e = lane; e < 64; e += 32) {
                        const uint r = e / 8, cc = e % 8;
                        dg[e] = q0 + r < n_q ? src.qv(q0 + r, h, k * 8 + cc)
                                             : 0.0f;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(qk, dg, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    qk = qm[QDEV ? 0 : k];
                }
                for (uint cb = 0; cb < C / 8; ++cb) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, kv + k * 8 * C + cb * 8, C);
                    simdgroup_multiply_accumulate(acc[cb], qk, kb,
                                                  acc[cb]);
                }
            }
            for (uint cb = 0; cb < C / 8; ++cb) {
                simdgroup_store(acc[cb], sp + cb * 8, C);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // The rows' online softmax: a row's max and sum over its 4
            // lanes take two shuffles each.
            for (uint e = lane; e < 64; e += 32) {
                dg[e] = 0.0f;
            }
            const uint qi = q0 + my_r;
            threadgroup float* srow = sp + my_r * C + my_c;
            float sv[kE];
            float mx = -INFINITY;
            for (uint e = 0; e < kE; ++e) {
                const uint j = c + my_c + e;
                const bool see = qi < n_q && j < last && src.sees(qi, j);
                sv[e] = see ? (QDEV ? srow[e] * src.scale() : srow[e])
                            : -INFINITY;
                mx = max(mx, sv[e]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            const float mn = max(m, mx);
            float sum = 0.0f;
            for (uint e = 0; e < kE; ++e) {
                const float p = sv[e] == -INFINITY ? 0.0f : exp(sv[e] - mn);
                srow[e] = p;
                sum += p;
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            const float sc = m == -INFINITY ? 0.0f : exp(m - mn);
            l = l * sc + sum;
            m = mn;
            // O by diag(sc), unless every row's scale is 1 (its max held):
            // then the product is O itself, bit for bit, and is skipped.
            if (!simd_all(sc == 1.0f)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane % 4 == 0) {
                    dg[my_r * 9] = sc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 dm;
                simdgroup_load(dm, dg, 8);
                for (uint k = 0; k < nd; ++k) {
                    simdgroup_float8x8 t;
                    simdgroup_multiply(t, dm, om[k]);
                    om[k] = t;
                }
            }
        }
        if (!both) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = sg; r < C; r += NSG) {
                const uint j = c + r;
                const ulong at = j < last ? src.v_at(j, h) : 0;
                for (uint i = lane * 4; i < hd; i += 128) {
                    *(threadgroup float4*)(vs + r * hd + i) =
                        j < last ? kvp4(src.vbuf(), at + i) : float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act) {
            // O += P V.
            simdgroup_float8x8 pm[C / 8];
            for (uint kb = 0; kb < C / 8; ++kb) {
                simdgroup_load(pm[kb], sp + kb * 8, C);
            }
            for (uint n = 0; n < nd; ++n) {
                for (uint kb = 0; kb < C / 8; ++kb) {
                    simdgroup_float8x8 vb;
                    simdgroup_load(vb, vs + kb * 8 * hd + n * 8, hd);
                    simdgroup_multiply_accumulate(om[n], pm[kb], vb, om[n]);
                }
            }
        }
    }
    // O / l, through dg, rows inside the queries; row r's sum from lane
    // 4 r.
    const float l_lo = simd_shuffle(l, (lane / 8) * 4);
    const float l_hi = simd_shuffle(l, (4 + lane / 8) * 4);
    for (uint n = 0; n < nd; ++n) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(om[n], dg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            const uint r = e / 8, c = e % 8;
            if (q0 + r < n_q) {
                src.o_at(q0 + r, h)[n * 8 + c] =
                    dg[e] / (e < 32 ? l_lo : l_hi);
            }
        }
    }
}

// Simdgroups (8 queries each) a threadgroup of attn_rows_mma: each staged
// K / V chunk serves 8 * kAttnRowsSg queries (i#1074).
constant constexpr uint kAttnRowsSg = 8;
kernel void attn_rows_mma(device const float* q [[buffer(0)]],
                          device const float* pool [[buffer(1)]],
                          device const uint* blocks [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant AttnRowsParams& pr [[buffer(4)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kv[kFaC * 128];
    threadgroup float spall[kAttnRowsSg * 8 * kFaC];
    threadgroup float dgall[kAttnRowsSg * 64];
    const MmaPagedT<float> src{q, pool, blocks, out, &pr};
    attn_mma<MmaPagedT<float>, kAttnRowsSg>(src, g, sg, lane, kv, spall,
                                            dgall);
}

// attn_rows_mma over a half pool (kv-type f16): K and V staged as float.
kernel void attn_rows_mma_f16(device const float* q [[buffer(0)]],
                              device const half* pool [[buffer(1)]],
                              device const uint* blocks [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              constant AttnRowsParams& pr [[buffer(4)]],
                              uint g [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kv[kFaC * 128];
    threadgroup float spall[kAttnRowsSg * 8 * kFaC];
    threadgroup float dgall[kAttnRowsSg * 64];
    const MmaPagedT<half> src{q, pool, blocks, out, &pr};
    attn_mma<MmaPagedT<half>, kAttnRowsSg>(src, g, sg, lane, kv, spall,
                                           dgall);
}

// The prefill attention in ggml's flash-attention structure (i#1335,
// i#1336; LOCUS_METAL_ATTN_FA=0 takes attn_rows_mma), for a KT (float
// or half) cache at head HD (a multiple of 32): threadgroup g takes
// the 8 queries q0 .. q0 + 7 of head g / nqb (query blocks first, so
// groups that run together read one head's K and V), with 4
// simdgroups. Q (as KT: an f32 cache keeps it float) lives in
// threadgroup memory; each simdgroup keeps its O column blocks (float)
// in simdgroup matrices for the whole loop, stored once at the end
// (i#1074). Per 64-position step:
// 1. S = Q K^T, 8 x 64 into ss: simdgroup s takes the blocks of 8 keys
//    s and s + 4, K read straight from the pool (a block's 8 rows sit
//    in one page at a fixed stride, as the page size is a multiple of
//    8; loaded transposed);
// 2. the online softmax, simdgroup s for rows s and s + 4: a lane takes
//    two scores; the row's max and sum by simd_max / simd_sum; P into
//    sp as KT (half with an f16 cache), the row's rescale factor onto
//    the diagonal of sd;
// 3. O = diag(sd) O + P V, simdgroup s for O's column blocks s, s + 4,
//    ... (HD / 32 of them), V read straight from the pool; in the block
//    that holds `last`, V is staged with its rows from `last` on as
//    zero (a reused page may hold anything there, and 0 x NaN is NaN).
// A threadgroup barrier after steps 1 and 2; the causal mask is the
// position test in step 2.
constant constexpr uint kFaSg = 4;
constant constexpr uint kFaStep = 64;  // positions a step
// lo[ii] += P's 8 x 8 block at p times V's block at v + 8 kFaSg ii (V
// rows at the given stride): one block of 8 keys of step 3. P is staged
// as KT (half with an f16 cache: half x half into float sums).
template <typename KT, uint NO>
inline void attn_fa_pv(thread simdgroup_float8x8* lo,
                       threadgroup const KT* p, device const KT* v,
                       ulong stride) {
    simdgroup_matrix<KT, 8, 8> ps;
    simdgroup_load(ps, p, kFaStep);
    for (uint ii = 0; ii < NO; ++ii) {
        simdgroup_matrix<KT, 8, 8> mv;
        simdgroup_load(mv, v + 8 * kFaSg * ii, stride);
        simdgroup_multiply_accumulate(lo[ii], ps, mv, lo[ii]);
    }
}
template <typename KT, uint HD>
inline void attn_fa(device const float* q, device const KT* pool,
                    device const uint* blocks, device float* out,
                    constant AttnRowsParams& pr, uint g, uint tid, uint sg,
                    uint lane, threadgroup KT* sq, threadgroup float* so,
                    threadgroup float* ss, threadgroup KT* sp,
                    threadgroup KT* vt, threadgroup float* sd) {
    static_assert(HD % 32 == 0, "attn_fa: O's column blocks by 4");
    constexpr uint hd = HD;
    constexpr uint NO = HD / 32;  // O's column blocks a simdgroup
    vt += sg * NO * 64;           // this simdgroup's staged V blocks
    const MmaPagedT<KT> src{q, pool, blocks, out, &pr};
    const uint n_q = src.n_q();
    const uint nqb = (n_q + 7) / 8;
    const uint h = g / nqb, q0 = (g % nqb) * 8;
    for (uint e = tid; e < 8 * hd; e += kFaSg * 32) {
        const uint r = e / hd, i = e % hd;
        sq[e] = KT(q0 + r < n_q ? src.qv(q0 + r, h, i) * src.scale()
                                  : 0.0f);
    }
    // sd: diag(the 8 rows' rescale factors) for step 3; the softmax
    // writes the diagonal, the rest stays 0.
    for (uint e = tid; e < 64; e += kFaSg * 32) {
        sd[e] = 0.0f;
    }
    // This simdgroup's O column blocks, in registers for the whole loop.
    simdgroup_float8x8 lo[NO];
    for (uint ii = 0; ii < NO; ++ii) {
        lo[ii] = simdgroup_float8x8(0.0f);
    }
    // This simdgroup's two rows' running max and sum (the same in every
    // lane).
    float rm[2] = {-INFINITY, -INFINITY}, rs[2] = {0.0f, 0.0f};
    const uint last = src.kv_end(min(q0 + 8, n_q));
    const ulong stride = src.row_stride();
    const ulong v_off = src.pp->a.v_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ic = 0; ic < last; ic += kFaStep) {
        // The step's 8 blocks' K row offsets: lane b < 8 finds block b's
        // (its page lookup), shared by shuffles. A block past `last`
        // reads position 0's row instead (its page may not exist); its
        // scores are masked, so its P is exactly 0.
        uint2 rw;
        {
            const uint k0 = ic + 8 * (lane % 8);
            const ulong r = src.k_at(k0 < last ? k0 : 0, h);
            rw = uint2(uint(r), uint(r >> 32));
        }
        ulong rows[kFaStep / 8];
        for (uint b = 0; b < kFaStep / 8; ++b) {
            const uint2 x = simd_shuffle(rw, ushort(b));
            rows[b] = ulong(x.x) | (ulong(x.y) << 32);
        }
        // 1. S = Q K^T.
        for (uint cc = 0; cc < 2; ++cc) {
            const uint b = cc * kFaSg + sg;  // block of 8 keys
            const ulong krow = rows[b];
            simdgroup_float8x8 mqk(0.0f);
            for (uint i = 0; i < hd / 8; ++i) {
                simdgroup_matrix<KT, 8, 8> mq;
                simdgroup_matrix<KT, 8, 8> mk;
                simdgroup_load(mq, sq + 8 * i, hd);
                simdgroup_load(mk, src.kbuf() + krow + 8 * i, stride,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
            }
            simdgroup_store(mqk, ss + 8 * b, kFaStep);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 2. The online softmax of rows sg and sg + 4; a step that all 8
        // queries see whole skips the mask test.
        const bool whole = q0 + 8 <= n_q && src.sees(q0, ic + kFaStep - 1);
        for (uint jj = 0; jj < 2; ++jj) {
            const uint j = jj * kFaSg + sg, qi = q0 + j;
            float2 s2 = *(threadgroup float2*)(ss + j * kFaStep + 2 * lane);
            if (!whole) {
                for (uint e = 0; e < 2; ++e) {
                    const uint key = ic + 2 * lane + e;
                    if (!(qi < n_q && key < last && src.sees(qi, key))) {
                        s2[e] = -INFINITY;
                    }
                }
            }
            const float mold = rm[jj];
            const float mnew = simd_max(max(mold, max(s2[0], s2[1])));
            const float ms = mold == -INFINITY ? 0.0f : exp(mold - mnew);
            float2 p2;
            for (uint e = 0; e < 2; ++e) {
                p2[e] = s2[e] == -INFINITY ? 0.0f : exp(s2[e] - mnew);
            }
            rs[jj] = rs[jj] * ms + simd_sum(p2[0] + p2[1]);
            rm[jj] = mnew;
            sp[j * kFaStep + 2 * lane] = KT(p2[0]);
            sp[j * kFaStep + 2 * lane + 1] = KT(p2[1]);
            if (lane == 0) {
                sd[9 * j] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. O = diag(ms) O + P V: column blocks sg, sg + 4, ...
        {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd, 8);
            for (uint ii = 0; ii < NO; ++ii) {
                simdgroup_multiply(lo[ii], md, lo[ii]);
            }
        }
        // The step's whole blocks of 8 below `last`; a step short of 8
        // is the last one: the blocks past `last` are skipped (their P
        // is 0), and the block that holds `last` has its V rows from
        // `last` on staged as zero.
        const uint nfull = min(kFaStep / 8, (last - ic) / 8);
        if (nfull == kFaStep / 8) {
            for (uint cc = 0; cc < kFaStep / 8; ++cc) {
                attn_fa_pv<KT, NO>(lo, sp + 8 * cc,
                                   src.vbuf() + rows[cc] + v_off + 8 * sg,
                                   stride);
            }
        } else {
            for (uint cc = 0; cc < nfull; ++cc) {
                attn_fa_pv<KT, NO>(lo, sp + 8 * cc,
                                   src.vbuf() + rows[cc] + v_off + 8 * sg,
                                   stride);
            }
            const uint live = last % 8;  // the tail block's rows below
            if (live != 0) {
                const ulong vrow = rows[nfull] + v_off;
                for (uint e = lane; e < NO * 64; e += 32) {
                    const uint ii = e / 64, r = (e % 64) / 8, c = e % 8;
                    vt[e] = r < live ? src.vbuf()[vrow + r * stride +
                                                  8 * (sg + kFaSg * ii) + c]
                                     : KT(0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<KT, 8, 8> ps;
                simdgroup_load(ps, sp + 8 * nfull, kFaStep);
                for (uint ii = 0; ii < NO; ++ii) {
                    simdgroup_matrix<KT, 8, 8> mv;
                    simdgroup_load(mv, vt + ii * 64, 8);
                    simdgroup_multiply_accumulate(lo[ii], ps, mv, lo[ii]);
                }
            }
        }
        // No barrier here: the next step's step 1 writes only ss, last
        // read before the barrier above, and its barrier keeps sp and sd
        // from being rewritten before every simdgroup is past step 3.
    }
    for (uint ii = 0; ii < NO; ++ii) {
        simdgroup_store(lo[ii], so + 8 * (sg + kFaSg * ii), hd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // O / sum, rows sg and sg + 4 by this simdgroup.
    for (uint jj = 0; jj < 2; ++jj) {
        const uint j = jj * kFaSg + sg;
        if (q0 + j >= n_q) {
            continue;
        }
        device float* o = src.o_at(q0 + j, h);
        for (uint i = lane; i < hd; i += 32) {
            o[i] = so[j * hd + i] / rs[jj];
        }
    }
}

// attn_fa_h<HD> (a float cache) and attn_fa_h<HD>_f16.
#define ATTN_FA_KERNEL(NAME, KT, HD)                                       \
    kernel void NAME(device const float* q [[buffer(0)]],                  \
                     device const KT* pool [[buffer(1)]],                  \
                     device const uint* blocks [[buffer(2)]],              \
                     device float* out [[buffer(3)]],                      \
                     constant AttnRowsParams& pr [[buffer(4)]],            \
                     uint g [[threadgroup_position_in_grid]],              \
                     uint tid [[thread_index_in_threadgroup]],             \
                     uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint lane [[thread_index_in_simdgroup]]) {            \
        threadgroup KT sq[8 * HD];                                         \
        threadgroup float so[8 * HD];                                      \
        threadgroup float ss[8 * kFaStep];                                 \
        threadgroup KT sp[8 * kFaStep];                                    \
        threadgroup KT vt[kFaSg * (HD / 32) * 64];                         \
        threadgroup float sd[64];                                          \
        attn_fa<KT, HD>(q, pool, blocks, out, pr, g, tid, sg, lane, sq, so, \
                        ss, sp, vt, sd);                                   \
    }
ATTN_FA_KERNEL(attn_fa_h64, float, 64)
ATTN_FA_KERNEL(attn_fa_h64_f16, half, 64)
ATTN_FA_KERNEL(attn_fa_h128, float, 128)
ATTN_FA_KERNEL(attn_fa_h128_f16, half, 128)

// Unmasked attention of n_q query rows over n_kv key / value rows (the
// image transformers, metal::Seq): as attn_rows_mma, rows at off + t *
// stride, every head its own K / V head, kSeqAttnSg simdgroups (8
// queries each) a threadgroup, so each staged K / V chunk serves more
// queries.
constant constexpr uint kSeqAttnSg = 8;
kernel void seq_attn_mma(device const float* q [[buffer(0)]],
                         device const float* k [[buffer(1)]],
                         device const float* v [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant SeqAttnParams& p [[buffer(4)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kv[kFaC * 128];
    threadgroup float spall[kSeqAttnSg * 8 * kFaC];
    threadgroup float dgall[kSeqAttnSg * 64];
    const MmaRows src{q, k, v, out, &p};
    attn_mma<MmaRows, kSeqAttnSg>(src, g, sg, lane, kv, spall, dgall);
}

// seq_attn_mma for heads of 136 to 256 (Ideogram 4.6's 256, i#1542):
// 16-position chunks, so K (then V) of a chunk takes 16 KB of the 32 KB
// of threadgroup memory; O as 32 matrices of 8 x 8, Q read from device
// memory a tile at a time (QDEV: M4 Max, 4200 x 18 heads, 296 to 155 ms;
// i#1639).
constant constexpr uint kFaC256 = 16;
kernel void seq_attn_mma_h256(device const float* q [[buffer(0)]],
                              device const float* k [[buffer(1)]],
                              device const float* v [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              constant SeqAttnParams& p [[buffer(4)]],
                              uint g [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kv[kFaC256 * 256];
    threadgroup float spall[kSeqAttnSg * 8 * kFaC256];
    threadgroup float dgall[kSeqAttnSg * 64];
    const MmaRows src{q, k, v, out, &p};
    attn_mma<MmaRows, kSeqAttnSg, kFaC256, 32, kFaC256 * 256, true>(
        src, g, sg, lane, kv, spall, dgall);
}

// ---------------------------------------------------------------------
// metal::Seq's row ops (the image transformers, i#868).

struct SeqLnParams {
    uint d, n, x_off, x_stride, o_off, o_stride, shift_off, scale_off;
    float eps;
    // 1: o = ln(x) * m[scale] + m[shift]; 2: the same with an RMS norm
    // (no mean; i#1556); 0: * (1 + m[scale]).
    uint affine;
};

// LayerNorm without affine over row g (d wide), then modulated (ln_mod)
// or with weight and bias (layer_norm), from m. One threadgroup a row.
kernel void seq_ln(device const float* x [[buffer(0)]],
                   device const float* m [[buffer(1)]],
                   device float* o [[buffer(2)]],
                   constant SeqLnParams& p [[buffer(3)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    if (row >= p.n) {
        return;
    }
    device const float* xr = x + p.x_off + ulong(row) * p.x_stride;
    device float* orow = o + p.o_off + ulong(row) * p.o_stride;
    // affine 2: an RMS norm, no mean taken (uniform for the group).
    float mean = 0.0f;
    if (p.affine != 2) {
        float s = 0.0f;
        for (uint i = tid; i < p.d; i += nt) {
            s += xr[i];
        }
        mean = group_sum(s, part, tid, nt) / float(p.d);
    }
    float v = 0.0f;
    for (uint i = tid; i < p.d; i += nt) {
        const float c = xr[i] - mean;
        v += c * c;
    }
    const float inv = rsqrt(group_sum(v, part, tid, nt) / float(p.d) + p.eps);
    for (uint i = tid; i < p.d; i += nt) {
        const float sc = p.affine != 0 ? m[p.scale_off + i]
                                       : 1.0f + m[p.scale_off + i];
        orow[i] = (xr[i] - mean) * inv * sc + m[p.shift_off + i];
    }
}

struct SeqNormRopeParams {
    uint n, heads, hd, x_off, x_stride, rope_row0;
    float eps;
};

// Per-head RMS norm (weight w) then RoPE on pairs (2 i, 2 i + 1) by the
// tables' row rope_row0 + t (hd floats a row: cos at cs, sin at sn), in
// place. A simdgroup a (token, head).
// HALF: rotate-half, pair (i, i + hd / 2) (Ideogram 4.6, i#1556).
template <bool HALF>
inline void seq_norm_rope(device float* x, device const float* w,
                          device const float* cs, device const float* sn,
                          constant SeqNormRopeParams& p, uint g, uint lane) {
    if (g >= p.n * p.heads) {
        return;
    }
    const uint t = g / p.heads;
    device float* xh = x + p.x_off + ulong(t) * p.x_stride +
                       (g % p.heads) * p.hd;
    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32) {
        ss += xh[i] * xh[i];
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    const ulong tab = ulong(p.rope_row0 + t) * p.hd;
    if (HALF) {
        const uint h2 = p.hd / 2;
        for (uint i = lane; i < h2; i += 32) {
            const float x0 = xh[i] * inv * w[i];
            const float x1 = xh[i + h2] * inv * w[i + h2];
            xh[i] = x0 * cs[tab + i] - x1 * sn[tab + i];
            xh[i + h2] = x1 * cs[tab + i + h2] + x0 * sn[tab + i + h2];
        }
        return;
    }
    for (uint i = 2 * lane; i + 1 < p.hd; i += 64) {
        const float x0 = xh[i] * inv * w[i];
        const float x1 = xh[i + 1] * inv * w[i + 1];
        xh[i] = x0 * cs[tab + i] - x1 * sn[tab + i];
        xh[i + 1] = x1 * cs[tab + i + 1] + x0 * sn[tab + i + 1];
    }
}

kernel void seq_head_norm_rope(device float* x [[buffer(0)]],
                               device const float* w [[buffer(1)]],
                               device const float* cs [[buffer(2)]],
                               device const float* sn [[buffer(3)]],
                               constant SeqNormRopeParams& p [[buffer(4)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    seq_norm_rope<false>(x, w, cs, sn, p, g, lane);
}

kernel void seq_head_norm_rope_half(device float* x [[buffer(0)]],
                                    device const float* w [[buffer(1)]],
                                    device const float* cs [[buffer(2)]],
                                    device const float* sn [[buffer(3)]],
                                    constant SeqNormRopeParams& p
                                        [[buffer(4)]],
                                    uint g [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    seq_norm_rope<true>(x, w, cs, sn, p, g, lane);
}

struct SeqEltParams {
    uint n, d, x_off, x_stride, y_off, y_stride, g_off;
    uint op;  // 0 gated add (g[i] y), 1 add, 2 tanh GELU, 3 erf GELU,
              // 4 silu(x) * y (SwiGLU)
};

// Elementwise over n rows of width d: x += g y, x += y, or a GELU of x
// in place (the Vulkan gated_add.comp family's formulas).
kernel void seq_elt(device float* x [[buffer(0)]],
                    device const float* y [[buffer(1)]],
                    device const float* gate [[buffer(2)]],
                    constant SeqEltParams& p [[buffer(3)]],
                    uint e [[thread_position_in_grid]]) {
    if (e >= p.n * p.d) {
        return;
    }
    const uint t = e / p.d, i = e % p.d;
    device float* xa = x + p.x_off + ulong(t) * p.x_stride + i;
    if (p.op <= 1) {
        const float yv = y[p.y_off + ulong(t) * p.y_stride + i];
        *xa += p.op == 0 ? gate[p.g_off + i] * yv : yv;
        return;
    }
    const float v = *xa;
    if (p.op == 4) {
        *xa = v / (1.0f + exp(-v)) * y[p.y_off + ulong(t) * p.y_stride + i];
        return;
    }
    if (p.op == 2) {
        const float kC = 0.79788456080286535588f;  // sqrt(2 / pi)
        const float a = clamp(kC * (v + 0.044715f * v * v * v), -15.0f,
                              15.0f);
        *xa = 0.5f * v * (1.0f + precise::tanh(a));
        return;
    }
    const float z = abs(v) * 0.70710678118654752440f;
    const float r = 1.0f / (1.0f + 0.3275911f * z);
    const float poly =
        r * (0.254829592f +
             r * (-0.284496736f +
                  r * (1.421413741f + r * (-1.453152027f + r * 1.061405429f))));
    const float ef = 1.0f - poly * exp(-z * z);
    *xa = 0.5f * v * (1.0f + (v < 0.0f ? -ef : ef));
}

struct SeqThinParams {
    uint rows, cols, n, x_off, x_stride, out_off, out_stride;
    uint type;  // 0 F32, 1 F16, 2 BF16
    float scale;
};

// out[t][r] += scale * dot(w row r, x[t]) for a matrix too thin for the
// matmul's k stages: a LoRA's B side of rank below 32. A thread an
// output; the rank is small, so each reads its row whole.
kernel void seq_thin_add(device const uchar* w [[buffer(0)]],
                         device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant SeqThinParams& p [[buffer(3)]],
                         uint e [[thread_position_in_grid]]) {
    if (e >= p.n * p.rows) {
        return;
    }
    const uint t = e / p.rows, r = e % p.rows;
    device const float* xr = x + p.x_off + ulong(t) * p.x_stride;
    const ulong row = ulong(r) * p.cols;
    float s = 0.0f;
    if (p.type == 0) {
        device const float* wr = (device const float*)w + row;
        for (uint k = 0; k < p.cols; ++k) {
            s += wr[k] * xr[k];
        }
    } else if (p.type == 1) {
        device const half* wr = (device const half*)w + row;
        for (uint k = 0; k < p.cols; ++k) {
            s += float(wr[k]) * xr[k];
        }
    } else {
        device const ushort* wr = (device const ushort*)w + row;
        for (uint k = 0; k < p.cols; ++k) {
            s += as_type<float>(uint(wr[k]) << 16) * xr[k];
        }
    }
    out[p.out_off + ulong(t) * p.out_stride + r] += p.scale * s;
}

struct AxpyParams {
    uint n;
    float a;
};

// x[i] += a * y[i]: a routed expert's output into the residual, by its
// mixing weight (MoE, i#868).
kernel void axpy(device float* x [[buffer(0)]],
                 device const float* y [[buffer(1)]],
                 constant AxpyParams& p [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        x[i] += p.a * y[i];
    }
}

struct AxpyRouteParams {
    uint n;
    uint slot;  // the weight is the float at route[slot]
};

// axpy with its weight from the route buffer (a routed expert's mixing
// weight, or the shared expert's gate), so no host round trip.
kernel void axpy_routed(device float* x [[buffer(0)]],
                        device const float* y [[buffer(1)]],
                        device const uint* route [[buffer(2)]],
                        constant AxpyRouteParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        x[i] += as_type<float>(route[p.slot]) * y[i];
    }
}

struct RouteParams {
    uint n_expert;
    uint k;            // experts a token
    uint softmax;      // 1: softmax gating, 0: sigmoid
    uint bias_on_logit;
    uint has_bias;     // exp_probs_b (selection bias) given
    uint norm;         // normalize the picked weights to sum 1
    float scale;       // expert_weights_scale
    uint shared_gate;  // also the gate: sigmoid(logits[n_expert])
    uint n_tok;        // tokens, a threadgroup each
    uint logit_stride; // floats between the tokens' logit rows
};

// moe_select on the GPU for one token (one threadgroup of 1024):
// gating, the selection score (plus the bias), the top k by repeated
// argmax (ties to the lowest id, as the CPU's strict >), and the
// weights. For token t (threadgroup t of n_tok): route[t k .. t k + k)
// gets its ids, route[n_tok k + t k ..] its weights as float bits, and
// route[2 n_tok k + t] its shared expert's sigmoid gate when asked (one
// token: ids at 0, weights at k, the gate at 2 k).
// n_expert at most 1024; no group-limited routing (the CPU keeps it).
// Its softmax adds in another order than the CPU's, so on a near-tie
// between two experts the pick can differ from the CPU forward's.
kernel void moe_route(device const float* logits_all [[buffer(0)]],
                      device const float* bias [[buffer(1)]],
                      device uint* route_all [[buffer(2)]],
                      constant RouteParams& p [[buffer(3)]],
                      uint tok [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    device const float* logits = logits_all + ulong(tok) * p.logit_stride;
    device uint* ids = route_all + tok * p.k;
    device uint* wts = route_all + (p.n_tok + tok) * p.k;
    threadgroup float prob[1024];
    threadgroup float sel[1024];
    threadgroup float part[32];
    threadgroup float bv[32];
    threadgroup uint bi[32];
    const bool live = tid < p.n_expert;
    const float lg = live ? logits[tid] : -INFINITY;
    float pr;
    if (p.softmax != 0) {
        const float m = group_max(lg, part, tid, nt);
        const float e = live ? exp(lg - m) : 0.0f;
        const float s = group_sum(e, part, tid, nt);
        pr = e / s;
    } else {
        pr = 1.0f / (1.0f + exp(-lg));
    }
    float sc = p.bias_on_logit != 0 ? lg : pr;
    if (live && p.has_bias != 0) {
        sc += bias[tid];
    }
    if (live) {
        prob[tid] = pr;
        sel[tid] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float wsum = 0.0f;
    for (uint j = 0; j < p.k; ++j) {
        // The argmax of sel, ties to the lowest id.
        float v = live ? sel[tid] : -INFINITY;
        uint id = live ? tid : 0xFFFFFFFFu;
        for (uint o = 16; o > 0; o >>= 1) {
            const float v2 = simd_shuffle_down(v, o);
            const uint i2 = simd_shuffle_down(id, o);
            if (v2 > v || (v2 == v && i2 < id)) {
                v = v2;
                id = i2;
            }
        }
        if (tid % 32 == 0) {
            bv[tid / 32] = v;
            bi[tid / 32] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float best = bv[0];
            uint at = bi[0];
            for (uint g = 1; g < (nt + 31) / 32; ++g) {
                if (bv[g] > best || (bv[g] == best && bi[g] < at)) {
                    best = bv[g];
                    at = bi[g];
                }
            }
            ids[j] = at;
            sel[at] = -INFINITY;  // taken
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        for (uint j = 0; j < p.k; ++j) {
            wsum += prob[ids[j]];
        }
        const float div = p.norm != 0 ? wsum : 1.0f;
        for (uint j = 0; j < p.k; ++j) {
            wts[j] = as_type<uint>(prob[ids[j]] / div * p.scale);
        }
        if (p.shared_gate != 0) {
            const float g = logits[p.n_expert];
            route_all[2 * p.n_tok * p.k + tok] =
                as_type<uint>(1.0f / (1.0f + exp(-g)));
        }
    }
}

struct HeadNormParams {
    ulong off;     // token 0's first float
    uint n_tok;
    uint n_heads;
    uint head_dim;
    uint stride;   // floats between token rows
    float eps;
};

// Per-head RMS norm in place (qwen3's q / k norm): each head's
// head_dim values times 1 / rms and the head_dim-wide weight w. A
// simdgroup a (token, head).
kernel void head_rmsnorm(device float* v [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         constant HeadNormParams& p [[buffer(2)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (g >= p.n_tok * p.n_heads) {
        return;
    }
    const uint t = g / p.n_heads, h = g % p.n_heads;
    device float* x =
        v + p.off + ulong(t) * p.stride + ulong(h) * p.head_dim;
    float s = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32) {
        s += x[i] * x[i];
    }
    s = simd_sum(s);
    const float inv = 1.0f / sqrt(s / float(p.head_dim) + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32) {
        x[i] = x[i] * inv * w[i];
    }
}

// head_rmsnorm then rope_norm on one token's heads in one dispatch
// (i#1064: qwen3's q / k): the normalized values stay in registers, with
// the same arithmetic as the two kernels, so the same bits. A simdgroup
// a head; NEOX pairs (i, i + head_dim / 2), else (2 i, 2 i + 1).
struct HeadNormRopeParams {
    HeadNormParams n;  // n_tok 1
    uint neox;
};

kernel void head_norm_rope(device float* v [[buffer(0)]],
                           device const float* w [[buffer(1)]],
                           device const float* cs [[buffer(2)]],
                           constant HeadNormRopeParams& p [[buffer(3)]],
                           uint g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (g >= p.n.n_heads) {
        return;
    }
    const uint hd = p.n.head_dim, half_d = hd / 2;
    device float* x = v + p.n.off + ulong(g) * hd;
    float s = 0.0f;
    for (uint i = lane; i < hd; i += 32) {
        s += x[i] * x[i];
    }
    s = simd_sum(s);
    const float inv = 1.0f / sqrt(s / float(hd) + p.n.eps);
    // Every lane has read its x before any lane writes.
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = lane; i < half_d; i += 32) {
        const uint i0 = p.neox != 0 ? i : 2 * i;
        const uint i1 = p.neox != 0 ? i + half_d : 2 * i + 1;
        const float a = x[i0] * inv * w[i0], b = x[i1] * inv * w[i1];
        const float c = cs[2 * i], sn = cs[2 * i + 1];
        x[i0] = a * c - b * sn;
        x[i1] = a * sn + b * c;
    }
}

struct MoeSumParams {
    uint n;      // the residual's width
    uint k;      // experts a token
    uint n_tok;  // token t: outputs at eout[(t k + j) n ..], weights at
                 // route[n_tok k + t k + j], its residual row x[t n ..]
};

// x[i] += sum_j w_j * eout[j * n + i]: the k experts of a token into
// the residual in one dispatch, weights from moe_route.
kernel void moe_sum(device float* x [[buffer(0)]],
                    device const float* eout [[buffer(1)]],
                    device const uint* route [[buffer(2)]],
                    constant MoeSumParams& p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.n_tok) {
        return;
    }
    const uint t = i / p.n, c = i % p.n;
    float acc = 0.0f;
    for (uint j = 0; j < p.k; ++j) {
        const uint s = t * p.k + j;
        acc += as_type<float>(route[p.n_tok * p.k + s]) *
               eout[ulong(s) * p.n + c];
    }
    x[i] += acc;
}

struct SharedAddParams {
    uint n;       // the residual's width
    uint n_tok;
    uint gated;   // weight token t by route[gate_at + t], else 1
    uint gate_at;
};

// x[t] += g_t * y[t] for n_tok rows: the shared expert's output into
// the residual by each token's gate (qwen2moe) or 1.
kernel void shared_add(device float* x [[buffer(0)]],
                       device const float* y [[buffer(1)]],
                       device const uint* route [[buffer(2)]],
                       constant SharedAddParams& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.n_tok) {
        return;
    }
    const float g =
        p.gated != 0 ? as_type<float>(route[p.gate_at + i / p.n]) : 1.0f;
    x[i] += g * y[i];
}

// ---------------------------------------------------------------------
// conv2d (i#1050): the image VAEs' 2D convolution, groups 1, as an
// implicit GEMM on the simdgroup matrices: out[oc][p] = bias[oc] +
// sum_k W[oc][k] B[k][p], k = (ci, ky, kx) in the weight's order and B
// the input pixels under the kernel (zero outside the plane).

struct Conv2dParams {
    uint in_ch, in_h, in_w, out_ch, oh, ow, kh, kw, stride, pad;
    uint has_bias, K, P;  // K = in_ch kh kw, P = oh ow
};

constant constexpr uint kCvT = 64;  // a tile's out channels
constant constexpr uint kCvP = 32;  // a tile's pixels
constant constexpr uint kCvK = 16;  // the K step staged a time
// The staged tiles' row strides, padded off a multiple of 32 floats so
// a simdgroup_load's 8 rows fall in different banks.
constant constexpr uint kCvPA = kCvK + 4;
constant constexpr uint kCvPB = kCvP + 4;

// tab[k]: k's input offset (ci in_h + ky) in_w + kx, then ky << 16 | kx,
// so the staging divides nothing. Threadgroup g (128 threads) takes
// out channels 64 (g / tiles_p) .. +64 and pixels 32 (g % tiles_p) ..
// +32; simdgroup sg a 32 x 16 quarter as 4 x 2 blocks of 8 x 8 (more
// accumulators a simdgroup ran slower: 64 x 64 tiles took twice as
// long). Each K step stages W's 64 x 16 and B's 16 x 32 in threadgroup
// memory.
kernel void conv2d_gemm(device const float* in [[buffer(0)]],
                        device const float* wt [[buffer(1)]],
                        device const float* bias [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        device const uint2* tab [[buffer(4)]],
                        constant Conv2dParams& p [[buffer(5)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ta[kCvT * kCvPA];  // W: [oc][k]
    threadgroup float tb[kCvK * kCvPB];  // B: [k][pixel]
    threadgroup float dgall[4 * 64];
    threadgroup float* d = dgall + sg * 64;
    const uint tiles_p = (p.P + kCvP - 1) / kCvP;
    const uint p0 = (g % tiles_p) * kCvP, oc0 = (g / tiles_p) * kCvT;
    const uint sr = (sg & 1) * 32, sc = (sg >> 1) * 16;

    // The bias, broadcast along the pixels, starts the sums.
    simdgroup_float8x8 acc[4][2];
    for (uint i = 0; i < 4; ++i) {
        for (uint e = lane; e < 64; e += 32) {
            const uint oc = oc0 + sr + i * 8 + e / 8;
            d[e] = p.has_bias != 0 && oc < p.out_ch ? bias[oc] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 bm;
        simdgroup_load(bm, d, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = bm;
        }
    }

    // B: this thread's pixel (128 threads over 32 pixels) and its rows
    // bk, bk + 4, ...; W: column tid % 16 of rows tid / 16, + 8, ...
    // (16 lanes read a row's 16 floats together).
    const uint bp = tid % kCvP, bk = tid / kCvP;
    const uint pix = p0 + bp;
    const bool pin = pix < p.P;
    const uint oy = pin ? pix / p.ow : 0, ox = pin ? pix % p.ow : 0;
    const int iy0 = int(oy * p.stride) - int(p.pad);
    const int ix0 = int(ox * p.stride) - int(p.pad);
    const long base = long(iy0) * p.in_w + ix0;
    const uint ac = tid % kCvK, ar0 = tid / kCvK;
    for (uint k0 = 0; k0 < p.K; k0 += kCvK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ar = ar0; ar < kCvT; ar += 128 / kCvK) {
            const uint k = k0 + ac, oc = oc0 + ar;
            ta[ar * kCvPA + ac] =
                oc < p.out_ch && k < p.K ? wt[ulong(oc) * p.K + k] : 0.0f;
        }
        for (uint i = 0; i < kCvK / 4; ++i) {
            const uint kr = bk + 4 * i, k = k0 + kr;
            float v = 0.0f;
            if (pin && k < p.K) {
                const uint2 t = tab[k];
                const int iy = iy0 + int(t.y >> 16);
                const int ix = ix0 + int(t.y & 0xffffu);
                if (iy >= 0 && iy < int(p.in_h) && ix >= 0 &&
                    ix < int(p.in_w)) {
                    v = in[base + long(t.x)];
                }
            }
            tb[kr * kCvPB + bp] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < kCvK; kk += 8) {
            simdgroup_float8x8 a[4], b[2];
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(a[i], ta + (sr + i * 8) * kCvPA + kk, kCvPA);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b[j], tb + kk * kCvPB + sc + j * 8, kCvPB);
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j],
                                                  acc[i][j]);
                }
            }
        }
    }

    // Whole blocks straight out; a block over the channel or pixel tail
    // through d, its inside rows and columns only.
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            const uint r0 = oc0 + sr + i * 8, c0 = p0 + sc + j * 8;
            if (r0 >= p.out_ch || c0 >= p.P) {
                continue;
            }
            if (r0 + 8 <= p.out_ch && c0 + 8 <= p.P) {
                simdgroup_store(acc[i][j], out + ulong(r0) * p.P + c0, p.P);
                continue;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc[i][j], d, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                const uint r = r0 + e / 8, c = c0 + e % 8;
                if (r < p.out_ch && c < p.P) {
                    out[ulong(r) * p.P + c] = d[e];
                }
            }
        }
    }
}
