// The Metal matvec (i#866); see matvec.hpp.
#include "locus/backend/metal/matvec.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include "locus/backend/metal/context.hpp"
#include "locus/backend/registry.hpp"
#include "locus/sys/mmap_file.hpp"

#include <atomic>
#include <cstdlib>
#include <string_view>

namespace locus::backend::metal {

namespace {

using gguf::TensorType;

/** A matvec kernel, its weight block (elements and bytes) and its
 *  threadgroup (threads and the rows it takes). */
struct Kind {
    const char* kernel = nullptr;
    std::uint32_t block = 0;
    std::uint32_t bytes = 0;
    std::uint32_t group = 128;  // 4 simdgroups
    std::uint32_t rows = 8;
};

Kind kind_of(TensorType t) {
    switch (t) {
        case TensorType::kF32:
            return {"mv_f32", 4, 16};
        case TensorType::kF16:
            return {"mv_f16", 4, 8};
        case TensorType::kBF16:
            return {"mv_bf16", 4, 8};
        case TensorType::kQ8_0:
            return {"mv_q8_0", 32, 34};
        case TensorType::kQ4_0:
            return {"mv_q4_0", 32, 18};
        case TensorType::kQ5_0:
            return {"mv_q5_0", 32, 22};
        case TensorType::kQ5_K:
            return {"mv_q5_k", 256, 176};
        case TensorType::kQ4_K:
            return {"mv_q4_k", 256, 144, 64, 4};
        case TensorType::kQ6_K:
            return {"mv_q6_k", 256, 210};
        default:
            return {};
    }
}

/**
 * @returns The prefill matmul tile's weight rows for ctx's GPU (i#1074,
 * the per-family table of #1240): 128 below Apple family 9 (the M2,
 * family 8: Llama 1B's prefill matmuls about 5% faster than with 64;
 * family 7, the M1, takes it too, unmeasured), 64 on 9 and up (the M4,
 * where mm_tile was tuned). LOCUS_METAL_MM_TILE=64 or 128 picks one
 * (tests, benches).
 */
std::uint32_t mm_tile_rows(const Context& ctx) {
    if (const char* e = std::getenv("LOCUS_METAL_MM_TILE")) {
        const std::string_view v(e);
        if (v == "64") {
            return 64;
        }
        if (v == "128") {
            return 128;
        }
    }
    return ctx.apple_family() >= 9 ? 64 : 128;
}

/**
 * @returns The Q6_K matvec kernel for ctx's GPU (i#1058): ggml's
 * half-block layout below Apple family 9 (the M2, family 8, reads Q6_K
 * at about twice the bandwidth with it; family 7, the M1, takes it too,
 * unmeasured), the unit layout on 9 and up (a few percent faster on the
 * M4). LOCUS_METAL_Q6K=halves or units picks one (tests).
 */
const char* q6k_kernel(const Context& ctx) {
    if (const char* e = std::getenv("LOCUS_METAL_Q6K")) {
        const std::string_view v(e);
        if (v == "halves") {
            return "mv_q6_k_halves";
        }
        if (v == "units") {
            return "mv_q6_k";
        }
    }
    return ctx.apple_family() >= 9 ? "mv_q6_k" : "mv_q6_k_halves";
}

/** MvParams in kernels.metal. */
struct MvParams {
    std::uint64_t w_off, out_off, expert_bytes;
    std::uint32_t rows, cols, accumulate, x_off;
    float scale;
    std::uint32_t route_slot, n_slots, x_slot_stride, out_slot_stride;
    std::uint32_t slot_div;
    std::uint32_t rope_hd;  // Q4_K's RoPE epilogue (record_matvec_fused)
    float eps;  // the _pn kernels' RMSNorm (record_matvec_fused)
};

constexpr std::uint32_t kNoRoute = 0xFFFFFFFFu;  // kernels.metal's


/** A cached weight: its buffer and the matrix it was made from. */
struct Cached {
    Context::Buffer buf;
    gguf::TensorType type;
    std::uint32_t rows, cols;
    std::uint64_t print;  // fingerprint() of the bytes when cached
    std::uint64_t off = 0;  // the matrix's bytes from buf's start
    bool wrapped = false;   // buf wraps file pages, no copy
};

/**
 * FNV-1a over three 64-byte windows of a weight's bytes (its start,
 * middle and end): another matrix of the same type and shape that
 * turns up at a freed one's address (a model unloaded and another
 * mapped there, a temporary) almost surely differs in one of them, so
 * the cache uploads it afresh instead of serving the old bytes.
 */
std::uint64_t fingerprint(const std::byte* p, std::size_t n) {
    std::uint64_t h = 1469598103934665603ULL;
    const auto mix = [&](std::size_t at) {
        const std::size_t end = std::min(n, at + 64);
        for (std::size_t i = at; i < end; ++i) {
            h = (h ^ static_cast<std::uint8_t>(p[i])) * 1099511628211ULL;
        }
    };
    mix(0);
    mix(n / 2 > 32 ? n / 2 - 32 : 0);
    mix(n > 64 ? n - 64 : 0);
    return h;
}

/** Weights by host pointer, and the x / out scratch buffers. */
struct State {
    std::unordered_map<const std::byte*, Cached> weights;
    Context::Buffer x, out;
};

State& state() {
    static State s;
    return s;
}

/** Makes b hold at least n bytes (contents not kept). */
void grow(Context& ctx, Context::Buffer& b, std::size_t n) {
    if (b.handle == nullptr || b.bytes < n) {
        ctx.free(b);
        b = ctx.alloc(n);
    }
}

std::size_t weight_bytes(const Mat& w, const Kind& k) {
    // Whole blocks a row for the quantized types; the float types'
    // rows may end mid block (a LoRA B side of rank 2), so count
    // elements.
    const std::size_t el = std::size_t{w.rows} * w.cols;
    return (el * k.bytes + k.block - 1) / k.block;
}

WeightRef weight(Context& ctx, const Mat& w, const Kind& k) {
    auto& ws = state().weights;
    const std::size_t bytes = weight_bytes(w, k);
    const std::uint64_t print = fingerprint(w.data, bytes);
    const auto it = ws.find(w.data);
    if (it != ws.end()) {
        Cached& c = it->second;
        if (c.type == w.type && c.rows == w.rows && c.cols == w.cols &&
            c.print == print) {
            return {&c.buf, c.off};
        }
        // Another matrix at a freed one's address: upload it afresh.
        ctx.free(c.buf);
        ws.erase(it);
    }
    // A model file's unmap drops its copies (i#1029): set up with the
    // first upload, as nothing is cached before.
    static const bool hooked = [] {
        sys::add_unmap_hook(&release_weights);
        return true;
    }();
    (void)hooked;
    // A model file's pages are wrapped, not copied (i#868, as the text
    // forward does): an image DiT's weights stayed twice in memory, the
    // mapping and an anonymous copy the OS cannot drop (a 9.9 GB DiT
    // gave a 12.8 GB footprint). The unmap hook frees the wrap first.
    // GGUF data is 32-byte aligned, so the offset suits every kernel; a
    // heap matrix (a test, a LoRA merge) or an odd offset is copied.
    Cached c{{}, w.type, w.rows, w.cols, print};
    if (sys::in_file_mapping(w.data, bytes)) {
        try {
            const Context::Wrapped wr = ctx.wrap(w.data, bytes);
            if (wr.offset % 32 == 0) {
                c.buf = wr.buf;
                c.off = wr.offset;
                c.wrapped = true;
            } else {
                Context::Buffer b = wr.buf;
                ctx.free(b);
            }
        } catch (const std::runtime_error&) {
            // The device refused the range: copy it, as before.
        }
    }
    if (!c.wrapped) {
        c.buf = ctx.upload({w.data, bytes});
    }
    Cached& got = ws.emplace(w.data, c).first->second;
    return {&got.buf, got.off};
}

/** Checks the shape and stages x; @returns the kernel's kind. */
Kind prepare(Context& ctx, const Mat& w, std::span<const float> x,
             std::span<float> out) {
    if (x.size() != w.cols || out.size() != w.rows) {
        throw std::invalid_argument("metal matvec: span sizes");
    }
    const Kind k = kind_of(w.type);
    if (k.kernel == nullptr || w.cols % k.block != 0) {
        throw std::invalid_argument("metal matvec: no kernel");
    }
    State& s = state();
    grow(ctx, s.x, x.size_bytes());
    grow(ctx, s.out, out.size_bytes());
    std::memcpy(s.x.data, x.data(), x.size_bytes());
    return k;
}

void record(Context& ctx, const Mat& w, const Kind& k) {
    State& s = state();
    const WeightRef wr = weight(ctx, w, k);
    record_matvec(ctx, w.type, w.rows, w.cols, *wr.buf, wr.off, s.x, 0,
                  s.out, 0, false);
}

}  // namespace

WeightRef cached_weight(Context& ctx, const Mat& w) {
    const Kind k = kind_of(w.type);
    if (k.kernel == nullptr) {
        throw std::invalid_argument("metal cached_weight: no kernel");
    }
    return weight(ctx, w, k);
}

bool matvec_supported(gguf::TensorType t) {
    return kind_of(t).kernel != nullptr;
}

bool matvec_shape_ok(gguf::TensorType t, std::uint32_t cols) {
    const Kind k = kind_of(t);
    return k.kernel != nullptr && cols % k.block == 0;
}

namespace {

void record_mv(Context& ctx, gguf::TensorType t, std::uint32_t rows,
               std::uint32_t cols, const Context::Buffer& w,
               std::uint64_t w_off, std::uint64_t expert_bytes,
               const Context::Buffer* route, std::uint32_t slot,
               const Context::Buffer& x, std::uint32_t x_off,
               const Context::Buffer& out, std::uint64_t out_off,
               bool accumulate, std::uint32_t n_slots = 1,
               std::uint32_t x_slot_stride = 0,
               std::uint32_t out_slot_stride = 0,
               std::uint32_t slot_div = 1,
               const MvFuse& fuse = {}) {
    const Kind k = kind_of(t);
    if (k.kernel == nullptr || cols % k.block != 0 || x_off % 4 != 0) {
        throw std::invalid_argument("metal record_matvec: no kernel");
    }
    const MvParams p{w_off,
                     out_off,
                     expert_bytes,
                     rows,
                     cols,
                     accumulate ? 1u : 0u,
                     x_off,
                     1.0f,
                     route != nullptr ? slot : kNoRoute,
                     n_slots,
                     x_slot_stride,
                     out_slot_stride,
                     slot_div,
                     fuse.rope_hd,
                     fuse.eps};
    // The route buffer binds at 7 always (x when there is none; the
    // kernel reads it only for a routed call).
    const Context::Arg args[] = {
        {&w, 0},
        {&x, 0},
        {&out, 0},
        {route != nullptr ? route : &x, 0, 7},
        {fuse.rope_cs != nullptr ? fuse.rope_cs : &x, 0, 8},
        {fuse.norm_w != nullptr ? fuse.norm_w : &x, 0, 9}};
    const std::uint32_t groups = (rows + k.rows - 1) / k.rows;
    // The Q6_K layout by GPU family (i#1058). The prenorm form is its
    // own kernel, so the plain one keeps its code (Q6_K has none).
    // Only the prenorm form builds a string (i#1689).
    const char* base = t == TensorType::kQ6_K ? q6k_kernel(ctx) : k.kernel;
    const std::string pn =
        fuse.norm_w != nullptr ? std::string(base) + "_pn" : std::string();
    ctx.dispatch(pn.empty() ? std::string_view(base) : std::string_view(pn),
                 args, std::as_bytes(std::span(&p, 1)),
                 groups * n_slots * k.group, k.group);
}

}  // namespace

void record_matvec(Context& ctx, gguf::TensorType t, std::uint32_t rows,
                   std::uint32_t cols, const Context::Buffer& w,
                   std::uint64_t w_off, const Context::Buffer& x,
                   std::uint32_t x_off, const Context::Buffer& out,
                   std::uint64_t out_off, bool accumulate) {
    record_mv(ctx, t, rows, cols, w, w_off, 0, nullptr, 0, x, x_off, out,
              out_off, accumulate);
}

bool record_matvec_cols(Context& ctx, gguf::TensorType t,
                        std::uint32_t rows, std::uint32_t cols,
                        const Context::Buffer& w, std::uint64_t w_off,
                        const Context::Buffer& x, std::uint32_t x_off,
                        std::uint32_t x_stride, const Context::Buffer& out,
                        std::uint64_t out_off, std::uint32_t out_stride,
                        std::uint32_t n, bool accumulate,
                        const Context::Buffer* norm_w, float eps,
                        bool kquant) {
    // Q6_K from 4 columns: at 2 its kernel was slower than 2 matvecs,
    // and 3 runs the 4-column build (M4 Max, i#1184).
    const bool kq = kquant && t == TensorType::kQ6_K && n >= 4;
    if ((t != TensorType::kQ8_0 && !kq) || n == 0 || n > 8 ||
        cols % (kq ? 256 : 32) != 0 || x_off % 4 != 0 ||
        x_stride % 4 != 0 || (kq && norm_w != nullptr)) {
        return false;
    }
    // A K-quant kernel takes up to 8 columns in one dispatch.
    if (n > 4 && !kq) {
        // Two dispatches of up to 4 columns, overlapping (different
        // columns): mv_q8_0_cols8 holds 8 columns of sums a lane and
        // ran 8 sequences at 639 tok/s against 707 this way (Llama 1B
        // Q8_0, M4 Max; i#1184).
        record_matvec_cols(ctx, t, rows, cols, w, w_off, x, x_off,
                           x_stride, out, out_off, out_stride, 4,
                           accumulate, norm_w, eps);
        ctx.overlap_next();
        return record_matvec_cols(ctx, t, rows, cols, w, w_off, x,
                                  x_off + 4 * x_stride, x_stride, out,
                                  out_off + std::uint64_t{4} * out_stride,
                                  out_stride, n - 4, accumulate, norm_w,
                                  eps);
    }
    const MvParams p{w_off,  out_off,    0,          rows,
                     cols,   accumulate ? 1u : 0u,  x_off,
                     1.0f,   kNoRoute,   n,          x_stride,
                     out_stride, 1,      0,          eps};
    const Context::Arg args[] = {{&w, 0},
                                 {&x, 0},
                                 {&out, 0},
                                 {norm_w != nullptr ? norm_w : &x, 0, 9}};
    const std::string size =
        std::string(n <= 2 ? "2" : "4") + (norm_w != nullptr ? "_pn" : "");
    if (kq) {
        // 4 lanes a row (a lane a unit of each block), 8 simdgroups a
        // threadgroup sharing each block's x: 64 rows.
        const std::uint32_t groups = (rows + 63) / 64;
        const std::string name =
            std::string("mv_q6_k_cols") + (n <= 4 ? "4" : "8");
        ctx.dispatch(name.c_str(), args, std::as_bytes(std::span(&p, 1)),
                     groups * 256, 256);
        return true;
    }
    // 32 rows (8 groups of 16 lanes, 4 rows a lane) a threadgroup.
    const std::uint32_t groups = (rows + 31) / 32;
    ctx.dispatch((std::string("mv_q8_0_cols") + size).c_str(), args,
                 std::as_bytes(std::span(&p, 1)), groups * 128, 128);
    return true;
}

namespace {

// -1: unset (the environment or the default); 0 / 1: set.
std::atomic<int> g_batch_invariant{-1};

}  // namespace

void set_batch_invariant(bool on) { g_batch_invariant.store(on ? 1 : 0); }

void reset_batch_invariant() { g_batch_invariant.store(-1); }

int batch_invariant_setting() {
    const int v = g_batch_invariant.load();
    if (v >= 0) {
        return v;
    }
    const char* e = std::getenv("LOCUS_METAL_BATCH_INVARIANT");
    if (e == nullptr) {
        return -1;
    }
    return std::string_view(e) != "0" ? 1 : 0;
}

bool matvec_prenorm_ok(gguf::TensorType t) {
    // Where the fold wins (i#1064, M4 Max decode): F32 and Q8_0 read x as
    // whole float4 runs, so the norm weight's loads ride along. In
    // Q4_K's layout (ggml's) a lane reads x in 8-float pieces at four
    // places a block; with the weight's loads added that cost more than
    // the dispatch saved (Llama 1B Q4_K_M 290 -> 197 tok/s), and Q4_K_M
    // models put Q6_K beside it, so neither takes the fold.
    return t == TensorType::kF32 || t == TensorType::kQ8_0;
}

bool record_matvec_fused(Context& ctx, gguf::TensorType t,
                         std::uint32_t rows, std::uint32_t cols,
                         const Context::Buffer& w, std::uint64_t w_off,
                         const Context::Buffer& x, std::uint32_t x_off,
                         const Context::Buffer& out, std::uint64_t out_off,
                         const MvFuse& fuse) {
    if (fuse.rope_cs != nullptr &&
        (t != TensorType::kQ4_K || fuse.rope_hd == 0 ||
         fuse.rope_hd % 2 != 0 || rows % fuse.rope_hd != 0)) {
        return false;
    }
    if (fuse.norm_w != nullptr && (!matvec_prenorm_ok(t) || x_off != 0)) {
        return false;
    }
    record_mv(ctx, t, rows, cols, w, w_off, 0, nullptr, 0, x, x_off, out,
              out_off, false, 1, 0, 0, 1, fuse);
    return true;
}

void record_matvec_slots(Context& ctx, gguf::TensorType t,
                         std::uint32_t rows, std::uint32_t cols,
                         const Context::Buffer& w, std::uint64_t w_off,
                         std::uint64_t expert_bytes,
                         const Context::Buffer& route,
                         std::uint32_t route_slot, std::uint32_t n_slots,
                         const Context::Buffer& x, std::uint32_t x_off,
                         std::uint32_t x_slot_stride,
                         const Context::Buffer& out, std::uint64_t out_off,
                         std::uint32_t out_slot_stride,
                         std::uint32_t slot_div) {
    if (x_slot_stride % 4 != 0 || slot_div == 0) {
        throw std::invalid_argument("metal record_matvec_slots: x stride");
    }
    record_mv(ctx, t, rows, cols, w, w_off, expert_bytes, &route,
              route_slot, x, x_off, out, out_off, false, n_slots,
              x_slot_stride, out_slot_stride, slot_div);
}

void record_matvec_routed(Context& ctx, gguf::TensorType t,
                          std::uint32_t rows, std::uint32_t cols,
                          const Context::Buffer& w, std::uint64_t w_off,
                          std::uint64_t expert_bytes,
                          const Context::Buffer& route, std::uint32_t slot,
                          const Context::Buffer& x, std::uint32_t x_off,
                          const Context::Buffer& out, std::uint64_t out_off,
                          bool accumulate) {
    record_mv(ctx, t, rows, cols, w, w_off, expert_bytes, &route, slot, x,
              x_off, out, out_off, accumulate);
}

namespace {

/** MmParams in kernels.metal. */
struct MmParams {
    std::uint64_t w_off, x_off, out_off;
    std::uint32_t rows, cols, n_tok, x_stride, out_stride, accumulate;
    float scale;
    std::uint32_t row_tiles, slot_div;
    std::uint64_t expert_bytes;
};

/** The matmul kernel for a type ("" for none) and its k-stage block. */
std::pair<std::string, std::uint32_t> mm_kernel(gguf::TensorType t) {
    using TT = gguf::TensorType;
    const char* k = t == TT::kQ4_K   ? "mm_q4_k"
                    : t == TT::kQ6_K ? "mm_q6_k"
                    : t == TT::kQ8_0 ? "mm_q8_0"
                    : t == TT::kQ4_0 ? "mm_q4_0"
                    : t == TT::kQ5_0 ? "mm_q5_0"
                    : t == TT::kF32  ? "mm_f32"
                    : t == TT::kF16  ? "mm_f16"
                    : t == TT::kBF16 ? "mm_bf16"
                                     : "";
    // A k stage is 32 columns: the K-quants need whole 256-blocks.
    return {k, t == TT::kQ4_K || t == TT::kQ6_K ? 256u : 32u};
}

}  // namespace

bool record_matmul(Context& ctx, gguf::TensorType t, std::uint32_t rows,
                   std::uint32_t cols, std::uint32_t n_tok,
                   const Context::Buffer& w, std::uint64_t w_off,
                   const Context::Buffer& x, std::uint64_t x_off,
                   std::uint32_t x_stride, const Context::Buffer& out,
                   std::uint64_t out_off, std::uint32_t out_stride,
                   bool accumulate, float scale) {
    const auto [kernel, block] = mm_kernel(t);
    if (kernel.empty() || cols % block != 0 || n_tok == 0) {
        return false;
    }
    // The tile by GPU family (i#1074): 128 rows on 256 threads, or 64 on
    // 128.
    const std::uint32_t tm = mm_tile_rows(ctx);
    const std::uint32_t row_tiles = (rows + tm - 1) / tm;
    const std::uint32_t tok_tiles = (n_tok + 31) / 32;
    const MmParams p{w_off,    x_off,      out_off,
                     rows,     cols,       n_tok,
                     x_stride, out_stride, accumulate ? 1u : 0u,
                     scale,    row_tiles,  1,
                     0};
    const Context::Arg args[] = {{&w, 0}, {&x, 0}, {&out, 0}};
    // Q8_0 on both families (i#1379): llama.cpp's structure staged in
    // half, 8 KB of runtime-sized threadgroup memory (M2 Pro, Llama 1B
    // Q8_0 prefill 10.2% faster than the float tile). LOCUS_METAL_MM_TILE
    // keeps the float tile (tests, benches; read each call, so a test
    // can switch). It does not scale.
    const bool tile_set = std::getenv("LOCUS_METAL_MM_TILE") != nullptr;
    // Q4_K, Q6_K, Q4_0 and Q5_0 too, through their mm_tile loaders
    // (i#1379). LOCUS_METAL_MM_HALF_K=0 keeps their float tile.
    static const bool half_k = [] {
        const char* e = std::getenv("LOCUS_METAL_MM_HALF_K");
        return e == nullptr || e[0] != '0';
    }();
    using TT = gguf::TensorType;
    const char* half = t == TT::kQ8_0 ? "mm_q8_0_half"
                       : !half_k      ? nullptr
                       : t == TT::kQ4_K ? "mm_q4_k_half"
                       : t == TT::kQ6_K ? "mm_q6_k_half"
                       : t == TT::kQ4_0 ? "mm_q4_0_half"
                       : t == TT::kQ5_0 ? "mm_q5_0_half"
                                        : nullptr;
    if (!tile_set && half != nullptr && scale == 1.0f) {
        // A matmul that stores takes the _st kernel, built without the
        // accumulate path (i#1385: 896 threads against 832 on the M2).
        const std::string name =
            accumulate ? std::string(half) : std::string(half) + "_st";
        ctx.dispatch(name, args, std::as_bytes(std::span(&p, 1)),
                     ((rows + 63) / 64) * tok_tiles * 128, 128, 8192);
        return true;
    }
    const std::uint32_t group = tm == 128 ? 256 : 128;
    const std::string name = tm == 128 ? kernel + "_r128" : kernel;
    ctx.dispatch(name.c_str(), args, std::as_bytes(std::span(&p, 1)),
                 row_tiles * tok_tiles * group, group);
    return true;
}

bool record_matmul8(Context& ctx, gguf::TensorType t, std::uint32_t rows,
                    std::uint32_t cols, std::uint32_t n_tok,
                    const Context::Buffer& w, std::uint64_t w_off,
                    const Context::Buffer& x, std::uint64_t x_off,
                    std::uint32_t x_stride, const Context::Buffer& out,
                    std::uint64_t out_off, std::uint32_t out_stride,
                    bool accumulate) {
    using gguf::TensorType;
    const char* k = t == TensorType::kQ4_K   ? "mm8_q4_k"
                    : t == TensorType::kQ6_K ? "mm8_q6_k"
                    : t == TensorType::kQ8_0 ? "mm8_q8_0"
                                             : nullptr;
    const std::uint32_t block = t == TensorType::kQ8_0 ? 32u : 256u;
    if (k == nullptr || cols % block != 0 || n_tok == 0) {
        return false;
    }
    const std::uint32_t row_tiles = (rows + 63) / 64;
    const std::uint32_t tok_tiles = (n_tok + 7) / 8;
    const MmParams p{w_off,    x_off,      out_off,
                     rows,     cols,       n_tok,
                     x_stride, out_stride, accumulate ? 1u : 0u,
                     1.0f,     row_tiles,  1,
                     0};
    const Context::Arg args[] = {{&w, 0}, {&x, 0}, {&out, 0}};
    ctx.dispatch(k, args, std::as_bytes(std::span(&p, 1)),
                 row_tiles * tok_tiles * 128, 128);
    return true;
}

std::uint32_t moe_max_tiles(std::uint32_t n_slots, std::uint32_t n_expert) {
    return n_slots / 32 + n_expert;
}

void record_moe_tiles(Context& ctx, const Context::Buffer& route,
                      std::uint32_t n_slots, std::uint32_t n_expert,
                      const Context::Buffer& idx) {
    const std::uint32_t p[] = {n_slots, n_expert,
                               moe_max_tiles(n_slots, n_expert)};
    const Context::Arg args[] = {{&route, 0}, {&idx, 0}};
    ctx.dispatch("moe_tiles", args, std::as_bytes(std::span(p)), 1024, 1024);
}

bool record_matmul_id(Context& ctx, gguf::TensorType t, std::uint32_t rows,
                      std::uint32_t cols, std::uint32_t n_slots,
                      std::uint32_t n_expert, const Context::Buffer& w,
                      std::uint64_t w_off, std::uint64_t expert_bytes,
                      const Context::Buffer& x, std::uint32_t x_stride,
                      std::uint32_t slot_div, const Context::Buffer& out,
                      std::uint32_t out_stride, const Context::Buffer& idx) {
    const auto [kernel, block] = mm_kernel(t);
    if (kernel.empty() || cols % block != 0 || n_slots == 0 ||
        slot_div == 0) {
        return false;
    }
    const std::uint32_t row_tiles = (rows + 63) / 64;
    const MmParams p{w_off,    0,          0,
                     rows,     cols,       n_slots,
                     x_stride, out_stride, 0,
                     1.0f,     row_tiles,  slot_div,
                     expert_bytes};
    const Context::Arg args[] = {{&w, 0}, {&x, 0}, {&out, 0}, {&idx, 0, 4}};
    ctx.dispatch((kernel + "_id").c_str(), args,
                 std::as_bytes(std::span(&p, 1)),
                 row_tiles * moe_max_tiles(n_slots, n_expert) * 128, 128);
    return true;
}

std::size_t matvec_weight_bytes(gguf::TensorType t, std::uint32_t rows,
                                std::uint32_t cols) {
    const Kind k = kind_of(t);
    return k.kernel == nullptr
               ? 0
               : std::size_t{rows} * (cols / k.block) * k.bytes;
}

void matvec(const Mat& w, std::span<const float> x, std::span<float> out) {
    const Kind kd = kind_of(w.type);
    if (kd.kernel == nullptr || w.cols % kd.block != 0) {
        backend::matvec(w, x, out);  // no kernel for this type
        return;
    }
    std::lock_guard lk(device_mutex());
    Context& ctx = Context::get();
    const Kind k = prepare(ctx, w, x, out);
    record(ctx, w, k);
    std::memcpy(out.data(), state().out.data, out.size_bytes());
}

double matvec_repeat(const Mat& w, std::span<const float> x,
                     std::span<float> out, std::uint32_t reps) {
    if (reps == 0) {
        throw std::invalid_argument("metal matvec_repeat: reps 0");
    }
    std::lock_guard lk(device_mutex());
    Context& ctx = Context::get();
    const Kind k = prepare(ctx, w, x, out);
    weight(ctx, w, k);  // uploaded before the clock starts
    ctx.begin_batch();
    try {
        for (std::uint32_t i = 0; i < reps; ++i) {
            record(ctx, w, k);
        }
    } catch (...) {
        ctx.end_batch();
        throw;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ctx.end_batch();
    const auto t1 = std::chrono::steady_clock::now();
    std::memcpy(out.data(), state().out.data, out.size_bytes());
    return std::chrono::duration<double, std::milli>(t1 - t0).count() /
           reps;
}

void matvec_batch(const Mat& w, std::span<const float> x,
                  std::span<float> out, std::uint32_t n) {
    if (n == 0) {
        return;
    }
    if (x.size() < std::size_t{n} * w.cols ||
        out.size() < std::size_t{n} * w.rows) {
        throw std::invalid_argument("metal matvec_batch: span sizes");
    }
    const Kind k = kind_of(w.type);
    if (k.kernel == nullptr || w.cols % k.block != 0 || w.cols % 4 != 0) {
        matvec_batch_scalar(w, x, out, n);  // no kernel for this type
        return;
    }
    std::lock_guard lk(device_mutex());
    Context& ctx = Context::get();
    State& s = state();
    grow(ctx, s.x, std::size_t{n} * w.cols * 4);
    grow(ctx, s.out, std::size_t{n} * w.rows * 4);
    std::memcpy(s.x.data, x.data(), std::size_t{n} * w.cols * 4);
    const WeightRef wr = weight(ctx, w, k);
    const Context::Buffer& wb = *wr.buf;
    ctx.begin_batch();
    try {
        // The matmul where the type has one, else a matvec a token.
        if (!record_matmul(ctx, w.type, w.rows, w.cols, n, wb, wr.off, s.x,
                           0, w.cols, s.out, 0, w.rows, false)) {
            for (std::uint32_t t = 0; t < n; ++t) {
                if (t > 0) {
                    ctx.overlap_next();
                }
                record_matvec(ctx, w.type, w.rows, w.cols, wb, wr.off, s.x,
                              t * w.cols, s.out, std::uint64_t{t} * w.rows,
                              false);
            }
        }
    } catch (...) {
        ctx.end_batch();
        throw;
    }
    ctx.end_batch();
    // Token-major on the GPU; the Ops contract is row-major.
    const auto* tok = static_cast<const float*>(s.out.data);
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t r = 0; r < w.rows; ++r) {
            out[std::size_t{r} * n + t] = tok[std::size_t{t} * w.rows + r];
        }
    }
}

const Ops& image_ops() {
    static const Ops ops{.matvec = &matvec,
                         .dequant_row = &dequant_row,
                         .matvec_batch = &matvec_batch,
                         .self_parallel = true,
                         .alloc_kv = nullptr,
                         .free_kv = nullptr,
                         .prefetch = nullptr,
                         .evict = nullptr,
                         .pool_budget = nullptr,
                         .pool_expect = nullptr,
                         .mt_safe = false,
                         .seq = SeqKind::kMetal};
    return ops;
}

void release_weights(const void* p, std::size_t n) {
    // No context, no cached weights: return without making one.
    if (!Context::made() || n == 0) {
        return;
    }
    const auto* lo = static_cast<const std::byte*>(p);
    const auto* hi = lo + n;
    std::lock_guard lk(device_mutex());
    Context& ctx = Context::get();
    auto& ws = state().weights;
    for (auto it = ws.begin(); it != ws.end();) {
        if (it->first >= lo && it->first < hi) {
            ctx.free(it->second.buf);
            it = ws.erase(it);
        } else {
            ++it;
        }
    }
}

std::size_t cached_weight_bytes() {
    if (!Context::made()) {
        return 0;
    }
    std::lock_guard lk(device_mutex());
    std::size_t b = 0;
    for (const auto& [ptr, c] : state().weights) {
        b += c.wrapped ? 0 : c.buf.bytes;
    }
    return b;
}

std::size_t wrapped_weight_count() {
    if (!Context::made()) {
        return 0;
    }
    std::lock_guard lk(device_mutex());
    std::size_t n = 0;
    for (const auto& [ptr, c] : state().weights) {
        n += c.wrapped ? 1 : 0;
    }
    return n;
}

namespace {

/** Frees the scratch over keep bytes; @returns the bytes still held.
 *  The caller holds device_mutex(). */
std::size_t trim_locked(Context& ctx, std::size_t keep) {
    State& s = state();
    std::size_t held = 0;
    for (Context::Buffer* b : {&s.x, &s.out}) {
        if (b->handle != nullptr && b->bytes > keep) ctx.free(*b);
        held += b->handle != nullptr ? b->bytes : 0;
    }
    return held + trim_conv_scratch(ctx, keep) +
           trim_attention_scratch(ctx, keep);
}

}  // namespace

void trim_scratch(std::size_t keep) {
    if (!Context::made()) {
        return;
    }
    std::lock_guard lk(device_mutex());
    trim_locked(Context::get(), keep);
}

std::size_t scratch_bytes() {
    if (!Context::made()) {
        return 0;
    }
    std::lock_guard lk(device_mutex());
    return trim_locked(Context::get(), SIZE_MAX);
}

void drop_weights() {
    if (!Context::usable()) {
        return;
    }
    std::lock_guard lk(device_mutex());
    Context& ctx = Context::get();
    for (auto& [ptr, c] : state().weights) {
        ctx.free(c.buf);
    }
    state().weights.clear();
}

}  // namespace locus::backend::metal
