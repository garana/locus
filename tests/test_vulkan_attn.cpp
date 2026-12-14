#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/backend/vulkan_seq.hpp"

using locus::backend::vk::Kernel;
using locus::backend::vk::VulkanContext;

namespace {

std::uint32_t fbits(float v) { return std::bit_cast<std::uint32_t>(v); }

/** Uploads host data into a fresh buffer (at least 4 bytes). */
template <typename T>
VulkanContext::Buffer upload(VulkanContext& ctx, const std::vector<T>& v) {
    auto b = ctx.create_buffer(std::max<std::size_t>(v.size() * sizeof(T),
                                                     4));
    ctx.write_buffer(b, std::as_bytes(std::span<const T>(v)));
    return b;
}

std::vector<float> download(VulkanContext& ctx, VulkanContext::Buffer b,
                            std::size_t n) {
    std::vector<float> out(n);
    ctx.read_buffer(b, std::as_writable_bytes(std::span<float>(out)));
    return out;
}

std::vector<float> random_floats(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& f : v) {
        f = dist(rng);
    }
    return v;
}

/** A shuffled block table covering n_blocks pool blocks. */
std::vector<std::uint32_t> shuffled_table(std::uint32_t n_blocks,
                                          std::mt19937& rng) {
    std::vector<std::uint32_t> t(n_blocks);
    std::iota(t.begin(), t.end(), 0u);
    std::shuffle(t.begin(), t.end(), rng);
    return t;
}

/** Softmax-weighted sum reference: scores in, weights out. */
void softmax(std::vector<double>& s) {
    const double mx = *std::max_element(s.begin(), s.end());
    double sum = 0.0;
    for (auto& v : s) {
        v = std::exp(v - mx);
        sum += v;
    }
    for (auto& v : s) {
        v /= sum;
    }
}

}  // namespace

namespace {

/** Paged-pool geometry shared by the attention cases. */
struct Paged {
    VulkanContext::Buffer pool, table;
    std::uint32_t bt, block_stride, row_w;
};

/** Split-K for a paged matmul: partial planes, then sum_splits. */
struct Splits {
    std::uint32_t n = 1;      // K splits
    std::uint32_t plane = 0;  // output floats per partial plane
    VulkanContext::Buffer scratch{};
};

/**
 * Records one paged matmul (matmul.comp PAGED / PAGED_T) the way
 * the forward does: W rows (or columns) are cache positions.
 */
void paged_matmul(VulkanContext& ctx, Kernel k, const Paged& pg,
                  std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t n_tok, bool acc, std::uint32_t w_off,
                  VulkanContext::Buffer x, std::uint32_t x_off,
                  std::uint32_t x_stride, VulkanContext::Buffer out,
                  std::uint32_t out_stride, std::uint32_t n_batch = 1,
                  std::uint32_t w_bstride = 0, std::uint32_t x_bstride = 0,
                  std::uint32_t out_bstride = 0, std::uint32_t w_bdiv = 1,
                  std::uint32_t div = 1, std::uint32_t x_inner = 0,
                  std::uint32_t out_inner = 0, const Splits& sp = {}) {
    const std::uint32_t tiles = (n_tok + 63) / 64;
    const VulkanContext::Buffer dst = sp.n > 1 ? sp.scratch : out;
    const VulkanContext::Buffer bufs[] = {pg.pool, x, dst, pg.table};
    const std::uint32_t push[] = {
        rows,      cols,      n_tok,       acc ? 1u : 0u, w_off,
        x_off,     x_stride,  0,           out_stride,    fbits(1.0f),
        w_bstride, x_bstride, out_bstride, tiles,         div,
        0,         w_bdiv,    pg.bt,       pg.block_stride, pg.row_w,
        sp.n,      sp.plane,  x_inner,     out_inner};
    ctx.dispatch(k, bufs, push, (rows + 63) / 64, tiles * n_batch * sp.n);
    if (sp.n > 1) {
        const VulkanContext::Buffer sbufs[] = {sp.scratch, out};
        const std::uint32_t spush[] = {sp.plane, sp.n, 0, acc ? 1u : 0u};
        ctx.dispatch(Kernel::kSumSplits, sbufs, spush,
                     (sp.plane + 255) / 256);
    }
}

void causal_softmax(VulkanContext& ctx, VulkanContext::Buffer s,
                    std::uint32_t rows, std::uint32_t n_pos,
                    std::uint32_t heads, std::uint32_t base, float scale,
                    std::uint32_t window = 0) {
    const VulkanContext::Buffer bufs[] = {s};
    const std::uint32_t push[] = {n_pos, heads, base, fbits(scale), rows,
                                  window};
    ctx.dispatch(Kernel::kAttnSoftmax, bufs, push, rows);
}

}  // namespace

// Attention as matmuls over the paged pool (S = K Q^T, causal
// softmax, O = V^T P), for n_q query tokens at the END of an n_pos
// context: token t sits at position n_pos - n_q + t and attends to
// positions 0 .. its own, or with a sliding window W (i#730) to the
// last W of them (q - p < W). n_q 1 is decode, n_q > 1 a prefill
// chunk.
TEST_CASE("vulkan paged attention matches the CPU reference",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(11);

    // head_dim 160 is not a 64-row tile multiple; n_pos 37 leaves a
    // ragged K step in O = V^T P; 300 spans several position tiles.
    const std::uint32_t head_dims[] = {64, 160};
    const std::uint32_t n_poss[] = {1, 37, 300};
    const std::uint32_t n_qs[] = {1, 3};
    for (std::uint32_t head_dim : head_dims) {
        for (std::uint32_t n_pos : n_poss) {
            for (std::uint32_t n_q : n_qs) {
              for (const std::uint32_t window : {0u, 20u}) {
                if (n_q > n_pos) {
                    continue;
                }
                DYNAMIC_SECTION("head_dim " << head_dim << " n_pos "
                                            << n_pos << " n_q " << n_q
                                            << " window " << window) {
                    const std::uint32_t n_heads = 4, n_kv = 2;
                    const std::uint32_t group = n_heads / n_kv;
                    const std::uint32_t kv_dim = n_kv * head_dim;
                    const std::uint32_t q_dim = n_heads * head_dim;
                    const std::uint32_t bt = 16, n_layers = 2, layer = 1;
                    const std::uint32_t layer_stride = bt * kv_dim * 2;
                    const std::uint32_t block_stride =
                        n_layers * layer_stride;
                    const std::uint32_t n_blocks = (n_pos + bt - 1) / bt;
                    const std::uint32_t base = n_pos - n_q;

                    auto q = random_floats(std::size_t{n_q} * q_dim, rng);
                    auto pool = random_floats(
                        static_cast<std::size_t>(n_blocks) * block_stride,
                        rng);
                    auto table = shuffled_table(n_blocks, rng);

                    auto kv_at = [&](std::uint32_t t, bool v,
                                     std::uint32_t i) {
                        return pool[table[t / bt] * block_stride +
                                    layer * layer_stride +
                                    (v ? layer_stride / 2 : 0) +
                                    (t % bt) * kv_dim + i];
                    };
                    std::vector<float> want(std::size_t{n_q} * q_dim);
                    for (std::uint32_t tq = 0; tq < n_q; ++tq) {
                        const std::uint32_t span = base + tq + 1;
                        const std::uint32_t lo =
                            window > 0 && span > window ? span - window : 0;
                        for (std::uint32_t h = 0; h < n_heads; ++h) {
                            const std::uint32_t kvh = (h / group) * head_dim;
                            const float* qh =
                                q.data() + tq * q_dim + h * head_dim;
                            std::vector<double> s(span - lo);
                            for (std::uint32_t t = lo; t < span; ++t) {
                                double d = 0.0;
                                for (std::uint32_t i = 0; i < head_dim; ++i) {
                                    d += qh[i] * kv_at(t, false, kvh + i);
                                }
                                s[t - lo] = d / std::sqrt(double(head_dim));
                            }
                            softmax(s);
                            for (std::uint32_t i = 0; i < head_dim; ++i) {
                                double acc = 0.0;
                                for (std::uint32_t t = lo; t < span; ++t) {
                                    acc += s[t - lo] *
                                           kv_at(t, true, kvh + i);
                                }
                                want[tq * q_dim + h * head_dim + i] =
                                    static_cast<float>(acc);
                            }
                        }
                    }

                    auto qb = upload(ctx, q);
                    auto pb = upload(ctx, pool);
                    auto tb = upload(ctx, table);
                    auto sb = ctx.create_buffer(n_q * n_heads * n_pos * 4);
                    auto ob = ctx.create_buffer(want.size() * 4);
                    const Paged pg{pb, tb, bt, block_stride, kv_dim};
                    // Decode splits O's K (positions) three ways.
                    Splits sp;
                    if (n_q == 1) {
                        sp = {3, q_dim, ctx.create_buffer(3 * q_dim * 4)};
                    }
                    ctx.begin_batch();
                    // One batch per K/V head; its query heads are
                    // token rows t * group + i, as the forward does.
                    paged_matmul(ctx, Kernel::kMatmulPagedF32, pg, n_pos,
                                 head_dim, n_q * group, false,
                                 layer * layer_stride, qb, 0, q_dim, sb,
                                 n_heads * n_pos, n_kv, head_dim,
                                 group * head_dim, group * n_pos, 1, group,
                                 head_dim, n_pos);
                    causal_softmax(ctx, sb, n_q * n_heads, n_pos, n_heads,
                                   base,
                                   1.0f / std::sqrt(float(head_dim)),
                                   window);
                    paged_matmul(ctx, Kernel::kMatmulPagedTF32, pg, head_dim,
                                 n_pos, n_q * group, false,
                                 layer * layer_stride + layer_stride / 2, sb,
                                 0, n_heads * n_pos, ob, q_dim, n_kv,
                                 head_dim, group * n_pos, group * head_dim, 1,
                                 group, n_pos, head_dim, sp);
                    ctx.end_batch();
                    if (sp.n > 1) {
                        ctx.destroy_buffer(sp.scratch);
                    }
                    auto got = download(ctx, ob, want.size());
                    for (std::size_t i = 0; i < want.size(); ++i) {
                        REQUIRE(got[i] == Catch::Approx(want[i])
                                              .margin(1e-5)
                                              .epsilon(1e-4));
                    }
                    for (auto b : {qb, pb, tb, sb, ob}) {
                        ctx.destroy_buffer(b);
                    }
                }
              }
            }
        }
    }
}

TEST_CASE("vulkan MLA attention matches the CPU reference",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(13);

    // DeepSeek-V2-Lite geometry (rank 512, rope 64); the (token,
    // head) pairs are the query rows of one matmul.
    const std::uint32_t n_poss[] = {5, 200};
    const std::uint32_t n_qs[] = {1, 4};
    for (std::uint32_t n_pos : n_poss) {
        for (std::uint32_t n_q : n_qs) {
            DYNAMIC_SECTION("n_pos " << n_pos << " n_q " << n_q) {
                const std::uint32_t n_heads = 3, rank = 512, nope = 128,
                                    rope = 64, qk = nope + rope;
                const std::uint32_t row = rank + rope;
                const std::uint32_t bt = 16, n_layers = 2, layer = 1;
                const std::uint32_t layer_stride = bt * row;
                const std::uint32_t block_stride = n_layers * layer_stride;
                const std::uint32_t n_blocks = (n_pos + bt - 1) / bt;
                const std::uint32_t base = n_pos - n_q;
                const std::uint32_t rows = n_q * n_heads;
                const float kq_scale = 0.07f;

                auto q = random_floats(std::size_t{rows} * qk, rng);
                auto qa = random_floats(std::size_t{rows} * rank, rng);
                auto pool = random_floats(
                    static_cast<std::size_t>(n_blocks) * block_stride, rng);
                auto table = shuffled_table(n_blocks, rng);

                auto lat_at = [&](std::uint32_t t, std::uint32_t i) {
                    return pool[table[t / bt] * block_stride +
                                layer * layer_stride + (t % bt) * row + i];
                };
                std::vector<float> want(std::size_t{rows} * rank);
                for (std::uint32_t j = 0; j < rows; ++j) {
                    const std::uint32_t span = base + j / n_heads + 1;
                    std::vector<double> s(span);
                    for (std::uint32_t t = 0; t < span; ++t) {
                        double d = 0.0;
                        for (std::uint32_t i = 0; i < rank; ++i) {
                            d += qa[j * rank + i] * lat_at(t, i);
                        }
                        for (std::uint32_t i = 0; i < rope; ++i) {
                            d += q[j * qk + nope + i] * lat_at(t, rank + i);
                        }
                        s[t] = d * kq_scale;
                    }
                    softmax(s);
                    for (std::uint32_t i = 0; i < rank; ++i) {
                        double acc = 0.0;
                        for (std::uint32_t t = 0; t < span; ++t) {
                            acc += s[t] * lat_at(t, i);
                        }
                        want[j * rank + i] = static_cast<float>(acc);
                    }
                }

                auto qb = upload(ctx, q);
                auto qab = upload(ctx, qa);
                auto pb = upload(ctx, pool);
                auto tb = upload(ctx, table);
                auto sb = ctx.create_buffer(rows * n_pos * 4);
                auto lb = ctx.create_buffer(want.size() * 4);
                const Paged pg{pb, tb, bt, block_stride, row};
                const std::uint32_t lo = layer * layer_stride;
                Splits sp;
                if (n_q == 1) {
                    const std::uint32_t plane = rows * rank;
                    sp = {3, plane, ctx.create_buffer(3 * plane * 4)};
                }
                ctx.begin_batch();
                paged_matmul(ctx, Kernel::kMatmulPagedF32, pg, n_pos, rank,
                             rows, false, lo, qab, 0, rank, sb, n_pos);
                paged_matmul(ctx, Kernel::kMatmulPagedF32, pg, n_pos, rope,
                             rows, true, lo + rank, qb, nope, qk, sb, n_pos);
                causal_softmax(ctx, sb, rows, n_pos, n_heads, base, kq_scale);
                paged_matmul(ctx, Kernel::kMatmulPagedTF32, pg, rank, n_pos,
                             rows, false, lo, sb, 0, n_pos, lb, rank, 1, 0,
                             0, 0, 1, 1, 0, 0, sp);
                ctx.end_batch();
                if (sp.n > 1) {
                    ctx.destroy_buffer(sp.scratch);
                }
                auto got = download(ctx, lb, want.size());
                for (std::size_t i = 0; i < want.size(); ++i) {
                    REQUIRE(got[i] ==
                            Catch::Approx(want[i]).margin(1e-5).epsilon(1e-4));
                }
                for (auto b : {qb, qab, pb, tb, sb, lb}) {
                    ctx.destroy_buffer(b);
                }
            }
        }
    }
}

TEST_CASE("vulkan rmsnorm matches the CPU reference", "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(17);

    // Not a multiple of the 256-thread workgroup; written at an
    // offset like the MLA kv_a_norm into the KV pool, with a tail
    // copied through unchanged (MLA's k_pe after the latent).
    const std::uint32_t n = 2051, out_off = 9, tail = 67;
    const float eps = 1e-5f;
    auto x = random_floats(n + tail, rng);
    auto w = random_floats(n, rng);
    double ss = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        ss += double(x[i]) * x[i];
    }
    const double scale = 1.0 / std::sqrt(ss / n + eps);

    auto xb = upload(ctx, x);
    auto wb = upload(ctx, w);
    auto ob = upload(ctx, std::vector<float>(n + tail + out_off + 1, -7.0f));
    ctx.begin_batch();
    const VulkanContext::Buffer bufs[] = {xb, wb, ob};
    const std::uint32_t push[] = {n, fbits(eps), out_off, tail};
    ctx.dispatch(Kernel::kRmsNorm, bufs, push, 1);
    ctx.end_batch();
    auto got = download(ctx, ob, n + tail + out_off + 1);
    for (std::uint32_t i = 0; i < n; ++i) {
        REQUIRE(got[out_off + i] ==
                Catch::Approx(x[i] * scale * w[i])
                    .margin(1e-5)
                    .epsilon(1e-4));
    }
    for (std::uint32_t i = n; i < n + tail; ++i) {
        REQUIRE(got[out_off + i] == x[i]);
    }
    REQUIRE(got[out_off - 1] == -7.0f);
    REQUIRE(got[out_off + n + tail] == -7.0f);
    for (auto b : {xb, wb, ob}) {
        ctx.destroy_buffer(b);
    }
}

TEST_CASE("vulkan decode attention (flash) matches the CPU reference",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(43);

    struct Case {
        const char* name;
        std::uint32_t heads, group, d1, d2, dv, n_pos;
        bool shared_kv;  // MLA: one latent row, V = its first dv
        std::uint32_t first = 0;  // a sliding window's first position
    };
    const Case cases[] = {
        {"gqa one block", 4, 2, 64, 0, 64, 37, false},
        {"gqa three blocks + combine", 4, 2, 64, 0, 64, 150, false},
        {"mla two-segment key", 3, 3, 512, 64, 512, 61, true},
        {"mla blocks + combine", 3, 3, 512, 64, 512, 200, true},
        // Windows starting mid-block, one block and three + combine.
        {"gqa window, one block", 4, 2, 64, 0, 64, 150, false, 101},
        {"gqa window, blocks + combine", 4, 2, 64, 0, 64, 300, false, 37},
    };
    for (const Case& c : cases) {
        DYNAMIC_SECTION(c.name) {
            const std::uint32_t n_kv = c.heads / c.group;
            const std::uint32_t dk = c.d1 + c.d2;
            // Pool row: GQA K for every KV head then V; MLA latent.
            const std::uint32_t kv_stride = c.shared_kv ? 0 : c.d1;
            const std::uint32_t k_off = 5;  // a layer's offset
            const std::uint32_t v_off =
                c.shared_kv ? k_off : k_off + n_kv * c.d1;
            const std::uint32_t row_w =
                c.shared_kv ? dk + 7 : k_off + 2 * n_kv * c.d1 + 3;
            const std::uint32_t bt = 16;
            const std::uint32_t n_blocks = (c.n_pos + bt - 1) / bt;
            const std::uint32_t block_stride = bt * row_w;
            auto pool = random_floats(
                static_cast<std::size_t>(n_blocks) * block_stride, rng);
            auto table = shuffled_table(n_blocks, rng);
            const std::uint32_t q1_stride = c.d1 + 3;
            const std::uint32_t q2_stride = c.d2 + 9, q2_off = 4;
            auto q1 = random_floats(c.heads * q1_stride, rng);
            auto q2 = random_floats(c.heads * q2_stride + q2_off + 1, rng);
            const float scale = 0.11f;

            auto row = [&](std::uint32_t p) {
                return table[p / bt] * block_stride + (p % bt) * row_w;
            };
            std::vector<float> want(c.heads * c.dv);
            for (std::uint32_t h = 0; h < c.heads; ++h) {
                const std::uint32_t kvh = h / c.group;
                std::vector<double> s(c.n_pos - c.first);
                for (std::uint32_t p = c.first; p < c.n_pos; ++p) {
                    const std::size_t kb = row(p) + k_off + kvh * kv_stride;
                    double d = 0.0;
                    for (std::uint32_t i = 0; i < c.d1; ++i) {
                        d += q1[h * q1_stride + i] * pool[kb + i];
                    }
                    for (std::uint32_t i = 0; i < c.d2; ++i) {
                        d += q2[h * q2_stride + q2_off + i] *
                             pool[kb + c.d1 + i];
                    }
                    s[p - c.first] = d * scale;
                }
                softmax(s);
                for (std::uint32_t i = 0; i < c.dv; ++i) {
                    double acc = 0.0;
                    for (std::uint32_t p = c.first; p < c.n_pos; ++p) {
                        acc += s[p - c.first] *
                               pool[row(p) + v_off + kvh * kv_stride + i];
                    }
                    want[h * c.dv + i] = static_cast<float>(acc);
                }
            }

            const std::uint32_t blocks = (c.n_pos - c.first + 63) / 64;
            auto pb = upload(ctx, pool);
            auto tb = upload(ctx, table);
            auto q1b = upload(ctx, q1);
            auto q2b = upload(ctx, q2);
            auto ob = ctx.create_buffer(want.size() * 4);
            auto partb = ctx.create_buffer(
                std::size_t{blocks} * c.heads * (c.dv + 2) * 4);
            ctx.begin_batch();
            const VulkanContext::Buffer bufs[] = {pb, tb, q1b, q2b, ob,
                                                  blocks > 1 ? partb : ob};
            const std::uint32_t push[] = {
                c.n_pos,   bt,      block_stride, row_w,
                k_off,     v_off,   kv_stride,    c.group,
                c.d1,      c.d2,    q1_stride,    q2_stride,
                q2_off,    c.dv,    fbits(scale), c.dv,
                0,         blocks,  c.first};
            ctx.dispatch(Kernel::kAttnDecode, bufs, push, blocks, c.heads);
            if (blocks > 1) {
                const VulkanContext::Buffer cb[] = {partb, ob};
                const std::uint32_t cp[] = {blocks, c.heads, c.dv, c.dv};
                ctx.dispatch(Kernel::kAttnCombine, cb, cp,
                             (c.dv + 63) / 64, c.heads);
            }
            ctx.end_batch();
            auto got = download(ctx, ob, want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                REQUIRE(got[i] ==
                        Catch::Approx(want[i]).margin(1e-5).epsilon(1e-4));
            }
            for (auto b : {pb, tb, q1b, q2b, ob, partb}) {
                ctx.destroy_buffer(b);
            }
        }
    }
}

TEST_CASE("vulkan decode attention rounds merge on one pool", "[vulkan]") {
    // i#1123: the partials cap splits a decode's blocks into rounds,
    // merged by attn_combine_part, then the rounds by attn_combine. On
    // one fixed pool and query (bit-identical inputs, unlike the model
    // case, where each cap writes its own K/V) caps 1 and 2 must give
    // the one-round result within 1e-5, on an F32 and an F16 pool. The
    // dispatches copy rec_attn_decode (matvec_vulkan.cpp); keep the
    // two in step.
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(1123);
    const std::uint32_t heads = 8, group = 4, d = 64, n_kv = heads / group;
    const std::uint32_t k_off = 8, v_off = k_off + n_kv * d;
    const std::uint32_t row_w = k_off + 2 * n_kv * d + 4;
    const std::uint32_t bt = 16, max_pos = 130;
    const std::uint32_t n_blocks = (max_pos + bt - 1) / bt;
    const std::uint32_t block_stride = bt * row_w;
    const std::uint32_t chunk = 32;  // attn_decode_grp.comp CH
    auto pool = random_floats(std::size_t{n_blocks} * block_stride, rng);
    auto table = shuffled_table(n_blocks, rng);
    auto q = random_floats(std::size_t{heads} * d, rng);
    const std::vector<float> q2(1, 0.0f);
    const float scale = 0.125f;
    for (const bool f16 : {false, true}) {
        VulkanContext::Buffer pb;
        if (f16) {
            std::vector<std::uint16_t> half(pool.size());
            for (std::size_t i = 0; i < pool.size(); ++i) {
                half[i] = locus::backend::f32_to_f16(pool[i]);
            }
            pb = upload(ctx, half);
        } else {
            pb = upload(ctx, pool);
        }
        auto tb = upload(ctx, table);
        auto qb = upload(ctx, q);
        auto q2b = upload(ctx, q2);
        // One decode of n_pos positions with `cap` blocks a round (0:
        // one round), as rec_attn_decode records it.
        const auto decode = [&](std::uint32_t n_pos, std::uint32_t cap) {
            const std::uint32_t blocks = (n_pos + chunk - 1) / chunk;
            const std::uint32_t rounds =
                cap > 0 && blocks > cap ? (blocks + cap - 1) / cap : 1;
            const std::uint32_t per = rounds > 1 ? cap : blocks;
            auto ob = ctx.create_buffer(std::size_t{heads} * d * 4);
            auto part = ctx.create_buffer(
                std::size_t{per} * heads * (d + 2) * 4);
            auto rnd = ctx.create_buffer(
                std::size_t{rounds} * heads * (d + 2) * 4);
            ctx.begin_batch();
            for (std::uint32_t r = 0; r < rounds; ++r) {
                const std::uint32_t c_base = r * per;
                const std::uint32_t nb = std::min(per, blocks - c_base);
                const VulkanContext::Buffer bufs[] = {
                    pb, tb, qb, q2b, ob, blocks > 1 ? part : ob};
                const std::uint32_t push[] = {
                    n_pos, bt,    block_stride, row_w, k_off, v_off,
                    d,     group, d,            0,     d,     0,
                    0,     d,     fbits(scale), d,     c_base, blocks,
                    0};
                ctx.dispatch(f16 ? Kernel::kAttnDecodeGrp8F16
                                 : Kernel::kAttnDecodeGrp8,
                             bufs, push, nb, n_kv);
                if (rounds > 1) {
                    const VulkanContext::Buffer cb[] = {part, rnd};
                    const std::uint32_t cp[] = {nb, heads, d, d, r, rounds};
                    ctx.dispatch(Kernel::kAttnCombinePart, cb, cp,
                                 (d + 63) / 64, heads);
                }
            }
            if (blocks > 1) {
                const VulkanContext::Buffer cb[] = {rounds > 1 ? rnd : part,
                                                    ob};
                const std::uint32_t cp[] = {rounds > 1 ? rounds : blocks,
                                            heads, d, d};
                ctx.dispatch(Kernel::kAttnCombine, cb, cp, (d + 63) / 64,
                             heads);
            }
            ctx.end_batch();
            auto got = download(ctx, ob, std::size_t{heads} * d);
            for (auto b : {ob, part, rnd}) {
                ctx.destroy_buffer(b);
            }
            return got;
        };
        // Past two blocks: one or two rounds left with one block.
        for (const std::uint32_t n_pos : {65u, 67u, 70u, 96u, 97u, 130u}) {
            const auto want = decode(n_pos, 0);
            for (const std::uint32_t cap : {1u, 2u}) {
                CAPTURE(f16, n_pos, cap);
                const auto got = decode(n_pos, cap);
                double err = 0.0, norm = 0.0;
                for (std::size_t i = 0; i < want.size(); ++i) {
                    const double e = double{got[i]} - want[i];
                    err += e * e;
                    norm += double{want[i]} * want[i];
                }
                CHECK(std::sqrt(err) <= 1e-5 * std::sqrt(norm));
            }
        }
        for (auto b : {pb, tb, qb, q2b}) {
            ctx.destroy_buffer(b);
        }
    }
}

TEST_CASE("vulkan grouped decode attention matches the CPU reference",
          "[vulkan]") {
    if (!VulkanContext::available()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    VulkanContext ctx;
    std::mt19937 rng(53);

    // attn_decode_grp.comp: 32 positions x up to 16 heads (8 in the HG8
    // build) of one KV head per workgroup. MLA: one shared latent row,
    // V = its first dv floats; GQA: K then V rows per KV head.
    struct Case {
        const char* name;
        std::uint32_t heads, group, d1, d2, dv, n_pos;
        bool mla;
        std::uint32_t first = 0;  // a sliding window's first position
    };
    const Case cases[] = {
        {"mla partial head chunk, one block", 3, 3, 512, 64, 512, 20, true},
        {"mla one chunk, blocks + combine", 16, 16, 512, 64, 512, 200, true},
        {"mla two chunks, ragged last block", 20, 20, 512, 64, 512, 77,
         true},
        {"mla narrow latent (8 head sets)", 16, 16, 128, 32, 128, 100, true},
        {"gqa group 4, position slices", 8, 4, 64, 0, 64, 150, false},
        {"gqa group 8, head dim 128", 16, 8, 128, 0, 128, 45, false},
        // Kolibri-1's shape: 12 query heads a KV head, a window
        // starting mid-block, one block and many + combine.
        {"gqa group 12, window, one block", 24, 12, 128, 0, 128, 90, false,
         70},
        {"gqa group 12, window over blocks", 24, 12, 128, 0, 128, 700,
         false, 187},
    };
    for (const Case& c : cases) {
        for (const unsigned v : {0u, 1u, 2u, 3u}) {
            const bool f16 = (v & 1u) != 0u;
            const std::uint32_t hg = (v & 2u) != 0u ? 8 : 16;
            DYNAMIC_SECTION(c.name << (f16 ? " (f16 pool)" : "")
                                   << " hg " << hg) {
                const std::uint32_t n_kv = c.heads / c.group;
                const std::uint32_t dk = c.d1 + c.d2;
                const std::uint32_t kv_stride = c.mla ? 0 : c.d1;
                const std::uint32_t k_off = 8;  // a layer's offset
                const std::uint32_t v_off =
                    c.mla ? k_off : k_off + n_kv * c.d1;
                const std::uint32_t row_w =
                    c.mla ? dk + 12 : k_off + 2 * n_kv * c.d1 + 4;
                const std::uint32_t bt = 16;
                const std::uint32_t n_blocks = (c.n_pos + bt - 1) / bt;
                const std::uint32_t block_stride = bt * row_w;
                auto pool = random_floats(
                    static_cast<std::size_t>(n_blocks) * block_stride, rng);
                if (f16) {
                    // The reference reads what the GPU reads.
                    for (auto& v : pool) {
                        v = locus::backend::f16_to_f32(
                            locus::backend::f32_to_f16(v));
                    }
                }
                auto table = shuffled_table(n_blocks, rng);
                const std::uint32_t q1_stride = c.d1 + 4;
                const std::uint32_t q2_stride = c.d2 + 40, q2_off = 40;
                auto q1 = random_floats(c.heads * q1_stride, rng);
                auto q2 = random_floats(c.heads * q2_stride + 1, rng);
                const float scale = 0.07f;

                auto row = [&](std::uint32_t p) {
                    return table[p / bt] * block_stride + (p % bt) * row_w;
                };
                std::vector<float> want(c.heads * c.dv);
                for (std::uint32_t h = 0; h < c.heads; ++h) {
                    const std::uint32_t kvh = h / c.group;
                    std::vector<double> sv(c.n_pos - c.first);
                    for (std::uint32_t p = c.first; p < c.n_pos; ++p) {
                        const std::size_t kb =
                            row(p) + k_off + kvh * kv_stride;
                        double d = 0.0;
                        for (std::uint32_t i = 0; i < c.d1; ++i) {
                            d += q1[h * q1_stride + i] * pool[kb + i];
                        }
                        for (std::uint32_t i = 0; i < c.d2; ++i) {
                            d += q2[h * q2_stride + q2_off + i] *
                                 pool[kb + c.d1 + i];
                        }
                        sv[p - c.first] = d * scale;
                    }
                    softmax(sv);
                    for (std::uint32_t i = 0; i < c.dv; ++i) {
                        double acc = 0.0;
                        for (std::uint32_t p = c.first; p < c.n_pos; ++p) {
                            acc += sv[p - c.first] * pool[row(p) + v_off +
                                                kvh * kv_stride + i];
                        }
                        want[h * c.dv + i] = static_cast<float>(acc);
                    }
                }

                VulkanContext::Buffer pb;
                if (f16) {
                    std::vector<std::uint16_t> half(pool.size());
                    for (std::size_t i = 0; i < pool.size(); ++i) {
                        half[i] = locus::backend::f32_to_f16(pool[i]);
                    }
                    pb = upload(ctx, half);
                } else {
                    pb = upload(ctx, pool);
                }
                const std::uint32_t blocks = (c.n_pos - c.first + 31) / 32;
                const std::uint32_t chunks = (c.group + hg - 1) / hg;
                auto tb = upload(ctx, table);
                auto q1b = upload(ctx, q1);
                auto q2b = upload(ctx, q2);
                auto ob = ctx.create_buffer(want.size() * 4);
                auto partb = ctx.create_buffer(
                    std::size_t{blocks} * c.heads * (c.dv + 2) * 4);
                ctx.begin_batch();
                const VulkanContext::Buffer bufs[] = {
                    pb, tb, q1b, q2b, ob, blocks > 1 ? partb : ob};
                const std::uint32_t push[] = {
                    c.n_pos,   bt,      block_stride, row_w,
                    k_off,     v_off,   kv_stride,    c.group,
                    c.d1,      c.d2,    q1_stride,    q2_stride,
                    q2_off,    c.dv,    fbits(scale), c.dv,
                    0,         blocks,  c.first};
                const Kernel k =
                    hg == 8 ? (f16 ? Kernel::kAttnDecodeGrp8F16
                                   : Kernel::kAttnDecodeGrp8)
                            : (f16 ? Kernel::kAttnDecodeGrpF16
                                   : Kernel::kAttnDecodeGrp);
                ctx.dispatch(k, bufs, push, blocks, n_kv * chunks);
                if (blocks > 1) {
                    const VulkanContext::Buffer cb[] = {partb, ob};
                    const std::uint32_t cp[] = {blocks, c.heads, c.dv,
                                                c.dv};
                    ctx.dispatch(Kernel::kAttnCombine, cb, cp,
                                 (c.dv + 63) / 64, c.heads);
                }
                ctx.end_batch();
                auto got = download(ctx, ob, want.size());
                for (std::size_t i = 0; i < want.size(); ++i) {
                    REQUIRE(got[i] == Catch::Approx(want[i])
                                          .margin(1e-5)
                                          .epsilon(1e-4));
                }
                for (auto b : {pb, tb, q1b, q2b, ob, partb}) {
                    ctx.destroy_buffer(b);
                }
            }
        }
    }
}

// i#640: VulkanSeq's image attention (flash_attn.comp when the heads
// fit, the score-matrix path when not) against a double-precision
// reference: query and key counts off the 64-row block, cross
// attention, PixArt's 72-wide heads, a fused q | k | v row (offsets and
// a 3 w stride) and a head width the flash kernel declines (6).
TEST_CASE("vulkan seq attention matches the reference", "[vulkan]") {
    if (!locus::backend::VulkanSeq::available()) {
        SKIP("no usable Vulkan device");
    }
    struct Case {
        std::uint32_t n_q, n_kv, heads, hd;
        bool fused;  // q, k, v side by side in one row (n_q == n_kv)
    };
    const Case cases[] = {{70, 70, 3, 128, false},
                          {130, 45, 2, 72, false},
                          {65, 65, 4, 64, true},
                          {33, 33, 2, 6, false},
                          // Ideogram 4.6's heads (i#1542): past the flash
                          // kernel's 128, so the score-matrix path.
                          {70, 70, 2, 256, false},
                          {37, 37, 2, 256, true}};
    std::mt19937 rng(640);
    for (const Case& c : cases) {
        CAPTURE(c.n_q, c.n_kv, c.heads, c.hd, c.fused);
        const std::uint32_t w = c.heads * c.hd;
        // Peaky scores (|q . k| up to 4 sqrt(hd)) so the online max
        // moves across key tiles.
        auto q = random_floats(std::size_t{c.n_q} * w, rng);
        auto k = random_floats(std::size_t{c.n_kv} * w, rng);
        auto v = random_floats(std::size_t{c.n_kv} * w, rng);
        for (auto& f : q) f *= 2.0f;
        for (auto& f : k) f *= 2.0f;

        std::vector<float> out(std::size_t{c.n_q} * w);
        {
            using Seq = locus::backend::VulkanSeq;
            Seq seq;
            if (c.fused) {
                std::vector<float> qkv(std::size_t{c.n_q} * 3 * w);
                for (std::uint32_t t = 0; t < c.n_q; ++t) {
                    for (std::uint32_t i = 0; i < w; ++i) {
                        qkv[(t * 3 + 0) * w + i] = q[t * w + i];
                        qkv[(t * 3 + 1) * w + i] = k[t * w + i];
                        qkv[(t * 3 + 2) * w + i] = v[t * w + i];
                    }
                }
                seq.reserve(0, qkv.size());
                seq.write(0, 0, qkv);
                seq.reserve(4, out.size());
                seq.attention({0, 0, 3 * w}, {0, w, 3 * w}, {0, 2 * w, 3 * w},
                              {4, 0, w}, c.n_q, c.heads, c.hd, 5, 6, 7);
            } else {
                seq.reserve(0, q.size());
                seq.reserve(1, k.size());
                seq.reserve(2, v.size());
                seq.reserve(4, out.size());
                seq.write(0, 0, q);
                seq.write(1, 0, k);
                seq.write(2, 0, v);
                seq.cross_attention({0, 0, w}, c.n_q, {1, 0, w}, {2, 0, w},
                                    c.n_kv, {4, 0, w}, c.heads, c.hd, 5, 6,
                                    7);
            }
            seq.read(4, 0, out);
        }

        double worst = 0.0;
        std::vector<double> p(c.n_kv);
        for (std::uint32_t h = 0; h < c.heads; ++h) {
            for (std::uint32_t t = 0; t < c.n_q; ++t) {
                double mx = -1e300;
                for (std::uint32_t j = 0; j < c.n_kv; ++j) {
                    double d = 0.0;
                    for (std::uint32_t e = 0; e < c.hd; ++e) {
                        d += double(q[t * w + h * c.hd + e]) *
                             k[j * w + h * c.hd + e];
                    }
                    p[j] = d / std::sqrt(double(c.hd));
                    mx = std::max(mx, p[j]);
                }
                double sum = 0.0;
                for (auto& x : p) sum += (x = std::exp(x - mx));
                for (std::uint32_t e = 0; e < c.hd; ++e) {
                    double o = 0.0;
                    for (std::uint32_t j = 0; j < c.n_kv; ++j) {
                        o += p[j] * v[j * w + h * c.hd + e];
                    }
                    o /= sum;
                    worst = std::max(
                        worst, std::abs(o - out[t * w + h * c.hd + e]));
                }
            }
        }
        CHECK(worst < 1e-5);
    }
}

// i#1517: VulkanSeq::swiglu as FLUX.2 klein's DiT calls it, on rows of
// [a, b] (a 2 f stride, b at offset f): a becomes silu(a) * b, against a
// double-precision reference, and the b halves stay as written. Covers
// hosts without the klein GGUF the DiT golden needs.
TEST_CASE("vulkan seq swiglu matches the reference", "[vulkan]") {
    if (!locus::backend::VulkanSeq::available()) {
        SKIP("no usable Vulkan device");
    }
    constexpr std::uint32_t n = 37, f = 300;
    std::mt19937 rng(1517);
    auto rows = random_floats(std::size_t{n} * 2 * f, rng);
    for (auto& v : rows) v *= 6.0f;  // silu's saturating tails too
    std::vector<float> got(rows.size());
    {
        using Seq = locus::backend::VulkanSeq;
        Seq seq;
        seq.reserve(0, rows.size());
        seq.write(0, 0, rows);
        seq.swiglu({0, 0, 2 * f}, {0, f, 2 * f}, n, f);
        seq.read(0, 0, got);
    }
    double worst = 0.0;
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t i = 0; i < f; ++i) {
            const double a = rows[std::size_t{t} * 2 * f + i];
            const double b = rows[std::size_t{t} * 2 * f + f + i];
            const double want = a / (1.0 + std::exp(-a)) * b;
            const double e = std::abs(got[std::size_t{t} * 2 * f + i] - want);
            worst = std::max(worst, e / (1.0 + std::abs(want)));
            REQUIRE(got[std::size_t{t} * 2 * f + f + i] ==
                    rows[std::size_t{t} * 2 * f + f + i]);
        }
    }
    CHECK(worst < 1e-5);
}

// i#1559: Ideogram 4.6's two VulkanSeq ops against double references,
// for hosts without the Ideogram GGUF the DiT golden needs:
// rms_norm (rms_mod: x / rms(x) * m[scale] + m[shift], rows at an
// offset and a stride past their width) and head_norm_rope with
// rotate_half (head_norm_rope_half: pair (i, i + hd / 2)) at heads of
// 256.
TEST_CASE("vulkan seq rms_norm and rotate-half rope match the reference",
          "[vulkan]") {
    if (!locus::backend::VulkanSeq::available()) {
        SKIP("no usable Vulkan device");
    }
    using Seq = locus::backend::VulkanSeq;
    std::mt19937 rng(1559);
    constexpr std::uint32_t n = 29, d = 512, off = 4, st = d + 12;
    const auto x = random_floats(off + std::size_t{n} * st, rng);
    const auto m = random_floats(std::size_t{2} * d, rng);  // shift, scale
    std::vector<float> got(x.size());
    {
        Seq seq;
        seq.reserve(0, x.size());
        seq.reserve(1, x.size());
        seq.reserve(2, m.size());
        seq.write(0, 0, x);
        seq.write(2, 0, m);
        seq.rms_norm({0, off, st}, {1, off, st}, n, d, 2, 0, d, 1e-6f);
        seq.read(1, 0, got);
    }
    double worst = 0.0;
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::size_t a = off + std::size_t{t} * st;
        double ss = 0;
        for (std::uint32_t i = 0; i < d; ++i) ss += double{x[a + i]} * x[a + i];
        const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
        for (std::uint32_t i = 0; i < d; ++i) {
            const double want = x[a + i] * inv * m[d + i] + m[i];
            worst = std::max(worst, std::abs(got[a + i] - want) /
                                        (1.0 + std::abs(want)));
        }
    }
    CHECK(worst < 1e-5);

    // Rotate-half RoPE: 2 heads of 256, tables from row r0.
    constexpr std::uint32_t heads = 2, hd = 256, h2 = hd / 2, r0 = 3;
    const std::uint32_t w = heads * hd;
    const auto q = random_floats(std::size_t{n} * w, rng);
    const auto norm = random_floats(hd, rng);
    const auto cs = random_floats(std::size_t{r0 + n} * hd, rng);
    const auto sn = random_floats(cs.size(), rng);
    std::vector<float> qr(q.size());
    {
        Seq seq;
        seq.reserve(0, q.size());
        seq.reserve(4, cs.size());
        seq.reserve(5, sn.size());
        seq.write(0, 0, q);
        seq.write(4, 0, cs);
        seq.write(5, 0, sn);
        seq.head_norm_rope({0, 0, w}, n, heads, hd, norm, 4, 5, r0, 1e-6f,
                           true);
        seq.read(0, 0, qr);
    }
    worst = 0.0;
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t h = 0; h < heads; ++h) {
            const std::size_t a = std::size_t{t} * w + h * hd;
            double ss = 0;
            for (std::uint32_t i = 0; i < hd; ++i) {
                ss += double{q[a + i]} * q[a + i];
            }
            const double inv = 1.0 / std::sqrt(ss / hd + 1e-6);
            const std::size_t tab = std::size_t{r0 + t} * hd;
            for (std::uint32_t i = 0; i < h2; ++i) {
                const double x0 = q[a + i] * inv * norm[i];
                const double x1 = q[a + i + h2] * inv * norm[i + h2];
                const double w0 = x0 * cs[tab + i] - x1 * sn[tab + i];
                const double w1 = x1 * cs[tab + i + h2] + x0 * sn[tab + i + h2];
                worst = std::max({worst,
                                  std::abs(qr[a + i] - w0) /
                                      (1.0 + std::abs(w0)),
                                  std::abs(qr[a + i + h2] - w1) /
                                      (1.0 + std::abs(w1))});
            }
        }
    }
    CHECK(worst < 1e-5);
}
