#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "locus/model/transformer_vulkan.hpp"
#include "locus/model/transformer_vulkan_impl.hpp"

namespace locus::backend {

using namespace vkf;
using namespace vkfwd;

bool vulkan_forward_batch(const model::TransformerModel& m,
                          std::span<const tok::TokenId> tokens,
                          kv::PagedKvCache& cache,
                          kv::PagedKvCache::Seq& seq,
                          std::span<float> logits, bool all_logits,
                          std::span<const float* const> embd) {
    using C = State::Chunk;
    const auto& hp = m.hparams();
    if (!embd.empty() && embd.size() != tokens.size()) {
        throw std::invalid_argument(
            "vulkan_forward_batch: one embedding entry per token");
    }
    if (hp.custom_layer && !hp.custom_layer_gpu) {
        return false;  // muse-spark / deepseek41: their own CPU layer
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    if (VulkanContext::tracing()) {
        s.ctx.take_traced_kernels();  // only this step's kernels
    }
    const auto n = static_cast<std::uint32_t>(tokens.size());
    const bool f16 = cache.geometry().kv_type == kv::KvType::kF16;
    const bool mla = hp.arch == model::Arch::kDeepseek2;
    // A Q8 / Q4 pool (i#1827) stores its rows through kv_store_q_b and
    // attends through attn_paged_q, one query token per workgroup row.
    const bool qblk = cache.quantized() && !f16;
    if (n == 0 || !vulkan_forward_supported(m)) {
        return false;
    }
    if (qblk && mla) {
        return batch_declined("quantized KV cache with MLA");
    }
    if (qblk && hp.swa_window > 0) {
        // attn_paged_q attends every position: no sliding window.
        return batch_declined("quantized KV cache with a sliding window");
    }
    if (qblk && cache.q_row_bytes() % 4 != 0) {
        // Two rows of one block would share a uint word of the pool.
        return batch_declined("quantized KV row not a multiple of 4 B");
    }
    if (qblk && n > s.ctx.max_groups()[1]) {
        return batch_declined("chunk past the y group limit");
    }
    auto pool_it = s.kv_pools.find(
        cache.quantized() ? static_cast<const void*>(cache.qpool_data())
                          : static_cast<const void*>(cache.pool_data()));
    if (pool_it == s.kv_pools.end()) {
        check_pool_device(cache.quantized()
                              ? static_cast<const void*>(cache.qpool_data())
                              : static_cast<const void*>(cache.pool_data()));
        return batch_declined("KV pool not GPU-mapped");
    }
    const auto& geom = cache.geometry();
    const std::uint32_t kv_dim = geom.kv_dim;
    const std::uint32_t rank = hp.kv_lora_rank;
    const std::uint32_t nope = hp.qk_nope_dim;
    const std::uint32_t rope_d = hp.qk_rope_dim;
    const std::uint32_t vd = hp.v_head_dim;
    const std::uint32_t qk = nope + rope_d;
    const std::uint32_t kvw = rank + rope_d;  // MLA latent row
    if (mla && kv_dim != kvw) {
        return batch_declined("MLA cache row is not rank + rope");
    }
    // Routed experts need GPU routing (all experts resident) and an
    // id-matmul; moe_group, like moe_route, takes up to 512 experts
    // (gpu_route_ok).
    for (const auto& lay : m.layers()) {
        if (!lay.is_moe()) {
            continue;
        }
        if (!gpu_route_ok(s, m, lay)) {
            return batch_declined("MoE experts routed on the host");
        }
        if (matmul_id_kernel(lay.gate_exps.base) == Kernel::kCount_ ||
            matmul_id_kernel(lay.up_exps.base) == Kernel::kCount_ ||
            matmul_id_kernel(lay.down_exps.base) == Kernel::kCount_) {
            return batch_declined("no expert matmul for a weight type");
        }
    }
    const std::uint32_t base = seq.n_tokens;
    if (base + n > hp.n_ctx || base + n > cache.capacity(seq)) {
        throw std::invalid_argument("seq capacity not ensured");
    }
    if (geom.layer_base != 0 || geom.n_layers != hp.n_layers ||
        m.layer_begin() != 0 || m.layer_end() != hp.n_layers) {
        return false;  // a stage's slice: whole models only here
    }

    const std::uint32_t E = hp.n_embd;
    const std::uint32_t H = hp.n_heads;
    const std::uint32_t layer_stride = geom.block_tokens * kv_dim * 2;
    const std::uint32_t block_stride = geom.n_layers * layer_stride;
    // Q8 / Q4 pools count bytes (R14 #45); unused otherwise.
    const std::uint32_t q_row_b =
        qblk ? static_cast<std::uint32_t>(cache.q_row_bytes()) : 0;
    const std::uint32_t q_layer_b =
        qblk ? static_cast<std::uint32_t>(cache.q_layer_stride()) : 0;
    const std::uint32_t q_block_b =
        qblk ? static_cast<std::uint32_t>(cache.q_block_stride()) : 0;
    const std::uint32_t kv_code =
        geom.kv_type == kv::KvType::kQ8 ? 1u : 2u;
    const std::uint32_t q_dim = mla ? H * qk : H * hp.head_dim;
    const std::uint32_t att_dim = mla ? H * vd : H * hp.head_dim;
    const std::uint32_t n_pos = base + n;  // last token's span
    const std::uint32_t k_used = hp.n_expert_used;
    const std::uint32_t ff_dense = std::max(hp.n_ff, shexp_ff(hp));
    const std::size_t ff_rows = std::max<std::size_t>(
        std::size_t{n} * ff_dense,
        std::size_t{n} * k_used * hp.n_ff_exp);
    const std::size_t n_logits =
        all_logits ? std::size_t{n} * hp.n_vocab : hp.n_vocab;
    if (logits.size() != n_logits) {
        throw std::invalid_argument(
            "vulkan_forward_batch: logits span size");
    }

    const auto bx = s.chunk_buf(C::kCX, std::size_t{n} * E);
    const auto bxb = s.chunk_buf(C::kCXb, std::size_t{n} * E);
    const auto bq = s.chunk_buf(C::kCQ, std::size_t{n} * q_dim);
    const auto bgate = s.chunk_buf(C::kCGate, ff_rows);
    const auto bup = s.chunk_buf(C::kCUp, ff_rows);
    const auto batt_out = s.chunk_buf(C::kCAttOut, std::size_t{n} * att_dim);
    // Sized by the same limit as the sub-blocks (rec_attn_*), as every
    // binding covers the whole buffer.
    const auto batt = s.chunk_buf(
        C::kCAtt, std::size_t{attn_block(n, H, n_pos,
                                         s.ctx.max_storage_range())} *
                      H * n_pos);
    const auto blogits = s.chunk_buf(C::kCLogits, n_logits);
    s.grow(s.table, s.table_n, cache.total_blocks());

    // CPU side: the chunk's embedding rows (a given input embedding in
    // place of the token's row, as forward_layers does) and the block
    // table.
    std::vector<float> x_host(std::size_t{n} * E);
    for (std::uint32_t t = 0; t < n; ++t) {
        float* row = x_host.data() + std::size_t{t} * E;
        if (!embd.empty() && embd[t] != nullptr) {
            std::copy(embd[t], embd[t] + E, row);
        } else {
            dequant_row(m.embedding(), static_cast<std::uint32_t>(tokens[t]),
                        {row, E});
        }
    }
    s.ctx.write_buffer(bx,
                       std::as_bytes(std::span<const float>(x_host)));
    s.ctx.write_buffer(
        s.table,
        std::as_bytes(std::span<const kv::BlockId>(seq.blocks)));

    const auto pool = pool_it->second.bind();
    if (pool_it->second.mirror.impl != nullptr && kv_check()) {
        cache.poison_host();  // LOCUS_VK_KV_CHECK (i#1687)
    }
    const PagedPool pp{pool, s.table, geom.block_tokens, block_stride,
                       kv_dim, f16};
    const std::uint32_t eps_bits = fbits(hp.rms_eps);
    const std::uint32_t base_bits = fbits(hp.rope_freq_base);
    float corr_lo = 0.0f, corr_hi = 0.0f;
    if (mla) {
        yarn_corr_range(rope_d, hp.rope_freq_base, hp.yarn, corr_lo,
                        corr_hi);
    }
    const std::uint32_t fs_bits = fbits(hp.yarn.freq_scale);
    const std::uint32_t lo_bits = fbits(corr_lo);
    const std::uint32_t hi_bits = fbits(corr_hi);
    const std::uint32_t group =
        hp.n_kv_heads > 0 ? hp.n_heads / hp.n_kv_heads : 1;

    // Row-wise helpers over the chunk's n token rows.
    auto norm_rows = [&](std::span<const float> w, VulkanContext::Buffer in,
                         VulkanContext::Buffer out, std::uint32_t width,
                         std::uint32_t in_off, std::uint32_t in_stride,
                         std::uint32_t out_stride, std::uint32_t rows) {
        const VulkanContext::Buffer bufs[] = {
            in, s.upload(w.data(), w.size() * 4), out};
        const std::uint32_t push[] = {width, eps_bits, 0,
                                      in_off, in_stride, out_stride};
        s.ctx.dispatch(Kernel::kRmsNormB, bufs, push, 1, rows);
    };
    auto rope_rows = [&](VulkanContext::Buffer buf,
                         VulkanContext::Buffer divisors,
                         std::uint32_t heads, std::uint32_t dim,
                         std::uint32_t offset, std::uint32_t stride,
                         std::uint32_t row_stride, bool yarn,
                         std::uint32_t bb) {
        const VulkanContext::Buffer bufs[] = {buf, divisors};
        const std::uint32_t push[] = {
            heads,  dim,
            base,   offset,
            stride, bb,
            yarn ? fs_bits : fbits(1.0f),
            yarn ? lo_bits : 0u,
            yarn ? hi_bits : 0u,
            row_stride};
        // GQA rows of NEOX models (qwen3moe) rotate NEOX pairs; MLA's
        // yarn rope is interleaved.
        s.ctx.dispatch(!mla && hp.rope_neox ? Kernel::kRopeNeoxB
                                             : Kernel::kRopeB,
                       bufs, push, heads, n);
    };
    auto scatter_rows = [&](VulkanContext::Buffer src, std::uint32_t width,
                            std::uint32_t dst_off) {
        const VulkanContext::Buffer bufs[] = {src, pool, s.table};
        const std::uint32_t push[] = {width,        base,
                                      geom.block_tokens, block_stride,
                                      kv_dim,       dst_off,
                                      0,            width,
                                      0,            0};
        rec_kv_scatter(s, f16, bufs, push, n, 1);
    };
    auto silu_rows = [&](std::size_t count) {
        const VulkanContext::Buffer bufs[] = {bgate, bup, bgate};
        const std::uint32_t push[] = {static_cast<std::uint32_t>(count)};
        s.ctx.dispatch(Kernel::kSiluMul, bufs, push,
                       stride_groups(s.ctx, (count + 63) / 64));
    };
    // Dense SwiGLU over the normed rows in bxb, accumulated into bx.
    // sh_gate: qwen2moe's gated shared expert, its activation rows
    // also scaled by sigmoid(sh_gate . x) (one logit per token, in
    // the router buffer, free once routing is done).
    auto swiglu_rows = [&](const Mat& wg, const Mat& wu, const Mat& wd,
                           std::uint32_t ff, const Mat* sh_gate = nullptr) {
        Mat g2 = wg, u2 = wu, d2 = wd;
        g2.rows = ff;
        u2.rows = ff;
        d2.cols = ff;
        const MatmulRows in{n, 0, E, 0, ff};
        rec_matmul(s, g2, s.upload_w(g2), bxb, bgate,
                   in, false);
        rec_matmul(s, u2, s.upload_w(u2), bxb, bup,
                   in, false);
        if (sh_gate != nullptr) {
            const auto blogit = s.chunk_buf(
                C::kCRouter, std::size_t{n} * 2 * hp.n_expert);
            rec_matmul(s, *sh_gate, s.upload_w(*sh_gate), bxb, blogit,
                       MatmulRows{n, 0, E, 0, 1}, false);
            const VulkanContext::Buffer bufs[] = {bgate, bup, bgate,
                                                  blogit};
            const std::uint32_t push[] = {n * ff, ff};
            s.ctx.dispatch(Kernel::kSiluMulSg, bufs, push,
                           stride_groups(s.ctx,
                                         (std::uint64_t{n} * ff + 63) / 64));
        } else {
            silu_rows(std::size_t{n} * ff);
        }
        rec_matmul(s, d2, s.upload_w(wd), bgate, bx,
                   MatmulRows{n, 0, ff, 0, E}, true);
    };
    // q / k / v biases (qwen2): bias added to each of n rows, in place.
    auto bias_rows = [&](std::span<const float> b, VulkanContext::Buffer o,
                         std::uint32_t dim) {
        if (b.empty()) {
            return;
        }
        const VulkanContext::Buffer bufs[] = {
            s.upload(b.data(), b.size() * 4), o};
        const std::uint32_t push[] = {dim, n, 0, dim, 0};
        s.ctx.dispatch(Kernel::kBiasRows, bufs, push,
                       stride_groups(s.ctx,
                                     (std::uint64_t{n} * dim + 255) / 256));
    };

    // kolibri1's post norms: rows saved across a branch, zeros to clear
    // the stream with, and x = resid + rmsnorm(in) * w over n rows.
    const bool post_norms = std::any_of(
        m.layers().begin(), m.layers().end(), [](const auto& l) {
            return !l.post_attn_norm.empty() || !l.post_ffw_norm.empty();
        });
    VulkanContext::Buffer bres{}, bzeros{};
    if (post_norms) {
        bres = s.chunk_buf(C::kCRes, std::size_t{n} * E);
        if (s.zeros_n < std::size_t{n} * E) {
            s.grow(s.zeros, s.zeros_n, std::size_t{n} * E);
            const std::vector<float> z(s.zeros_n, 0.0f);
            s.ctx.write_buffer(s.zeros,
                               std::as_bytes(std::span<const float>(z)));
        }
        bzeros = s.zeros;
    }
    auto norm_res_rows = [&](std::span<const float> w,
                             VulkanContext::Buffer in,
                             VulkanContext::Buffer resid) {
        const VulkanContext::Buffer bufs[] = {
            in, s.upload(w.data(), w.size() * 4), bx, resid};
        const std::uint32_t push[] = {E, eps_bits, 0, 0, E, E};
        s.ctx.dispatch(Kernel::kRmsNormResB, bufs, push, 1, n);
    };
    auto copy_rows = [&](VulkanContext::Buffer src,
                         VulkanContext::Buffer dst) {
        const std::uint32_t count = n * E;
        const VulkanContext::Buffer bufs[] = {src, dst};
        const std::uint32_t push[] = {count, 0, 0};
        // Not capped: copy.comp does one element an invocation (no grid
        // stride), so a cap of 65535 groups dropped every element past
        // 16.7 M; dispatch() refuses such a grid instead (i#1685).
        s.ctx.dispatch(Kernel::kCopy, bufs, push, (count + 255) / 256);
    };

    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& lay = m.layers()[l];
        const std::uint32_t layer_off = l * layer_stride;
        // Sliding-window archs (kolibri1), as the decode forward: a
        // sliding layer ropes at rope_freq_base_swa over the last
        // swa_window positions, a global one attends all with no rope.
        const bool swa_l = hp.swa_window > 0 && hp.swa_layers[l];
        const bool no_rope = hp.swa_window > 0 && !swa_l;
        const std::uint32_t lbase =
            swa_l ? fbits(hp.rope_freq_base_swa) : base_bits;
        const std::uint32_t window = swa_l ? hp.swa_window : 0;

        norm_rows(lay.attn_norm, bx, bxb, E, 0, E, E, n);
        mark(s, metrics::Stage::kNorm);
        if (!mla) {
            const std::uint32_t hd = hp.head_dim;
            const auto divisors =
                s.rope_divisors(m.rope_factors(), hd / 2);
            const auto bk = s.chunk_buf(C::kCK, std::size_t{n} * kv_dim);
            const auto bv = s.chunk_buf(C::kCV, std::size_t{n} * kv_dim);
            // Decode's stacked q|k|v buffer when it has one (no
            // second copy of the weights), else one per matrix.
            const Mat* qkv[] = {&lay.wq, &lay.wk, &lay.wv};
            const bool cat = seg_ok(qkv);
            const auto wcat =
                cat ? s.upload_cat(qkv) : VulkanContext::Buffer{};
            const std::uint64_t k_at = weight_bytes(lay.wq);
            const std::uint64_t v_at = k_at + weight_bytes(lay.wk);
            rec_matmul(s, lay.wq, cat ? wcat : s.upload_w(lay.wq), bxb,
                       bq, MatmulRows{n, 0, E, 0, q_dim}, false);
            rec_matmul(s, lay.wk, cat ? wcat : s.upload_w(lay.wk), bxb,
                       bk, MatmulRows{n, 0, E, 0, kv_dim}, false,
                       cat ? k_at : 0);
            rec_matmul(s, lay.wv, cat ? wcat : s.upload_w(lay.wv), bxb,
                       bv, MatmulRows{n, 0, E, 0, kv_dim}, false,
                       cat ? v_at : 0);
            bias_rows(lay.wq_bias, bq, q_dim);
            bias_rows(lay.wk_bias, bk, kv_dim);
            bias_rows(lay.wv_bias, bv, kv_dim);
            if (lay.has_qk_norm()) {
                // Per-head q / k RMS norm (qwen3moe) before rope: n *
                // heads rows of hd floats, in place.
                norm_rows(lay.attn_q_norm, bq, bq, hd, 0, hd, hd, n * H);
                norm_rows(lay.attn_k_norm, bk, bk, hd, 0, hd, hd,
                          n * hp.n_kv_heads);
            }
            if (!no_rope) {
                rope_rows(bq, divisors, H, hd, 0, hd, q_dim, false, lbase);
                rope_rows(bk, divisors, hp.n_kv_heads, hd, 0, hd, kv_dim,
                          false, lbase);
            }
            if (qblk) {
                // Q8 / Q4 (i#1827): the chunk's K and V rows quantized
                // into their blocks, then each query token attends its
                // causal span through the block codec, in query
                // sub-blocks that keep the scores within batt.
                const std::uint32_t v_b = geom.block_tokens * q_row_b;
                for (const auto& [src, off] :
                     {std::pair{bk, l * q_layer_b},
                      std::pair{bv, l * q_layer_b + v_b}}) {
                    const VulkanContext::Buffer bufs[] = {src, pool,
                                                          s.table};
                    const std::uint32_t push[] = {
                        kv_dim,    kv_code, base,   geom.block_tokens,
                        q_block_b, q_row_b, off,    0,
                        0,         kv_dim,  0};
                    s.ctx.dispatch(Kernel::kKvStoreQB, bufs, push, 1, n);
                }
                const std::uint32_t mb =
                    attn_block(n, H, n_pos, s.ctx.max_storage_range());
                for (std::uint32_t t0 = 0; t0 < n; t0 += mb) {
                    const std::uint32_t mq = std::min(mb, n - t0);
                    const VulkanContext::Buffer bufs[] = {
                        bq, pool, s.table, batt, batt_out};
                    const std::uint32_t push[] = {
                        H,         group,
                        hd,        kv_dim,
                        base + t0 + 1, geom.block_tokens,
                        q_block_b, l * q_layer_b,
                        v_b,       q_row_b,
                        kv_code,   q_dim,
                        n_pos,     t0 * q_dim};
                    s.ctx.dispatch(Kernel::kAttnPagedQ, bufs, push, H, mq);
                }
            } else {
                scatter_rows(bk, kv_dim, layer_off);
                scatter_rows(bv, kv_dim, layer_off + layer_stride / 2);
                rec_attn_gqa(s, pp, bq, batt, batt_out, n, base, H, group,
                             hd, q_dim, layer_off, layer_stride / 2,
                             window);
            }
        } else {
            const bool split = lay.wk_b.rows > 0;
            const auto divisors = s.rope_divisors({}, rope_d / 2);
            const auto bkva = s.chunk_buf(C::kCKva, std::size_t{n} * kvw);
            const auto bqabs =
                s.chunk_buf(C::kCQAbs, std::size_t{n} * H * rank);
            const auto blat =
                s.chunk_buf(C::kCLat, std::size_t{n} * H * rank);
            if (hp.q_lora_rank > 0) {
                const std::uint32_t qr = hp.q_lora_rank;
                const auto bqa = s.chunk_buf(C::kCQa, std::size_t{n} * qr);
                rec_matmul(s, lay.wq_a,
                           s.upload_w(lay.wq_a),
                           bxb, bqa, MatmulRows{n, 0, E, 0, qr}, false);
                norm_rows(lay.q_a_norm, bqa, bqa, qr, 0, qr, qr, n);
                rec_matmul(s, lay.wq_b,
                           s.upload_w(lay.wq_b),
                           bqa, bq, MatmulRows{n, 0, qr, 0, q_dim}, false);
            }
            // Decode's stacked q|kv_a buffer when it has one.
            const Mat* qkv[] = {&lay.wq, &lay.wkv_a};
            const bool cat = hp.q_lora_rank == 0 && seg_ok(qkv);
            const auto wcat =
                cat ? s.upload_cat(qkv) : VulkanContext::Buffer{};
            if (hp.q_lora_rank == 0) {
                rec_matmul(s, lay.wq, cat ? wcat : s.upload_w(lay.wq),
                           bxb, bq, MatmulRows{n, 0, E, 0, q_dim}, false);
            }
            // Latent rows: rms-norm the c_kv part and rope the k_pe
            // part in place, then scatter the rows into the pool.
            rec_matmul(s, lay.wkv_a,
                       cat ? wcat : s.upload_w(lay.wkv_a), bxb, bkva,
                       MatmulRows{n, 0, E, 0, kvw}, false,
                       cat ? weight_bytes(lay.wq) : 0);
            norm_rows(lay.kv_a_norm, bkva, bkva, rank, 0, kvw, kvw, n);
            rope_rows(bkva, divisors, 1, rope_d, rank, 0, kvw, true,
                      base_bits);
            scatter_rows(bkva, kvw, layer_off);
            rope_rows(bq, divisors, H, rope_d, nope, qk, q_dim, true,
                      base_bits);

            // Per-head absorption q_abs = W_uk^T q_nope, all heads
            // and tokens in one matmul (head = batch).
            MatmulRows absorb{n, 0, H * qk, 0, H * rank};
            absorb.n_batch = H;
            absorb.x_bstride = qk;
            absorb.out_bstride = rank;
            if (!split) {
                const Mat kbt{gguf::TensorType::kF32, nullptr, rank, nope};
                absorb.w_bstride_bytes = std::uint64_t{rank} * nope * 4;
                rec_matmul(s, kbt,
                           s.upload_kb_t(lay.wkv_b, H, nope, vd, rank),
                           bq, bqabs, absorb, false);
            } else {
                Mat kb = lay.wk_b;
                kb.rows = rank;
                absorb.w_bstride_bytes =
                    std::uint64_t{rank} * mat_row_bytes(lay.wk_b);
                rec_matmul(s, kb,
                           s.upload_w(lay.wk_b),
                           bq, bqabs, absorb, false);
            }
            rec_attn_mla(s, pp, bq, bqabs, batt, blat, n, base, H, rank, nope,
                         rope_d, layer_off, hp.kq_scale);
            // Per-head W_uv projection of the latents.
            MatmulRows uv_rows{n, 0, H * rank, 0, att_dim};
            uv_rows.n_batch = H;
            uv_rows.x_bstride = rank;
            uv_rows.out_bstride = vd;
            if (!split) {
                const Mat uv{gguf::TensorType::kF32, nullptr, vd, rank};
                uv_rows.w_bstride_bytes = std::uint64_t{nope + vd} * rank * 4;
                rec_matmul(s, uv, s.upload_f32(lay.wkv_b), blat, batt_out,
                           uv_rows, false, std::uint64_t{nope} * rank * 4);
            } else {
                Mat vb = lay.wv_b;
                vb.rows = vd;
                uv_rows.w_bstride_bytes =
                    std::uint64_t{vd} * mat_row_bytes(lay.wv_b);
                rec_matmul(s, vb,
                           s.upload_w(lay.wv_b),
                           blat, batt_out, uv_rows, false);
            }
        }
        if (lay.post_attn_norm.empty()) {
            rec_matmul(s, lay.wo, s.upload_w(lay.wo),
                       batt_out, bx, MatmulRows{n, 0, att_dim, 0, E}, true);
        } else {
            // kolibri1: x += rmsnorm(wo . attn) * post_attention_norm.
            rec_matmul(s, lay.wo, s.upload_w(lay.wo), batt_out, bres,
                       MatmulRows{n, 0, att_dim, 0, E}, false);
            norm_res_rows(lay.post_attn_norm, bres, bx);
        }
        mark(s, metrics::Stage::kAttention);

        norm_rows(lay.ffn_norm, bx, bxb, E, 0, E, E, n);
        mark(s, metrics::Stage::kNorm);
        // kolibri1's post-FFN norm, as decode: the branch accumulates
        // into cleared rows, then x = saved + rmsnorm(branch) * w.
        const bool post_ffw = !lay.post_ffw_norm.empty();
        if (post_ffw) {
            copy_rows(bx, bres);
            copy_rows(bzeros, bx);
        }
        if (!lay.is_moe()) {
            swiglu_rows(lay.w_gate, lay.w_up, lay.w_down, hp.n_ff);
            if (post_ffw) {
                norm_res_rows(lay.post_ffw_norm, bx, bres);
            }
            mark(s, metrics::Stage::kFfn);
            continue;
        }
        // MoE: route every token on the GPU, run the picked experts
        // (rec_moe_routed), then the shared expert.
        rec_moe_routed(s, hp, lay, n, bx, bxb, bgate, bup);
        if (hp.n_expert_shared > 0) {
            swiglu_rows(lay.gate_shexp, lay.up_shexp, lay.down_shexp,
                        shexp_ff(hp),
                        lay.gate_inp_shexp.rows > 0 ? &lay.gate_inp_shexp
                                                    : nullptr);
        }
        if (post_ffw) {
            norm_res_rows(lay.post_ffw_norm, bx, bres);
        }
        mark(s, metrics::Stage::kMoe);
    }

    // Prefill needs only the last row's logits; speculative verify
    // needs every row's.
    const Mat& out_w = m.output_weight();
    if (all_logits) {
        norm_rows(m.output_norm(), bx, bxb, E, 0, E, E, n);
        mark(s, metrics::Stage::kNorm);
        rec_matmul(s, out_w, s.upload_w(out_w), bxb,
                   blogits, MatmulRows{n, 0, E, 0, hp.n_vocab}, false);
    } else {
        norm_rows(m.output_norm(), bx, bxb, E, (n - 1) * E, 0, 0, 1);
        mark(s, metrics::Stage::kNorm);
        rec_matvec(s, out_w, bxb, blogits, 0, false);
    }
    mark(s, metrics::Stage::kHead);
    s.end_batch();

    s.ctx.read_buffer(blogits, std::as_writable_bytes(logits));
    for (std::uint32_t t = 0; t < n; ++t) {
        s.ctx.note_token();
    }
    if (VulkanContext::tracing()) {
        // pos is the chunk's first position; tok its last token.
        trace_step(s, "prefill", n);
        trace_seq(base, tokens.empty() ? -1 : tokens.back(), logits);
    }
    seq.n_tokens = base + n;
    return true;
}

}  // namespace locus::backend
