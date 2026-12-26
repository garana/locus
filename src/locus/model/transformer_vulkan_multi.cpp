#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "locus/model/transformer_vulkan.hpp"
#include "locus/model/transformer_vulkan_impl.hpp"

namespace locus::backend {

using namespace vkf;
using namespace vkfwd;

bool vulkan_forward_multi_layers(const model::TransformerModel& m,
                                 std::span<const model::EmbedStep> steps,
                                 std::uint32_t layer_begin,
                                 std::uint32_t layer_end,
                                 kv::PagedKvCache& cache,
                                 std::uint32_t row_begin,
                                 std::uint32_t row_end) {
    const auto& hp = m.hparams();
    const auto n = static_cast<std::uint32_t>(steps.size());
    const bool last = layer_end == hp.n_layers;
    if (layer_begin > layer_end || layer_end > hp.n_layers ||
        layer_begin < m.layer_begin() || layer_end > m.layer_end()) {
        throw std::invalid_argument(
            "vulkan_forward_multi_layers: layer range outside the "
            "loaded slice");
    }
    // The layers this call runs (a stage's slice loads only these).
    const auto run =
        std::span(m.layers()).subspan(layer_begin, layer_end - layer_begin);
    if (run.empty()) {
        return false;  // nothing to run (and no first layer to read)
    }
    // Every weight needs a short-batch kernel: otherwise its projection
    // is a mostly-padding matmul tile or one matvec per row, and two
    // vulkan_forward calls (with their fused kernels) are faster.
    const auto short_ok = [n](const Mat& w) {
        return small_batch_kernel(w, n) != Kernel::kCount_;
    };
    // A lone sequence under the device default (not a set mode) keeps
    // vulkan_forward on K-quant weights: their short-batch kernels cost
    // it 9 to 11% on an M2 Pro (#436), against level for Q8_0.
    const auto kquant = [](const Mat& w) {
        return w.type == gguf::TensorType::kQ4_K ||
               w.type == gguf::TensorType::kQ6_K;
    };
    if (n == 1 && batch_invariant_state() == 2 &&
        ((last && kquant(m.output_weight())) ||
         std::ranges::any_of(run, [&](const auto& l) {
             return kquant(l.wq) || kquant(l.wk) || kquant(l.wv) ||
                    kquant(l.wo) || kquant(l.w_gate) || kquant(l.w_up) ||
                    kquant(l.w_down);
         }))) {
        trace_decline("multi", n, "lone K-quant sequence, device default");
        return false;
    }
    if (n == 0 || n > State::kMultiMax || n > kSmallBatch ||
        cache.quantized() || hp.arch == model::Arch::kDeepseek2 ||
        hp.custom_layer ||  // kolibri1: single-token forward only
        !vulkan_forward_supported(m) ||
        (last && !short_ok(m.output_weight())) ||
        std::ranges::any_of(run, [&](const auto& l) {
            if (!short_ok(l.wq) || !short_ok(l.wk) || !short_ok(l.wv) ||
                !short_ok(l.wo)) {
                return true;
            }
            if (!l.is_moe()) {
                return !short_ok(l.w_gate) || !short_ok(l.w_up) ||
                       !short_ok(l.w_down);
            }
            // MoE (i#623): the routed experts through rec_moe_routed;
            // a shared expert through the dense FFN below, ungated
            // only (qwen2moe's sigmoid-gated one stays per sequence).
            return hp.n_expert_shared > 0 &&
                   (l.gate_inp_shexp.rows > 0 || !short_ok(l.gate_shexp) ||
                    !short_ok(l.up_shexp) || !short_ok(l.down_shexp));
        })) {
        trace_decline("multi", n, "batch size, cache or model unsupported");
        return false;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    if (VulkanContext::tracing()) {
        s.ctx.take_traced_kernels();  // only this step's kernels
    }
    // The routed experts need GPU routing (all experts resident) and an
    // id-matmul for their weight types, as vulkan_forward_batch's.
    for (const auto& lay : run) {
        if (lay.is_moe() &&
            (!gpu_route_ok(s, m, lay) ||
             matmul_id_kernel(lay.gate_exps.base) == Kernel::kCount_ ||
             matmul_id_kernel(lay.up_exps.base) == Kernel::kCount_ ||
             matmul_id_kernel(lay.down_exps.base) == Kernel::kCount_)) {
            trace_decline("multi", n, "MoE experts not GPU-routed");
            return false;
        }
    }
    auto pool_it =
        s.kv_pools.find(static_cast<const void*>(cache.pool_data()));
    if (pool_it == s.kv_pools.end()) {
        check_pool_device(cache.pool_data());
        trace_decline("multi", n, "KV pool not GPU-mapped");
        return false;  // cache pool is not GPU-mapped
    }
    for (const auto& st : steps) {
        if (st.seq->n_tokens >= hp.n_ctx ||
            st.seq->n_tokens >= cache.capacity(*st.seq)) {
            throw std::invalid_argument("seq capacity not ensured");
        }
    }
    const auto& geom = cache.geometry();
    // A stage's cache holds only its slice: the loop runs absolute
    // layer l and indexes the cache at l - layer_base (i#566).
    if (layer_begin < geom.layer_base ||
        layer_end > geom.layer_base + geom.n_layers) {
        throw std::invalid_argument(
            "vulkan_forward_multi_layers: layer range outside the cache");
    }
    // After layer 0, embd_in carries the previous stage's residual
    // stream; before the last layer, logits receives this stage's.
    for (const auto& st : steps) {
        if ((layer_begin > 0 && st.embd_in.size() != hp.n_embd) ||
            (!last && st.logits.size() < hp.n_embd)) {
            throw std::invalid_argument(
                "vulkan_forward_multi_layers: hidden in / out must be "
                "n_embd");
        }
    }
    const std::uint32_t E = hp.n_embd, hd = hp.head_dim, H = hp.n_heads;
    const std::uint32_t ff = hp.n_ff;
    const std::uint32_t kv_dim = geom.kv_dim;
    const std::uint32_t q_dim = H * hd;
    const std::uint32_t layer_stride = geom.block_tokens * kv_dim * 2;
    const std::uint32_t block_stride = geom.n_layers * layer_stride;
    const std::uint32_t group =
        hp.n_kv_heads > 0 ? H / hp.n_kv_heads : 1;
    const std::uint32_t n_rows = row_end - row_begin;

    // Rows of all the sequences side by side: residual, normed, q, K
    // then V, FFN, attention output, head rows.
    using C = State::Chunk;
    const auto bx = s.chunk_buf(C::kCX, std::size_t{n} * E);
    const auto bxb = s.chunk_buf(C::kCXb, std::size_t{n} * E);
    // q, k and v of every layer stacked per token ([q | k | v], R
    // floats a token) by one short-batch dispatch over the concatenated
    // weights, when all three are Q8_0: each row is the same dot the
    // separate projections compute.
    // The first layer this call runs (layer 0 is empty on a later
    // stage's slice).
    const auto& lay0 = m.layers()[layer_begin];
    const bool qkv_cat = n <= kSmallBatch &&
                         lay0.wq.type == gguf::TensorType::kQ8_0 &&
                         lay0.wk.type == gguf::TensorType::kQ8_0 &&
                         lay0.wv.type == gguf::TensorType::kQ8_0;
    const std::uint32_t R = q_dim + 2 * kv_dim;
    const auto bq =
        s.chunk_buf(C::kCQ, std::size_t{n} * (qkv_cat ? R : q_dim));
    const auto bkv = s.chunk_buf(C::kCK, std::size_t{2} * n * kv_dim);
    // FFN rows: the dense width, a shared expert's, or every routed
    // (token, expert) pair's.
    const std::size_t ff_rows = std::max<std::size_t>(
        {std::size_t{n} * ff, std::size_t{n} * shexp_ff(hp),
         std::size_t{n} * hp.n_expert_used * hp.n_ff_exp});
    const auto bgate = s.chunk_buf(C::kCGate, ff_rows);
    const auto bup = s.chunk_buf(C::kCUp, ff_rows);
    const auto batt = s.chunk_buf(C::kCAttOut, std::size_t{n} * q_dim);
    const auto blog = s.chunk_buf(C::kCLogits, std::size_t{n} * n_rows);
    // The decode attention reads q and writes its output at offset 0:
    // one sequence at a time goes through these.
    s.grow(s.q, s.q_n, q_dim);
    s.grow(s.attout, s.attout_n, q_dim);
    s.grow(s.att, s.att_n, static_cast<std::size_t>(H) * hp.n_ctx);

    std::vector<float> x_host(std::size_t{n} * E);
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& st = steps[i];
        auto row = std::span<float>(x_host).subspan(std::size_t{i} * E, E);
        if (!st.embd_in.empty()) {
            std::copy(st.embd_in.begin(), st.embd_in.end(), row.begin());
        } else {
            dequant_row(m.embedding(), static_cast<std::uint32_t>(st.token),
                        row);
        }
        s.grow(s.mtable[i], s.mtable_n[i], cache.total_blocks());
        s.ctx.write_buffer(s.mtable[i],
                           std::as_bytes(std::span<const kv::BlockId>(
                               st.seq->blocks)));
    }
    s.ctx.write_buffer(bx, std::as_bytes(std::span<const float>(x_host)));

    const auto pool = pool_it->second.bind();
    if (pool_it->second.mirror.impl != nullptr && kv_check()) {
        cache.poison_host();  // LOCUS_VK_KV_CHECK (i#1687)
    }
    const std::uint32_t eps_bits = fbits(hp.rms_eps);
    const std::uint32_t base_bits = fbits(hp.rope_freq_base);
    const Kernel rope_k = hp.rope_neox ? Kernel::kRopeNeox : Kernel::kRope;
    const VulkanContext::Buffer divisors =
        s.rope_divisors(m.rope_factors(), hd / 2);

    // Every row of `in` RMS-normed into `out` (rows E apart).
    auto norm_rows = [&](std::span<const float> w, VulkanContext::Buffer in,
                         VulkanContext::Buffer out) {
        const VulkanContext::Buffer bufs[] = {
            in, s.upload(w.data(), w.size() * 4), out};
        const std::uint32_t push[] = {E, eps_bits, 0, 0, E, E};
        s.ctx.dispatch(Kernel::kRmsNormB, bufs, push, 1, n);
    };
    // out row i (+)= w x row i, every row in one weight read.
    auto proj = [&](const Mat& w, VulkanContext::Buffer x,
                    std::uint32_t x_stride, VulkanContext::Buffer out,
                    std::uint32_t out_off, std::uint32_t out_stride,
                    bool acc) {
        rec_matmul(s, w, s.upload_w(w), x, out,
                   MatmulRows{n, 0, x_stride, out_off, out_stride}, acc);
    };
    auto copy = [&](VulkanContext::Buffer src, std::uint32_t src_off,
                    VulkanContext::Buffer dst, std::uint32_t dst_off,
                    std::uint32_t count) {
        const VulkanContext::Buffer bufs[] = {src, dst};
        const std::uint32_t push[] = {count, src_off, dst_off};
        s.ctx.dispatch(Kernel::kCopy, bufs, push, (count + 255) / 256);
    };

    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    for (std::uint32_t l = layer_begin; l < layer_end; ++l) {
        const auto& lay = m.layers()[l];
        const std::uint32_t rel = l - geom.layer_base;  // cache's index
        norm_rows(lay.attn_norm, bx, bxb);
        mark(s, metrics::Stage::kNorm);
        if (qkv_cat) {
            const Mat* qkv[] = {&lay.wq, &lay.wk, &lay.wv};
            const VulkanContext::Buffer bufs[] = {s.upload_cat(qkv), bxb,
                                                  bq};
            const std::uint32_t push[] = {R, E, 0, 0, 0, 0, fbits(1.0f), n,
                                          E, R, 0, 0, 0};
            const Kernel k = q8n_variant(s.ctx, Kernel::kMatvecQ8_0N, n);
            dispatch_rows(s.ctx, k, bufs, push, R);
        } else {
            proj(lay.wq, bxb, E, bq, 0, q_dim, false);
            proj(lay.wk, bxb, E, bkv, 0, kv_dim, false);
            proj(lay.wv, bxb, E, bkv, n * kv_dim, kv_dim, false);
        }
        // Where sequence i's q and k rows start, and its V row's
        // distance from its K row.
        const VulkanContext::Buffer bk = qkv_cat ? bq : bkv;
        // q / k / v biases (qwen2), on every sequence's rows at once
        // (i#623): stacked [q | k | v] rows R apart, or one plane each.
        auto bias = [&](std::span<const float> b, VulkanContext::Buffer o,
                        std::uint32_t dim, std::uint32_t off,
                        std::uint32_t stride) {
            const VulkanContext::Buffer bufs[] = {
                s.upload(b.data(), b.size() * 4), o};
            const std::uint32_t push[] = {dim, n, off, stride, 0};
            s.ctx.dispatch(Kernel::kBiasRows, bufs, push,
                           stride_groups(s.ctx,
                                         (std::uint64_t{n} * dim + 255) / 256));
        };
        if (lay.has_qkv_bias()) {
            bias(lay.wq_bias, bq, q_dim, 0, qkv_cat ? R : q_dim);
            bias(lay.wk_bias, bk, kv_dim, qkv_cat ? q_dim : 0,
                 qkv_cat ? R : kv_dim);
            bias(lay.wv_bias, bk, kv_dim,
                 qkv_cat ? q_dim + kv_dim : n * kv_dim,
                 qkv_cat ? R : kv_dim);
        }
        // Per-head q / k RMS norms (qwen3, qwen3moe) before rope: each
        // head's hd floats, in place, one dispatch per sequence and
        // matrix (the heads of a row are hd apart, the rows are not).
        if (lay.has_qk_norm()) {
            auto head_norms = [&](std::span<const float> w,
                                  VulkanContext::Buffer o, std::uint32_t at,
                                  std::uint32_t heads) {
                const VulkanContext::Buffer bufs[] = {
                    o, s.upload(w.data(), w.size() * 4), o};
                const std::uint32_t push[] = {hd, eps_bits, at, at, hd, hd};
                s.ctx.dispatch(Kernel::kRmsNormB, bufs, push, 1, heads);
            };
            for (std::uint32_t i = 0; i < n; ++i) {
                head_norms(lay.attn_q_norm, bq, qkv_cat ? i * R : i * q_dim,
                           H);
                head_norms(lay.attn_k_norm, bk,
                           qkv_cat ? i * R + q_dim : i * kv_dim,
                           hp.n_kv_heads);
            }
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t pos = steps[i].seq->n_tokens;
            const std::uint32_t q_at = qkv_cat ? i * R : i * q_dim;
            const std::uint32_t k_at = qkv_cat ? i * R + q_dim : i * kv_dim;
            const std::uint32_t v_from_k = qkv_cat ? kv_dim : n * kv_dim;
            {
                const VulkanContext::Buffer bufs[] = {bq, divisors};
                const std::uint32_t push[] = {
                    H,         hd, pos, q_at, hd, base_bits,
                    fbits(1.0f), 0, 0};
                s.ctx.dispatch(rope_k, bufs, push, H);
            }
            {
                const VulkanContext::Buffer bufs[] = {bk, divisors};
                const std::uint32_t push[] = {
                    hp.n_kv_heads, hd, pos, k_at, hd, base_bits,
                    fbits(1.0f),   0,  0};
                s.ctx.dispatch(rope_k, bufs, push, hp.n_kv_heads);
            }
            {
                // This sequence's K and V rows into its own block,
                // through its own table.
                const VulkanContext::Buffer bufs[] = {bk, pool,
                                                      s.mtable[i]};
                const std::uint32_t push[] = {
                    kv_dim,       pos,        geom.block_tokens,
                    block_stride, kv_dim,     rel * layer_stride,
                    k_at,         kv_dim,     v_from_k,
                    layer_stride / 2};
                s.ctx.dispatch(Kernel::kKvScatter, bufs, push, 1, 1, 2);
            }
            // Sequence 0's q and output rows sit at offset 0 of the
            // batch planes, so its attention reads and writes them in
            // place; the others go through the scratch rows (copies
            // only, so the math is the same either way).
            const PagedPool pp{pool, s.mtable[i], geom.block_tokens,
                               block_stride, kv_dim, false};
            if (i == 0) {
                rec_attn_gqa(s, pp, bq, s.att, batt, 1, pos, H, group, hd,
                             q_dim, rel * layer_stride, layer_stride / 2);
            } else {
                copy(bq, q_at, s.q, 0, q_dim);
                rec_attn_gqa(s, pp, s.q, s.att, s.attout, 1, pos, H, group,
                             hd, q_dim, rel * layer_stride, layer_stride / 2);
                copy(s.attout, 0, batt, i * q_dim, q_dim);
            }
        }
        proj(lay.wo, batt, q_dim, bx, 0, E, true);
        mark(s, metrics::Stage::kAttention);

        norm_rows(lay.ffn_norm, bx, bxb);
        mark(s, metrics::Stage::kNorm);
        // SwiGLU of width f on the normed rows, added into bx: the dense
        // FFN, or an MoE layer's shared expert.
        auto dense_ffn = [&](const Mat& wg0, const Mat& wu0, const Mat& wd0,
                             std::uint32_t f) {
            Mat wg = wg0, wu = wu0, wd = wd0;
            wg.rows = f;
            wu.rows = f;
            wd.cols = f;
            const auto gt = wg.type;
            if ((gt == gguf::TensorType::kQ8_0 ||
                 gt == gguf::TensorType::kQ4_K) &&
                wu.type == gt && n <= kSmallBatch) {
                // Gate, up and silu_mul in one short-batch dispatch (both
                // dots as matvec_q8_0_n / matvec_q4_k_n computes one).
                const VulkanContext::Buffer bufs[] = {
                    s.upload_w(wg), bxb, bgate, s.upload_w(wu)};
                const std::uint32_t push[] = {f, E, 0, 0, 0, 0, fbits(1.0f),
                                              n, E, f, 0, 0, 0};
                const Kernel k =
                    gt == gguf::TensorType::kQ4_K
                        ? (n <= 2   ? Kernel::kMatvecQ4_KN2Glu
                           : n <= 4 ? Kernel::kMatvecQ4_KN4Glu
                                    : Kernel::kMatvecQ4_KNGlu)
                        : q8n_variant(s.ctx, Kernel::kMatvecQ8_0NGlu, n);
                dispatch_rows(s.ctx, k, bufs, push, f);
            } else {
                proj(wg, bxb, E, bgate, 0, f, false);
                proj(wu, bxb, E, bup, 0, f, false);
                const VulkanContext::Buffer bufs[] = {bgate, bup, bgate};
                const std::uint32_t push[] = {n * f};
                // Capped (silu_mul is grid-stride): a 512-token chunk of
                // an FFN 14336 wide is 114688 groups (i#1685).
                s.ctx.dispatch(
                    Kernel::kSiluMul, bufs, push,
                    stride_groups(s.ctx, (std::uint64_t{n} * f + 63) / 64));
            }
            proj(wd, bgate, f, bx, 0, E, true);
        };
        if (!lay.is_moe()) {
            dense_ffn(lay.w_gate, lay.w_up, lay.w_down, ff);
            mark(s, metrics::Stage::kFfn);
            continue;
        }
        // MoE (i#623): every sequence's row through the routed experts,
        // then the shared expert.
        rec_moe_routed(s, hp, lay, n, bx, bxb, bgate, bup);
        if (hp.n_expert_shared > 0) {
            dense_ffn(lay.gate_shexp, lay.up_shexp, lay.down_shexp,
                      shexp_ff(hp));
        }
        mark(s, metrics::Stage::kMoe);
    }
    if (!last) {
        // A stage before the last hands each residual stream on: no
        // final norm or head, and the seqs do not advance here.
        s.end_batch();
        std::vector<float> hidden_host(std::size_t{n} * E);
        s.ctx.read_buffer(bx, std::as_writable_bytes(std::span(hidden_host)));
        for (std::uint32_t i = 0; i < n; ++i) {
            std::copy_n(hidden_host.begin() + std::size_t{i} * E, E,
                        steps[i].logits.begin());
            s.ctx.note_token();
        }
        if (VulkanContext::tracing()) {
            trace_step(s, "multi", n);
            for (const auto& st : steps) {
                trace_seq(st.seq->n_tokens, st.token, st.logits.first(E));
            }
        }
        return true;
    }
    norm_rows(m.output_norm(), bx, bxb);
    mark(s, metrics::Stage::kNorm);
    // Head rows [row_begin, row_end) of every sequence: a row view of
    // the uploaded head, as vulkan_forward's partial head.
    const Mat& out_w = m.output_weight();
    rec_matmul(s, mat_rows(out_w, row_begin, n_rows), s.upload_w(out_w),
               bxb, blog, MatmulRows{n, 0, E, 0, n_rows}, false,
               std::uint64_t{row_begin} * mat_row_bytes(out_w));
    mark(s, metrics::Stage::kHead);
    s.end_batch();

    std::vector<float> logits_host(std::size_t{n} * n_rows);
    std::vector<float> normed_host(std::size_t{n} * E);
    s.ctx.read_buffer(blog, std::as_writable_bytes(std::span(logits_host)));
    s.ctx.read_buffer(bxb, std::as_writable_bytes(std::span(normed_host)));
    if (VulkanContext::tracing()) {
        trace_step(s, "multi", n);
        for (std::uint32_t i = 0; i < n; ++i) {
            trace_seq(steps[i].seq->n_tokens, steps[i].token,
                      std::span<const float>(logits_host)
                          .subspan(std::size_t{i} * n_rows, n_rows));
        }
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& st = steps[i];
        std::copy_n(logits_host.begin() + std::size_t{i} * n_rows, n_rows,
                    st.logits.begin() + row_begin);
        std::copy_n(normed_host.begin() + std::size_t{i} * E, E,
                    st.normed_out.begin());
        st.seq->n_tokens += 1;
        s.ctx.note_token();
    }
    return true;
}

bool vulkan_forward_multi(const model::TransformerModel& m,
                          std::span<const model::EmbedStep> steps,
                          kv::PagedKvCache& cache, std::uint32_t row_begin,
                          std::uint32_t row_end) {
    return vulkan_forward_multi_layers(m, steps, 0, m.hparams().n_layers,
                                       cache, row_begin, row_end);
}

}  // namespace locus::backend
