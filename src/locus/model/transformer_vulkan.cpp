#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "locus/backend/fallbacks.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/limits.hpp"
#include "locus/backend/vulkan/mem_fit.hpp"
#include "locus/metrics/expert_metrics.hpp"
#include "locus/metrics/moe_stats.hpp"
#include "locus/metrics/stage_metrics.hpp"
#include "locus/model/transformer_vulkan.hpp"
#include "locus/model/transformer_vulkan_impl.hpp"
#include "locus/sys/env.hpp"

namespace locus::backend {

using namespace vkf;
using namespace vkfwd;

namespace vkfwd {

/**
 * @returns Whether a GPU-routed MoE layer's shared experts can ride
 * the routed dispatches (matvec_q8_0_glu_sh_b / _sh_b): all Q8_0,
 * gate / up as wide as the routed expert g, and n_expert_shared
 * slots of n_ff_exp rows each, d being the routed down slice.
 */
bool moe_shared_ok(const model::Hparams& hp,
                   const model::TransformerModel::Layer& lay,
                   const Mat& g, const Mat& d) {
    const auto q8 = gguf::TensorType::kQ8_0;
    const std::uint64_t ff_sh =
        std::uint64_t{hp.n_ff_exp} * hp.n_expert_shared;
    // A gated shared expert (qwen2moe) needs its sigmoid scale; the
    // fused routed + shared kernels have none.
    return hp.n_expert_shared > 0 && hp.n_ff_shexp == 0 &&
           lay.gate_inp_shexp.rows == 0 && g.type == q8 && d.type == q8 &&
           lay.up_exps.expert(0).type == q8 &&
           lay.gate_exps.expert_bytes == lay.up_exps.expert_bytes &&
           lay.gate_shexp.type == q8 && lay.up_shexp.type == q8 &&
           lay.down_shexp.type == q8 && lay.gate_shexp.cols == g.cols &&
           lay.up_shexp.cols == g.cols && lay.gate_shexp.rows >= ff_sh &&
           lay.up_shexp.rows >= ff_sh && lay.down_shexp.cols == ff_sh &&
           lay.down_shexp.rows == d.rows && ff_sh % 32 == 0;
}

/** @returns The shared-expert FFN width (n_ff_shexp when it differs
 * from the routed width: qwen2moe), as the CPU forward uses it. */
std::uint32_t shexp_ff(const model::Hparams& hp) {
    return hp.n_ff_shexp > 0 ? hp.n_ff_shexp
                             : hp.n_ff_exp * hp.n_expert_shared;
}

}  // namespace vkfwd

namespace vkfwd {
// LOCUS_VK_TRACE (i#682): each forward step prints the path it took,
// the batch-invariant state, the weight uploads and evictions since the
// last line, the kernels it dispatched and a hash of each sequence's
// output, so two runs that should agree can be diffed step by step.

/** @returns FNV-1a over v's bytes. */
std::uint64_t trace_hash(std::span<const float> v) {
    std::uint64_t h = 1469598103934665603ull;
    for (const std::byte b : std::as_bytes(v)) {
        h = (h ^ static_cast<std::uint8_t>(b)) * 1099511628211ull;
    }
    return h;
}

/** Prints a decline: `path` hands its n tokens to another path. */
void trace_decline(const char* path, std::uint32_t n, const char* why) {
    if (VulkanContext::tracing()) {
        std::fprintf(stderr, "vk-trace: %s n=%u declined: %s\n", path, n,
                     why);
    }
}

/**
 * Prints the step line of `path` over n tokens: the state, then the
 * pool's misses and evictions and the kernels since the last step line.
 * The caller holds state_mu and prints one trace_seq line per sequence
 * after it.
 */
void trace_step(State& s, const char* path, std::uint32_t n) {
    static std::uint64_t misses = 0, evictions = 0;
    std::fprintf(stderr,
                 "vk-trace: %s n=%u inv=%d misses=%llu evictions=%llu "
                 "kernels=%s\n",
                 path, n, batch_invariant_state(),
                 static_cast<unsigned long long>(s.pool.misses_ - misses),
                 static_cast<unsigned long long>(s.pool.evictions_ -
                                                 evictions),
                 s.ctx.take_traced_kernels().c_str());
    misses = s.pool.misses_;
    evictions = s.pool.evictions_;
}

/** Prints one sequence of a step: its position, token and output. */
void trace_seq(std::uint32_t pos, tok::TokenId token,
               std::span<const float> out) {
    std::fprintf(stderr, "vk-trace:   pos=%u tok=%d out=%016llx\n", pos,
                 static_cast<int>(token),
                 static_cast<unsigned long long>(trace_hash(out)));
}
}  // namespace vkfwd

namespace vkfwd {

static_assert(static_cast<std::size_t>(metrics::Stage::kCount) <=
              GpuMetrics::kStageSlots);

/** Ends stage st of the open batch (its device time, i#391). */
void mark(State& s, metrics::Stage st) {
    s.ctx.mark_stage(static_cast<std::uint32_t>(st));
}

/**
 * Uploads a whole stacked expert tensor (every expert) as one
 * buffer, keyed by the ExpertMat itself: its base pointer is
 * also expert 0's key on the per-expert (CPU-routed) path.
 */
VulkanContext::Buffer upload_experts(
    State& s, const model::TransformerModel::ExpertMat& em,
    std::uint32_t n_expert) {
    const std::uint64_t bytes = em.expert_bytes * n_expert;
    return s.upload_rows(&em, em.base, bytes);
}

/**
 * Whether a MoE layer can route on the GPU (moe_route + batched
 * expert matvecs, no host sync). Needs every expert resident, so
 * not under a LOCUS_GPU_POOL_MB budget, and only when all of the
 * model's expert tensors fit in 80% of the device's available
 * memory (decided once per model, before any is uploaded); not
 * while LOCUS_MOE_STATS wants host-side picks; byte offsets must
 * fit the shaders' uint. LOCUS_VK_CPU_ROUTE=1 forces the
 * host-routed path.
 */
/**
 * Logs, once per reason, that vulkan_forward_batch declined: the
 * caller then prefills one token at a time (i#321). Each decline also
 * counts in the fallback metrics. Called under state_mu.
 * @param why A string literal naming the reason.
 * @returns false, for `return batch_declined(...)`.
 */
bool batch_declined(const char* why) {
    fallback("vulkan", "per_token", why).add();
    // Its own lock: two devices' threads decline at once (i#573).
    static std::mutex mu;
    static std::set<const char*> seen;
    std::lock_guard lk(mu);
    if (seen.insert(why).second) {
        std::fprintf(stderr,
                     "[vulkan] batched prefill off (%s): prompts "
                     "prefill one token at a time\n",
                     why);
    }
    return false;
}

/**
 * LOCUS_VK_KV_CHECK=1 (i#1687, debug): each forward that binds a KV
 * mirror first fills the cache's host copy with 0xFF bytes (NaN), but
 * for blocks a disk load is filling, so a host read that missed its
 * pull reads NaN and the goldens fail. A memset of the pool a forward.
 */
bool kv_check() {
    static const bool on = sys::env_flag("LOCUS_VK_KV_CHECK", false);
    return on;
}

/** @returns Whether m's routed experts fit the device's free memory
 *  (vk::moe_experts_fit), settled at the first call for m and kept
 *  (s.moe_gpu_fits); a misfit prints why the MoE routes on the host.
 *  gpu_route_ok's last check, and host_experts'. */
bool experts_fit(State& s, const model::TransformerModel& m);

bool gpu_route_ok(State& s, const model::TransformerModel& m,
                  const model::TransformerModel::Layer& lay) {
    const auto& hp = m.hparams();
    static const bool forced_cpu = sys::env_flag("LOCUS_VK_CPU_ROUTE", false);
    if (forced_cpu || metrics::MoeStats::enabled()) {
        return false;
    }
    if (s.pool.budget_ == 0) {
        s.pool.init_budget();
    }
    if (s.pool.budget_ != std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    if (hp.n_expert_used > 16 || hp.n_expert_used == 0 ||
        hp.n_group > 32 || hp.n_expert > 512 ||
        (hp.n_group > 1 && hp.n_expert % hp.n_group != 0)) {
        return false;
    }
    // moe_route's bias on the logit (has_bias 2) assumes sigmoid
    // gating (softmax reuses its scores as scratch) and a bias tensor
    // (without one the groups would rank by the gated score, the CPU
    // by the logit): kolibri1's case. Anything else routes on the
    // host.
    if (hp.bias_on_logit &&
        (hp.gating != model::GatingFunc::kSigmoid ||
         lay.exp_probs_b.empty())) {
        return false;
    }
    for (const auto* em : {&lay.gate_exps, &lay.up_exps, &lay.down_exps}) {
        if (batched_kernel(em->base) == Kernel::kCount_ ||
            em->expert_bytes * hp.n_expert >
                std::numeric_limits<std::uint32_t>::max() ||
            !gpu_bytes_fit(em->expert_bytes * hp.n_expert)) {
            return false;  // the stack is one buffer (i#1818)
        }
    }
    return experts_fit(s, m);
}

bool experts_fit(State& s, const model::TransformerModel& m) {
    const auto& hp = m.hparams();
    auto fit = s.moe_gpu_fits.find(&m);
    if (fit == s.moe_gpu_fits.end()) {
        // Experts imported in place (#317: every type but Q8_0's
        // repacked rows) take no device memory of their own, except on
        // Apple: there an imported buffer counts toward the GPU's
        // working set like any other (i#589: Qwen3-Coder's 16 GiB of
        // experts plus a 7.5 GiB KV pool lost the device).
        std::uint64_t copied = 0, imported = 0;
        for (const auto& l : m.layers()) {
            if (!l.is_moe()) {
                continue;
            }
            for (const auto* em : {&l.gate_exps, &l.up_exps, &l.down_exps}) {
                const std::uint64_t b = em->expert_bytes * hp.n_expert;
                if (!s.ctx.host_import() ||
                    em->base.type == gguf::TensorType::kQ8_0) {
                    copied += b;
                } else if (s.ctx.moltenvk()) {
                    imported += b;
                }
            }
        }
        const std::uint64_t experts = copied + imported;
        const std::uint64_t avail = s.ctx.memory_available();
        fit = s.moe_gpu_fits
                  .emplace(&m, !s.moe_misfit_for_test &&
                                   vk::moe_experts_fit(copied, imported,
                                                       avail))
                  .first;
        if (!fit->second) {
            std::fprintf(stderr,
                         "[vulkan] MoE experts (%llu MB) do not fit the "
                         "available device memory (%llu MB): routing "
                         "on the host (a smaller --ctx or --kv-type "
                         "f16 frees room)\n",
                         static_cast<unsigned long long>(experts >> 20),
                         static_cast<unsigned long long>(avail >> 20));
        }
    }
    return fit->second;
}

/** @returns Whether the host-routed decode computes the picked experts
 *  on the CPU (i#1174): they do not fit the device (experts_fit, which
 *  settles the verdict here when gpu_route_ok returned before reaching
 *  it: a pool budget, no batched kernel, a bias the GPU router lacks,
 *  i#1178), and LOCUS_VK_HOST_EXPERTS is not "0". */
bool host_experts(State& s, const model::TransformerModel& m) {
    static const bool off = !sys::env_flag("LOCUS_VK_HOST_EXPERTS", true);
    return !off && !experts_fit(s, m);
}

/** @returns The CPU backend host_experts' picks run on: the best CPU
 *  variant (registry order puts every CPU one before the GPUs), or
 *  scalar when that one cannot run beside the GPU forward. */
const backend::Backend& host_cpu_backend() {
    static const backend::Backend* const b = [] {
        const backend::Backend* best = &backend::best_backend();
        if (best->ops.self_parallel || !best->ops.mt_safe) {
            best = backend::find_backend("scalar");
        }
        return best;
    }();
    return *b;
}

/** @returns true when every layer has the attention shape the GPU
 * forward implements and every weight it reads has a matvec kernel
 * (fused wkv_b goes through the F32-dequant path). */
bool gpu_weights_ok(const model::TransformerModel& m) {
    const auto& hp = m.hparams();
    // A pipeline stage's slice loads only its layers [layer_begin(),
    // layer_end()) (i#29), and the head only on the last stage; the
    // embedding is read on the host. Check what the slice will run.
    const bool mla = hp.arch == model::Arch::kDeepseek2;
    for (std::uint32_t i = m.layer_begin(); i < m.layer_end(); ++i) {
        const auto& l = m.layers()[i];
        // The full GPU forward implements the llama / deepseek2
        // attention plus per-head q/k norms (qwen3moe); q/k/v biases
        // (qwen2moe) and any other extra take the CPU path.
        // q / k / v biases (qwen2moe) are added after the
        // projections; a lone q or k norm is not a known arch.
        if (l.attn_q_norm.empty() != l.attn_k_norm.empty()) {
            return false;
        }
        // Outside MLA it reads separate q, k and v projections of the
        // GQA shapes; anything else (dbrx's fused qkv held in wq, wk
        // and wv empty) is declined rather than admitted by omission.
        if (!mla && !l.has_separate_qkv(hp)) {
            return false;
        }
        if (matvec_kernel(l.wo) == Kernel::kCount_ ||
            !gpu_weight_fits(l.wo)) {
            return false;
        }
        // A kernel for the type, and a buffer within the binding limit
        // (i#1818). The routed experts of a tensor are one stacked
        // buffer (upload_experts: expert_bytes x n_expert).
        auto ok = [](const Mat& w) {
            return w.rows == 0 ||
                   (matvec_kernel(w) != Kernel::kCount_ &&
                    gpu_weight_fits(w));
        };
        for (const auto* em : {&l.gate_exps, &l.up_exps, &l.down_exps}) {
            if (em->base.rows != 0 &&
                !gpu_bytes_fit(em->expert_bytes * hp.n_expert)) {
                return false;
            }
        }
        if (!ok(l.wq) || !ok(l.wq_a) || !ok(l.wq_b) ||
            !ok(l.wk) || !ok(l.wv) || !ok(l.w_gate) ||
            !ok(l.w_up) || !ok(l.w_down) || !ok(l.gate_inp) ||
            !ok(l.gate_exps.base) || !ok(l.up_exps.base) ||
            !ok(l.down_exps.base) || !ok(l.gate_shexp) ||
            !ok(l.up_shexp) || !ok(l.down_shexp) ||
            !ok(l.wkv_a) || !ok(l.wk_b) || !ok(l.wv_b)) {
            return false;
        }
    }
    // A head past the limit (a 0.5 to 1B model's on llvmpipe) runs in
    // row slices (i#1845); the layer weights above must fit whole.
    const Mat& head = m.output_weight();
    return m.layer_end() != hp.n_layers ||
           (matvec_kernel(head) != Kernel::kCount_ &&
            (gpu_weight_fits(head) || gpu_weight_slices(head)));
}

KvGeom kv_geom(const kv::PagedKvCache& cache) {
    const auto& geom = cache.geometry();
    KvGeom g;
    g.block_tokens = geom.block_tokens;
    g.kv_dim = geom.kv_dim;
    g.layer_base = geom.layer_base;
    g.layer_stride = geom.block_tokens * geom.kv_dim * 2;
    g.block_stride = geom.n_layers * g.layer_stride;
    // F16 keeps the F32 pool layout (the strides above count halves);
    // only Q8 / Q4 take the block-codec byte layout.
    g.f16 = geom.kv_type == kv::KvType::kF16;
    g.qblk = cache.quantized() && !g.f16;
    if (g.qblk) {
        g.q_row_b = static_cast<std::uint32_t>(cache.q_row_bytes());
        g.q_layer_b = static_cast<std::uint32_t>(cache.q_layer_stride());
        g.q_block_b = static_cast<std::uint32_t>(cache.q_block_stride());
    }
    g.kv_code = geom.kv_type == kv::KvType::kQ8 ? 1u : 2u;
    return g;
}

void rec_kv_store(State& s, const KvGeom& g, VulkanContext::Buffer pool,
                  VulkanContext::Buffer table, std::uint32_t rel,
                  std::uint32_t pos0, std::uint32_t n, const KvSrc& src,
                  KvPlane which) {
    const bool both = which == KvPlane::kKV;
    const VulkanContext::Buffer bufs[] = {src.buf, pool, table};
    const std::uint32_t push[] = {
        src.width,
        pos0,
        g.block_tokens,
        g.block_stride,
        g.kv_dim,
        g.layer_off(rel) + (which == KvPlane::kV ? g.v_plane() : 0),
        src.off,
        src.stride,
        both ? src.plane : 0,
        both ? g.v_plane() : 0};
    rec_kv_scatter(s, g.f16, bufs, push, n, both ? 2 : 1);
}

void rec_kv_store_q(State& s, const KvGeom& g, VulkanContext::Buffer src,
                    VulkanContext::Buffer pool, std::uint32_t block,
                    std::uint32_t rel, std::uint32_t in_block, bool v) {
    const std::uint32_t dst =
        g.q_row_off(block, rel, in_block) + (v ? g.q_v_plane() : 0);
    const VulkanContext::Buffer bufs[] = {src, pool};
    const std::uint32_t push[] = {g.kv_dim, dst, g.kv_code, 0};
    s.ctx.dispatch(Kernel::kKvStoreQ, bufs, push, 1);
}

void rec_kv_store_qb(State& s, const KvGeom& g, VulkanContext::Buffer src,
                     VulkanContext::Buffer pool, VulkanContext::Buffer table,
                     std::uint32_t rel, std::uint32_t pos0, std::uint32_t n,
                     bool v) {
    const std::uint32_t off =
        g.q_layer_off(rel) + (v ? g.q_v_plane() : 0);
    const VulkanContext::Buffer bufs[] = {src, pool, table};
    const std::uint32_t push[] = {
        g.kv_dim,    g.kv_code, pos0, g.block_tokens,
        g.q_block_b, g.q_row_b, off,  0,
        0,           g.kv_dim,  0};
    s.ctx.dispatch(Kernel::kKvStoreQB, bufs, push, 1, n);
}

PagedPool paged_pool(const KvGeom& g, VulkanContext::Buffer pool,
                     VulkanContext::Buffer table) {
    return PagedPool{pool, table, g.block_tokens, g.block_stride, g.kv_dim,
                     g.f16};
}

GqaShape gqa_shape(const model::Hparams& hp) {
    GqaShape sh;
    sh.heads = hp.n_heads;
    sh.group = hp.n_kv_heads > 0 ? hp.n_heads / hp.n_kv_heads : 1;
    sh.hd = hp.head_dim;
    sh.q_dim = hp.n_heads * hp.head_dim;
    return sh;
}

std::uint32_t attn_window(const model::Hparams& hp, std::uint32_t l) {
    return hp.swa_window > 0 && hp.swa_layers[l] ? hp.swa_window : 0;
}

void rec_attn_gqa_layer(State& s, const KvGeom& g, const PagedPool& pp,
                        const GqaShape& sh, const AttnIo& io,
                        std::uint32_t rel, std::uint32_t window) {
    rec_attn_gqa(s, pp, io.q, io.scores, io.out, io.n, io.base, sh.heads,
                 sh.group, sh.hd, sh.q_dim, g.layer_off(rel), g.v_plane(),
                 window);
}

void rec_attn_q_layer(State& s, const KvGeom& g, const PagedPool& pp,
                      const GqaShape& sh, const AttnIo& io,
                      std::uint32_t rel, std::uint32_t q_stride) {
    const std::uint32_t n_pos = io.base + io.n;
    // attn_block returns 1 for one query: decode's single dispatch.
    const std::uint32_t mb =
        attn_block(io.n, sh.heads, n_pos, s.ctx.max_storage_range());
    for (std::uint32_t t0 = 0; t0 < io.n; t0 += mb) {
        const std::uint32_t mq = std::min(mb, io.n - t0);
        const VulkanContext::Buffer bufs[] = {io.q, pp.pool, pp.table,
                                              io.scores, io.out};
        const std::uint32_t push[] = {
            sh.heads,         sh.group,
            sh.hd,            g.kv_dim,
            io.base + t0 + 1, g.block_tokens,
            g.q_block_b,      g.q_layer_off(rel),
            g.q_v_plane(),    g.q_row_b,
            g.kv_code,        q_stride,
            n_pos,            t0 * sh.q_dim};
        s.ctx.dispatch(Kernel::kAttnPagedQ, bufs, push, sh.heads, mq);
    }
}

void rec_attn_mla_layer(State& s, const KvGeom& g, const PagedPool& pp,
                        const model::Hparams& hp, const AttnIo& io,
                        VulkanContext::Buffer q_abs, std::uint32_t rel) {
    rec_attn_mla(s, pp, io.q, q_abs, io.scores, io.out, io.n, io.base,
                 hp.n_heads, hp.kv_lora_rank, hp.qk_nope_dim, hp.qk_rope_dim,
                 g.layer_off(rel), hp.kq_scale);
}

void rec_norm_rows(State& s, std::span<const float> w,
                   VulkanContext::Buffer in, VulkanContext::Buffer out,
                   std::uint32_t eps_bits, const NormRows& r) {
    const VulkanContext::Buffer bufs[] = {
        in, s.upload(w.data(), w.size() * 4), out};
    const std::uint32_t push[] = {r.width,  eps_bits,    r.out_off,
                                  r.in_off, r.in_stride, r.out_stride};
    s.ctx.dispatch(Kernel::kRmsNormB, bufs, push, 1, r.rows);
}

void rec_bias_rows(State& s, std::span<const float> b,
                   VulkanContext::Buffer o, std::uint32_t dim,
                   std::uint32_t n, std::uint32_t off, std::uint32_t stride) {
    const VulkanContext::Buffer bufs[] = {s.upload(b.data(), b.size() * 4),
                                          o};
    const std::uint32_t push[] = {dim, n, off, stride, 0};
    s.ctx.dispatch(Kernel::kBiasRows, bufs, push,
                   stride_groups(s.ctx,
                                 (std::uint64_t{n} * dim + 255) / 256));
}

YarnBits yarn_bits(const model::Hparams& hp, bool mla) {
    float corr_lo = 0.0f, corr_hi = 0.0f;
    if (mla) {
        yarn_corr_range(hp.qk_rope_dim, hp.rope_freq_base, hp.yarn,
                        corr_lo, corr_hi);
    }
    return {fbits(hp.yarn.freq_scale), fbits(corr_lo), fbits(corr_hi)};
}

LayerRope layer_rope(const model::Hparams& hp, std::uint32_t l) {
    // Sliding-window archs (kolibri1; hp.swa_layers): a sliding layer
    // ropes at rope_freq_base_swa, a global layer does not rope.
    const bool swa_l = hp.swa_window > 0 && hp.swa_layers[l];
    LayerRope r;
    r.on = !(hp.swa_window > 0 && !swa_l);
    r.base_bits =
        fbits(swa_l ? hp.rope_freq_base_swa : hp.rope_freq_base);
    return r;
}

void rec_rope(State& s, bool neox, VulkanContext::Buffer buf,
              VulkanContext::Buffer divisors, const RopeSpec& r,
              std::uint32_t pos) {
    const VulkanContext::Buffer bufs[] = {buf, divisors};
    const std::uint32_t push[] = {r.heads,     r.dim,       pos,
                                  r.off,       r.stride,    r.base_bits,
                                  r.yarn.fs,   r.yarn.lo,   r.yarn.hi};
    s.ctx.dispatch(neox ? Kernel::kRopeNeox : Kernel::kRope, bufs, push,
                   r.heads);
}

void rec_rope_rows(State& s, bool neox, VulkanContext::Buffer buf,
                   VulkanContext::Buffer divisors, const RopeSpec& r,
                   std::uint32_t pos0, std::uint32_t row_stride,
                   std::uint32_t n) {
    const VulkanContext::Buffer bufs[] = {buf, divisors};
    const std::uint32_t push[] = {r.heads,   r.dim,     pos0,
                                  r.off,     r.stride,  r.base_bits,
                                  r.yarn.fs, r.yarn.lo, r.yarn.hi,
                                  row_stride};
    s.ctx.dispatch(neox ? Kernel::kRopeNeoxB : Kernel::kRopeB, bufs, push,
                   r.heads, n);
}

void rec_silu_mul(State& s, VulkanContext::Buffer gate,
                  VulkanContext::Buffer up, std::uint64_t count,
                  bool capped) {
    const VulkanContext::Buffer bufs[] = {gate, up, gate};
    const std::uint32_t push[] = {static_cast<std::uint32_t>(count)};
    const std::uint64_t groups = (count + 63) / 64;
    s.ctx.dispatch(Kernel::kSiluMul, bufs, push,
                   capped ? stride_groups(s.ctx, groups)
                          : static_cast<std::uint32_t>(groups));
}

void rec_silu_mul_sg(State& s, VulkanContext::Buffer gate,
                     VulkanContext::Buffer up, VulkanContext::Buffer logit,
                     std::uint64_t count, std::uint32_t ff, bool capped) {
    const VulkanContext::Buffer bufs[] = {gate, up, gate, logit};
    const std::uint32_t push[] = {static_cast<std::uint32_t>(count), ff};
    const std::uint64_t groups = (count + 63) / 64;
    s.ctx.dispatch(Kernel::kSiluMulSg, bufs, push,
                   capped ? stride_groups(s.ctx, groups)
                          : static_cast<std::uint32_t>(groups));
}

/**
 * Records the copy of count floats from src to dst (copy.comp, one
 * element an invocation).
 * @param s The device state.
 * @param src The source buffer, from offset 0.
 * @param dst The destination buffer, from offset 0.
 * @param count The float count.
 */
static void rec_copy(State& s, VulkanContext::Buffer src,
                     VulkanContext::Buffer dst, std::uint32_t count) {
    const VulkanContext::Buffer bufs[] = {src, dst};
    const std::uint32_t push[] = {count, 0, 0};
    // Not capped: copy.comp has no grid stride, so a cap of 65535
    // groups dropped every element past 16.7 M; dispatch() refuses
    // such a grid instead (i#1685).
    s.ctx.dispatch(Kernel::kCopy, bufs, push, (count + 255) / 256);
}

void rec_save_clear(State& s, VulkanContext::Buffer x,
                    VulkanContext::Buffer res, VulkanContext::Buffer zeros,
                    std::uint32_t count) {
    rec_copy(s, x, res, count);
    rec_copy(s, zeros, x, count);
}

const Mat* shexp_gate(const model::TransformerModel::Layer& lay) {
    return lay.gate_inp_shexp.rows > 0 ? &lay.gate_inp_shexp : nullptr;
}

ExpertMats expert_mats(const model::TransformerModel::Layer& lay,
                       std::uint32_t ff) {
    ExpertMats e{lay.gate_exps.expert(0), lay.up_exps.expert(0),
                 lay.down_exps.expert(0)};
    e.g.rows = ff;
    e.u.rows = ff;
    e.d.cols = ff;
    return e;
}

/**
 * Records moe_route (one token) or moe_route_b (rows): the push
 * constants both share, then the batched form's two row strides.
 * @param s The device state.
 * @param hp The model's hyperparameters.
 * @param lay The MoE layer.
 * @param router The router logits.
 * @param route The picks.
 * @param splits The partial-logit planes.
 * @param n The row count, or 0 for moe_route's one token.
 */
static void rec_route(State& s, const model::Hparams& hp,
                      const model::TransformerModel::Layer& lay,
                      VulkanContext::Buffer router,
                      VulkanContext::Buffer route, std::uint32_t splits,
                      std::uint32_t n) {
    const bool has_bias = !lay.exp_probs_b.empty();
    const VulkanContext::Buffer bufs[] = {
        router,
        has_bias ? s.upload(lay.exp_probs_b.data(),
                            lay.exp_probs_b.size() * 4)
                 : router,
        route};
    const std::uint32_t push[] = {
        hp.n_expert,
        hp.n_expert_used,
        hp.gating == model::GatingFunc::kSigmoid ? 1u : 0u,
        has_bias ? (hp.bias_on_logit ? 2u : 1u) : 0u,
        hp.n_group,
        hp.n_group_used,
        hp.expert_weights_norm ? 1u : 0u,
        fbits(hp.expert_weights_scale),
        splits,
        2 * hp.n_expert,
        2 * hp.n_expert_used};
    if (n == 0) {
        s.ctx.dispatch(Kernel::kMoeRoute, bufs, std::span(push).first(9),
                       1);
    } else {
        s.ctx.dispatch(Kernel::kMoeRouteB, bufs, push, 1, n);
    }
}

void rec_moe_route(State& s, const model::Hparams& hp,
                   const model::TransformerModel::Layer& lay,
                   VulkanContext::Buffer router, VulkanContext::Buffer route,
                   std::uint32_t splits) {
    rec_route(s, hp, lay, router, route, splits, 0);
}

void rec_moe_route_rows(State& s, const model::Hparams& hp,
                        const model::TransformerModel::Layer& lay,
                        VulkanContext::Buffer router,
                        VulkanContext::Buffer route, std::uint32_t n) {
    rec_route(s, hp, lay, router, route, 1, n);
}

void rec_ffn_rows(State& s, const model::Hparams& hp, const FfnRows& io,
                  const Mat& wg, const Mat& wu, const Mat& wd,
                  std::uint32_t ff, const Mat* sh_gate) {
    using C = State::Chunk;
    const std::uint32_t E = hp.n_embd;
    const std::uint32_t n = io.n;
    Mat g2 = wg, u2 = wu, d2 = wd;
    g2.rows = ff;
    u2.rows = ff;
    d2.cols = ff;
    const auto gt = g2.type;
    if (io.short_glu &&
        (gt == gguf::TensorType::kQ8_0 || gt == gguf::TensorType::kQ4_K) &&
        u2.type == gt && n <= kSmallBatch) {
        // Gate, up and silu_mul in one short-batch dispatch (both dots
        // as matvec_q8_0_n / matvec_q4_k_n computes one).
        const VulkanContext::Buffer bufs[] = {s.upload_w(g2), io.xb,
                                              io.gate, s.upload_w(u2)};
        const std::uint32_t push[] = {ff, E, 0, 0, 0, 0, fbits(1.0f),
                                      n,  E, ff, 0, 0, 0};
        const Kernel k =
            gt == gguf::TensorType::kQ4_K
                ? (n <= 2   ? Kernel::kMatvecQ4_KN2Glu
                   : n <= 4 ? Kernel::kMatvecQ4_KN4Glu
                            : Kernel::kMatvecQ4_KNGlu)
                : q8n_variant(s.ctx, Kernel::kMatvecQ8_0NGlu, n);
        dispatch_rows(s.ctx, k, bufs, push, ff);
    } else {
        const MatmulRows in{n, 0, E, 0, ff};
        rec_matmul(s, g2, s.upload_w(g2), io.xb, io.gate, in, false);
        rec_matmul(s, u2, s.upload_w(u2), io.xb, io.up, in, false);
        if (sh_gate != nullptr) {
            // One logit per token, in the router buffer (free once
            // routing is done).
            const auto blogit = s.chunk_buf(
                C::kCRouter, std::size_t{n} * 2 * hp.n_expert);
            rec_matmul(s, *sh_gate, s.upload_w(*sh_gate), io.xb, blogit,
                       MatmulRows{n, 0, E, 0, 1}, false);
            rec_silu_mul_sg(s, io.gate, io.up, blogit, std::uint64_t{n} * ff,
                            ff, true);
        } else {
            // Capped (silu_mul is grid-stride): a 512-token chunk of an
            // FFN 14336 wide is 114688 groups (i#1685).
            rec_silu_mul(s, io.gate, io.up, std::uint64_t{n} * ff, true);
        }
    }
    rec_matmul(s, d2, s.upload_w(io.down_stored ? wd : d2), io.gate, io.x,
               MatmulRows{n, 0, ff, 0, E}, true);
}

void rec_moe_rows(State& s, const model::Hparams& hp,
                  const model::TransformerModel::Layer& lay,
                  const FfnRows& io) {
    rec_moe_routed(s, hp, lay, io.n, io.x, io.xb, io.gate, io.up);
    if (hp.n_expert_shared > 0) {
        rec_ffn_rows(s, hp, io, lay.gate_shexp, lay.up_shexp,
                     lay.down_shexp, shexp_ff(hp), shexp_gate(lay));
    }
}

/**
 * Tells if the one-token Q8 / Q4 KV branch cannot run the model. That
 * branch skips the K / V biases, ropes K with interleaved pairs only
 * and has no K norm.
 * @param m the model.
 * @returns true for neox rope, or any layer with a qk norm or a q / k /
 *     v bias.
 */
bool qblk_unsupported(const model::TransformerModel& m) {
    return m.hparams().rope_neox ||
           std::ranges::any_of(m.layers(), [](const auto& l) {
               return l.has_qk_norm() || l.has_qkv_bias();
           });
}

}  // namespace vkfwd

bool vulkan_hparams_supported(const model::Hparams& hp) {
    // rmsnorm only (no LayerNorm: dbrx). DSA indexer models: the
    // 704-float cache row and the top-k selection are CPU-only for
    // now. The attention kernels stage per-head slices in a fixed
    // shared array (vk::kAttnPartMax floats): wider heads, or a
    // larger MLA latent rank, would overrun it.
    // Archs with their own layer body (muse-spark) run on the CPU
    // single-token forward only, unless the GPU forward implements it
    // (custom_layer_gpu: kolibri1). Sliding layers rope at their own
    // base; the window needs the decode kernels' first position.
    // The embedding, residual and logit scales (granite): the Vulkan
    // forwards apply none of them, so such a model runs per op.
    const bool mla = hp.arch == model::Arch::kDeepseek2;
    return (!hp.custom_layer || hp.custom_layer_gpu) &&
           hp.gpu_scales_why_not() == nullptr && hp.logit_scale == 1.0f &&
           hp.final_logit_softcap == 0.0f &&
           (hp.swa_window == 0 || hp.swa_layers.size() == hp.n_layers) &&
           hp.norm_type == model::NormType::kRmsNorm &&
           hp.idx_top_k == 0 && vk::attn_width_fits(hp.head_dim) &&
           (!mla || vk::attn_width_fits(hp.kv_lora_rank));
}

bool vulkan_forward_supported(const model::TransformerModel& m) {
    // Experts on another host (i#1185): only the host forward's moe_ffn
    // and moe_ffn_batch send their picks, so the GPU forwards (single,
    // batched, multi-
    // sequence: all ask here) decline the model, as Metal's does; it
    // then runs per op, its matvecs still on the GPU.
    return vulkan_hparams_supported(m.hparams()) &&
           !m.has_remote_experts() && gpu_weights_ok(m);
}

bool vulkan_moe_gpu_route(const model::TransformerModel& m) {
    if (m.hparams().n_expert == 0 || !vulkan_backend_usable()) {
        return false;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    bool any = false;
    for (const auto& lay : m.layers()) {
        if (lay.is_moe() && gpu_route_ok(s, m, lay)) {
            any = true;
        }
    }
    return any;
}

bool vulkan_moe_host_cpu_picks(const model::TransformerModel& m) {
    if (m.hparams().n_expert == 0 || !vulkan_backend_usable()) {
        return false;
    }
    std::lock_guard lk(state_mu());
    State& s = state();
    for (const auto& lay : m.layers()) {
        if (lay.is_moe() && !gpu_route_ok(s, m, lay) && host_experts(s, m)) {
            return true;
        }
    }
    return false;
}

namespace vkfwd {
// The decline checks the three GPU forwards share, then one predicate
// per forward built from them. Each predicate returns the first reason
// in the order its forward has always checked them.

/**
 * @param why The reason, as the fallback counter or trace names it.
 * @param trace Decode's trace text, or nullptr for no trace line.
 * @returns A decline that the forward counts or traces.
 */
Decline declined(const char* why, const char* trace = nullptr) {
    Decline d;
    d.why = why;
    d.trace = trace;
    return d;
}

/**
 * @param why The name of the check; the forward prints and counts
 *     nothing.
 * @returns A quiet decline.
 */
Decline declined_quiet(const char* why) {
    Decline d;
    d.why = why;
    d.quiet = true;
    return d;
}

/**
 * @param cache A KV cache.
 * @returns The key of the cache's pool in State::kv_pools: the byte
 *     pool of a quantized cache (F16, Q8, Q4), else the float pool.
 */
const void* kv_pool_key(const kv::PagedKvCache& cache) {
    return cache.quantized() ? static_cast<const void*>(cache.qpool_data())
                             : static_cast<const void*>(cache.pool_data());
}

/**
 * @param s The device state.
 * @param cache A KV cache.
 * @returns Whether the cache's pool is mapped on this device.
 */
bool kv_pool_gpu_mapped(const State& s, const kv::PagedKvCache& cache) {
    return s.kv_pools.contains(kv_pool_key(cache));
}

/**
 * @param cache A KV cache.
 * @returns Whether the cache is Q8 or Q4 (the block-codec pool; F16
 *     keeps the float layout).
 */
bool qblk_cache(const kv::PagedKvCache& cache) {
    return cache.quantized() &&
           cache.geometry().kv_type != kv::KvType::kF16;
}

/**
 * @param hp The model's hyperparameters.
 * @returns Whether the model caches one MLA latent row (deepseek2).
 */
bool mla_model(const model::Hparams& hp) {
    return hp.arch == model::Arch::kDeepseek2;
}

/**
 * @param lay A MoE layer.
 * @returns Whether its gate, up and down experts each have an
 *     id-matmul kernel (the batched expert path).
 */
bool expert_matmuls_ok(const model::TransformerModel::Layer& lay) {
    return matmul_id_kernel(lay.gate_exps.base) != Kernel::kCount_ &&
           matmul_id_kernel(lay.up_exps.base) != Kernel::kCount_ &&
           matmul_id_kernel(lay.down_exps.base) != Kernel::kCount_;
}

/**
 * @param m The model.
 * @param cache Its KV cache.
 * @returns Whether both hold every layer (not a pipeline stage's
 *     slice).
 */
bool whole_model(const model::TransformerModel& m,
                 const kv::PagedKvCache& cache) {
    const auto& hp = m.hparams();
    const auto& geom = cache.geometry();
    return geom.layer_base == 0 && geom.n_layers == hp.n_layers &&
           m.layer_begin() == 0 && m.layer_end() == hp.n_layers;
}

/**
 * The quantized-cache rules of one path. Decode reads Q8 / Q4 with no
 * window and no MLA; multi reads only an F32 cache; batch adds a 4 B
 * row rule and a y group limit.
 * @param p The path.
 * @param s The device state (batch's y group limit).
 * @param hp The model's hyperparameters.
 * @param cache The KV cache.
 * @param n The token or sequence count.
 * @returns The path's reason, or nullptr when the cache can run there.
 */
const char* qcache_decline(VkPath p, const State& s,
                           const model::Hparams& hp,
                           const kv::PagedKvCache& cache, std::uint32_t n) {
    const bool qblk = qblk_cache(cache);
    switch (p) {
        case VkPath::kDecode:
            // attn_paged_q reads from position 0: no window there.
            if (qblk && hp.swa_window > 0) {
                return "sliding window with a Q8 or Q4 KV cache";
            }
            // MLA caches a single latent row (no separate K/V); its
            // Q8/Q4 read is a #45 follow-up.
            if (qblk && mla_model(hp)) {
                return "MLA with a Q8 or Q4 KV cache";
            }
            return nullptr;
        case VkPath::kMulti:
            return cache.quantized() ? "batch size, cache or model unsupported"
                                     : nullptr;
        case VkPath::kBatch:
            if (qblk && mla_model(hp)) {
                return "quantized KV cache with MLA";
            }
            // attn_paged_q attends every position: no sliding window.
            if (qblk && hp.swa_window > 0) {
                return "quantized KV cache with a sliding window";
            }
            // Two rows of one block would share a uint word of the pool.
            if (qblk && cache.q_row_bytes() % 4 != 0) {
                return "quantized KV row not a multiple of 4 B";
            }
            if (qblk && n > s.ctx.max_groups()[1]) {
                return "chunk past the y group limit";
            }
            return nullptr;
    }
    return nullptr;
}

/**
 * The one-token forward's decline predicate (vulkan_forward_layers).
 * Its reasons go to the fallback counter (vulkan, per_op); the first
 * two also print a trace line.
 * @param s The device state.
 * @param m The model.
 * @param cache The KV cache.
 * @returns The first failing reason, or none.
 */
Decline decode_decline(const State& s, const model::TransformerModel& m,
                       const kv::PagedKvCache& cache) {
    if (!kv_pool_gpu_mapped(s, cache)) {
        return declined(kPoolUnmapped, kPoolUnmapped);
    }
    if (!vulkan_forward_supported(m)) {
        return declined("model shape or weight type unsupported",
                        "model unsupported");
    }
    if (const char* q = qcache_decline(VkPath::kDecode, s, m.hparams(),
                                       cache, 1)) {
        return declined(q);
    }
    // The Q8/Q4 KV store path norms and ropes K inside the store:
    // interleaved pairs only, no per-head norm.
    if (qblk_cache(cache) && qblk_unsupported(m)) {
        Decline d = declined("Q8 or Q4 KV cache with neox rope or qk norm");
        d.late = true;
        return d;
    }
    return {};
}

/**
 * The multi-sequence forward's decline predicate
 * (vulkan_forward_multi_layers). Its reasons go to the trace line.
 * @param s The device state.
 * @param m The model.
 * @param cache The KV cache.
 * @param n The sequence count.
 * @param layer_begin The first layer to run.
 * @param layer_end One past the last (a valid range of the slice).
 * @returns The first failing reason, or none.
 */
Decline multi_decline(State& s, const model::TransformerModel& m,
                      const kv::PagedKvCache& cache, std::uint32_t n,
                      std::uint32_t layer_begin, std::uint32_t layer_end) {
    const auto& hp = m.hparams();
    const bool last = layer_end == hp.n_layers;
    // The layers this call runs (a stage's slice loads only these).
    const auto run =
        std::span(m.layers()).subspan(layer_begin, layer_end - layer_begin);
    if (run.empty()) {
        // Nothing to run (and no first layer to read).
        return declined_quiet("no layer to run");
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
        return declined("lone K-quant sequence, device default");
    }
    constexpr const char* kUnsupported =
        "batch size, cache or model unsupported";
    if (n == 0 || n > State::kMultiMax || n > kSmallBatch) {
        return declined(kUnsupported);
    }
    if (const char* q = qcache_decline(VkPath::kMulti, s, hp, cache, n)) {
        return declined(q);
    }
    if (mla_model(hp) ||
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
            // a shared expert through the dense FFN, ungated only
            // (qwen2moe's sigmoid-gated one stays per sequence).
            return hp.n_expert_shared > 0 &&
                   (l.gate_inp_shexp.rows > 0 || !short_ok(l.gate_shexp) ||
                    !short_ok(l.up_shexp) || !short_ok(l.down_shexp));
        })) {
        return declined(kUnsupported);
    }
    // The routed experts need GPU routing (all experts resident) and an
    // id-matmul for their weight types, as vulkan_forward_batch's.
    for (const auto& lay : run) {
        if (lay.is_moe() &&
            (!gpu_route_ok(s, m, lay) || !expert_matmuls_ok(lay))) {
            return declined("MoE experts not GPU-routed");
        }
    }
    if (!kv_pool_gpu_mapped(s, cache)) {
        return declined(kPoolUnmapped);
    }
    return {};
}

/**
 * The batched prefill's decline predicate (vulkan_forward_batch). Its
 * reasons go to batch_declined, but the quiet ones.
 * @param s The device state.
 * @param m The model.
 * @param cache The KV cache.
 * @param n The chunk's token count.
 * @returns The first failing reason, or none.
 */
Decline batch_decline(State& s, const model::TransformerModel& m,
                      const kv::PagedKvCache& cache, std::uint32_t n) {
    const auto& hp = m.hparams();
    if (hp.custom_layer && !hp.custom_layer_gpu) {
        // muse-spark / deepseek41: their own CPU layer.
        return declined_quiet("custom layer on the CPU");
    }
    if (n == 0 || !vulkan_forward_supported(m)) {
        return declined_quiet("no token or model unsupported");
    }
    if (const char* q = qcache_decline(VkPath::kBatch, s, hp, cache, n)) {
        return declined(q);
    }
    if (!kv_pool_gpu_mapped(s, cache)) {
        return declined(kPoolUnmapped);
    }
    if (mla_model(hp) &&
        cache.geometry().kv_dim != hp.kv_lora_rank + hp.qk_rope_dim) {
        return declined("MLA cache row is not rank + rope");
    }
    // Routed experts need GPU routing (all experts resident) and an
    // id-matmul; moe_group, like moe_route, takes up to 512 experts
    // (gpu_route_ok).
    for (const auto& lay : m.layers()) {
        if (!lay.is_moe()) {
            continue;
        }
        if (!gpu_route_ok(s, m, lay)) {
            return declined("MoE experts routed on the host");
        }
        if (!expert_matmuls_ok(lay)) {
            return declined("no expert matmul for a weight type");
        }
    }
    if (!whole_model(m, cache)) {
        // A stage's slice: whole models only here.
        Decline d = declined_quiet("a stage's slice");
        d.late = true;
        return d;
    }
    return {};
}

/**
 * @param what The calling function, for the message.
 * @throws std::logic_error without a usable Vulkan device: the
 *     decline queries read its state.
 */
void need_device(const char* what) {
    if (!vulkan_backend_usable()) {
        throw std::logic_error(std::string(what) +
                               ": no usable Vulkan device");
    }
}

}  // namespace vkfwd

const char* vulkan_decode_decline(const model::TransformerModel& m,
                                  const kv::PagedKvCache& cache) {
    need_device("vulkan_decode_decline");
    std::lock_guard lk(state_mu());
    return decode_decline(state(), m, cache).why;
}

const char* vulkan_multi_decline(const model::TransformerModel& m,
                                 const kv::PagedKvCache& cache,
                                 std::uint32_t n, std::uint32_t layer_begin,
                                 std::uint32_t layer_end) {
    need_device("vulkan_multi_decline");
    const auto& hp = m.hparams();
    if (layer_begin > layer_end || layer_end > hp.n_layers ||
        layer_begin < m.layer_begin() || layer_end > m.layer_end()) {
        throw std::invalid_argument(
            "vulkan_multi_decline: layer range outside the loaded slice");
    }
    std::lock_guard lk(state_mu());
    return multi_decline(state(), m, cache, n, layer_begin, layer_end).why;
}

const char* vulkan_batch_decline(const model::TransformerModel& m,
                                 const kv::PagedKvCache& cache,
                                 std::uint32_t n) {
    need_device("vulkan_batch_decline");
    std::lock_guard lk(state_mu());
    return batch_decline(state(), m, cache, n).why;
}

bool vulkan_forward_layers(const model::TransformerModel& m,
                           tok::TokenId token,
                           std::span<const float> hidden_in,
                           std::uint32_t layer_begin, std::uint32_t layer_end,
                           kv::PagedKvCache& cache,
                           kv::PagedKvCache::Seq& seq, std::span<float> out,
                           std::uint32_t row_begin, std::uint32_t row_end,
                           std::span<float> normed_out) {
    const auto& hp = m.hparams();
    std::lock_guard lk(state_mu());
    State& s = state();
    if (VulkanContext::tracing()) {
        s.ctx.take_traced_kernels();  // only this step's kernels
    }
    // Each decline hands the token to the host's per-op loop
    // (forward_layers, one matvec_vulkan per weight). A late one waits
    // for the argument checks below, which throw first.
    const Decline dec = decode_decline(s, m, cache);
    const auto decline = [&] {
        fallback("vulkan", "per_op", dec.why).add();
        if (dec.trace != nullptr) {
            trace_decline("single", 1, dec.trace);
        }
        return false;
    };
    if (dec && !dec.late) {
        if (dec.why == kPoolUnmapped) {
            check_pool_device(kv_pool_key(cache));
        }
        return decline();
    }
    const auto pool_it = s.kv_pools.find(kv_pool_key(cache));
    const bool mla = mla_model(hp);

    if (seq.n_tokens >= hp.n_ctx ||
        seq.n_tokens >= cache.capacity(seq)) {
        throw std::invalid_argument("seq capacity not ensured");
    }
    const std::uint32_t pos = seq.n_tokens;
    const auto& geom = cache.geometry();
    const std::uint32_t kv_dim = geom.kv_dim;
    // The pool layout (block stride from the CACHE's layer count, not
    // the model's: under slice-only loading, DESIGN.md R15+, they
    // differ). A stage's cache holds only its slice: the loop runs
    // absolute layer l and indexes the cache at l - layer_base (i#565).
    const KvGeom kg = kv_geom(cache);
    if (layer_begin > layer_end || layer_end > hp.n_layers ||
        layer_begin < geom.layer_base ||
        layer_end > geom.layer_base + geom.n_layers ||
        layer_begin < m.layer_begin() || layer_end > m.layer_end()) {
        throw std::invalid_argument(
            "vulkan_forward_layers: layer range outside the cache or "
            "the loaded slice");
    }
    if (out.size() != (layer_end == hp.n_layers ? hp.n_vocab : hp.n_embd)) {
        throw std::invalid_argument("vulkan_forward_layers: wrong out size");
    }
    const bool f16 = kg.f16;
    const bool qblk = kg.qblk;
    // decode_decline's late reason: a Q8 / Q4 cache with neox rope or a
    // qk norm (qblk_unsupported) stays on the CPU.
    if (dec) {
        return decline();
    }
    // Computed once: the qblk branch below checks it on every layer, as
    // a guard against a model the decline above let through.
    const bool qblk_bad = qblk && qblk_unsupported(m);

    const std::uint32_t rank = hp.kv_lora_rank;
    const std::uint32_t nope = hp.qk_nope_dim;
    const std::uint32_t rope_d = hp.qk_rope_dim;
    const std::uint32_t vd = hp.v_head_dim;
    const std::uint32_t qk = nope + rope_d;

    s.grow(s.x, s.x_n, hp.n_embd);
    const std::uint32_t ff_max =
        std::max({hp.n_ff, hp.n_ff_exp, shexp_ff(hp)});
    s.grow(s.xb, s.xb_n,
           std::max<std::size_t>(hp.n_embd, ff_max));
    // GQA q / attention output: n_heads * head_dim, which exceeds
    // n_embd when head_dim != n_embd / n_heads (qwen3moe).
    const std::size_t gqa_q =
        std::max<std::size_t>(hp.n_embd, std::size_t{hp.n_heads} *
                                             hp.head_dim);
    s.grow(s.q, s.q_n, mla ? std::size_t{hp.n_heads} * qk : gqa_q);
    // The non-MLA quantized-KV path reuses gate/up as F32 scratch
    // for this token's K and V rows (kv_dim elements each), so they
    // must be at least kv_dim wide, not just ff_max. Every real
    // transformer has n_ff >= n_embd >= kv_dim so this is normally
    // just ff_max, but a model with an inverted ratio would
    // otherwise overrun the FFN scratch with a K/V write -- size
    // defensively.
    // GPU-routed MoE keeps all n_expert_used experts' gate/up rows
    // side by side, then the shared experts' (moe_shared_ok).
    const std::size_t ff_kv = std::max<std::size_t>(
        {ff_max, std::size_t{2} * kv_dim,
         std::size_t{hp.n_expert_used + hp.n_expert_shared} *
             hp.n_ff_exp});
    s.grow(s.gate, s.gate_n, ff_kv);
    s.grow(s.up, s.up_n, ff_kv);
    s.grow(s.attout, s.attout_n,
           mla ? std::size_t{hp.n_heads} * vd : gqa_q);
    s.grow(s.att, s.att_n,
           static_cast<std::size_t>(hp.n_heads) * hp.n_ctx);
    s.grow(s.logits, s.logits_n, hp.n_vocab);
    s.grow(s.table, s.table_n, cache.total_blocks());
    if (std::any_of(m.layers().begin() + layer_begin,
                    m.layers().begin() + layer_end, [](const auto& l) {
                        return !l.post_attn_norm.empty() ||
                               !l.post_ffw_norm.empty();
                    })) {
        s.grow(s.res, s.res_n, hp.n_embd);
        if (s.zeros_n < hp.n_embd) {
            s.grow(s.zeros, s.zeros_n, hp.n_embd);
            const std::vector<float> z(s.zeros_n, 0.0f);
            s.ctx.write_buffer(
                s.zeros, std::as_bytes(std::span<const float>(z)));
        }
    }
    if (hp.n_expert > 0) {
        s.grow(s.router, s.router_n, std::size_t{hp.n_expert} * 2);
        s.grow(s.route, s.route_n,
               std::max<std::size_t>(hp.n_expert_used * 2, 1));
    }
    if (mla) {
        s.grow(s.kv_a, s.kv_a_n, rank + rope_d);
        s.grow(s.q_abs, s.q_abs_n,
               static_cast<std::size_t>(hp.n_heads) * rank);
        s.grow(s.latent, s.latent_n,
               static_cast<std::size_t>(hp.n_heads) * rank);
        s.grow(s.q_a, s.q_a_n,
               std::max<std::size_t>(hp.q_lora_rank, 1));
    }

    // CPU side: embedding lookup (or the given input embedding) and
    // this token's block table.
    std::vector<float> x_host(hp.n_embd);
    if (!hidden_in.empty() || layer_begin > 0) {
        // A later stage's residual stream, or at layer 0 the input
        // embedding used instead of the token's row.
        if (hidden_in.size() != hp.n_embd) {
            throw std::invalid_argument(
                "vulkan_forward_layers: hidden_in must be n_embd");
        }
        std::copy(hidden_in.begin(), hidden_in.end(), x_host.begin());
    } else {
        dequant_row(m.embedding(), static_cast<std::uint32_t>(token),
                    x_host);
    }
    s.ctx.write_buffer(
        s.x, std::as_bytes(std::span<const float>(x_host)));
    s.ctx.write_buffer(
        s.table,
        std::as_bytes(std::span<const kv::BlockId>(seq.blocks)));

    const auto pool = pool_it->second.bind();
    if (pool_it->second.mirror.impl != nullptr && kv_check()) {
        cache.poison_host();  // LOCUS_VK_KV_CHECK (i#1687)
    }
    const PagedPool pp = paged_pool(kg, pool, s.table);
    const std::uint32_t eps_bits = fbits(hp.rms_eps);
    const YarnBits yb = yarn_bits(hp, mla);
    const std::uint32_t block = seq.blocks[pos / geom.block_tokens];
    const std::uint32_t in_block = pos % geom.block_tokens;
    const GqaShape sh = gqa_shape(hp);
    // One query token at pos (decode).
    const AttnIo gqa_io{s.q, s.att, s.attout, 1, pos};
    const AttnIo mla_io{s.q, s.att, s.latent, 1, pos};

    // out[out_off..] = rmsnorm(in[0, n)) then in[n, n + tail) as is.
    auto norm = [&](std::span<const float> w,
                    VulkanContext::Buffer in,
                    VulkanContext::Buffer out,
                    std::uint32_t n, std::uint32_t out_off,
                    std::uint32_t tail = 0) {
        const VulkanContext::Buffer bufs[] = {
            in, s.upload(w.data(), w.size() * 4), out};
        const std::uint32_t push[] = {n, eps_bits, out_off, tail};
        s.ctx.dispatch(Kernel::kRmsNorm, bufs, push, 1);
    };
    // x = resid + rmsnorm(in) * w (rmsnorm_res), written into x; in or
    // resid may be x itself.
    auto norm_res = [&](std::span<const float> w,
                        VulkanContext::Buffer in,
                        VulkanContext::Buffer resid) {
        const VulkanContext::Buffer bufs[] = {
            in, s.upload(w.data(), w.size() * 4), s.x, resid};
        const std::uint32_t push[] = {hp.n_embd, eps_bits, 0, 0};
        s.ctx.dispatch(Kernel::kRmsNormRes, bufs, push, 1);
    };
    auto swiglu = [&](const Mat& wg, const Mat& wu, const Mat& wd,
                      std::uint32_t ff, float wgt,
                      std::uint64_t off_g, std::uint64_t off_u,
                      std::uint64_t off_d,
                      VulkanContext::Buffer* whole_g,
                      VulkanContext::Buffer* whole_u,
                      VulkanContext::Buffer* whole_d,
                      const Mat* sh_gate = nullptr) {
        Mat g2 = wg, u2 = wu, d2 = wd;
        g2.rows = ff;
        u2.rows = ff;
        d2.cols = ff;
        if (sh_gate != nullptr) {
            // Gated shared expert (qwen2moe): the activation is also
            // scaled by sigmoid(sh_gate . x), its 1-wide logit (in
            // s.router: routing has consumed it by now).
            rec_matvec(s, *sh_gate, s.xb, s.router, 0, false);
            rec_matvec(s, g2, s.xb, s.gate, 0, false, off_g, 0, 1.0f,
                       whole_g);
            rec_matvec(s, u2, s.xb, s.up, 0, false, off_u, 0, 1.0f,
                       whole_u);
            rec_silu_mul_sg(s, s.gate, s.up, s.router, ff, ff, false);
        } else if (wg.type == wu.type &&
                   (wg.type == gguf::TensorType::kQ8_0 ||
                    wg.type == gguf::TensorType::kQ4_K ||
                    wg.type == gguf::TensorType::kQ3_K) &&
                   wg.cols == wu.cols && off_g == off_u) {
            // Gate, up and silu_mul in one fused dispatch. The up
            // weights bind at 3 (matvec_q8_0_glu) or 4 (matvec_q4_k_glu,
            // i#688, and its Q3_K build, i#173, whose binding 3 is
            // unused: the gate fills it).
            const bool q8 = wg.type == gguf::TensorType::kQ8_0;
            const Kernel k = q8 ? Kernel::kMatvecQ8_0Glu
                             : wg.type == gguf::TensorType::kQ3_K
                                 ? Kernel::kMatvecQ3_KGlu
                                 : Kernel::kMatvecQ4_KGlu;
            const VulkanContext::Buffer gw =
                whole_g != nullptr ? *whole_g : s.upload_w(g2);
            const VulkanContext::Buffer uw =
                whole_u != nullptr ? *whole_u : s.upload_w(u2);
            const VulkanContext::Buffer bufs[] = {
                gw, s.xb, s.gate, q8 ? uw : gw, uw};
            const std::uint32_t push[] = {
                ff, wg.cols, 0, 0, w_off_units(wg, off_g), 0,
                fbits(1.0f)};
            dispatch_rows(s.ctx, k, {bufs, q8 ? 4u : 5u}, push, ff);
        } else {
            rec_matvec(s, g2, s.xb, s.gate, 0, false, off_g, 0, 1.0f,
                       whole_g);
            rec_matvec(s, u2, s.xb, s.up, 0, false, off_u, 0, 1.0f,
                       whole_u);
            rec_silu_mul(s, s.gate, s.up, ff, false);
        }
        rec_matvec(s, d2, s.gate, s.x, 0, true, off_d, 0, wgt,
                   whole_d);
    };

    std::vector<float> xb_host(hp.n_embd);
    std::vector<float> router(hp.n_expert);

    s.ctx.begin_batch();
    State::BatchScope batch_scope{s};
    for (std::uint32_t l = layer_begin; l < layer_end; ++l) {
        const auto& lay = m.layers()[l];
        // The cache's own layer index: a stage holds only its slice.
        const std::uint32_t rel = kg.rel(l);
        const std::uint32_t row_off = kg.row_off(block, rel, in_block);
        // Sliding-window archs (kolibri1; hp.swa_layers): a sliding
        // layer ropes at rope_freq_base_swa and sees the window's last
        // swa_window positions (key t while pos - t < window, as the
        // CPU's), a global layer attends everything with no rope.
        const LayerRope lr = layer_rope(hp, l);
        const bool no_rope = !lr.on;
        const std::uint32_t base_bits = lr.base_bits;
        const std::uint32_t window = attn_window(hp, l);

        norm(lay.attn_norm, s.x, s.xb, hp.n_embd, 0);
        mark(s, metrics::Stage::kNorm);
        if (!mla) {
            const VulkanContext::Buffer divisors =
                s.rope_divisors(m.rope_factors(),
                                hp.head_dim / 2);
            const Mat* qkv[] = {&lay.wq, &lay.wk, &lay.wv};
            const bool fused = !qblk && seg_ok(qkv) &&
                               hp.head_dim % 2 == 0;
            // Q4_K q and k (and v when it is Q4_K too) in one dispatch.
            const std::size_t n_q4k_seg =
                fused || qblk ? 0
                              : q4k_seg_count(lay.wq, lay.wk, lay.wv);
            // The seg epilogue ropes interleaved pairs and has no q/k
            // norm, so NEOX / q-k-norm models (qwen3moe) still stack
            // the projection but norm and rope q and k afterwards.
            const bool qk_norm = lay.has_qk_norm();
            const bool bias = lay.has_qkv_bias();
            // Biases land before rope, so no epilogue rope with them.
            // The Q4_K stacked projection ropes in its epilogue too
            // (i#688).
            const bool epi_rope = (fused || n_q4k_seg > 0) &&
                                  !hp.rope_neox && !qk_norm && !bias &&
                                  !no_rope;
            // q-k-norm models norm and rope q and K in one dispatch,
            // once K has landed (below).
            const bool qk_fused = !epi_rope && qk_norm && !qblk &&
                                  !no_rope &&
                                  hp.head_dim <=
                                      VulkanContext::kQkNormRopeHdMax;
            // Per-head RMS norm in place: `heads` rows of head_dim
            // floats from `off`, each scaled by the same weights.
            auto head_norm = [&](VulkanContext::Buffer buf,
                                 std::uint32_t off, std::uint32_t heads,
                                 std::span<const float> w) {
                rec_norm_rows(s, w, buf, buf, eps_bits,
                              NormRows::heads_at(hp.head_dim, heads, off));
            };
            // q (from 0) or K (from k_at) roped whole heads at pos.
            auto rope_heads = [&](VulkanContext::Buffer buf,
                                  std::uint32_t heads, std::uint32_t off,
                                  bool neox) {
                rec_rope(s, neox, buf, divisors,
                         RopeSpec{heads, hp.head_dim, off, hp.head_dim,
                                  base_bits},
                         pos);
            };
            // F32: K/V rows straight into the pool. F16: into F32
            // scratch (K then V in s.gate, free until the FFN), then
            // packed into the pool. With epi_rope the fused projection
            // ropes q and k in its epilogue; otherwise q and K are
            // normed (qk_norm) and roped where they land, below.
            const VulkanContext::Buffer kv_dst = f16 ? s.gate : pool;
            const std::uint32_t k_at = f16 ? 0 : row_off;
            const std::uint32_t v_at =
                f16 ? kv_dim : row_off + kg.v_plane();
            SegRope rope;  // rd 0: no epilogue rope
            if (epi_rope) {
                // q and k roped in the epilogue (whole heads).
                rope.hs0 = rope.rd0 = hp.head_dim;
                rope.hs1 = rope.rd1 = hp.head_dim;
                rope.pos = pos;
                rope.base_bits = base_bits;
                rope.fs_bits = fbits(1.0f);
                rope.divisors = divisors;
            }
            if (fused) {
                rec_matvec_seg(s, qkv, s.xb, s.q, 0, kv_dst, k_at, v_at,
                               rope);
            } else if (n_q4k_seg > 0) {
                rec_matvec_q4k_seg(s, {qkv, n_q4k_seg}, s.xb, s.q, 0,
                                   kv_dst, k_at, v_at, rope);
            } else {
                rec_matvec(s, lay.wq, s.xb, s.q, 0, false);
            }
            if (!lay.wq_bias.empty()) {
                rec_bias(s, lay.wq_bias, s.q, 0);
            }
            if (!epi_rope && !qk_fused) {
                if (qk_norm) {
                    head_norm(s.q, 0, hp.n_heads, lay.attn_q_norm);
                }
                if (!no_rope) {
                    rope_heads(s.q, hp.n_heads, 0, hp.rope_neox);
                }
            }
            if (!qblk) {
                if (!fused && n_q4k_seg == 0) {
                    rec_matvec(s, lay.wk, s.xb, kv_dst, k_at, false);
                }
                if (!fused && n_q4k_seg < 3) {
                    rec_matvec(s, lay.wv, s.xb, kv_dst, v_at, false);
                }
                if (!lay.wk_bias.empty()) {
                    rec_bias(s, lay.wk_bias, kv_dst, k_at);
                }
                if (!lay.wv_bias.empty()) {
                    rec_bias(s, lay.wv_bias, kv_dst, v_at);
                }
                if (qk_fused) {
                    const VulkanContext::Buffer bufs[] = {
                        s.q, kv_dst,
                        s.upload(lay.attn_q_norm.data(),
                                 lay.attn_q_norm.size() * 4),
                        s.upload(lay.attn_k_norm.data(),
                                 lay.attn_k_norm.size() * 4),
                        divisors};
                    const std::uint32_t push[] = {
                        hp.n_heads, hp.head_dim, eps_bits,
                        0,          k_at,        pos,
                        base_bits,  hp.rope_neox ? 1u : 0u};
                    s.ctx.dispatch(Kernel::kQkNormRope, bufs, push,
                                   hp.n_heads + hp.n_kv_heads);
                } else if (!epi_rope) {
                    if (qk_norm) {
                        head_norm(kv_dst, k_at, hp.n_kv_heads,
                                  lay.attn_k_norm);
                    }
                    if (!no_rope) {
                        rope_heads(kv_dst, hp.n_kv_heads, k_at,
                                   hp.rope_neox);
                    }
                }
                if (f16) {
                    // K and V rows (planes kv_dim apart) in one go.
                    rec_kv_store(s, kg, pool, s.table, rel, pos, 1,
                                 KvSrc{s.gate, kv_dim, 0, kv_dim, kv_dim},
                                 KvPlane::kKV);
                }
                rec_attn_gqa_layer(s, kg, pp, sh, gqa_io, rel, window);
            } else {
                // R14 #45: K/V into F32 scratch (reuse the FFN
                // gate/up buffers -- free until this layer's FFN),
                // rope K, quantize-store into the byte pool, then
                // attention decodes the quantized rows in-shader.
                if (qblk_bad) {
                    // No K / V bias, interleaved K rope, no K norm
                    // here: the guard above must decline such models.
                    throw std::logic_error(
                        "vulkan_forward_layers: Q8 / Q4 KV branch got a "
                        "model with neox rope, a qk norm or a qkv bias");
                }
                rec_matvec(s, lay.wk, s.xb, s.gate, 0, false);
                rec_matvec(s, lay.wv, s.xb, s.up, 0, false);
                // Interleaved pairs whatever rope_neox says, and a rope
                // on every layer, as before the shared rope step.
                rope_heads(s.gate, hp.n_kv_heads, 0, false);
                rec_kv_store_q(s, kg, s.gate, pool, block, rel, in_block,
                               false);
                rec_kv_store_q(s, kg, s.up, pool, block, rel, in_block,
                               true);
                // One query: a q stride of 0, one workgroup row.
                rec_attn_q_layer(s, kg, pp, sh, gqa_io, rel, 0);
            }
        } else {
            const bool split = lay.wk_b.rows > 0;
            // A Q8_0 fused wkv_b is read as stored (split rows): W_uk^T
            // by the transposed Q8 matvec, W_uv by the batched one.
            // Other types go through a dequantized F32 copy.
            const bool kv_q8 = !split &&
                               lay.wkv_b.type == gguf::TensorType::kQ8_0 &&
                               rank % 128 == 0;
            VulkanContext::Buffer wkv_b32{}, wkv_bq{};
            if (kv_q8) {
                wkv_bq = s.upload_w(lay.wkv_b);
            } else if (!split) {
                wkv_b32 = s.upload_f32(lay.wkv_b);
            }
            const std::uint32_t kv_row_b =
                kv_q8 ? static_cast<std::uint32_t>(mat_row_bytes(lay.wkv_b))
                      : 0;
            const VulkanContext::Buffer divisors =
                s.rope_divisors({}, rope_d / 2);
            if (hp.q_lora_rank > 0) {
                rec_matvec(s, lay.wq_a, s.xb, s.q_a, 0, false);
                norm(lay.q_a_norm, s.q_a, s.q_a,
                     hp.q_lora_rank, 0);
                rec_matvec(s, lay.wq_b, s.q_a, s.q, 0, false);
                rec_matvec(s, lay.wkv_a, s.xb, s.kv_a, 0, false);
            }
            // q | kv_a in one dispatch, q_pe and k_pe roped in its
            // epilogue (rope widths even).
            const Mat* qkv[] = {&lay.wq, &lay.wkv_a};
            const bool fused = hp.q_lora_rank == 0 && seg_ok(qkv) &&
                               rope_d % 2 == 0 && nope % 2 == 0 &&
                               rank % 2 == 0;
            if (fused) {
                SegRope rope;
                rope.hs0 = qk;
                rope.ro0 = nope;
                rope.rd0 = rope_d;
                rope.hs1 = rank + rope_d;
                rope.ro1 = rank;
                rope.rd1 = rope_d;
                rope.pos = pos;
                rope.base_bits = base_bits;
                rope.fs_bits = yb.fs;
                rope.lo_bits = yb.lo;
                rope.hi_bits = yb.hi;
                rope.divisors = divisors;
                rec_matvec_seg(s, qkv, s.xb, s.q, 0, s.kv_a, 0, 0, rope);
            } else if (hp.q_lora_rank == 0) {
                rec_matvec(s, lay.wq, s.xb, s.q, 0, false);
                rec_matvec(s, lay.wkv_a, s.xb, s.kv_a, 0, false);
            }
            // Latent row [norm(c_kv) | k_pe] in one norm (k_pe as its
            // tail, roped by the fused epilogue or just below): into
            // the pool (F32), or into F32 scratch (s.gate, free until
            // the FFN) and packed into the pool once roped (F16).
            const VulkanContext::Buffer lat_dst = f16 ? s.gate : pool;
            const std::uint32_t lat_at = f16 ? 0 : row_off;
            norm(lay.kv_a_norm, s.kv_a, lat_dst, rank, lat_at, rope_d);
            if (!fused) {
                // k_pe then q_pe, interleaved pairs with yarn.
                rec_rope(s, false, lat_dst, divisors,
                         RopeSpec{1, rope_d, lat_at + rank, 0, base_bits,
                                  yb},
                         pos);
                rec_rope(s, false, s.q, divisors,
                         RopeSpec{hp.n_heads, rope_d, nope, qk, base_bits,
                                  yb},
                         pos);
            }
            if (f16) {
                rec_kv_store(s, kg, pool, s.table, rel, pos, 1,
                             KvSrc{s.gate, rank + rope_d}, KvPlane::kK);
            }
            // Per-head weight absorption, all heads per dispatch
            // where a batched kernel exists (head h = slot h).
            if (kv_q8) {
                const VulkanContext::Buffer bufs[] = {wkv_bq, s.q,
                                                      s.q_abs};
                const std::uint32_t push[] = {
                    nope, rank, 0, 0, 0, (nope + vd) * kv_row_b, qk,
                    rank};
                s.ctx.dispatch(Kernel::kMatvecTQ8, bufs, push, rank / 128,
                               hp.n_heads);
            } else if (!split) {
                const VulkanContext::Buffer bufs[] = {wkv_b32, s.q,
                                                      s.q_abs};
                const std::uint32_t push[] = {
                    nope, rank, 0, 0, 0, (nope + vd) * rank, qk,
                    rank};
                s.ctx.dispatch(Kernel::kMatvecT, bufs, push,
                               (rank + 63) / 64, hp.n_heads);
            } else if (batched_kernel(lay.wk_b) != Kernel::kCount_) {
                // Pre-transposed k_b: one rank-row matvec per head.
                Mat kb = lay.wk_b;
                kb.rows = rank;
                rec_matvec_b(
                    s, kb, s.upload_w(lay.wk_b),
                    s.q, s.q_abs, 0, false, 0, 0,
                    std::uint64_t{rank} * mat_row_bytes(lay.wk_b), qk,
                    rank, hp.n_heads, 0, s.q);
            } else {
                for (std::uint32_t h = 0; h < hp.n_heads; ++h) {
                    Mat kb = lay.wk_b;
                    kb.rows = rank;
                    rec_matvec(
                        s, kb, s.q, s.q_abs, h * rank, false,
                        std::uint64_t{h} * rank *
                            mat_row_bytes(lay.wk_b),
                        h * qk, 1.0f);
                }
            }
            rec_attn_mla_layer(s, kg, pp, hp, mla_io, s.q_abs, rel);
            if (kv_q8) {
                // W_uv: head h's vd rows start at row h * (nope + vd)
                // + nope of wkv_b.
                Mat uv{gguf::TensorType::kQ8_0, lay.wkv_b.data, vd, rank};
                rec_matvec_b(s, uv, wkv_bq, s.latent, s.attout, 0, false,
                             std::uint64_t{nope} * kv_row_b, 0,
                             std::uint64_t{nope + vd} * kv_row_b, rank, vd,
                             hp.n_heads, 0, s.latent);
            } else if (!split) {
                // W_uv rows of the dequantized fused wkv_b, head h
                // at element (h * (nope + vd) + nope) * rank.
                Mat uv{gguf::TensorType::kF32, nullptr, vd, rank};
                rec_matvec_b(s, uv, wkv_b32, s.latent, s.attout, 0,
                             false, std::uint64_t{nope} * rank * 4, 0,
                             std::uint64_t{nope + vd} * rank * 4, rank,
                             vd, hp.n_heads, 0, s.latent);
            } else if (batched_kernel(lay.wv_b) != Kernel::kCount_) {
                Mat vb = lay.wv_b;
                vb.rows = vd;
                rec_matvec_b(
                    s, vb, s.upload_w(lay.wv_b),
                    s.latent, s.attout, 0, false, 0, 0,
                    std::uint64_t{vd} * mat_row_bytes(lay.wv_b), rank,
                    vd, hp.n_heads, 0, s.latent);
            } else {
                for (std::uint32_t h = 0; h < hp.n_heads; ++h) {
                    Mat vb = lay.wv_b;
                    vb.rows = vd;
                    rec_matvec(
                        s, vb, s.latent, s.attout, h * vd,
                        false,
                        std::uint64_t{h} * vd *
                            mat_row_bytes(lay.wv_b),
                        h * rank, 1.0f);
                }
            }
        }
        if (lay.post_attn_norm.empty()) {
            rec_matvec(s, lay.wo, s.attout, s.x, 0, true);
        } else {
            // kolibri1: x += rmsnorm(wo . attn) * post_attention_norm.
            rec_matvec(s, lay.wo, s.attout, s.res, 0, false);
            norm_res(lay.post_attn_norm, s.res, s.x);
        }
        mark(s, metrics::Stage::kAttention);

        norm(lay.ffn_norm, s.x, s.xb, hp.n_embd, 0);
        mark(s, metrics::Stage::kNorm);
        // kolibri1's post-FFN norm: with the FFN input normed into xb,
        // the branch accumulates into a cleared x, then x = saved +
        // rmsnorm(branch) * post_ffw_norm.
        const bool post_ffw = !lay.post_ffw_norm.empty();
        if (post_ffw) {
            rec_save_clear(s, s.x, s.res, s.zeros, hp.n_embd);
        }
        if (!lay.is_moe()) {
            swiglu(lay.w_gate, lay.w_up, lay.w_down, hp.n_ff,
                   1.0f, 0, 0, 0, nullptr, nullptr, nullptr);
            mark(s, metrics::Stage::kFfn);
        } else if (gpu_route_ok(s, m, lay)) {
            // Router, top-k and the routed experts all on the GPU
            // in the open batch: moe_route writes the picked ids
            // and weights, the batched matvecs read them.
            const std::uint32_t k_used = hp.n_expert_used;
            const std::uint32_t ff = hp.n_ff_exp;
            // Router logits as split-K partials over column chunks
            // (one batched-matvec slot each, so the small router
            // matrix spreads over many workgroups); moe_route sums
            // the planes. Q8_0 rows are not column-contiguous in the
            // GPU layout, so they take one plane.
            const Mat& gi = lay.gate_inp;
            const std::uint32_t chunk = 128;
            const std::uint32_t splits =
                gi.type != gguf::TensorType::kQ8_0 &&
                        batched_kernel(gi) != Kernel::kCount_ &&
                        gi.cols % chunk == 0
                    ? gi.cols / chunk
                    : 1;
            if (splits > 1) {
                Mat part = gi;
                part.cols = chunk;
                const std::uint64_t elt =
                    gi.type == gguf::TensorType::kF32 ? 4 : 2;
                // Slot y: columns y*chunk.., rows still gi.cols apart.
                rec_matvec_b(s, part, s.upload_w(gi), s.xb, s.router, 0,
                             false, 0, 0, chunk * elt, chunk, hp.n_expert,
                             splits, 0, s.xb, gi.cols);
            } else {
                rec_matvec(s, gi, s.xb, s.router, 0, false);
            }
            rec_moe_route(s, hp, lay, s.router, s.route, splits);
            const auto [g, u, d] = expert_mats(lay, ff);
            const bool sh = moe_shared_ok(hp, lay, g, d);
            const std::uint32_t n_sh = sh ? hp.n_expert_shared : 0;
            Mat gs = lay.gate_shexp, us = lay.up_shexp,
                ds = lay.down_shexp;
            gs.rows = us.rows = hp.n_ff_exp * hp.n_expert_shared;
            ds.cols = gs.rows;
            if (sh) {
                // Routed and shared experts in one dispatch: slots
                // k_used.. run the shared gate / up, ff rows each.
                const VulkanContext::Buffer bufs[] = {
                    upload_experts(s, lay.gate_exps, hp.n_expert), s.xb,
                    s.gate, s.route,
                    upload_experts(s, lay.up_exps, hp.n_expert),
                    s.upload_w(gs), s.upload_w(us)};
                const std::uint32_t push[] = {
                    ff, g.cols, 0, 0, 0, 0, fbits(1.0f),
                    w_off_units(g, lay.gate_exps.expert_bytes), 0, ff,
                    k_used, kRouteIds, 0,
                    static_cast<std::uint32_t>(ff * mat_row_bytes(gs)),
                    0};
                dispatch_rows(s.ctx, Kernel::kMatvecQ8_0GluShB, bufs, push,
                              ff, k_used + n_sh);
            } else if (g.type == u.type &&
                       (g.type == gguf::TensorType::kQ8_0 ||
                        g.type == gguf::TensorType::kQ4_K) &&
                       lay.gate_exps.expert_bytes ==
                           lay.up_exps.expert_bytes) {
                // Routed gate, up and silu_mul in one dispatch, over Q8_0
                // or Q4_K experts (matvec_q8_0_glu_b / matvec_q4_k_glu_b;
                // the activations read once): slot y = picked expert y,
                // its ff outputs at y * ff.
                const Kernel glu = g.type == gguf::TensorType::kQ8_0
                                       ? Kernel::kMatvecQ8_0GluB
                                       : Kernel::kMatvecQ4_KGluB;
                const VulkanContext::Buffer bufs[] = {
                    upload_experts(s, lay.gate_exps, hp.n_expert), s.xb,
                    s.gate, s.route,
                    upload_experts(s, lay.up_exps, hp.n_expert)};
                const std::uint32_t push[] = {
                    ff, g.cols, 0, 0, 0, 0, fbits(1.0f),
                    w_off_units(g, lay.gate_exps.expert_bytes), 0, ff,
                    k_used, kRouteIds, 0};
                dispatch_rows(s.ctx, glu, bufs, push, ff, k_used);
            } else {
                rec_matvec_b(s, g,
                             upload_experts(s, lay.gate_exps, hp.n_expert),
                             s.xb, s.gate, 0, false, 0, 0,
                             lay.gate_exps.expert_bytes, 0, ff, k_used,
                             kRouteIds, s.route);
                rec_matvec_b(s, u,
                             upload_experts(s, lay.up_exps, hp.n_expert),
                             s.xb, s.up, 0, false, 0, 0,
                             lay.up_exps.expert_bytes, 0, ff, k_used,
                             kRouteIds, s.route);
                rec_silu_mul(s, s.gate, s.up, k_used * ff, false);
            }
            if (sh) {
                // Weighted routed sum plus the shared down row.
                const VulkanContext::Buffer bufs[] = {
                    upload_experts(s, lay.down_exps, hp.n_expert), s.gate,
                    s.x, s.route, s.upload_w(ds)};
                const std::uint32_t push[] = {
                    d.rows, ff, 0, 1, 0, 0, fbits(1.0f),
                    w_off_units(d, lay.down_exps.expert_bytes), ff, 0,
                    k_used, kRouteIds | kSlotSum, 0, ds.cols,
                    k_used * ff};
                dispatch_rows(s.ctx, Kernel::kMatvecQ8_0ShB, bufs, push,
                              d.rows);
            } else {
                rec_matvec_b(s, d,
                             upload_experts(s, lay.down_exps, hp.n_expert),
                             s.gate, s.x, 0, true, 0, 0,
                             lay.down_exps.expert_bytes, ff, 0, k_used,
                             kRouteIds | kSlotSum, s.route);
            }
            if (hp.n_expert_shared > 0 && !sh) {
                swiglu(lay.gate_shexp, lay.up_shexp, lay.down_shexp,
                       shexp_ff(hp), 1.0f, 0, 0, 0, nullptr, nullptr,
                       nullptr, shexp_gate(lay));
            }
            mark(s, metrics::Stage::kMoe);
        } else {
            // Router runs on the CPU: sync the batch, read the
            // normed activations, gate, then keep recording.
            static Fallback& f = fallback(
                "vulkan", "host_route", "MoE experts not GPU-routed");
            f.add();  // once per MoE layer per token
            s.end_batch();
            s.ctx.read_buffer(
                s.xb,
                std::as_writable_bytes(std::span<float>(
                    xb_host.data(), hp.n_embd)));
            matvec(lay.gate_inp,
                   {xb_host.data(), hp.n_embd}, router);
            const auto picked =
                model::moe_select(hp, lay, router);
            if (metrics::MoeStats::enabled()) {
                for (const auto& [e, wgt] : picked) {
                    metrics::MoeStats::record(l, e, hp.n_layers,
                                              hp.n_expert);
                }
            }
            // The experts do not fit the device (i#1174): compute the
            // picks on the CPU too, from the mapped file, and add them
            // into x here; uploading them each token is the slow part
            // (Qwen1.5-MoE on a 2 GB GTX 750 Ti: 0.3 tok/s against 4.2
            // on the CPU). LOCUS_VK_HOST_EXPERTS=0 keeps the uploads.
            const bool cpu_experts = host_experts(s, m);
            for (const auto& [e, wgt] : picked) {
                const std::string_view api = cpu_experts
                                                 ? host_cpu_backend().name
                                                 : vulkan_api_name();
                metrics::ExpertCalls::record(l, e, hp.n_layers, hp.n_expert,
                                             !cpu_experts, api);
                // Its bytes not in RAM, before it runs (i#1219).
                m.record_expert_disk(l, e, !cpu_experts, api);
            }
            if (cpu_experts) {
                const backend::Backend& cpu = host_cpu_backend();
                std::vector<float> x_host(hp.n_embd), d(hp.n_embd),
                    g(hp.n_ff_exp), u(hp.n_ff_exp);
                s.ctx.read_buffer(s.x, std::as_writable_bytes(
                                           std::span<float>(x_host)));
                const std::span<const float> xb(xb_host.data(), hp.n_embd);
                // In moe_select order, x += wgt * d, as moe_ffn adds.
                for (const auto& [e, wgt] : picked) {
                    // One run of one token on the host CPU (i#1219).
                    const auto t0 = std::chrono::steady_clock::now();
                    m.expert_out_on(cpu, l, e, xb, g, u, d);
                    metrics::ExpertCalls::record_run(
                        l, e, hp.n_layers, hp.n_expert, false, cpu.name, 1,
                        static_cast<std::uint64_t>(
                            std::chrono::duration_cast<
                                std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count()));
                    for (std::uint32_t i = 0; i < hp.n_embd; ++i) {
                        x_host[i] += wgt * d[i];
                    }
                }
                s.ctx.write_buffer(s.x, std::as_bytes(
                                            std::span<const float>(x_host)));
            }
            s.ctx.begin_batch();
            // Upload only the ROUTED experts, each to its own
            // pooled buffer keyed by that expert's mmap pointer, so
            // the pager caches/evicts per expert across tokens.
            // Uploading all n_expert inflated MoE residency by
            // n_expert/n_expert_used (e.g. 64/6) and OOMs big
            // models on small hosts; only the picked experts are
            // ever read by the swiglu dispatches below.
            const auto up_expert =
                [&](const model::TransformerModel::ExpertMat& em,
                    std::uint32_t e) {
                    const Mat m = em.expert(e);
                    return s.upload_rows(m.data, m, em.expert_bytes);
                };
            for (const auto& [e, wgt] : picked) {
                if (cpu_experts) {
                    break;  // added into x above
                }
                VulkanContext::Buffer bg =
                    up_expert(lay.gate_exps, e);
                VulkanContext::Buffer bu =
                    up_expert(lay.up_exps, e);
                VulkanContext::Buffer bd =
                    up_expert(lay.down_exps, e);
                swiglu(lay.gate_exps.expert(e),
                       lay.up_exps.expert(e),
                       lay.down_exps.expert(e), hp.n_ff_exp, wgt, 0,
                       0, 0, &bg, &bu, &bd);
            }
            if (hp.n_expert_shared > 0) {
                swiglu(lay.gate_shexp, lay.up_shexp, lay.down_shexp,
                       shexp_ff(hp), 1.0f, 0, 0, 0, nullptr, nullptr,
                       nullptr, shexp_gate(lay));
            }
            mark(s, metrics::Stage::kMoe);
        }
        if (post_ffw) {
            norm_res(lay.post_ffw_norm, s.x, s.res);
        }
    }
    if (layer_end < hp.n_layers) {
        // A stage before the last hands the residual stream on: no
        // final norm or head, and the token is not consumed here (the
        // last stage advances seq, as forward_layers does).
        s.end_batch();
        s.ctx.read_buffer(s.x,
                          std::as_writable_bytes(out.first(hp.n_embd)));
        s.ctx.note_token();
        if (VulkanContext::tracing()) {
            trace_step(s, "single", 1);
            trace_seq(pos, token, out.first(hp.n_embd));
        }
        return true;
    }
    norm(m.output_norm(), s.x, s.xb, hp.n_embd, 0);
    mark(s, metrics::Stage::kNorm);
    const Mat& out_w = m.output_weight();
    if (row_end == 0 || (row_begin == 0 && row_end == out_w.rows)) {
        rec_matvec(s, out_w, s.xb, s.logits, 0, false);
    } else {
        // Only head rows [row_begin, row_end): the same kernel over a
        // row view of the uploaded weights, written at the same logit
        // offsets, so each computed row is bit-identical to the full
        // head's.
        VulkanContext::Buffer whole = s.upload_w(out_w);
        rec_matvec(s, mat_rows(out_w, row_begin, row_end - row_begin),
                   s.xb, s.logits, row_begin, false,
                   std::uint64_t{row_begin} * mat_row_bytes(out_w), 0, 1.0f,
                   &whole);
    }
    mark(s, metrics::Stage::kHead);
    s.end_batch();

    s.ctx.read_buffer(s.logits, std::as_writable_bytes(out));
    if (!normed_out.empty()) {
        s.ctx.read_buffer(
            s.xb, std::as_writable_bytes(normed_out.first(hp.n_embd)));
    }
    s.ctx.note_token();
    seq.n_tokens = pos + 1;
    if (VulkanContext::tracing()) {
        trace_step(s, "single", 1);
        trace_seq(pos, token,
                  row_end == 0 ? out
                               : out.subspan(row_begin, row_end - row_begin));
    }
    return true;
}

namespace vkfwd {

/**
 * The routed experts of MoE layer `lay` over n token rows (i#623): the
 * router on the normed rows in bxb, the routing on the GPU, then either
 * matvecs per (token, expert) pair (a short batch of Q8_0 experts) or
 * the pairs grouped by expert through the id-matmuls, and each token's
 * weighted expert outputs added into its residual row in bx. bgate and
 * bup hold n * n_expert_used * n_ff_exp floats. The shared expert is
 * the caller's.
 */
void rec_moe_routed(State& s, const model::Hparams& hp,
                    const model::TransformerModel::Layer& lay,
                    std::uint32_t n, VulkanContext::Buffer bx,
                    VulkanContext::Buffer bxb, VulkanContext::Buffer bgate,
                    VulkanContext::Buffer bup) {
    using C = State::Chunk;
    const std::uint32_t E = hp.n_embd;
    const std::uint32_t ne = hp.n_expert;
    const std::uint32_t ff = hp.n_ff_exp;
    const std::uint32_t k_used = hp.n_expert_used;
    const auto brouter = s.chunk_buf(C::kCRouter, std::size_t{n} * 2 * ne);
    const auto broute = s.chunk_buf(C::kCRoute, std::size_t{n} * 2 * k_used);
    // Counts, per-expert lists, then moe_group's tile list.
    const auto bids =
        s.chunk_buf(C::kCIds, ne + std::size_t{ne} * n + 1 +
                                  moe_tiles_max(n, k_used, ne));
    const auto bdown = s.chunk_buf(C::kCDown, std::size_t{n} * k_used * E);
    rec_matmul(s, lay.gate_inp, s.upload_w(lay.gate_inp), bxb, brouter,
               MatmulRows{n, 0, E, 0, 2 * ne}, false);
    rec_moe_route_rows(s, hp, lay, brouter, broute, n);
    const auto [g, u, d] = expert_mats(lay, ff);
    // The pair kernels for these weight types: gate / up with silu_mul,
    // and the weighted down sum (Q8_0; Q4_K; Q6_K down only, i#623).
    using T = gguf::TensorType;
    const Kernel glu_k = g.type != u.type ? Kernel::kCount_
                         : g.type == T::kQ8_0 ? Kernel::kMatvecQ8_0GluP
                         : g.type == T::kQ4_K ? Kernel::kMatvecQ4_KGluP
                                              : Kernel::kCount_;
    const Kernel down_k = d.type == T::kQ8_0   ? Kernel::kMatvecQ8_0P
                          : d.type == T::kQ4_K ? Kernel::kMatvecQ4_KP
                          : d.type == T::kQ6_K ? Kernel::kMatvecQ6_KP
                                               : Kernel::kCount_;
    if (n <= kSmallBatch && glu_k != Kernel::kCount_ &&
        down_k != Kernel::kCount_ &&
        lay.gate_exps.expert_bytes == lay.up_exps.expert_bytes) {
        // A short batch (speculative verify, a multi-sequence decode):
        // matvecs per (token, expert) pair read each picked expert once,
        // instead of grouping pairs by expert into mostly-padding matmul
        // tiles. Gate / up / silu per pair, then each token's weighted
        // down sum straight into its residual row.
        const std::uint32_t r_stride = 2 * k_used;
        {
            const VulkanContext::Buffer bufs[] = {
                upload_experts(s, lay.gate_exps, ne), bxb, bgate, broute,
                upload_experts(s, lay.up_exps, ne)};
            const std::uint32_t push[] = {
                ff, g.cols, 0, 0, 0, 0, fbits(1.0f),
                w_off_units(g, lay.gate_exps.expert_bytes), E, ff,
                0, 0, 0, r_stride, k_used};
            dispatch_rows(s.ctx, glu_k, bufs, push, ff, n * k_used);
        }
        {
            const VulkanContext::Buffer bufs[] = {
                upload_experts(s, lay.down_exps, ne), bgate, bx, broute};
            const std::uint32_t push[] = {
                d.rows, ff, 0, 1, 0, 0, fbits(1.0f),
                w_off_units(d, lay.down_exps.expert_bytes), ff, E,
                0, 0, 0, r_stride, k_used};
            dispatch_rows(s.ctx, down_k, bufs, push, d.rows, n);
        }
        return;
    }
    {
        const VulkanContext::Buffer bufs[] = {broute, bids};
        const std::uint32_t push[] = {n, k_used, ne, n, kMatmulToksId};
        s.ctx.dispatch(Kernel::kMoeGroup, bufs, push, 1);
    }
    rec_matmul_id(s, g, upload_experts(s, lay.gate_exps, ne), bxb, bgate,
                  bids, n, k_used, ne, lay.gate_exps.expert_bytes, E, k_used,
                  ff);
    rec_matmul_id(s, u, upload_experts(s, lay.up_exps, ne), bxb, bup, bids, n,
                  k_used, ne, lay.up_exps.expert_bytes, E, k_used, ff);
    rec_silu_mul(s, bgate, bup, std::uint64_t{n} * k_used * ff, true);
    rec_matmul_id(s, d, upload_experts(s, lay.down_exps, ne), bgate, bdown,
                  bids, n, k_used, ne, lay.down_exps.expert_bytes, ff, 1, E);
    const VulkanContext::Buffer bufs[] = {bdown, broute, bx};
    const std::uint32_t push[] = {E, k_used};
    s.ctx.dispatch(Kernel::kMoeCombine, bufs, push, (E + 255) / 256, n);
}

}  // namespace vkfwd

bool vulkan_forward(const model::TransformerModel& m, tok::TokenId token,
                    kv::PagedKvCache& cache,
                    kv::PagedKvCache::Seq& seq,
                    std::span<float> logits, std::uint32_t row_begin,
                    std::uint32_t row_end, std::span<const float> embd_in,
                    std::span<float> normed_out) {
    return vulkan_forward_layers(m, token, embd_in, 0, m.hparams().n_layers,
                                 cache, seq, logits, row_begin, row_end,
                                 normed_out);
}

}  // namespace locus::backend
