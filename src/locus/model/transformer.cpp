#include "locus/model/transformer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include "locus/backend/accelerate.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/repack.hpp"
#include "locus/backend/variants.hpp"
#include "locus/metrics/expert_metrics.hpp"
#include "locus/metrics/moe_stats.hpp"
#include "locus/model/arch.hpp"
#include "locus/model/expert_cache.hpp"
#include "locus/model/gguf_load.hpp"
#include "locus/model/gqa_attend.hpp"
#include "locus/model/transformer_vulkan.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/meminfo.hpp"
#include "locus/sys/thread_pool.hpp"

namespace locus::model {

using namespace load_util;
using backend::Mat;
using gguf::Error;
using gguf::GgufFile;
using gguf::TensorInfo;
using metrics::expert_api;
using metrics::ExpertCalls;
using metrics::MoeStats;
using metrics::run_phase;
using metrics::RunPhase;
using metrics::RunPhaseScope;
using metrics::Stage;
using metrics::StageLap;
using metrics::StageMetrics;

namespace {

/**
 * Refuses hparams whose attention widths wrap 32 bits (R01): the shape
 * checks and the workspace use the uint32 products, the forward the
 * size_t ones, so a wrapped width (65537 heads of 65536 passed as
 * 65536) wrote GBs past the q buffer. Each size and each derived width
 * is at most 2^24, computed in 64 bits.
 *
 * @throws Error naming the width.
 */
void check_widths(const Hparams& hp) {
    constexpr std::uint64_t kMax = std::uint64_t{1} << 24;
    const auto need = [](std::uint64_t v, const char* what) {
        if (v > kMax) {
            throw Error(std::string("model: ") + what + " " +
                        std::to_string(v) + " is past 2^24");
        }
    };
    const std::uint64_t heads = hp.n_heads, kv = hp.n_kv_heads;
    need(hp.n_embd, "embedding_length");
    need(heads, "head_count");
    need(kv, "head_count_kv");
    need(hp.head_dim, "head_dim");
    need(hp.v_head_dim, "value head_dim");
    need(hp.qk_nope_dim, "qk_nope_dim");
    need(hp.qk_rope_dim, "qk_rope_dim");
    need(hp.kv_lora_rank, "kv_lora_rank");
    need(hp.q_lora_rank, "q_lora_rank");
    need(hp.idx_heads, "indexer head_count");
    need(hp.idx_dim, "indexer head_dim");
    need(heads * hp.head_dim, "head_count x head_dim");
    need(kv * hp.head_dim, "head_count_kv x head_dim");
    need(heads * hp.v_head_dim, "head_count x value head_dim");
    need(heads * (std::uint64_t{hp.qk_nope_dim} + hp.v_head_dim),
         "head_count x (qk_nope_dim + value head_dim)");
    need(heads * (std::uint64_t{hp.qk_nope_dim} + hp.qk_rope_dim),
         "head_count x (qk_nope_dim + qk_rope_dim)");
    need(std::uint64_t{hp.kv_lora_rank} + hp.qk_rope_dim,
         "kv_lora_rank + qk_rope_dim");
    need(std::uint64_t{hp.idx_heads} * hp.idx_dim,
         "indexer head_count x head_dim");
}

/**
 * R8 readahead (expert + layer) is on by default: it measured
 * 33% faster cold streaming on GLM-5.2 with bit-identical
 * output. The madvise half runs only for models that stream
 * (weights_stream); the pager's op.prefetch half always does.
 * LOCUS_NO_READAHEAD=1 opts out of both (A/B benchmarks).
 */
bool readahead_enabled() {
    return !sys::env_flag("LOCUS_NO_READAHEAD", false);
}

}  // namespace

/**
 * The MoE hybrid (i#252): in decode and batched prefill, the routed
 * experts in the step WLRU hot zone (ExpertCache) run on the GPU
 * backend while the other picks run on the best CPU backend at the
 * same time. Only a promotion uploads an expert; a demotion frees it
 * (Ops.evict). On when moe_hybrid_on() says so: by default where the
 * weights do not fit the pool (i#652), or forced by LOCUS_MOE_HYBRID.
 *
 * The hot zone holds LOCUS_MOE_HYBRID_SLOTS experts when set, else
 * what fits in 90% of the GPU weight pool after the non-expert
 * weights. LOCUS_MOE_STEP (default 16) is the ranks a pick moves up.
 * Needs a backend with a weight pool (prefetch, evict, pool_budget):
 * CUDA.
 */
struct MoeHybrid {
    std::once_flag once;
    /** Null when the mode is off. */
    std::unique_ptr<ExpertCache> cache;
    /** The backend the cache was sized for. */
    const backend::Backend* gpu = nullptr;
    /** Runs the cold experts. */
    const backend::Backend* cpu = nullptr;
    std::atomic<std::uint64_t> hot{0}, cold{0}, promoted{0}, evicted{0};

    ~MoeHybrid() {
        if (cache == nullptr || !sys::env_flag("LOCUS_MOE_STATS", false)) {
            return;
        }
        const std::uint64_t h = hot.load(), c = cold.load();
        std::fprintf(stderr,
                     "[moe-hybrid] slots=%u step=%u gpu=%llu cpu=%llu "
                     "hit_rate=%.1f%% promoted=%llu evicted=%llu\n",
                     cache->capacity(), cache->step(),
                     static_cast<unsigned long long>(h),
                     static_cast<unsigned long long>(c),
                     h + c ? 100.0 * static_cast<double>(h) /
                                 static_cast<double>(h + c)
                           : 0.0,
                     static_cast<unsigned long long>(promoted.load()),
                     static_cast<unsigned long long>(evicted.load()));
    }
};

bool weights_stream(std::uint64_t weight_bytes, std::uint64_t ram_bytes) {
    return ram_bytes == 0 || weight_bytes > ram_bytes / 2;
}

std::uint64_t stage_weight_bytes(const gguf::GgufFile& g,
                                 std::uint32_t layer_begin,
                                 std::uint32_t layer_end,
                                 std::uint32_t n_layers) {
    const bool first = layer_begin == 0;
    const bool last = layer_end >= n_layers;
    const bool tied = g.find_tensor("output.weight") == nullptr;
    std::uint64_t bytes = 0;
    // Every shard of a split model, not only the first file's tensors.
    g.for_each_file([&](const gguf::GgufFile& f) {
        for (const gguf::TensorInfo& t : f.tensors()) {
            bool mine;
            std::uint32_t l = 0;
            const char* s = t.name.c_str();
            if (t.name.rfind("blk.", 0) == 0 &&
                std::sscanf(s + 4, "%u", &l) == 1) {
                // Past n_layers (a next-token head's blocks): the last
                // stage.
                mine = l < n_layers ? l >= layer_begin && l < layer_end
                                    : last;
            } else if (t.name == "token_embd.weight") {
                mine = first || (last && tied);
            } else {
                mine = last;  // the output norm and head
            }
            if (mine) {
                bytes += t.nbytes;
            }
        }
    });
    return bytes;
}

namespace {

/** Hints a whole matrix for readahead; empty mats are skipped. */
void advise_mat(const backend::Mat& m) {
    if (m.data != nullptr && m.rows > 0) {
        sys::advise_willneed(
            m.data, m.rows * backend::mat_row_bytes(m));
    }
}

/**
 * Applies f to every statically-known weight of a layer --
 * attention (incl. MLA projections and the DSA indexer), dense
 * FFN, router and shared experts. Routed experts are excluded:
 * their identity is only known after routing (see moe_ffn).
 * Shared by the R8 layer readahead and the R9 static pinning.
 */
template <class F>
void for_each_static_mat(const TransformerModel::Layer& lay, F&& f) {
    f(lay.wq);
    f(lay.wk);
    f(lay.wv);
    f(lay.wo);
    f(lay.w_gate);
    f(lay.w_up);
    f(lay.w_down);
    f(lay.gate_inp);
    f(lay.gate_shexp);
    f(lay.up_shexp);
    f(lay.down_shexp);
    f(lay.wkv_a);
    f(lay.wkv_b);
    f(lay.wk_b);
    f(lay.wv_b);
    f(lay.wq_a);
    f(lay.wq_b);
    f(lay.idx_proj);
    f(lay.idx_k);
    f(lay.idx_q_b);
}

void advise_layer_statics(const TransformerModel::Layer& lay) {
    for_each_static_mat(
        lay, [](const backend::Mat& m) { advise_mat(m); });
}

/** Hints routed expert e's gate, up and down weights for readahead. */
void advise_expert(const TransformerModel::Layer& lay, std::uint32_t e) {
    sys::advise_willneed(lay.gate_exps.expert(e).data,
                         lay.gate_exps.expert_bytes);
    sys::advise_willneed(lay.up_exps.expert(e).data,
                         lay.up_exps.expert_bytes);
    sys::advise_willneed(lay.down_exps.expert(e).data,
                         lay.down_exps.expert_bytes);
}

/** @returns Whether expert picks measure their disk bytes (i#1219):
 *  LOCUS_MOE_DISK_BYTES=1, opt-in, since mincore over each pick's
 *  weights halves a resident model's CPU decode (Qwen1.5-MoE on the
 *  M4 Max: 92 to 46 tok/s). */
bool disk_bytes_on() {
    static const bool on = sys::env_flag("LOCUS_MOE_DISK_BYTES", false);
    return on;
}

/** @returns The bytes of routed expert e's gate, up and down weights
 *  not in RAM (mincore, i#1219). */
std::uint64_t expert_disk_bytes(const TransformerModel::Layer& lay,
                                std::uint32_t e) {
    return sys::nonresident_bytes(lay.gate_exps.expert(e).data,
                                  lay.gate_exps.expert_bytes) +
           sys::nonresident_bytes(lay.up_exps.expert(e).data,
                                  lay.up_exps.expert_bytes) +
           sys::nonresident_bytes(lay.down_exps.expert(e).data,
                                  lay.down_exps.expert_bytes);
}

/** @returns Host-clock nanoseconds since t0 (an expert run, i#1219). */
std::uint64_t ns_since(std::chrono::steady_clock::time_point t0) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
}

/**
 * How many row-slices to split a `rows`-row matvec across: the
 * fan-out (mt_fanout), capped by keeping at least kMinRowsPerSlice
 * rows per slice so dispatch overhead never dominates. Returns <= 1
 * when the work should run inline.
 */
std::size_t mt_slices(std::uint32_t rows) {
    constexpr std::uint32_t kMinRowsPerSlice = 64;
    return std::min<std::size_t>(mt_fanout(), rows / kMinRowsPerSlice);
}

/**
 * @returns The first row of slice i of n over rows: rows * i / n
 *     rounded down to a multiple of 4, so each slice starts on a quad
 *     of a load-time Q8_0 copy (i#1243); rows for i == n. Each row's
 *     dot does not depend on its slice, so the cut moves no bits. Under
 *     4 rows a slice, neighbours may round to the same row: that slice
 *     is empty, a no-op for the kernels.
 */
std::uint32_t slice_row(std::uint32_t rows, std::uint64_t i,
                        std::uint64_t n) {
    if (i >= n) {
        return rows;
    }
    return static_cast<std::uint32_t>(std::uint64_t{rows} * i / n) & ~3u;
}

}  // namespace

/*
 * Without LOCUS_THREADS, a heterogeneous CPU defaults to its
 * performance-core count: work is split evenly, so a share landing on
 * an efficiency core finishes last and everything waits for it (M4 Max
 * Orpheus decode: 14 slices 19.7 tok/s, 10 slices 22.0). An explicit
 * LOCUS_THREADS still reaches the full pool.
 */
std::size_t mt_fanout() {
    const std::size_t pool = sys::ThreadPool::instance().parallelism();
    static const unsigned pcores = sys::performance_cores();
    std::size_t t =
        pcores > 0 ? std::min<std::size_t>(pool, pcores) : pool;
    if (const std::uint64_t v = sys::env_u64("LOCUS_THREADS", 0); v >= 1) {
        t = static_cast<std::size_t>(std::min<std::uint64_t>(pool, v));
    }
    return t;
}

/** The backend Ops the model runs with, honoring the R16 opt-in: when
 *  Q8_K-activation mode is off, matvec_q8k is nulled so matvec_mt /
 *  matvec_batch keep the f32 path (they already gate on it being set).
 *  Copies a handful of function pointers -- cheap, called once per
 *  forward method. */
backend::Ops effective_ops(const backend::Backend* b, bool q8k) {
    backend::Ops op = b->ops;
    if (!q8k) {
        op.matvec_q8k = nullptr;
    }
    return op;
}

bool TransformerModel::q8k_activations() const {
    return q8k_activations_for(backend_);
}

bool TransformerModel::experts_on_gpu() const {
    return hp_.n_expert > 0 && backend_->name == "vulkan" &&
           backend::vulkan_moe_gpu_route(*this);
}

bool TransformerModel::experts_on_host_cpu() const {
    return hp_.n_expert > 0 && backend_->name == "vulkan" &&
           backend::vulkan_moe_host_cpu_picks(*this);
}

bool TransformerModel::q8k_activations_for(const backend::Backend* b) const {
    if (q8k_override_ >= 0) {
        return q8k_override_ == 1;
    }
    if (sys::env_flag("LOCUS_F32_ACTIVATIONS", false)) {
        return false;
    }
    return hp_.q8k_default || (b != nullptr && b->ops.prefers_q8k);
}

backend::Ops TransformerModel::ops() const {
    return effective_ops(backend_, q8k_activations());
}

void TransformerModel::use_backend(const backend::Backend& b) {
    // A variant the CPU lacks would fault in its kernels (SIGILL), so
    // refuse it here with its name, as resolve_backend() does (i#1226).
    if (!b.available) {
        throw std::invalid_argument(
            "backend not available on this machine: " + std::string(b.name));
    }
    backend_ = &b;
    prepare_cpu_layout();
}

struct TransformerModel::PackedSet {
    std::vector<std::unique_ptr<backend::PackedBlock32>> mats;
    std::uint64_t bytes = 0;

    /** The copies as raw pointers, for one register or unregister. */
    std::vector<backend::PackedBlock32*> ptrs() const {
        std::vector<backend::PackedBlock32*> p;
        for (const auto& m : mats) {
            p.push_back(m.get());
        }
        return p;
    }
    /** Unregisters the whole set in one step, then frees it. */
    ~PackedSet() { backend::unregister_packed(ptrs()); }
};

std::uint64_t TransformerModel::packed_bytes() const {
    return packed_ != nullptr ? packed_->bytes : 0;
}

void TransformerModel::prepare_cpu_layout() {
    // A backend that does not read the copy (a GPU one, sse4) frees it,
    // so a GPU run does not hold a second copy of the weights.
    if (backend_ == nullptr || !backend_->ops.packs_block32) {
        packed_.reset();
        return;
    }
    if (packed_ != nullptr) {
        return;
    }
    if (!sys::env_flag("LOCUS_CPU_REPACK", true)) {
        return;
    }
    // The copy is anonymous memory about the size of the weights it
    // covers; the mapped pages it replaces go cold and the kernel may
    // reclaim them. A streamed model
    // keeps the rows as stored, and so does one whose weights and copy
    // would pass 3/4 of RAM.
    const std::uint64_t ram = sys::total_ram_bytes();
    if (weights_stream(weight_bytes_, ram)) {
        return;
    }
    std::vector<const Mat*> todo;
    const auto add = [&](const Mat& w) {
        if (backend::packs_block32(w) &&
            std::none_of(todo.begin(), todo.end(), [&](const Mat* o) {
                return o->data == w.data;
            })) {
            todo.push_back(&w);
        }
    };
    for (std::uint32_t l = layer_begin_; l < layer_end_; ++l) {
        for_each_static_mat(layers_[l], add);
    }
    add(out_w_);
    std::uint64_t bytes = 0;
    for (const Mat* w : todo) {
        bytes += backend::packed_size(*w);
    }
    if (todo.empty() || weight_bytes_ + bytes > ram / 4 * 3) {
        return;
    }
    auto set = std::make_shared<PackedSet>();
    set->mats.resize(todo.size());
    sys::ThreadPool::instance().parallel_for(
        todo.size(), [&](std::size_t i) {
            set->mats[i] =
                std::make_unique<backend::PackedBlock32>(*todo[i]);
        });
    set->bytes = bytes;
    // One publish for the whole model (not one per matrix).
    backend::register_packed(set->ptrs());
    packed_ = std::move(set);
}

namespace {

/**
 * Runs fn(t) for each of a batch's n tokens across the pool (i#1076):
 * the per-token norm, SwiGLU and residual steps of a prefill, which ran
 * on the calling thread alone with the other cores idle. Each token's
 * floats are computed as before, so the bits do not change.
 * @param n The token count.
 * @param fn Called once per token index; it must touch only that
 *     token's rows.
 */
template <typename F>
void for_tokens(std::uint32_t n, const F& fn) {
    if (n == 1) {
        fn(0u);
        return;
    }
    sys::ThreadPool::instance().parallel_for(n, [&](std::size_t t) {
        fn(static_cast<std::uint32_t>(t));
    });
}

/** Row-splits w across the pool through kernel mv (see matvec_mt). */
void matvec_rows_mt(const backend::Ops& op,
                    decltype(backend::Ops::matvec) mv,
                    const Mat& w, std::span<const float> x,
                    std::span<float> out) {
    // A backend whose matvec is not re-entrant (Vulkan's single
    // VulkanContext singleton) must run inline: parallel calls
    // crash the driver. A self-parallel one (CUDA) gets the whole
    // matrix: one launch, and one weight-pool page per weight.
    if (!backend::splits_rows(op)) {
        mv(w, x, out);
        return;
    }
    const std::size_t t = mt_slices(w.rows);
    if (t <= 1) {
        mv(w, x, out);
        return;
    }
    sys::ThreadPool::instance().parallel_for(t, [&](std::size_t i) {
        const std::uint32_t r0 = slice_row(w.rows, i, t);
        const std::uint32_t r1 = slice_row(w.rows, i + 1, t);
        mv(backend::mat_rows(w, r0, r1 - r0), x,
           out.subspan(r0, r1 - r0));
    });
}

}  // namespace

namespace {

/** The kernel matvec_mt runs for w: matvec_q8k for the quantized-
 *  activation types when the R16 mode is on, else matvec. */
decltype(backend::Ops::matvec) matvec_kernel(const backend::Ops& op,
                                             const Mat& w) {
    return (op.matvec_q8k != nullptr &&
            backend::uses_quantized_activation(w.type))
               ? op.matvec_q8k
               : op.matvec;
}

}  // namespace

void matvec_mt(const backend::Ops& op, const Mat& w,
               std::span<const float> x, std::span<float> out) {
    // R16 ggml parity: QK_K weight types integer-dot a Q8_K-quantized
    // activation (matches llama.cpp bit-for-bit); everything else keeps
    // the f32-activation dot. Each backend points matvec_q8k at its own
    // Q8_K entry (scalar/cuda/sse4), falling back to scalar for types it
    // does not vectorize. Re-quantizing x per row-slice below is
    // O(cols) vs the O(rows_slice*cols) dot -- negligible.
    matvec_rows_mt(op, matvec_kernel(op, w), w, x, out);
}

void matvec_mt_group(const backend::Ops& op,
                     std::span<const MatvecJob> jobs) {
    std::uint64_t total = 0;
    for (const MatvecJob& j : jobs) {
        total += j.w.rows;
    }
    const std::size_t t =
        backend::splits_rows(op)
            ? mt_slices(static_cast<std::uint32_t>(total))
            : 0;
    if (t <= 1) {
        for (const MatvecJob& j : jobs) {
            matvec_kernel(op, j.w)(j.w, j.x, j.out);
        }
        return;
    }
    // (job, first row, row count) per slice, at least one per job. A
    // job's share of the t slices follows its bytes, not its rows (the
    // dot's cost): Q4_K_M stores attn_v as Q6_K in some layers, with
    // rows 1.46x as big as attn_q's Q4_K, and the pool waits for the
    // biggest slice (i#1956: Llama 3.2 1B Q4_K_M decode +5%).
    struct Slice {
        std::size_t job;
        std::uint32_t r0, n;
    };
    thread_local std::vector<Slice> slices;
    slices.clear();
    std::uint64_t total_bytes = 0;
    for (const MatvecJob& j : jobs) {
        total_bytes += std::uint64_t{j.w.rows} * backend::mat_row_bytes(j.w);
    }
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        const std::uint32_t rows = jobs[k].w.rows;
        const std::uint64_t bytes =
            std::uint64_t{rows} * backend::mat_row_bytes(jobs[k].w);
        const std::uint64_t s = std::max<std::uint64_t>(
            1, (bytes * t + total_bytes / 2) / total_bytes);
        for (std::uint64_t i = 0; i < s; ++i) {
            const std::uint32_t r0 = slice_row(rows, i, s);
            const std::uint32_t r1 = slice_row(rows, i + 1, s);
            if (r1 > r0) {
                slices.push_back({k, r0, r1 - r0});
            }
        }
    }
    const std::vector<Slice>& sl = slices;
    sys::ThreadPool::instance().parallel_for(
        sl.size(), [&](std::size_t i) {
            const MatvecJob& j = jobs[sl[i].job];
            matvec_kernel(op, j.w)(
                backend::mat_rows(j.w, sl[i].r0, sl[i].n), j.x,
               j.out.subspan(sl[i].r0, sl[i].n));
        });
}

float dsa_index_score(std::span<const float> q,
                      std::span<const float> w,
                      std::span<const float> k) {
    const std::size_t d = k.size();
    float score = 0.0f;
    for (std::size_t h = 0; h < w.size(); ++h) {
        const float* qh = q.data() + h * d;
        float dot = 0.0f;
        for (std::size_t i = 0; i < d; ++i) {
            dot += qh[i] * k[i];
        }
        if (dot > 0.0f) {  // ReLU
            score += w[h] * dot;
        }
    }
    return score;
}

const backend::Backend& TransformerModel::use_backend_for(
    std::string_view choice, kv::KvType kv_type, std::string* why) {
    std::string note;
    const backend::Backend& b = [&]() -> const backend::Backend& {
        if (!backend::backend_defaulted(choice)) {
            note = choice.empty() ? "LOCUS_BACKEND" : "--backend";
            const backend::Backend& r = backend::resolve_backend(choice);
            use_backend(r);
            return r;
        }
        const auto usable = [](const backend::Backend* p) {
            return p != nullptr && p->available && p->selectable;
        };
        const backend::Backend* mt = backend::find_backend("metal");
        if (usable(mt)) {
            std::string not_taken;
            if (kv_type == kv::KvType::kF32 || kv_type == kv::KvType::kF16) {
                use_backend(*mt);  // metal_forward_why_not reads it
                not_taken = metal_forward_why_not();
                if (not_taken.empty()) {
                    note = "default; metal_forward takes this model";
                    return *mt;
                }
            } else {
                const char* name =
                    kv_type == kv::KvType::kQ8 ? "q8" : "q4";
                not_taken = std::string("a ") + name +
                            " KV cache (metal_forward takes f32 and f16)";
            }
            note = "default; metal_forward does not take this model: " +
                   not_taken + "; metal would be used if it did";
            // Not Metal's per-op path: Vulkan, where it is usable.
            if (const backend::Backend* vk = backend::find_backend("vulkan");
                usable(vk)) {
                use_backend(*vk);
                return *vk;
            }
        } else if (const backend::Backend* cu = backend::find_backend("cuda");
                   usable(cu)) {
            // i#1253: CUDA when its one-submit forward takes the model
            // (an f32 or f16 KV cache, the ones with a device mirror,
            // i#1441; a plain llama or qwen2 with no MoE, and
            // weights within the pool's budget, about 80% of free
            // VRAM). Else the CPU: the per-op CUDA path paged a model
            // over the budget and ran slower than the CPU on a 2 GB card
            // (Orpheus 3B decode 1.6 against 6.5 tok/s).
            const auto mb = [](std::uint64_t b) {
                return std::to_string(b >> 20);
            };
            const std::size_t budget = cu->ops.pool_budget != nullptr
                                           ? cu->ops.pool_budget()
                                           : 0;
            const std::string size =
                mb(weight_bytes_) + " MB of weights, a " + mb(budget) +
                " MB weight pool";
            if (!kv::PagedKvCache::mirrorable(kv_type)) {
                note = "default; a KV cache that is not f32 or f16 "
                       "(cuda_forward takes those): the best backend here";
            } else {
                use_backend(*cu);  // cuda_forward_supported reads it
                if (cuda_forward_supported()) {
                    note = "default; the model fits the CUDA device (" +
                           size + ")";
                    return *cu;
                }
                note = "default; cuda_forward does not take this model (" +
                       size + "): the best backend here";
            }
        } else {
            note = "default; the best backend here";
        }
        const backend::Backend& r = backend::best_backend();
        use_backend(r);
        return r;
    }();
    if (why != nullptr) *why = std::move(note);
    return b;
}

TransformerModel TransformerModel::load(const GgufFile& g,
                            std::uint32_t layer_begin,
                            std::uint32_t layer_end) {
    const auto arch_name = g.get_string("general.architecture");
    const ArchSpec* spec =
        find_arch(arch_name.value_or("<missing>"));
    if (spec == nullptr) {
        std::string supported;
        for (const ArchSpec& a : archs()) {
            supported += supported.empty() ? "" : ", ";
            supported += a.name;
        }
        throw Error("unsupported general.architecture \"" +
                    std::string(arch_name.value_or("")) +
                    "\" (supported: " + supported + ")");
    }

    TransformerModel m;
    m.spec_ = spec;
    m.file_backed_ = g.file_backed();
    std::uint64_t weight_bytes = 0;
    g.for_each_file([&](const GgufFile& f) {  // every shard
        for (const TensorInfo& t : f.tensors()) {
            weight_bytes += t.nbytes;
        }
    });
    m.advise_weights_ = readahead_enabled() &&
                        weights_stream(weight_bytes, sys::total_ram_bytes());
    Hparams& hp = m.hp_;
    const std::string p = std::string(spec->name) + ".";

    hp.n_embd = need_uint(g, p + "embedding_length");
    hp.n_layers = need_uint(g, p + "block_count");
    hp.n_heads = need_uint(g, p + "attention.head_count");
    hp.n_kv_heads = static_cast<std::uint32_t>(
        g.get_uint(p + "attention.head_count_kv")
            .value_or(hp.n_heads));
    // All-MoE arches (deepseek41) carry no dense width; a dense
    // layer's need_mat still rejects n_ff 0.
    hp.n_ff = static_cast<std::uint32_t>(
        g.get_uint(p + "feed_forward_length").value_or(0));
    hp.n_ctx = need_uint(g, p + "context_length");
    hp.n_expert = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_count").value_or(0));
    hp.n_expert_used = static_cast<std::uint32_t>(
        g.get_uint(p + "expert_used_count").value_or(0));
    if (hp.n_expert > 0 &&
        (hp.n_expert_used == 0 ||
         hp.n_expert_used > hp.n_expert)) {
        throw Error("invalid expert_used_count");
    }
    hp.rms_eps = get_float(
        g, p + "attention.layer_norm_rms_epsilon", 1e-5f);
    hp.rope_freq_base =
        get_float(g, p + "rope.freq_base", 10000.0f);
    spec->load_hparams(g, p, hp);
    check_widths(hp);

    const TensorInfo* embd = g.find_tensor("token_embd.weight");
    if (embd == nullptr) {
        throw Error("missing tensor: token_embd.weight");
    }
    hp.n_vocab = static_cast<std::uint32_t>(embd->ne[1]);

    // Slice-only loading (multi-server, DESIGN.md R15+): a stage loads
    // only its owned layer range [layer_begin, layer_end); layer_end 0
    // (or past the end) means the whole model. layers_ stays indexed by
    // absolute layer number -- skipped layers are default-constructed
    // and never touched -- so forward_layers' absolute layers_[l] needs
    // no remap; only the pages of the owned layers ever fault in.
    if (layer_end == 0 || layer_end > hp.n_layers) {
        layer_end = hp.n_layers;
    }
    if (layer_begin >= layer_end) {
        throw Error("invalid layer range for load");
    }
    m.layer_begin_ = layer_begin;
    m.layer_end_ = layer_end;
    m.weight_bytes_ =
        stage_weight_bytes(g, layer_begin, layer_end, hp.n_layers);
    // A stage maps only the model-level weights it runs (i#29): the
    // embedding on the first stage, the output norm and head on the
    // last. A tied head is the embedding, so a last stage keeps it.
    const bool first = layer_begin == 0;
    const bool last = layer_end == hp.n_layers;
    const bool tied = g.find_tensor("output.weight") == nullptr;
    if (first || (last && tied)) {
        m.embd_ = need_mat(g, "token_embd.weight", hp.n_embd,
                           hp.n_vocab);
    }

    m.layers_.resize(hp.n_layers);
    for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
        if (l < layer_begin || l >= layer_end) {
            continue;  // slice-only: skip layers this stage does not own
        }
        const std::string bp = "blk." + std::to_string(l) + ".";
        Layer lay;
        lay.attn_norm = need_vec(g, bp + "attn_norm.weight",
                                 hp.n_embd);
        // Most arches name the pre-FFN norm ffn_norm.weight; a few
        // (dbrx: attn_output_norm.weight) use a different name and
        // fill lay.ffn_norm in their load_attention, so load it here
        // only when present.
        if (g.find_tensor(bp + "ffn_norm.weight") != nullptr) {
            lay.ffn_norm =
                need_vec(g, bp + "ffn_norm.weight", hp.n_embd);
        }
        spec->load_attention(g, bp, hp, lay);
        const bool moe_layer =
            hp.n_expert > 0 && l >= hp.n_dense_lead;
        if (moe_layer) {
            // Experts read and write the latent width under a latent
            // MoE (muse-spark); the router still reads the stream.
            const std::uint32_t ew =
                hp.moe_latent > 0 ? hp.moe_latent : hp.n_embd;
            lay.gate_inp = need_mat(g, bp + "ffn_gate_inp.weight",
                                    hp.n_embd, hp.n_expert);
            lay.gate_exps =
                need_mat3(g, bp + "ffn_gate_exps.weight",
                          ew, hp.n_ff_exp, hp.n_expert);
            lay.up_exps =
                need_mat3(g, bp + "ffn_up_exps.weight",
                          ew, hp.n_ff_exp, hp.n_expert);
            lay.down_exps =
                need_mat3(g, bp + "ffn_down_exps.weight",
                          hp.n_ff_exp, ew, hp.n_expert);
            if (g.find_tensor(bp + "exp_probs_b.bias") !=
                nullptr) {
                lay.exp_probs_b = need_vec(
                    g, bp + "exp_probs_b.bias", hp.n_expert);
            }
            if (hp.n_expert_shared > 0) {
                const std::uint32_t sh =
                    hp.n_ff_shexp > 0
                        ? hp.n_ff_shexp
                        : hp.n_ff_exp * hp.n_expert_shared;
                lay.gate_shexp =
                    need_mat(g, bp + "ffn_gate_shexp.weight",
                             hp.n_embd, sh);
                lay.up_shexp =
                    need_mat(g, bp + "ffn_up_shexp.weight",
                             hp.n_embd, sh);
                lay.down_shexp =
                    need_mat(g, bp + "ffn_down_shexp.weight",
                             sh, hp.n_embd);
                // qwen2moe gates the shared expert by sigmoid of a
                // 1-logit projection; absent on deepseek2 (ungated).
                if (g.find_tensor(bp + "ffn_gate_inp_shexp.weight") !=
                    nullptr) {
                    lay.gate_inp_shexp = need_mat(
                        g, bp + "ffn_gate_inp_shexp.weight",
                        hp.n_embd, 1);
                }
            }
        } else {
            lay.w_gate = need_mat(g, bp + "ffn_gate.weight",
                                  hp.n_embd, hp.n_ff);
            lay.w_up = need_mat(g, bp + "ffn_up.weight",
                                hp.n_embd, hp.n_ff);
            lay.w_down = need_mat(g, bp + "ffn_down.weight",
                                  hp.n_ff, hp.n_embd);
        }
        m.layers_[l] = std::move(lay);  // absolute-indexed slot
    }

    m.backend_ = &backend::best_backend();
    m.moe_hybrid_ = std::make_shared<MoeHybrid>();
    if (g.find_tensor("rope_freqs.weight") != nullptr) {
        m.rope_factors_ =
            need_vec(g, "rope_freqs.weight", hp.head_dim / 2);
    }
    if (last) {
        m.out_norm_ = need_vec(g, "output_norm.weight", hp.n_embd);
        // Tied embeddings when output.weight is absent.
        m.out_w_ = tied ? m.embd_
                        : need_mat(g, "output.weight", hp.n_embd,
                                   hp.n_vocab);
    }

    // R9 static pinning (opt-in): wire every non-expert weight
    // into RAM so per-token streaming is only the routed
    // experts. Policy decision on a small-RAM host, hence the
    // env gate; failures degrade to plain demand paging.
    if (sys::env_flag("LOCUS_PIN_STATIC", false)) {
        std::size_t locked = 0, failed = 0;
        auto pin_bytes = [&](const void* p, std::size_t n) {
            if (p == nullptr || n == 0) {
                return;
            }
            (sys::lock_resident(p, n) ? locked : failed) += n;
        };
        auto pin = [&](const Mat& w) {
            if (w.data != nullptr && w.rows > 0) {
                pin_bytes(w.data,
                          w.rows * backend::mat_row_bytes(w));
            }
        };
        for (const Layer& lay : m.layers_) {
            for_each_static_mat(lay, pin);
            pin_bytes(lay.attn_norm.data(),
                      lay.attn_norm.size_bytes());
            pin_bytes(lay.ffn_norm.data(),
                      lay.ffn_norm.size_bytes());
            pin_bytes(lay.kv_a_norm.data(),
                      lay.kv_a_norm.size_bytes());
            pin_bytes(lay.q_a_norm.data(),
                      lay.q_a_norm.size_bytes());
            pin_bytes(lay.exp_probs_b.data(),
                      lay.exp_probs_b.size_bytes());
            pin_bytes(lay.idx_k_norm.data(),
                      lay.idx_k_norm.size_bytes());
            pin_bytes(lay.idx_k_norm_b.data(),
                      lay.idx_k_norm_b.size_bytes());
        }
        pin(m.embd_);
        if (m.out_w_.data != m.embd_.data) {
            pin(m.out_w_);
        }
        pin_bytes(m.out_norm_.data(), m.out_norm_.size_bytes());
        pin_bytes(m.rope_factors_.data(),
                  m.rope_factors_.size_bytes());
        std::fprintf(stderr,
                     "locus: pinned %zu MB static weights"
                     " (%zu MB failed)\n",
                     locked >> 20, failed >> 20);
    }
    m.stage_metrics_ = std::make_shared<StageMetrics>(m.hp_.n_layers);
    // No copy here: use_backend makes it once the backend is chosen
    // (use_backend_for may move the model to a GPU first).
    return m;
}

TransformerModel::Workspace TransformerModel::make_workspace() const {
    Workspace ws;
    const bool mla = hp_.kv_lora_rank > 0;
    ws.x.resize(hp_.n_embd);
    ws.xb.resize(hp_.n_embd);
    ws.xb2.resize(hp_.n_embd);
    // GQA q / attention output are n_heads * head_dim wide: n_embd
    // on most arches, wider when head_dim != n_embd / n_heads
    // (qwen3moe).
    const std::uint32_t q_dim = hp_.n_heads * hp_.head_dim;
    ws.q.resize(mla || q_dim > hp_.n_embd ? q_dim : hp_.n_embd);
    ws.att.resize(hp_.n_ctx);
    const std::uint32_t ff = std::max(
        {hp_.n_ff, hp_.n_ff_exp,
         hp_.n_ff_exp * hp_.n_expert_shared, hp_.n_ff_shexp});
    ws.gate.resize(ff);
    ws.up.resize(ff);
    ws.out.resize(mla           ? hp_.n_heads * hp_.v_head_dim
                  : q_dim > hp_.n_embd ? q_dim
                                       : hp_.n_embd);
    ws.router.resize(hp_.n_expert);
    ws.moe_acc.resize(hp_.n_expert > 0 ? hp_.n_embd : 0);
    if (mla) {
        ws.kv_a.resize(hp_.kv_lora_rank + hp_.qk_rope_dim);
        ws.q_abs.resize(hp_.kv_lora_rank);
        ws.latent.resize(hp_.kv_lora_rank);
        ws.q_a.resize(hp_.q_lora_rank);
    }
    if (hp_.idx_heads > 0) {
        ws.idx_q.resize(static_cast<std::size_t>(hp_.idx_heads) *
                        hp_.idx_dim);
        ws.idx_w.resize(hp_.idx_heads);
        ws.idx_scores.resize(hp_.n_ctx);
        ws.idx_sel.reserve(hp_.idx_top_k);
    }
    return ws;
}

namespace {
// The paged-cache geometry make_cache and kv_pool_bytes share, so a
// pre-allocation size estimate matches what make_cache then allocates.
// Sized to the layers this model loaded (the whole model for a normal
// load; a stage's slice under slice-only loading), with layer_base
// recorded so callers keep passing absolute layer indices while the
// cache stores only [layer_base, layer_end).
kv::PagedKvCache::Geometry cache_geometry(std::uint32_t n_layers_slice,
                                          std::uint32_t layer_base,
                                          std::uint32_t kv_dim,
                                          std::uint32_t n_ctx,
                                          std::uint32_t n_blocks,
                                          kv::KvType kv_type) {
    kv::PagedKvCache::Geometry geom;
    geom.n_layers = n_layers_slice;
    geom.layer_base = layer_base;
    geom.kv_dim = kv_dim;
    geom.block_tokens = 16;
    geom.kv_type = kv_type;
    // Default pool covers min(n_ctx, 4096) tokens: long-context
    // models (128k+) would otherwise demand tens of GB up front.
    // Callers wanting more pass n_blocks explicitly.
    const std::uint32_t cap_tokens = std::min(n_ctx, 4096u);
    geom.n_blocks = n_blocks != 0
                        ? n_blocks
                        : (cap_tokens + geom.block_tokens - 1) /
                              geom.block_tokens;
    return geom;
}
}  // namespace

std::uint32_t TransformerModel::cache_layer_count() const {
    return spec_->cache_layers != nullptr ? spec_->cache_layers(hp_)
                                          : layer_end_ - layer_begin_;
}

std::size_t TransformerModel::kv_pool_bytes(std::uint32_t n_blocks,
                                      kv::KvType kv_type) const {
    const auto geom = cache_geometry(cache_layer_count(),
                                     layer_begin_, spec_->kv_dim(hp_),
                                     hp_.n_ctx, n_blocks, kv_type);
    // F32 commits pool_floats() floats; a quantized pool commits
    // pool_bytes() bytes.
    return kv_type == kv::KvType::kF32
               ? kv::PagedKvCache::pool_floats(geom) * sizeof(float)
               : kv::PagedKvCache::pool_bytes(geom);
}

std::uint32_t TransformerModel::cache_tokens(std::uint32_t n_blocks) const {
    const auto geom = cache_geometry(cache_layer_count(), layer_begin_,
                                     spec_->kv_dim(hp_), hp_.n_ctx, n_blocks,
                                     kv::KvType::kF32);
    return geom.n_blocks * geom.block_tokens;
}

kv::PagedKvCache TransformerModel::make_cache(
    std::uint32_t n_blocks, kv::KvType kv_type) const {
    const kv::PagedKvCache::Geometry geom =
        cache_geometry(cache_layer_count(), layer_begin_,
                       spec_->kv_dim(hp_), hp_.n_ctx, n_blocks, kv_type);
    // GPU-mapped KV pool when the backend provides one (alloc_kv is
    // set only for Vulkan today; it hands back unified-memory float*).
    if (backend_->ops.alloc_kv != nullptr) {
        if (backend_->name == "vulkan") {
            // A KV mirror only where these weights still fit (i#1687).
            backend::vulkan_kv_mirror_reserve(weight_bytes_);
        }
        if (kv_type == kv::KvType::kF32) {
            float* storage = backend_->ops.alloc_kv(
                kv::PagedKvCache::pool_floats(geom));
            if (storage != nullptr) {
                kv::PagedKvCache c(geom, storage, backend_->ops.free_kv);
                c.attach_device_sync({backend_->ops.kv_pull,
                                      backend_->ops.kv_push,
                                      backend_->ops.kv_to_host});
                return c;
            }
        } else {
            // R14 #45: quantized GPU-mapped KV pool. Size the float
            // allocation to cover pool_bytes and reinterpret to the
            // byte pool the Vulkan attention shaders quantize into
            // and read back (block-of-32 Q8/Q4 layout).
            const std::size_t bytes =
                kv::PagedKvCache::pool_bytes(geom);
            float* storage =
                backend_->ops.alloc_kv((bytes + 3) / 4);
            if (storage != nullptr) {
                kv::PagedKvCache c(
                    geom, reinterpret_cast<std::uint8_t*>(storage),
                    backend_->ops.free_kv);
                c.attach_device_sync({backend_->ops.kv_pull,
                                      backend_->ops.kv_push,
                                      backend_->ops.kv_to_host});
                return c;
            }
        }
    }
    kv::PagedKvCache cache(geom);
    // A device mirror of the host pool when the backend keeps one
    // (CUDA, i#466); none when it does not fit on the device. Plain
    // attention, and qwen2's where the CUDA forward takes the model
    // (i#1196): their host paths write just the (layer, pos) rows they
    // sync after each attention.
    // An F16 cache's mirror holds its halves (i#1420), so the GPU attends
    // over the values the host would.
    if (kv::PagedKvCache::mirrorable(kv_type) &&
        (spec_->plain_attention ||
         (spec_->qwen2_attention && cuda_forward_supported())) &&
        backend_->ops.kv_mirror_alloc != nullptr) {
        void* dev = backend_->ops.kv_mirror_alloc(
            kv::PagedKvCache::pool_floats(geom), cache.mirror_elem_bytes());
        if (dev != nullptr) {
            cache.attach_mirror({dev, backend_->ops.kv_mirror_store,
                                 backend_->ops.kv_mirror_free,
                                 backend_->ops.kv_mirror_commit});
        }
    }
    return cache;
}

void TransformerModel::scale_logits(std::span<float> logits) const {
    if (hp_.logit_scale != 1.0f) {
        for (float& v : logits) {
            v *= hp_.logit_scale;
        }
    }
    if (hp_.final_logit_softcap > 0.0f) {
        const float cap = hp_.final_logit_softcap;
        for (float& v : logits) {
            v = cap * std::tanh(v / cap);
        }
    }
}

void TransformerModel::scale_embedding(std::span<float> x) const {
    if (hp_.embd_scale != 1.0f) {
        for (std::uint32_t i = 0; i < hp_.n_embd; ++i) {
            x[i] *= hp_.embd_scale;
        }
    }
}

void TransformerModel::add_residual(float* x, const float* d,
                                    std::size_t n) const {
    // The plain add when the scale is 1, so other archs keep their bits.
    if (hp_.residual_scale == 1.0f) {
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += d[i];
        }
        return;
    }
    const float s = hp_.residual_scale;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] += s * d[i];
    }
}

void TransformerModel::forward_embedding(
    tok::TokenId token, std::span<const float> embd_in,
    kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq, Workspace& ws,
    std::span<float> logits, LogitRows rows,
    std::span<float> normed_out) const {
    if (normed_out.size() < hp_.n_embd) {
        throw std::invalid_argument(
            "forward_embedding: normed_out must hold n_embd floats");
    }
    // forward()'s checks: vulkan_forward reads the token's row and the
    // head rows unchecked.
    if (embd_in.empty() &&
        (token < 0 || static_cast<std::uint32_t>(token) >= hp_.n_vocab)) {
        throw std::invalid_argument("token id out of vocab");
    }
    if (rows.end == 0) {
        rows = {0, hp_.n_vocab};
    }
    if (rows.begin >= rows.end || rows.end > hp_.n_vocab) {
        throw std::invalid_argument("forward_embedding: bad logit row range");
    }
    StageLap lap(stage_metrics_.get());
    if (backend_->name == "vulkan" &&
        backend::vulkan_forward(*this, embd_in.empty() ? token : 0, cache,
                                seq, logits, rows.begin, rows.end, embd_in,
                                normed_out)) {
        lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
        return;
    }
    forward_layers(token, embd_in, 0, hp_.n_layers, cache, seq, ws, logits,
                   rows);
    std::copy_n(ws.xb.begin(), hp_.n_embd, normed_out.begin());
}

void TransformerModel::forward_embeddings(std::span<const EmbedStep> steps,
                                          kv::PagedKvCache& cache,
                                          Workspace& ws,
                                          LogitRows rows) const {
    if (rows.end == 0) {
        rows = {0, hp_.n_vocab};
    }
    if (rows.begin >= rows.end || rows.end > hp_.n_vocab) {
        throw std::invalid_argument(
            "forward_embeddings: bad logit row range");
    }
    // forward_embedding's checks for every step first, so the GPU path
    // never sees a bad one; and no sequence twice.
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const EmbedStep& st = steps[i];
        if (st.seq == nullptr || st.normed_out.size() < hp_.n_embd ||
            st.logits.size() < hp_.n_vocab ||
            (!st.embd_in.empty() && st.embd_in.size() != hp_.n_embd)) {
            throw std::invalid_argument(
                "forward_embeddings: bad step buffers");
        }
        if (st.embd_in.empty() &&
            (st.token < 0 ||
             static_cast<std::uint32_t>(st.token) >= hp_.n_vocab)) {
            throw std::invalid_argument("token id out of vocab");
        }
        // All or nothing: no step may fail after another has advanced.
        if (st.seq->n_tokens >= hp_.n_ctx ||
            st.seq->n_tokens >= cache.capacity(*st.seq)) {
            throw std::invalid_argument("seq capacity not ensured");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (steps[j].seq == st.seq) {
                throw std::invalid_argument(
                    "forward_embeddings: a sequence appears twice");
            }
        }
    }
    StageLap lap(stage_metrics_.get());
    // Batch-invariant mode: one sequence takes the multi-sequence
    // kernels too (#432).
    if (backend_->name == "vulkan" &&
        (steps.size() > 1 || backend::vulkan_batch_invariant()) &&
        backend::vulkan_forward_multi(*this, steps, cache, rows.begin,
                                      rows.end)) {
        lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
        return;
    }
    for (const EmbedStep& st : steps) {
        forward_embedding(st.token, st.embd_in, cache, *st.seq, ws,
                          st.logits, rows, st.normed_out);
    }
}

void TransformerModel::forward(tok::TokenId token,
                         kv::PagedKvCache& cache,
                         kv::PagedKvCache::Seq& seq, Workspace& ws,
                         std::span<float> logits, LogitRows rows) const {
    using namespace locus::backend;

    if (token < 0 ||
        static_cast<std::uint32_t>(token) >= hp_.n_vocab) {
        throw std::invalid_argument("token id out of vocab");
    }
    if (rows.end == 0) {
        rows = {0, hp_.n_vocab};
    }
    if (rows.begin >= rows.end || rows.end > hp_.n_vocab) {
        throw std::invalid_argument("forward: bad logit row range");
    }
    StageLap lap(stage_metrics_.get());
    // Batch-invariant mode: a lone sequence takes the multi-sequence
    // kernels too, so its bits match a batched decode's (#432).
    const bool multi_one =
        backend_->name == "vulkan" && backend::vulkan_batch_invariant();
    std::vector<float> normed1(multi_one ? hp_.n_embd : 0);
    const EmbedStep one{token, {}, &seq, logits, normed1};
    if (multi_one &&
        backend::vulkan_forward_multi(
            *this, std::span<const EmbedStep>(&one, 1), cache, rows.begin,
            rows.end)) {
        lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
    } else if (backend_->name == "vulkan" &&
        vulkan_forward(*this, token, cache, seq, logits, rows.begin,
                       rows.end)) {
        lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
    } else {
        // The whole stack is the [0, n_layers) slice. forward_layers
        // holds the one shared implementation; pipeline stages run
        // sub-ranges.
        forward_layers(token, {}, 0, hp_.n_layers, cache, seq, ws, logits,
                       rows);
    }
    // Rows outside the range are -inf on every path, whether or not the
    // path skipped them (an arch hook may compute the whole head).
    const float ninf = -std::numeric_limits<float>::infinity();
    std::fill(logits.begin(), logits.begin() + rows.begin, ninf);
    std::fill(logits.begin() + rows.end, logits.begin() + hp_.n_vocab, ninf);
}

void TransformerModel::prefetch_after(const backend::Ops& op, std::uint32_t l,
                                      std::uint32_t layer_end, bool last,
                                      const backend::Mat& head) const {
    // The same one-step-ahead schedule feeds both tiers: madvise (SSD
    // -> page cache) and, on backends with a weight pager, op.prefetch
    // (host -> device).
    if (l + 1 < layer_end) {
        if (advise_weights_) {
            advise_layer_statics(layers_[l + 1]);
        }
        if (op.prefetch != nullptr) {
            for_each_static_mat(layers_[l + 1], [&](const backend::Mat& m) {
                if (m.data != nullptr && m.rows > 0) {
                    op.prefetch(m);
                }
            });
        }
    } else if (last) {
        if (advise_weights_) {
            advise_mat(head);
        }
        if (op.prefetch != nullptr) {
            op.prefetch(head);
        }
    }
}

void TransformerModel::attend_one(const backend::Ops& op, const Layer& lay,
                                  std::uint32_t l, kv::PagedKvCache& cache,
                                  kv::PagedKvCache::Seq& seq,
                                  std::uint32_t pos, std::span<float> x,
                                  Workspace& ws, StageLap& lap) const {
    apply_norm(x, lay.attn_norm, hp_.rms_eps, ws.xb);
    lap.lap(l, Stage::kNorm);
    spec_->attention(*this, lay, cache, seq, ws, l, pos);
    // The attention output is wo.cols wide (n_heads * head_dim for GQA),
    // which ws.out (max of it and n_embd) can exceed.
    matvec_mt(op, lay.wo, {ws.out.data(), lay.wo.cols}, ws.xb2);
    add_residual(x.data(), ws.xb2.data(), hp_.n_embd);
    lap.lap(l, Stage::kAttention);
}

void TransformerModel::attend_plain_batch(
    const backend::Ops& op, const Layer& lay, std::uint32_t l,
    kv::PagedKvCache& cache, std::span<kv::PagedKvCache::Seq* const> seqs,
    std::span<const std::uint32_t> pos, BatchBufs& b, StageLap& lap) const {
    const auto n = static_cast<std::uint32_t>(seqs.size());
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t hd = hp_.head_dim;
    const std::size_t kv_dim = std::size_t{hp_.n_kv_heads} * hd;
    // q and the attention output: n_heads * head_dim per token (wq's
    // rows, wo's cols), not always n_embd (Mistral Small 3.1: 4096).
    const std::uint32_t qd = hp_.n_heads * hd;
    const std::uint32_t group = hp_.n_heads / hp_.n_kv_heads;
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::size_t o = static_cast<std::size_t>(t) * E;
        apply_norm({b.x.data() + o, E}, lay.attn_norm, hp_.rms_eps,
                   {b.xbf.data() + o, E});
    }
    lap.lap(l, Stage::kNorm);
    matvec_batch(op, lay.wq, b.xbf, b.q, n);
    matvec_batch(op, lay.wk, b.xbf, b.k, n);
    matvec_batch(op, lay.wv, b.xbf, b.v, n);
    // A non-f32 cache (forward_batch_decode lets one in only where the
    // attention reads its rows as stored: f16, q8 or q4, i#1356 /
    // i#1374): RoPE on the batch's own K rows, then each stored through
    // the codec.
    const bool stored = cache.quantized();
    for (std::uint32_t t = 0; t < n; ++t) {
        const kv::PagedKvCache::Seq& s = *seqs[t];
        const std::span<float> q(b.q.data() + std::size_t{t} * qd, qd);
        float* const kt = b.k.data() + std::size_t{t} * kv_dim;
        float* const vt = b.v.data() + std::size_t{t} * kv_dim;
        float* krow = kt;
        if (!stored) {
            krow = cache.k(s, l, pos[t]);
            std::copy_n(kt, kv_dim, krow);
            std::copy_n(vt, kv_dim, cache.v(s, l, pos[t]));
        }
        backend::rope_norm(q, hp_.n_heads, hd, pos[t], hp_.rope_freq_base,
                           rope_factors());
        backend::rope_norm({krow, kv_dim}, hp_.n_kv_heads, hd, pos[t],
                           hp_.rope_freq_base, rope_factors());
        if (stored) {
            cache.store_row(s, l, pos[t], false, {kt, kv_dim});
            cache.store_row(s, l, pos[t], true, {vt, kv_dim});
        }
        cache.sync_rows(s, l, pos[t], 1);
    }
    // On the GPU over the device mirror when there is one (an F32 or F16
    // cache's, holding the host's values), else on the host.
    if (device_gqa_attend_seqs(op, cache, seqs, l, hp_, pos, b.q.data(),
                               b.xb2.data(), qd)) {
        // done on the GPU
    } else if (stored) {
        // The rows as stored, by type, as the one-token path reads them
        // (attend_quantized), so the same values and bits.
        for (std::uint32_t t = 0; t < n; ++t) {
            const kv::PagedKvCache::Seq& s = *seqs[t];
            const auto run = [&](const auto& krow, const auto& vrow) {
                gqa_attend(b.q.data() + std::size_t{t} * qd,
                           b.xb2.data() + std::size_t{t} * qd, hp_.n_heads,
                           hd, group, pos[t], hp_.kq_scale, krow, vrow,
                           kAttendMinWork, attend_isa(op));
            };
            switch (cache.geometry().kv_type) {
                case kv::KvType::kF16:
                    run([&](std::uint32_t p) {
                            return cache.half_row(s, l, p, false);
                        },
                        [&](std::uint32_t p) {
                            return cache.half_row(s, l, p, true);
                        });
                    break;
                case kv::KvType::kQ8:
                    run([&](std::uint32_t p) {
                            return KvQ8Row{cache.quant_row(s, l, p, false),
                                           0};
                        },
                        [&](std::uint32_t p) {
                            return KvQ8Row{cache.quant_row(s, l, p, true),
                                           0};
                        });
                    break;
                case kv::KvType::kQ4:
                    run([&](std::uint32_t p) {
                            return KvQ4Row{cache.quant_row(s, l, p, false),
                                           0};
                        },
                        [&](std::uint32_t p) {
                            return KvQ4Row{cache.quant_row(s, l, p, true),
                                           0};
                        });
                    break;
                case kv::KvType::kF32:
                    break;
            }
        }
    } else {
        for (std::uint32_t t = 0; t < n; ++t) {
            const kv::PagedKvCache::Seq& s = *seqs[t];
            gqa_attend(
                b.q.data() + std::size_t{t} * qd,
                b.xb2.data() + std::size_t{t} * qd, hp_.n_heads, hd, group,
                pos[t], hp_.kq_scale,
                [&](std::uint32_t p) -> const float* {
                    return cache.k(s, l, p);
                },
                [&](std::uint32_t p) -> const float* {
                    return cache.v(s, l, p);
                },
                kAttendMinWork, attend_isa(op));
        }
    }
    // wo reads the outputs at stride qd and writes at stride E, into q
    // (sized for both).
    matvec_batch(op, lay.wo, {b.xb2.data(), std::size_t{n} * qd},
                 {b.q.data(), std::size_t{n} * E}, n);
    add_residual(b.x.data(), b.q.data(), static_cast<std::size_t>(n) * E);
    lap.lap(l, Stage::kAttention);
}

void TransformerModel::ffn_one(const backend::Ops& op, const Layer& lay,
                               std::uint32_t l, Workspace& ws,
                               StageLap& lap) const {
    apply_norm(ws.x, lay.ffn_norm, hp_.rms_eps, ws.xb);
    lap.lap(l, Stage::kNorm);
    if (!lay.is_moe()) {
        const MatvecJob gu[] = {{lay.w_gate, ws.xb, ws.gate},
                                {lay.w_up, ws.xb, ws.up}};
        matvec_mt_group(op, gu);
        backend::silu_mul({ws.gate.data(), hp_.n_ff},
                          {ws.up.data(), hp_.n_ff},
                          {ws.gate.data(), hp_.n_ff});
        matvec_mt(op, lay.w_down, {ws.gate.data(), hp_.n_ff}, ws.xb2);
        add_residual(ws.x.data(), ws.xb2.data(), hp_.n_embd);
        lap.lap(l, Stage::kFfn);
    } else {
        moe_ffn(lay, ws, l);
        add_residual(ws.x.data(), ws.moe_acc.data(), hp_.n_embd);
        lap.lap(l, Stage::kMoe);
    }
}

void TransformerModel::ffn_batch(const backend::Ops& op, const Layer& lay,
                                 std::uint32_t l, BatchBufs& b,
                                 std::uint32_t n, Workspace& ws,
                                 StageLap& lap) const {
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t ff = hp_.n_ff;
    for_tokens(n, [&](std::uint32_t t) {
        const std::size_t o = static_cast<std::size_t>(t) * E;
        apply_norm({b.x.data() + o, E}, lay.ffn_norm, hp_.rms_eps,
                   {b.xbf.data() + o, E});
    });
    lap.lap(l, Stage::kNorm);
    if (!lay.is_moe()) {
        matvec_batch(op, lay.w_gate, b.xbf, b.gate, n);
        matvec_batch(op, lay.w_up, b.xbf, b.up, n);
        for_tokens(n, [&](std::uint32_t t) {
            const std::size_t o = static_cast<std::size_t>(t) * ff;
            backend::silu_mul({b.gate.data() + o, ff}, {b.up.data() + o, ff},
                              {b.gate.data() + o, ff});
        });
        matvec_batch(op, lay.w_down, b.gate, b.xb2, n);
        for_tokens(n, [&](std::uint32_t t) {
            const std::size_t o = static_cast<std::size_t>(t) * E;
            add_residual(b.x.data() + o, b.xb2.data() + o, E);
        });
        lap.lap(l, Stage::kFfn);
    } else {
        moe_ffn_batch(lay, l, b.xbf, b.x, n, ws);
        lap.lap(l, Stage::kMoe);
    }
}

void TransformerModel::forward_layers(tok::TokenId token,
                                std::span<const float> hidden_in,
                                std::uint32_t layer_begin,
                                std::uint32_t layer_end,
                                kv::PagedKvCache& cache,
                                kv::PagedKvCache::Seq& seq, Workspace& ws,
                                std::span<float> out,
                                LogitRows rows) const {
    using namespace locus::backend;

    if (layer_begin > layer_end || layer_end > hp_.n_layers) {
        throw std::invalid_argument("forward_layers: bad layer range");
    }
    // Under slice-only loading only [layer_begin_, layer_end_) is
    // resident; running outside it would read a default-constructed
    // (empty) Layer. A full load has the whole model, so this never
    // fires for the single-process path.
    if (layer_begin < layer_begin_ || layer_end > layer_end_) {
        throw std::invalid_argument(
            "forward_layers: range outside the loaded layer slice");
    }
    const bool first = layer_begin == 0;
    const bool last = layer_end == hp_.n_layers;
    // forward()'s row check, here too: forward_layers is public, and
    // the head's mat_rows would wrap on a reversed range.
    if (last && rows.end != 0 &&
        (rows.begin >= rows.end || rows.end > hp_.n_vocab)) {
        throw std::invalid_argument("forward_layers: bad logit row range");
    }
    // At layer 0 a non-empty hidden_in is the input embedding itself,
    // used instead of the token's row (Janus image tokens enter through
    // their own embedding and aligner).
    const bool embed_in = first && !hidden_in.empty();
    if (embed_in) {
        if (hidden_in.size() != hp_.n_embd) {
            throw std::invalid_argument(
                "forward_layers: an input embedding must be n_embd");
        }
    } else if (first) {
        if (token < 0 ||
            static_cast<std::uint32_t>(token) >= hp_.n_vocab) {
            throw std::invalid_argument("token id out of vocab");
        }
    } else if (hidden_in.size() != hp_.n_embd) {
        throw std::invalid_argument(
            "forward_layers: hidden_in must be n_embd");
    }
    if (out.size() != (last ? hp_.n_vocab : hp_.n_embd)) {
        throw std::invalid_argument("forward_layers: wrong out size");
    }
    if (seq.n_tokens >= hp_.n_ctx) {
        throw std::invalid_argument("context window exhausted");
    }
    if (seq.n_tokens >= cache.capacity(seq)) {
        throw std::invalid_argument("seq capacity not ensured");
    }
    // Wall time per part, one clock read each (i#285).
    StageLap lap(stage_metrics_.get());
    constexpr std::uint32_t kNoLayer = StageMetrics::kNoLayer;
    if (spec_->forward != nullptr) {
        // The arch's own whole-token forward (residual state spans
        // layers): full model, one stage.
        if (!first || !last || embed_in) {
            throw std::invalid_argument(
                "forward_layers: this arch runs the whole model only");
        }
        cache.to_host();  // the host reads and writes its rows (i#1687)
        spec_->forward(*this, token, cache, seq, ws, out);
        lap.lap(kNoLayer, Stage::kLayer);
        seq.n_tokens += 1;
        return;
    }
    // A Vulkan stage's slice runs on the GPU (i#565); the whole model
    // reaches here only after vulkan_forward declined, so skip it then.
    if (backend_->name == "vulkan" && (!first || !last) &&
        vulkan_forward_layers(*this, token, hidden_in, layer_begin,
                              layer_end, cache, seq, out, rows.begin,
                              rows.end)) {
        lap.lap(kNoLayer, Stage::kDevice);  // one submit, as forward()
        return;
    }
    // From here the host reads and writes this cache's rows: a device
    // copy (a Vulkan mirror, i#1687) is pulled once and dropped.
    cache.to_host();
    const std::uint32_t pos = seq.n_tokens;
    if (first && last && backend_->name == "cuda") {
        // Plain llama on CUDA, the whole model: the layers on the GPU
        // (i#517), as every other CUDA forward of the full model, and
        // only the requested head rows (speech's, i#689).
        kv::PagedKvCache::Seq* one = &seq;
        const float* e = embed_in ? hidden_in.data() : nullptr;
        if (cuda_forward({&token, 1}, {&one, 1}, {&pos, 1}, cache, ws, out,
                         false, {&e, 1}, rows)) {
            lap.lap(kNoLayer, Stage::kDevice);
            seq.n_tokens = pos + 1;
            return;
        }
    }
    if (first && last && backend_->name == "metal" && !embed_in &&
        metal_batch_invariant()) {
        // Batch-invariant mode (i#1184): a lone token through the
        // batched decode's forward, so its logits and K / V have a
        // batched step's bits. The whole head; rows outside the range
        // are then -inf, as metal_forward leaves them.
        kv::PagedKvCache::Seq* const one_seq[] = {&seq};
        const tok::TokenId one_tok[] = {token};
        // ws.xb gets the normed hidden state, as on every other path:
        // embed() and Janus's image head read it (i#1821).
        if (metal_forward_multi(one_tok, one_seq, cache,
                                out.first(hp_.n_vocab),
                                std::span<float>(ws.xb).first(hp_.n_embd))) {
            if (rows.end != 0) {
                const float ninf = -std::numeric_limits<float>::infinity();
                std::fill(out.begin(), out.begin() + rows.begin, ninf);
                std::fill(out.begin() + rows.end,
                          out.begin() + hp_.n_vocab, ninf);
            }
            lap.lap(kNoLayer, Stage::kDevice);
            return;  // metal_forward_multi advanced seq
        }
    }
    if (first && last && backend_->name == "metal") {
        // Plain llama on Metal, the whole model, one command batch
        // (i#866).
        const float* e = embed_in ? hidden_in.data() : nullptr;
        if (metal_forward(token, e, seq, pos, cache, ws, out, rows)) {
            lap.lap(kNoLayer, Stage::kDevice);
            seq.n_tokens = pos + 1;
            return;
        }
    }
    const backend::Ops op =
        effective_ops(backend_, q8k_activations());

    // Stage input: the first stage embeds the token; a later stage
    // loads the residual stream handed over by the previous stage.
    if (first && !embed_in) {
        op.dequant_row(embd_, static_cast<std::uint32_t>(token),
                       ws.x);
        scale_embedding(ws.x);
        if (hp_.embd_norm) {
            backend::rmsnorm_unit(ws.x, hp_.rms_eps);
        }
    } else {
        std::copy_n(hidden_in.data(), hp_.n_embd, ws.x.data());
    }
    lap.lap(kNoLayer, Stage::kEmbed);

    // R8 layer readahead: while layer l computes, ask the kernel
    // to page in layer l+1's static weights (and the output head
    // after this stage's last layer, when it is the final stage).
    // Routed experts are covered separately at selection time
    // (moe_ffn). Prefetch stays within this stage's owned layers.
    const bool layer_ra = readahead_enabled();
    // The head view the final stage multiplies by: the whole head, or
    // only the requested rows (e.g. speech's audio band).
    const bool whole_head =
        rows.end == 0 || (rows.begin == 0 && rows.end == hp_.n_vocab);
    const Mat head =
        !last || whole_head
            ? out_w_
            : mat_rows(out_w_, rows.begin, rows.end - rows.begin);

    for (std::uint32_t l = layer_begin; l < layer_end; ++l) {
        const Layer& lay = layers_[l];
        if (layer_ra) {
            prefetch_after(op, l, layer_end, last, head);
            lap.lap(l, Stage::kPrefetch);
        }
        if (spec_->layer != nullptr) {
            spec_->layer(*this, lay, cache, seq, ws, l, pos);
            lap.lap(l, Stage::kLayer);
            continue;
        }
        attend_one(op, lay, l, cache, seq, pos, ws.x, ws, lap);
        ffn_one(op, lay, l, ws, lap);
    }

    if (last) {
        // Final stage: normalize and project to logits, and only now
        // consume the token (advance the sequence). ws.xb keeps the
        // normed hidden state after return: Janus's image head reads it
        // (image/janus.cpp), so keep it there.
        apply_norm(ws.x, out_norm_, hp_.rms_eps, ws.xb);
        lap.lap(kNoLayer, Stage::kNorm);
        if (whole_head) {
            matvec_mt(op, out_w_, ws.xb, out);
        } else {
            matvec_mt(op, head, ws.xb,
                      out.subspan(rows.begin, rows.end - rows.begin));
        }
        scale_logits(out);
        lap.lap(kNoLayer, Stage::kHead);
        seq.n_tokens = pos + 1;
    } else {
        // Hand the residual stream to the next stage; the token is not
        // consumed yet, so seq.n_tokens is left for the final stage.
        std::copy_n(ws.x.data(), hp_.n_embd, out.data());
    }
}

bool TransformerModel::embed(std::span<const tok::TokenId> tokens,
                       kv::PagedKvCache& cache,
                       kv::PagedKvCache::Seq& seq, Workspace& ws,
                       std::span<float> out,
                       const std::function<bool()>& alive,
                       bool hidden_only) const {
    if (tokens.empty()) {
        throw std::invalid_argument("embed: empty input");
    }
    if (out.size() != hp_.n_embd) {
        throw std::invalid_argument("embed: out must be n_embd");
    }
    if (backend_->name == "vulkan") {
        throw std::invalid_argument(
            "embed: needs a CPU/CUDA backend");
    }
    // Run the sequence through the layer stack; forward() leaves the
    // last token's final-normed hidden in ws.xb (the LM head reads
    // it), which is the embedding under last-token pooling. The
    // tokens before the last run in batched chunks with no head
    // (i#1746: one forward a token, each with the whole LM head, made
    // a long input many times slower than a prefill).
    const auto reserve = [&](std::size_t n) {
        if (!cache.ensure_capacity(seq, static_cast<std::uint32_t>(n))) {
            throw std::runtime_error("embed: cache exhausted");
        }
    };
    const std::size_t head = tokens.size() - 1;
    const bool batched = supports_batch_prefill();
    const std::size_t chunk =
        batched ? std::max<std::size_t>(prefill_chunk(), 1) : 1;
    std::vector<float> logits(hp_.n_vocab);
    for (std::size_t at = 0; at < head;) {
        if (alive && !alive()) {
            return false;
        }
        const std::size_t nb = std::min(chunk, head - at);
        reserve(nb);
        if (batched && nb >= 2) {
            forward_batch(tokens.subspan(at, nb), cache, seq, ws, {});
        } else {
            for (std::size_t k = 0; k < nb; ++k) {
                forward(tokens[at + k], cache, seq, ws, logits);
            }
        }
        at += nb;
    }
    if (alive && !alive()) {
        return false;
    }
    reserve(1);
    // hidden_only: one head row (the hidden state is the same; only
    // the logits, which embed drops, differ).
    forward(tokens.back(), cache, seq, ws, logits,
            hidden_only ? LogitRows{0, 1} : LogitRows{});
    std::copy_n(ws.xb.data(), hp_.n_embd, out.data());
    return true;
}

bool TransformerModel::f16_kv_rows() const {
    const std::uint32_t kvd = spec_->kv_dim(hp_);
    return (spec_->plain_attention || spec_->qwen2_attention ||
            spec_->qwen3_attention) &&
           hp_.head_dim % 8 == 0 && kvd == hp_.n_kv_heads * hp_.head_dim &&
           kvd % kv::kKvBlock == 0;
}

bool TransformerModel::supports_bidirectional() const {
    // Only the CPU batched GQA attention (plain, qwen2, qwen3) lets a
    // chunk's tokens see each other both ways; the GPU forwards and the
    // per-token attention are causal.
    return (spec_->plain_attention || spec_->qwen2_attention ||
            spec_->qwen3_attention) &&
           spec_->forward == nullptr && spec_->layer_batch == nullptr &&
           backend_->name != "vulkan" && backend_->name != "cuda" &&
           !backend_->ops.self_parallel;
}

bool TransformerModel::supports_batch() const {
    // forward_batch batches the FFN through op.matvec and reuses
    // the per-token attention, so every CPU/CUDA arch (llama /
    // deepseek2 / glm-dsa, dense or MoE) is supported. The Vulkan
    // backend has its own full forward (vulkan_forward) that this
    // CPU-driver path would bypass, so it opts out. Arches with their
    // own layer body (hp.custom_layer) run single-token only.
    return backend_->name != "vulkan" && !hp_.custom_layer;
}

bool TransformerModel::supports_batch_layers() const {
    // Vulkan batches a stage's sequences through its own multi-sequence
    // forward (i#566), without the CPU-driver path supports_batch covers.
    return supports_batch() ||
           (backend_->name == "vulkan" && !hp_.custom_layer);
}

bool TransformerModel::supports_batch_decode() const {
    return supports_batch() ||
           (backend_->name == "vulkan" && !hp_.custom_layer);
}

bool TransformerModel::supports_batch_prefill() const {
    // A custom-layer arch with a batched body (layer_batch: kolibri1)
    // prefills in chunks on the CPU backends too (i#739).
    return supports_batch() || backend_->name == "vulkan" ||
           (spec_->layer_batch != nullptr && backend_->name != "cuda");
}

std::uint32_t TransformerModel::prefill_chunk() const {
    // The GPU forwards (Vulkan, and Metal's batched prefill where it
    // runs) take the big chunks below.
    const bool gpu = backend_->name == "vulkan" ||
                     (backend_->name == "metal" && metal_forward_supported());
    if (!gpu) {
        // Accelerate's sgemm dequantizes every weight a call (i#782); it
        // takes the CPU backends' matmuls only (matvec_batch).
        if (backend_->ops.cpu && backend::sgemm_prefill_on()) {
            return backend::kSgemmPrefillChunk;
        }
        // CUDA's prefill GEMM dequantizes every weight a chunk too
        // (i#1200): at 64 tokens a 511-token prompt dequantized each one
        // 8 times, and cuBLAS took its small tiles.
        if (backend_->name == "cuda" && backend::cuda_prefill_gemm_on()) {
            return 512;
        }
        // A batched custom layer over many experts (kolibri1: 384, 6 a
        // token) groups each chunk's picks per expert: at 64 tokens an
        // expert gets one or two, so it takes a bigger chunk (i#739).
        if (spec_->layer_batch != nullptr && hp_.n_expert > 0) {
            return 512;  // Kolibri-1, 560 tokens: 64 -> 512 is +8%
        }
        return 64;
    }
    // MoE prefill groups each chunk's (token, expert) pairs per expert
    // into 64-token matmul tiles: 2048 tokens give an expert ~2048 * k
    // / n_expert pairs (Qwen3-Coder: ~128 vs ~64 at 1024), so its
    // tiles run fuller (M4 Max, Qwen3-Coder: +4 to +6% over 1024,
    // which gained 8% over 512 on DeepSeek-V2-Lite). On Vulkan, dense
    // models gain nothing and pay for the bigger attention score block.
    // Metal's prefill takes 2048 for every model: its attention and
    // matmuls fill the GPU better (M4 Max, against 512: Llama 1B +9%,
    // Orpheus +9%, Qwen2.5-0.5B +31%).
    if (backend_->name == "metal") {
        return 2048;
    }
    return hp_.n_expert > 0 ? 2048 : 512;
}

void TransformerModel::project_head_batch(
    const backend::Ops& op, std::span<const float> x,
    std::span<float> xbf, std::span<float> logits,
    std::uint32_t n) const {
    // out_w_ (the LM head, n_vocab x n_embd) is the biggest tensor, so
    // reading it once for the whole batch instead of once per token is a
    // large win on a bandwidth-bound device (it also lowers single-
    // request latency, so there is no latency/throughput tradeoff).
    // Normalize each of the n token hidden states in x (token-major,
    // n*E) into the scratch xbf, then project the whole batch with ONE
    // matvec_batch into logits (token-major, n*n_vocab). matvec_batch
    // already writes the token-major layout logits wants, so no
    // transpose is needed. In the default path matvec_batch is byte-
    // identical to n per-token matvec() calls (so the result is bit-for-
    // bit the per-token head); under LOCUS_BATCH_DEQUANT it follows the
    // same token-exact (not bit-identical) tradeoff as the rest of the
    // batched forward.
    // One bound check closes all three call sites (forward_batch and
    // forward_batch_decode lack the span check forward_batch_layers
    // has): logits is caller-supplied, so turn a silent out-of-bounds
    // write into a thrown error.
    if (logits.size() != static_cast<std::size_t>(n) * hp_.n_vocab) {
        throw std::invalid_argument(
            "project_head_batch: logits span must be n*n_vocab");
    }
    const std::uint32_t E = hp_.n_embd;
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::size_t o = static_cast<std::size_t>(t) * E;
        apply_norm({x.data() + o, E}, out_norm_, hp_.rms_eps,
                   {xbf.data() + o, E});
    }
    matvec_batch(op, out_w_, xbf, logits, n);
    for (std::uint32_t t = 0; t < n; ++t) {
        scale_logits(logits.subspan(std::size_t{t} * hp_.n_vocab,
                                    hp_.n_vocab));
    }
}

std::vector<MropePos> mrope_positions(std::uint32_t n_before,
                                      std::uint32_t grid_h,
                                      std::uint32_t grid_w,
                                      std::uint32_t n_after) {
    std::vector<MropePos> p;
    p.reserve(std::size_t{n_before} + std::size_t{grid_h} * grid_w +
              n_after);
    for (std::uint32_t i = 0; i < n_before; ++i) p.push_back({i, i, i});
    for (std::uint32_t r = 0; r < grid_h; ++r) {
        for (std::uint32_t c = 0; c < grid_w; ++c) {
            p.push_back({n_before, n_before + r, n_before + c});
        }
    }
    // Text resumes after the image's largest position.
    const std::uint32_t next =
        grid_h * grid_w == 0
            ? n_before
            : n_before + std::max(grid_h, grid_w);
    for (std::uint32_t i = 0; i < n_after; ++i) {
        p.push_back({next + i, next + i, next + i});
    }
    return p;
}

void TransformerModel::forward_batch(std::span<const tok::TokenId> toks,
                               kv::PagedKvCache& cache,
                               kv::PagedKvCache::Seq& seq,
                               Workspace& ws,
                               std::span<float> logits,
                               bool all_logits,
                               std::span<const float* const> embd,
                               std::span<const MropePos> mrope,
                               bool hidden_only, ChunkAttend attend) const {
    using namespace locus::backend;
    const auto n = static_cast<std::uint32_t>(toks.size());
    if (n == 0) {
        throw std::invalid_argument("forward_batch: empty batch");
    }
    const bool bidirectional = attend != ChunkAttend::kCausal;
    // gqa_attend_batch's horizon 0 means causal, so a prefix of one row
    // (horizon 0) cannot be asked for; real prompts are longer.
    if (attend == ChunkAttend::kPrefix && seq.n_tokens < 2) {
        throw std::invalid_argument(
            "forward_batch: a prefix-only chunk needs 2 or more rows "
            "before it");
    }
    // The taps (i#1503) read the CPU layer loop's residual rows.
    if (!ws.taps.empty() &&
        (!hidden_only || spec_->layer_batch != nullptr ||
         ws.tap_out.size() != ws.taps.size() * std::size_t{n} * hp_.n_embd ||
         !std::is_sorted(ws.taps.begin(), ws.taps.end()) ||
         ws.taps.front() == 0 || ws.taps.back() > hp_.n_layers)) {
        throw std::invalid_argument(
            "forward_batch: taps need hidden_only, increasing layer counts "
            "in 1..n_layers and taps * n * n_embd outputs");
    }
    // The deepstack (i#1512) adds to the CPU layer loop's residual rows.
    if (!ws.deepstack_rows.empty() || !ws.deepstack_add.empty()) {
        const std::size_t per = ws.deepstack_rows.size() * hp_.n_embd;
        bool ok = supports_bidirectional() && per != 0 &&
                  ws.deepstack_add.size() % per == 0 &&
                  ws.deepstack_add.size() / per <= hp_.n_layers &&
                  ws.deepstack_rows.back() < n;
        for (std::size_t i = 1; ok && i < ws.deepstack_rows.size(); ++i) {
            ok = ws.deepstack_rows[i - 1] < ws.deepstack_rows[i];
        }
        if (!ok) {
            throw std::invalid_argument(
                "forward_batch: deepstack needs the CPU layer loop, "
                "increasing rows in the chunk and k <= n_layers blocks of "
                "rows * n_embd floats");
        }
    }
    // A chunk that is not causal (both ways, or the prefix only) runs on
    // the CPU batched GQA attention only (supports_bidirectional).
    if (bidirectional && !supports_bidirectional()) {
        throw std::invalid_argument(
            "forward_batch: bidirectional needs a CPU backend and a dense "
            "GQA arch");
    }
    // The GPU paths below return before the output branch: refuse them
    // rather than hand back logits as hidden states.
    if (hidden_only &&
        (all_logits || backend_->name == "vulkan" ||
         backend_->name == "cuda" || spec_->forward != nullptr ||
         logits.size() != std::size_t{n} * hp_.n_embd)) {
        throw std::invalid_argument(
            "forward_batch: hidden_only needs a CPU backend, the llama "
            "forward and n * n_embd outputs");
    }
    if (!supports_batch_prefill()) {
        throw std::invalid_argument(
            "forward_batch: unsupported backend");
    }
    if (!embd.empty() && embd.size() != n) {
        throw std::invalid_argument(
            "forward_batch: embd needs one entry per token");
    }
    if (!mrope.empty()) {
        // Only the CPU per-token attention ropes with M-RoPE so far.
        if (mrope.size() != n || hp_.rope_sections[0] == 0) {
            throw std::invalid_argument(
                "forward_batch: mrope needs one position per token and "
                "an M-RoPE arch");
        }
        if (backend_->name == "vulkan" || backend_->ops.self_parallel ||
            (spec_->plain_attention && !spec_->qwen2_attention) ||
            spec_->forward != nullptr) {
            throw std::invalid_argument(
                "forward_batch: mrope runs on a CPU backend only");
        }
    }
    const bool any_embd =
        std::any_of(embd.begin(), embd.end(),
                    [](const float* e) { return e != nullptr; });
    if (any_embd && spec_->forward != nullptr) {
        throw std::invalid_argument(
            "forward_batch: this arch takes no input embeddings");
    }
    const std::uint32_t base = seq.n_tokens;
    // gqa_attend_batch's horizon: 0 causal, else every query of the
    // chunk sees rows 0..horizon.
    const std::uint32_t horizon =
        attend == ChunkAttend::kBidirectional ? base + n - 1
        : attend == ChunkAttend::kPrefix      ? base - 1
                                              : 0u;
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto t = toks[i];
        if ((embd.empty() || embd[i] == nullptr) &&
            (t < 0 || static_cast<std::uint32_t>(t) >= hp_.n_vocab)) {
            throw std::invalid_argument("token id out of vocab");
        }
    }
    if (base + n > hp_.n_ctx || base + n > cache.capacity(seq)) {
        throw std::invalid_argument(
            "forward_batch: seq capacity not ensured");
    }
    // Empty logits: no head (a prompt chunk before its last, i#1404; on
    // a Pi 5, Llama 3.2 1B Q4_0's 2048-token prefill ran its 215 MB head
    // once a 64-token chunk, and skipping all but the last is 8.7%
    // faster). cuda_forward skips it too (i#1440); the other GPU forwards
    // write the head regardless, so they get a scratch row; the CPU
    // forward skips it at the end.
    std::vector<float> head_scratch;
    const bool no_head = logits.empty() && !all_logits && !hidden_only;
    if (no_head && (backend_->name == "cuda" || backend_->name == "vulkan" ||
                    backend_->name == "metal")) {
        head_scratch.resize(hp_.n_vocab);
        logits = head_scratch;
    }
    StageLap lap(stage_metrics_.get());
    if (backend_->name == "cuda" && mrope.empty()) {
        // Plain llama on CUDA: the whole chunk on the GPU (i#517), input
        // embeddings included, the same per-token bits as decode's
        // cuda_forward (which takes no M-RoPE positions).
        std::vector<kv::PagedKvCache::Seq*> same(n, &seq);
        std::vector<std::uint32_t> at(n);
        for (std::uint32_t t = 0; t < n; ++t) {
            at[t] = base + t;
        }
        if (cuda_forward(toks, same, at, cache, ws,
                         no_head ? std::span<float>{} : logits, all_logits,
                         embd)) {
            lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
            seq.n_tokens = base + n;
            return;
        }
    }
    if (mrope.empty() && !hidden_only && !bidirectional &&
        metal_forward_supported()) {
        // Metal (i#866): the batched prefill when it runs (matmuls,
        // token-exact to the per-token forward), else one GPU forward a
        // position.
        if (metal_forward_batch(toks, embd, seq, cache, ws, logits,
                                all_logits)) {
            return;
        }
        const std::uint32_t V = hp_.n_vocab;
        std::vector<float> spare(all_logits ? 0 : V);
        for (std::uint32_t t = 0; t < n; ++t) {
            std::span<float> out =
                all_logits ? logits.subspan(std::size_t{t} * V, V)
                           : (t + 1 == n ? logits.first(V)
                                         : std::span<float>(spare));
            // A token whose logits are dropped computes one head row.
            const bool keep = all_logits || t + 1 == n;
            const LogitRows rows = keep ? LogitRows{} : LogitRows{0, 1};
            const float* e = embd.empty() ? nullptr : embd[t];
            forward_layers(e != nullptr ? 0 : toks[t],
                           e != nullptr
                               ? std::span<const float>(e, hp_.n_embd)
                               : std::span<const float>{},
                           0, hp_.n_layers, cache, seq, ws, out, rows);
        }
        return;
    }
    if (backend_->name == "vulkan" && any_embd) {
        // The GPU batch with the embeddings in place of those tokens'
        // rows (i#257); where it declines, one GPU forward per position.
        if (vulkan_forward_batch(*this, toks, cache, seq, logits, all_logits,
                                 embd)) {
            lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
            return;
        }
        const std::uint32_t V = hp_.n_vocab;
        std::vector<float> scratch(V);
        std::vector<float> normed(hp_.n_embd);
        for (std::uint32_t t = 0; t < n; ++t) {
            const bool keep = all_logits || t + 1 == n;
            std::span<float> out =
                all_logits ? logits.subspan(std::size_t{t} * V, V)
                : t + 1 == n ? logits
                             : std::span<float>(scratch);
            const std::span<const float> e =
                embd[t] != nullptr
                    ? std::span<const float>(embd[t], hp_.n_embd)
                    : std::span<const float>();
            forward_embedding(toks[t], e, cache, seq, ws, out,
                              keep ? LogitRows{} : LogitRows{0, 1},
                              normed);
        }
        return;
    }
    if (backend_->name == "vulkan") {
        // A short chunk gives each routed expert about one token, and
        // the GPU expert matmul's token tiles then run nearly empty: on
        // Qwen3-Coder-30B-A3B (128 experts, 8 per token) its three
        // matmuls per layer cost ~265 ms whatever the chunk, so under
        // ~30 tokens one decode step per token is faster (i#436). Below
        // 2 tokens per expert on average, this chunk goes per token.
        const bool few_per_expert =
            hp_.n_expert > 0 &&
            std::uint64_t{n} * hp_.n_expert_used <
                std::uint64_t{2} * hp_.n_expert;
        if (!few_per_expert &&
            vulkan_forward_batch(*this, toks, cache, seq, logits,
                                 all_logits)) {
            lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
            return;
        }
        // Unsupported on the GPU batch path, or too short for it: one
        // forward() per token, which itself picks the GPU or the CPU.
        const std::uint32_t V = hp_.n_vocab;
        std::vector<float> scratch(V);
        for (std::uint32_t t = 0; t < n; ++t) {
            std::span<float> out =
                all_logits ? logits.subspan(std::size_t{t} * V, V)
                : t + 1 == n ? logits
                             : std::span<float>(scratch);
            forward(toks[t], cache, seq, ws, out);
        }
        return;
    }
    const Ops op = effective_ops(backend_, q8k_activations());
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t ff = hp_.n_ff;

    // Per-token residual stream x, plus batched dense-FFN scratch.
    std::vector<float> x(static_cast<std::size_t>(n) * E);
    std::vector<float> xbf(static_cast<std::size_t>(n) * E);
    std::vector<float> xb2(static_cast<std::size_t>(n) * E);
    std::vector<float> gate(static_cast<std::size_t>(n) * ff);
    std::vector<float> up(static_cast<std::size_t>(n) * ff);
    // Batched attention projections (plain llama attention, qwen2's
    // with its biases and NEOX / M-RoPE, or qwen3's with per-head q / k
    // norms and NEOX rope). A non-F32 cache (f16, q8, q4) stores each
    // row through its codec and attends over the layer's rows decoded
    // once a chunk (i#1354), as the one-token path decodes them once a
    // token.
    const bool qwen2 = spec_->qwen2_attention;
    const bool qwen3 = spec_->qwen3_attention;
    const bool plain = spec_->plain_attention || qwen2 || qwen3;
    const bool quant = cache.quantized();
    std::vector<float> kmat, vmat;  // a quantized cache's decoded rows
    const std::uint32_t hd = hp_.head_dim;
    // A non-f32 cache's rows attended as stored where the kernel
    // decodes them in registers (f16, i#1356; q8 / q4, i#1368); else
    // they are decoded into kmat / vmat a chunk.
    const bool stored_rows = quant && attend_f16_rows(attend_isa(op), hd);
    // q is n_heads * head_dim wide: often n_embd, wider for qwen3
    // (Qwen3-0.6B: 16 * 128 against 1024), narrower for Mistral Small
    // 3.1 (32 * 128 against 5120).
    const std::size_t q_dim = std::size_t{hp_.n_heads} * hd;
    const std::size_t kv_dim = std::size_t{hp_.n_kv_heads} * hd;
    const std::uint32_t group = hp_.n_heads / hp_.n_kv_heads;
    std::vector<float> qb, kb, vb, ab;
    if (plain) {
        qb.resize(static_cast<std::size_t>(n) *
                  std::max<std::size_t>(q_dim, E));
        kb.resize(static_cast<std::size_t>(n) * kv_dim);
        vb.resize(kb.size());
        ab.resize(static_cast<std::size_t>(n) * q_dim);  // attention out
    }
    // qwen3's per-head RMS norm (weights head_dim wide), in place, as
    // qwen3moe_attention applies it.
    const auto head_norm = [&](std::span<float> v, std::uint32_t heads,
                               std::span<const float> w) {
        for (std::uint32_t h = 0; h < heads; ++h) {
            const std::span<float> vh = v.subspan(std::size_t{h} * hd, hd);
            backend::rmsnorm(vh, w, hp_.rms_eps, vh);
        }
    };

    lap.restart();  // wall time per part (i#285)
    constexpr std::uint32_t kNoLayer = StageMetrics::kNoLayer;
    for (std::uint32_t t = 0; t < n; ++t) {
        float* row = x.data() + static_cast<std::size_t>(t) * E;
        if (!embd.empty() && embd[t] != nullptr) {
            std::copy_n(embd[t], E, row);  // an input embedding
        } else {
            op.dequant_row(embd_, static_cast<std::uint32_t>(toks[t]),
                           {row, E});
            scale_embedding({row, E});
        }
    }
    lap.lap(kNoLayer, Stage::kEmbed);

    for (std::uint32_t l = 0; l < hp_.n_layers; ++l) {
        const Layer& lay = layers_[l];
        if (spec_->layer_batch != nullptr) {
            // The arch's own batched layer body (kolibri1, i#739).
            spec_->layer_batch(*this, lay, cache, seq, ws, l, base, n, x);
            lap.lap(l, Stage::kLayer);
            continue;
        }
        // The last dense layer's output is read only for the tokens whose
        // logits are asked: none in a chunk before the prompt's last, the
        // last token in that one. So its attention, wo and FFN run for
        // those tokens only, the chunk's tokens t0 .. n - 1; its q / k /
        // v, RoPE and cache rows still run for all n, which later tokens
        // read (as llama.cpp's inp_out_ids; i#1431). After it, x's rows
        // below t0 still hold the layer before's values: stale.
        const std::uint32_t keep =
            plain && l + 1 == hp_.n_layers && !lay.is_moe() &&
                    !all_logits && !hidden_only
                ? (logits.empty() ? 0u : 1u)
                : n;
        const std::uint32_t t0 = n - keep;
        if (plain) {
            // Plain llama attention: q / k / v and wo as batched
            // matvecs over the chunk (each weight read once), RoPE, the
            // cache rows and the attention per token, as
            // llama_attention does them. Byte-identical to it.
            for_tokens(n, [&](std::uint32_t t) {
                const std::size_t o = static_cast<std::size_t>(t) * E;
                apply_norm({x.data() + o, E}, lay.attn_norm, hp_.rms_eps,
                           {xbf.data() + o, E});
            });
            lap.lap(l, Stage::kNorm);
            const std::span<float> qall(qb.data(), std::size_t{n} * q_dim);
            matvec_batch(op, lay.wq, xbf, qall, n);
            matvec_batch(op, lay.wk, xbf, kb, n);
            matvec_batch(op, lay.wv, xbf, vb, n);
            // qwen2: the biases after the projections, as
            // qwen2moe_attention adds them.
            auto add_bias = [n](std::vector<float>& d,
                                std::span<const float> b) {
                if (b.empty()) return;
                for (std::uint32_t t = 0; t < n; ++t) {
                    float* r = d.data() + std::size_t{t} * b.size();
                    for (std::size_t i = 0; i < b.size(); ++i) r[i] += b[i];
                }
            };
            add_bias(qb, lay.wq_bias);
            add_bias(kb, lay.wk_bias);
            add_bias(vb, lay.wv_bias);
            // Each token's RoPE and cache rows (its own rows only).
            for_tokens(n, [&](std::uint32_t t) {
                const std::uint32_t pos = base + t;
                const std::span<float> q(qb.data() + std::size_t{t} * q_dim,
                                         q_dim);
                float* const kt = kb.data() + std::size_t{t} * kv_dim;
                float* const vt = vb.data() + std::size_t{t} * kv_dim;
                // An F32 cache takes the rows as they are and RoPE in
                // place; a quantized one stores them after RoPE (below).
                float* krow = kt;
                if (!quant) {
                    krow = cache.k(seq, l, pos);
                    std::copy_n(kt, kv_dim, krow);
                    std::copy_n(vt, kv_dim, cache.v(seq, l, pos));
                }
                const std::span<float> k(krow, kv_dim);
                if (qwen3) {
                    head_norm(q, hp_.n_heads, lay.attn_q_norm);
                    head_norm(k, hp_.n_kv_heads, lay.attn_k_norm);
                    if (!mrope.empty()) {
                        // qwen3vl's (t, h, w) positions (i#1476).
                        backend::rope_mrope(q, hp_.n_heads, hd,
                                            mrope[t].data(),
                                            hp_.rope_sections,
                                            hp_.rope_freq_base,
                                            hp_.rope_interleaved);
                        backend::rope_mrope(k, hp_.n_kv_heads, hd,
                                            mrope[t].data(),
                                            hp_.rope_sections,
                                            hp_.rope_freq_base,
                                            hp_.rope_interleaved);
                    } else {
                        backend::rope_neox_yarn(q, hp_.n_heads, hd, pos,
                                                hp_.rope_freq_base,
                                                backend::Yarn{});
                        backend::rope_neox_yarn(k, hp_.n_kv_heads, hd, pos,
                                                hp_.rope_freq_base,
                                                backend::Yarn{});
                    }
                } else if (!qwen2) {
                    backend::rope_norm(q, hp_.n_heads, hd, pos,
                                       hp_.rope_freq_base, rope_factors());
                    backend::rope_norm(k, hp_.n_kv_heads, hd, pos,
                                       hp_.rope_freq_base, rope_factors());
                } else if (!mrope.empty() && hp_.rope_sections[0] != 0) {
                    backend::rope_mrope(q, hp_.n_heads, hd, mrope[t].data(),
                                        hp_.rope_sections,
                                        hp_.rope_freq_base);
                    backend::rope_mrope(k, hp_.n_kv_heads, hd,
                                        mrope[t].data(), hp_.rope_sections,
                                        hp_.rope_freq_base);
                } else {
                    backend::rope_neox_yarn(q, hp_.n_heads, hd, pos,
                                            hp_.rope_freq_base,
                                            backend::Yarn{});
                    backend::rope_neox_yarn(k, hp_.n_kv_heads, hd, pos,
                                            hp_.rope_freq_base,
                                            backend::Yarn{});
                }
                if (quant) {
                    cache.store_row(seq, l, pos, false, {kt, kv_dim});
                    cache.store_row(seq, l, pos, true, {vt, kv_dim});
                }
            });
            cache.sync_rows(seq, l, base, n);
            // Every row is stored, so all (token, head) pairs attend in
            // one dispatch: on the GPU over the device KV mirror when
            // there is one (an F32 or F16 cache's, holding the host's
            // values; the same bits per token as the decode path), else
            // on the host. Only the tokens t0 .. n - 1 whose output is
            // read (all but in the last layer).
            float* const qk = qb.data() + std::size_t{t0} * q_dim;
            float* const ak = ab.data() + std::size_t{t0} * q_dim;
            const bool on_device =
                keep > 0 && !bidirectional &&
                device_gqa_attend(op, cache, seq, l, hp_,
                                              base + t0, keep, qk, ak, q_dim);
            if (!on_device && quant && !stored_rows && keep > 0) {
                // The layer's rows 0 .. base + n - 1 decoded once, the
                // chunk's own rows read back through the codec as the
                // one-token path reads them.
                const std::uint32_t rows = base + n;
                kmat.resize(std::size_t{rows} * kv_dim);
                vmat.resize(kmat.size());
                for_tokens(rows, [&](std::uint32_t p) {
                    const std::size_t o = std::size_t{p} * kv_dim;
                    cache.load_row(seq, l, p, false,
                                   {kmat.data() + o, kv_dim});
                    cache.load_row(seq, l, p, true,
                                   {vmat.data() + o, kv_dim});
                });
            }
            // Causal: token t sees the rows up to base + t. Bidirectional:
            // every token sees the chunk's rows too, up to base + n - 1
            // (the horizon, i#1494). All tokens in one dispatch.
            const auto attend = [&](const auto& krow, const auto& vrow) {
                gqa_attend_batch(qk, ak, q_dim, keep, base + t0, hp_.n_heads,
                                 hd, group, hp_.kq_scale, krow, vrow,
                                 attend_isa(op),
                                 horizon);
            };
            if (keep == 0 || on_device) {
                // No output of this layer is read, or done on the GPU.
            } else if (stored_rows) {
                // The cache read as stored, decoded in the kernel: the
                // same values as its decoded rows, fewer bytes, and no
                // whole-layer copy.
                const auto run = [&](const auto& krow, const auto& vrow) {
                    attend(krow, vrow);
                };
                switch (cache.geometry().kv_type) {
                    case kv::KvType::kF16:
                        run([&](std::uint32_t p) {
                                return cache.half_row(seq, l, p, false);
                            },
                            [&](std::uint32_t p) {
                                return cache.half_row(seq, l, p, true);
                            });
                        break;
                    case kv::KvType::kQ8:
                        run([&](std::uint32_t p) {
                                return KvQ8Row{
                                    cache.quant_row(seq, l, p, false), 0};
                            },
                            [&](std::uint32_t p) {
                                return KvQ8Row{
                                    cache.quant_row(seq, l, p, true), 0};
                            });
                        break;
                    case kv::KvType::kQ4:
                        run([&](std::uint32_t p) {
                                return KvQ4Row{
                                    cache.quant_row(seq, l, p, false), 0};
                            },
                            [&](std::uint32_t p) {
                                return KvQ4Row{
                                    cache.quant_row(seq, l, p, true), 0};
                            });
                        break;
                    case kv::KvType::kF32:
                        break;
                }
            } else {
                attend(
                    [&](std::uint32_t p) -> const float* {
                        return quant ? kmat.data() + std::size_t{p} * kv_dim
                                     : cache.k(seq, l, p);
                    },
                    [&](std::uint32_t p) -> const float* {
                        return quant ? vmat.data() + std::size_t{p} * kv_dim
                                     : cache.v(seq, l, p);
                    });
            }
            if (keep > 0) {
                matvec_batch(op, lay.wo,
                             {ak, std::size_t{keep} * q_dim},
                             {qb.data() + std::size_t{t0} * E,
                              std::size_t{keep} * E},
                             keep);
                for_tokens(keep, [&](std::uint32_t t) {
                    const std::size_t o =
                        static_cast<std::size_t>(t0 + t) * E;
                    add_residual(x.data() + o, qb.data() + o, E);
                });
            }
            lap.lap(l, Stage::kAttention);
        } else {
            // Attention per token via the shared arch implementation
            // (reusing it keeps every arch byte-identical to the
            // sequential path).
            for (std::uint32_t t = 0; t < n; ++t) {
                const std::size_t o = static_cast<std::size_t>(t) * E;
                apply_norm({x.data() + o, E}, lay.attn_norm, hp_.rms_eps,
                           ws.xb);
                lap.lap(l, Stage::kNorm);
                ws.mrope_pos = mrope.empty() ? nullptr : mrope[t].data();
                spec_->attention(*this, lay, cache, seq, ws, l, base + t);
                ws.mrope_pos = nullptr;
                matvec_mt(op, lay.wo, {ws.out.data(), lay.wo.cols}, ws.xb2);
                add_residual(x.data() + o, ws.xb2.data(), E);
                lap.lap(l, Stage::kAttention);
            }
        }
        if (!lay.is_moe()) {
            // Dense FFN: weight-stationary batched matvecs; the per-token
            // steps between them across the pool (for_tokens). Only the
            // tokens t0 .. n - 1 whose output is read.
            const std::size_t e0 = std::size_t{t0} * E;
            const std::size_t f0 = std::size_t{t0} * ff;
            const std::span<float> xbf_k(xbf.data() + e0,
                                         std::size_t{keep} * E);
            const std::span<float> gate_k(gate.data() + f0,
                                          std::size_t{keep} * ff);
            const std::span<float> up_k(up.data() + f0,
                                        std::size_t{keep} * ff);
            const std::span<float> xb2_k(xb2.data() + e0,
                                         std::size_t{keep} * E);
            for_tokens(keep, [&](std::uint32_t t) {
                const std::size_t o =
                    static_cast<std::size_t>(t0 + t) * E;
                apply_norm({x.data() + o, E}, lay.ffn_norm,
                        hp_.rms_eps, {xbf.data() + o, E});
            });
            lap.lap(l, Stage::kNorm);
            if (keep > 0) {
                matvec_batch(op, lay.w_gate, xbf_k, gate_k, keep);
                matvec_batch(op, lay.w_up, xbf_k, up_k, keep);
            }
            for_tokens(keep, [&](std::uint32_t t) {
                const std::size_t o =
                    static_cast<std::size_t>(t0 + t) * ff;
                silu_mul({gate.data() + o, ff}, {up.data() + o, ff},
                         {gate.data() + o, ff});
            });
            if (keep > 0) {
                matvec_batch(op, lay.w_down, gate_k, xb2_k, keep);
            }
            for_tokens(keep, [&](std::uint32_t t) {
                const std::size_t o =
                    static_cast<std::size_t>(t0 + t) * E;
                add_residual(x.data() + o, xb2.data() + o, E);
            });
            lap.lap(l, Stage::kFfn);
        } else {
            // MoE: ffn-norm all tokens, then apply the routed
            // experts weight-stationary (each read once across the
            // tokens that picked it). Byte-identical to per token.
            for (std::uint32_t t = 0; t < n; ++t) {
                const std::size_t o =
                    static_cast<std::size_t>(t) * E;
                apply_norm({x.data() + o, E}, lay.ffn_norm,
                        hp_.rms_eps, {xbf.data() + o, E});
            }
            lap.lap(l, Stage::kNorm);
            moe_ffn_batch(lay, l, xbf, x, n, ws);
            lap.lap(l, Stage::kMoe);
        }
        // The deepstack (i#1512): block l added to its rows after layer l.
        if (const std::size_t per = ws.deepstack_rows.size() * E;
            per != 0 && (std::size_t{l} + 1) * per <= ws.deepstack_add.size()) {
            const float* add = ws.deepstack_add.data() + std::size_t{l} * per;
            for (std::size_t i = 0; i < ws.deepstack_rows.size(); ++i) {
                float* row = x.data() + std::size_t{ws.deepstack_rows[i]} * E;
                for (std::size_t c = 0; c < E; ++c) row[c] += add[i * E + c];
            }
        }
        // The residual after l + 1 layers, when tapped (i#1503). Past the
        // last tap no layer's output is read: stop.
        for (std::size_t i = 0; i < ws.taps.size(); ++i) {
            if (ws.taps[i] == l + 1) {
                const std::size_t len = std::size_t{n} * E;
                std::copy_n(x.data(), len, ws.tap_out.data() + i * len);
            }
        }
        if (!ws.taps.empty() && l + 1 == ws.taps.back()) break;
    }

    // Prefill needs only the last token's logits; speculative verify
    // needs every position's (logits is then n * n_vocab); a text
    // encoder needs every position's normed hidden state (i#574).
    if (hidden_only) {
        for (std::uint32_t t = 0; t < n; ++t) {
            const std::size_t o = static_cast<std::size_t>(t) * E;
            apply_norm({x.data() + o, E}, out_norm_, hp_.rms_eps,
                       logits.subspan(o, E));
        }
    } else if (all_logits) {
        // Speculative verify needs every position's logits; amortize the
        // head over all n positions (i#52).
        project_head_batch(op, x, xbf, logits, n);
    } else if (!logits.empty()) {
        const std::size_t last = static_cast<std::size_t>(n - 1) * E;
        apply_norm({x.data() + last, E}, out_norm_, hp_.rms_eps, ws.xb);
        matvec_mt(op, out_w_, ws.xb, logits);
        scale_logits(logits.first(hp_.n_vocab));
    }
    lap.lap(kNoLayer, Stage::kHead);
    seq.n_tokens = base + n;
}

void TransformerModel::forward_batch_decode(
    std::span<const tok::TokenId> toks, kv::PagedKvCache& cache,
    std::span<kv::PagedKvCache::Seq* const> seqs, Workspace& ws,
    std::span<float> logits) const {
    using namespace locus::backend;
    const auto n = static_cast<std::uint32_t>(toks.size());
    if (n == 0) {
        throw std::invalid_argument("forward_batch_decode: empty");
    }
    if (seqs.size() != n) {
        throw std::invalid_argument(
            "forward_batch_decode: seqs/tokens size mismatch");
    }
    if (!supports_batch_decode()) {
        throw std::invalid_argument(
            "forward_batch_decode: unsupported backend");
    }
    if (metal_forward_supported()) {
        // Metal: groups of up to kMultiMax sequences through one forward
        // that reads each matrix once for all of them (i#1184), in even
        // groups (9 as 5 + 4); a model it does not take runs one GPU
        // forward a sequence (i#866). In the batch-invariant mode (a
        // Q8_0 model's default) a lone sequence takes the same forward,
        // so a sequence's logits match alone and in a batch; with it
        // off (a K-quant model's default) a lone sequence takes
        // metal_forward, and they differ in the last bits, as Vulkan.
        const std::uint32_t V = hp_.n_vocab;
        const std::uint32_t n_groups = (n + kMultiMax - 1) / kMultiMax;
        const std::uint32_t group = (n + n_groups - 1) / n_groups;
        for (std::uint32_t g = 0; g < n; g += group) {
            const std::uint32_t m = std::min(group, n - g);
            if ((m >= 2 || metal_batch_invariant()) &&
                metal_forward_multi(toks.subspan(g, m), seqs.subspan(g, m),
                                    cache,
                                    logits.subspan(std::size_t{g} * V,
                                                   std::size_t{m} * V))) {
                continue;
            }
            for (std::uint32_t t = g; t < g + m; ++t) {
                forward_layers(toks[t], {}, 0, hp_.n_layers, cache,
                               *seqs[t], ws,
                               logits.subspan(std::size_t{t} * V, V), {});
            }
        }
        return;
    }
    if (backend_->name == "vulkan") {
        // The Vulkan backend has its own multi-sequence forward
        // (vulkan_forward_multi, through forward_embeddings): one
        // command batch, each weight read once for up to 8 sequences,
        // so a larger step runs in even groups (9 as 5 + 4). A model it
        // does not take, or a lone sequence, runs one forward per
        // sequence with the faster single-sequence kernels. So Vulkan
        // is not batch-invariant: a sequence's logits differ in the
        // last bits alone and in a batch (#432).
        constexpr std::uint32_t kMaxGroup = 8;
        const std::uint32_t n_groups = (n + kMaxGroup - 1) / kMaxGroup;
        const std::uint32_t kGroup = (n + n_groups - 1) / n_groups;
        const std::uint32_t V = hp_.n_vocab;
        std::vector<float> normed(static_cast<std::size_t>(n) * hp_.n_embd);
        std::vector<EmbedStep> steps(n);
        for (std::uint32_t t = 0; t < n; ++t) {
            steps[t].token = toks[t];
            steps[t].seq = seqs[t];
            steps[t].logits = logits.subspan(std::size_t{t} * V, V);
            steps[t].normed_out =
                std::span<float>(normed).subspan(std::size_t{t} * hp_.n_embd,
                                                 hp_.n_embd);
        }
        for (std::uint32_t g = 0; g < n; g += kGroup) {
            forward_embeddings(
                std::span<const EmbedStep>(steps).subspan(
                    g, std::min(kGroup, n - g)),
                cache, ws, {});
        }
        return;
    }
    const Ops op = effective_ops(backend_, q8k_activations());
    const std::uint32_t E = hp_.n_embd;

    // Each token is an independent sequence at its own position.
    std::vector<std::uint32_t> pos(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        if (toks[t] < 0 ||
            static_cast<std::uint32_t>(toks[t]) >= hp_.n_vocab) {
            throw std::invalid_argument("token id out of vocab");
        }
        pos[t] = seqs[t]->n_tokens;
        if (pos[t] + 1 > hp_.n_ctx ||
            pos[t] + 1 > cache.capacity(*seqs[t])) {
            throw std::invalid_argument(
                "forward_batch_decode: seq capacity not ensured");
        }
    }
    if (backend_->name == "cuda") {
        // Plain llama on CUDA: every sequence's step on the GPU in one
        // pass (i#517), each with the bits of its own decode.
        StageLap dlap(stage_metrics_.get());
        if (cuda_forward(toks, seqs, pos, cache, ws, logits, true)) {
            dlap.lap(StageMetrics::kNoLayer, Stage::kDevice);
            for (std::uint32_t t = 0; t < n; ++t) {
                seqs[t]->n_tokens = pos[t] + 1;
            }
            return;
        }
    }

    BatchBufs b(n, E, hp_.n_ff);
    // Plain llama attention, F32 cache: the projections as batched
    // matvecs over the sequences, as forward_batch does for one, and
    // the GPU attends all the sequences in one launch. An f16, q8 or q4
    // cache too where the CPU attention reads its rows as stored
    // (i#1356, i#1374).
    const bool plain =
        spec_->plain_attention &&
        (!cache.quantized() ||
         attend_f16_rows(attend_isa(op), hp_.head_dim));
    if (plain) {
        // q holds n_heads * head_dim per token, then wo's n_embd; xb2
        // the attention outputs (n_heads * head_dim) and the FFN's.
        const std::size_t qd = std::size_t{hp_.n_heads} * hp_.head_dim;
        const std::size_t w = std::size_t{n} * std::max<std::size_t>(qd, E);
        b.q.resize(w);
        if (b.xb2.size() < w) b.xb2.resize(w);
        b.k.resize(std::size_t{n} * hp_.n_kv_heads * hp_.head_dim);
        b.v.resize(b.k.size());
    }

    StageLap lap(stage_metrics_.get());  // wall time per part (i#285)
    constexpr std::uint32_t kNoLayer = StageMetrics::kNoLayer;
    for (std::uint32_t t = 0; t < n; ++t) {
        const std::span<float> row(
            b.x.data() + static_cast<std::size_t>(t) * E, E);
        op.dequant_row(embd_, static_cast<std::uint32_t>(toks[t]), row);
        scale_embedding(row);
    }
    lap.lap(kNoLayer, Stage::kEmbed);

    for (std::uint32_t l = 0; l < hp_.n_layers; ++l) {
        const Layer& lay = layers_[l];
        if (plain) {
            attend_plain_batch(op, lay, l, cache, seqs, pos, b, lap);
        } else {
            // Attention: each token against ITS OWN sequence's cache.
            for (std::uint32_t t = 0; t < n; ++t) {
                attend_one(op, lay, l, cache, *seqs[t], pos[t],
                           {b.x.data() + std::size_t{t} * E, E}, ws, lap);
            }
        }
        ffn_batch(op, lay, l, b, n, ws, lap);
    }

    // Every decode token needs logits; amortize the head over the batch
    // (i#52).
    project_head_batch(op, b.x, b.xbf, logits, n);
    lap.lap(kNoLayer, Stage::kHead);
    for (std::uint32_t t = 0; t < n; ++t) {
        seqs[t]->n_tokens = pos[t] + 1;
    }
}

void TransformerModel::forward_batch_layers(
    std::span<const tok::TokenId> toks, std::span<const float> hidden_in,
    std::uint32_t layer_begin, std::uint32_t layer_end,
    kv::PagedKvCache& cache,
    std::span<kv::PagedKvCache::Seq* const> seqs, Workspace& ws,
    std::span<float> out) const {
    using namespace locus::backend;
    const auto n = static_cast<std::uint32_t>(seqs.size());
    if (n == 0) {
        throw std::invalid_argument("forward_batch_layers: empty");
    }
    if (!supports_batch_layers()) {
        throw std::invalid_argument(
            "forward_batch_layers: unsupported backend");
    }
    if (layer_begin > layer_end || layer_end > hp_.n_layers) {
        throw std::invalid_argument(
            "forward_batch_layers: bad layer range");
    }
    // Only the loaded slice is resident under slice-only loading.
    if (layer_begin < layer_begin_ || layer_end > layer_end_) {
        throw std::invalid_argument(
            "forward_batch_layers: range outside the loaded slice");
    }
    const bool first = layer_begin == 0;
    const bool last = layer_end == hp_.n_layers;
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t V = hp_.n_vocab;
    if (first) {
        if (toks.size() != n) {
            throw std::invalid_argument(
                "forward_batch_layers: tokens/seqs size mismatch");
        }
    } else if (hidden_in.size() != static_cast<std::size_t>(n) * E) {
        throw std::invalid_argument(
            "forward_batch_layers: hidden_in must be n*n_embd");
    }
    if (out.size() != static_cast<std::size_t>(n) * (last ? V : E)) {
        throw std::invalid_argument(
            "forward_batch_layers: wrong out size");
    }

    std::vector<std::uint32_t> pos(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        pos[t] = seqs[t]->n_tokens;
        if (pos[t] + 1 > hp_.n_ctx ||
            pos[t] + 1 > cache.capacity(*seqs[t])) {
            throw std::invalid_argument(
                "forward_batch_layers: seq capacity not ensured");
        }
    }
    if (first && last && metal_forward_supported()) {
        // Metal: the whole model as forward_batch_decode (its groups
        // through metal_forward_multi, i#1184), so the bits agree.
        forward_batch_decode(toks, cache, seqs, ws, out);
        return;
    }
    if (first && last && backend_->name == "cuda") {
        // The whole model on CUDA: the same GPU forward as forward() and
        // forward_batch_decode (i#517), so the bits agree with them.
        StageLap dlap(stage_metrics_.get());
        if (cuda_forward(toks, seqs, pos, cache, ws, out, true)) {
            dlap.lap(StageMetrics::kNoLayer, Stage::kDevice);
            for (std::uint32_t t = 0; t < n; ++t) {
                seqs[t]->n_tokens = pos[t] + 1;
            }
            return;
        }
    }

    if (backend_->name == "vulkan") {
        vulkan_batch_layers(toks, hidden_in, layer_begin, layer_end, cache,
                            seqs, ws, out);
        return;
    }

    const Ops op = effective_ops(backend_, q8k_activations());
    BatchBufs b(n, E, hp_.n_ff);

    // First stage embeds each token; a later stage loads the residual
    // stream handed over per sequence.
    StageLap lap(stage_metrics_.get());  // wall time per part (i#285)
    constexpr std::uint32_t kNoLayer = StageMetrics::kNoLayer;
    if (first) {
        for (std::uint32_t t = 0; t < n; ++t) {
            if (toks[t] < 0 ||
                static_cast<std::uint32_t>(toks[t]) >= hp_.n_vocab) {
                throw std::invalid_argument("token id out of vocab");
            }
            const std::span<float> row(
                b.x.data() + static_cast<std::size_t>(t) * E, E);
            op.dequant_row(embd_, static_cast<std::uint32_t>(toks[t]), row);
            scale_embedding(row);
        }
    } else {
        std::copy_n(hidden_in.data(),
                    static_cast<std::size_t>(n) * E, b.x.data());
    }
    lap.lap(kNoLayer, Stage::kEmbed);

    // forward_batch_decode's per-layer body without its plain attention
    // (both byte-identical to per-sequence forward), over [layer_begin,
    // layer_end).
    for (std::uint32_t l = layer_begin; l < layer_end; ++l) {
        const Layer& lay = layers_[l];
        for (std::uint32_t t = 0; t < n; ++t) {
            attend_one(op, lay, l, cache, *seqs[t], pos[t],
                       {b.x.data() + std::size_t{t} * E, E}, ws, lap);
        }
        ffn_batch(op, lay, l, b, n, ws, lap);
    }

    if (last) {
        // Final stage: project to logits (amortized head, i#52), consume
        // the token.
        project_head_batch(op, b.x, b.xbf, out, n);
        lap.lap(kNoLayer, Stage::kHead);
        for (std::uint32_t t = 0; t < n; ++t) {
            seqs[t]->n_tokens = pos[t] + 1;
        }
    } else {
        // Hand the residual streams on; the tokens are not consumed yet
        // (the final stage advances the seqs), matching forward_layers.
        std::copy_n(b.x.data(), static_cast<std::size_t>(n) * E, out.data());
    }
}

void TransformerModel::vulkan_batch_layers(
    std::span<const tok::TokenId> toks, std::span<const float> hidden_in,
    std::uint32_t layer_begin, std::uint32_t layer_end,
    kv::PagedKvCache& cache, std::span<kv::PagedKvCache::Seq* const> seqs,
    Workspace& ws, std::span<float> out) const {
    // A Vulkan stage (i#566): the sequences in multi-sequence passes of
    // at most 8 when the model fits them, else one GPU forward per
    // sequence. A lone sequence keeps the single kernels unless the
    // batch-invariant mode is on, as forward() does.
    const auto n = static_cast<std::uint32_t>(seqs.size());
    const bool first = layer_begin == 0;
    const bool last = layer_end == hp_.n_layers;
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t V = hp_.n_vocab;
    if (first) {
        for (const tok::TokenId t : toks) {
            if (t < 0 || static_cast<std::uint32_t>(t) >= V) {
                throw std::invalid_argument("token id out of vocab");
            }
        }
    }
    constexpr std::uint32_t kMultiMax = 8;  // vulkan_forward_multi's
    const std::size_t ow = last ? V : E;
    std::vector<float> normed(last ? std::size_t{n} * E : 0);
    std::vector<EmbedStep> steps(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        steps[t].token = first ? toks[t] : 0;
        if (!first) {
            steps[t].embd_in = hidden_in.subspan(std::size_t{t} * E, E);
        }
        steps[t].seq = seqs[t];
        steps[t].logits = out.subspan(t * ow, ow);
        if (last) {
            steps[t].normed_out =
                std::span(normed).subspan(std::size_t{t} * E, E);
        }
    }
    StageLap lap(stage_metrics_.get());
    // All or nothing, as the CPU path: a failure restores every seq's
    // position (a rerun rewrites the same KV rows).
    std::vector<std::uint32_t> before(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        before[t] = seqs[t]->n_tokens;
    }
    try {
        for (std::uint32_t c = 0; c < n; c += kMultiMax) {
            const std::uint32_t cn = std::min(kMultiMax, n - c);
            const auto chunk = std::span(steps).subspan(c, cn);
            if ((cn > 1 || backend::vulkan_batch_invariant()) &&
                backend::vulkan_forward_multi_layers(*this, chunk,
                                                     layer_begin, layer_end,
                                                     cache, 0, V)) {
                continue;
            }
            for (std::uint32_t t = c; t < c + cn; ++t) {
                if (first && last) {
                    forward(toks[t], cache, *seqs[t], ws, steps[t].logits);
                } else {
                    forward_layers(steps[t].token, steps[t].embd_in,
                                   layer_begin, layer_end, cache, *seqs[t],
                                   ws, steps[t].logits);
                }
            }
        }
    } catch (...) {
        for (std::uint32_t t = 0; t < n; ++t) {
            seqs[t]->n_tokens = before[t];
        }
        throw;
    }
    lap.lap(StageMetrics::kNoLayer, Stage::kDevice);
}

namespace {

/** Tokens a CPU batch needs before Accelerate's sgemm takes it under
 *  LOCUS_CPU_FAST (i#782); smaller batches stay on the CPU kernels. */
constexpr std::uint32_t kSgemmMinTokens = 32;

/** Cached LOCUS_BATCH_DEQUANT toggle (read once). */
bool batch_dequant_enabled() {
    static const bool on = sys::env_flag("LOCUS_BATCH_DEQUANT", false);
    return on;
}

/** The calling thread's QuantBatch (i#1198): reused across matmuls, so
 *  its buffers grow to the largest batch once. */
backend::QuantBatch& quant_batch() {
    thread_local backend::QuantBatch qb;
    return qb;
}

/**
 * How many row-slices for_row_slices cuts a rows-row batched matmul into
 * (i#1425): kSlicesPerThread a thread when the fan-out is the whole
 * pool, so the pool hands slices to threads as they free up and a late
 * or preempted thread stalls the others for one small slice, not a
 * quarter of the matrix (Pi 5, Llama 1B prefill: the matmuls' idle
 * thread time 23% -> 10%; Q4_0 81.6 -> 88.4 tok/s, Q4_K_M 59.6 ->
 * 67.7). When the fan-out is
 * capped (LOCUS_THREADS, or performance cores only), mt_slices(): one a
 * thread, as the slice count is then what caps the threads taking part.
 * @param rows The matrix's rows.
 * @returns The slice count, at most rows / 64.
 */
std::size_t batch_slices(std::uint32_t rows) {
    constexpr std::size_t kSlicesPerThread = 8;
    constexpr std::uint32_t kMinRowsPerSlice = 64;
    const std::size_t fan = mt_fanout();
    if (fan < sys::ThreadPool::instance().parallelism()) {
        return mt_slices(rows);
    }
    return std::min<std::size_t>(fan * kSlicesPerThread,
                                 rows / kMinRowsPerSlice);
}

/**
 * Runs body(r0, r1) over row-slices of a rows-row matvec: threaded
 * across batch_slices() when the backend is re-entrant, else inline.
 * Each slice carries the full n-token batch, so the weight rows in
 * that slice stay hot across all n tokens (weight-stationary) while
 * the slices themselves fan out over cores.
 */
template <typename Body>
void for_row_slices(const backend::Ops& op, std::uint32_t rows,
                    Body&& body) {
    const std::size_t nslice = op.mt_safe ? batch_slices(rows) : 0;
    if (nslice <= 1) {
        body(0u, rows);
        return;
    }
    sys::ThreadPool::instance().parallel_for(
        nslice, [&](std::size_t i) {
            body(slice_row(rows, i, nslice), slice_row(rows, i + 1, nslice));
        });
}

}  // namespace

void matvec_batch_deq(const backend::Ops& op, const Mat& w,
                      std::span<const float> x_batch,
                      std::span<float> out_batch, std::uint32_t n) {
    const std::uint32_t xc = w.cols;
    const std::uint32_t oc = w.rows;
    for_row_slices(op, oc, [&](std::uint32_t r0, std::uint32_t r1) {
        std::vector<float> row(xc);
        for (std::uint32_t r = r0; r < r1; ++r) {
            op.dequant_row(w, r, row);
            for (std::uint32_t t = 0; t < n; ++t) {
                const float* x = x_batch.data() +
                                 static_cast<std::size_t>(t) * xc;
                float acc = 0.0f;
                for (std::uint32_t c = 0; c < xc; ++c) {
                    acc += row[c] * x[c];
                }
                out_batch[static_cast<std::size_t>(t) * oc + r] =
                    acc;
            }
        }
    });
}

void matvec_batch(const backend::Ops& op, const Mat& w,
                  std::span<const float> x_batch,
                  std::span<float> out_batch, std::uint32_t n) {
    // R16 ggml parity: QK_K types (Q8_K) and block-32 types (Q8_0) run
    // the quantized-activation dot, so prefill == decode: the backend's
    // matvec_q8k_batch (row-sliced; each row dotted against all n
    // tokens while cached, byte-identical to n matvec_q8k calls), else
    // matvec_q8k per token via matvec_mt. The register-blocked f32
    // batch kernel and the dequant-once path are bypassed for these
    // types.
    const std::uint32_t xc = w.cols;
    const std::uint32_t oc = w.rows;
    // i#782: under LOCUS_CPU_FAST, on Apple, a batch of at least
    // kSgemmMinTokens on a CPU backend (Ops::cpu, not vulkan's or
    // cuda's) goes to Accelerate's sgemm instead: its own sum order on
    // F32 activations, so not the bits of the kernels below.
    if (n >= kSgemmMinTokens && op.cpu && backend::sgemm_prefill_on() &&
        backend::sgemm_batch(w, x_batch, out_batch, n)) {
        return;
    }
    if (op.matvec_q8k != nullptr &&
        backend::uses_quantized_activation(w.type)) {
        if (op.matvec_q8k_batch != nullptr && !op.self_parallel &&
            op.q8k_batch_size != nullptr &&
            op.q8k_batch_size(w, n, quant_batch())) {
            // i#1198: the batch quantized once, its tokens split over
            // the pool, then every row slice dots against it (before,
            // each row slice quantized all n tokens again).
            backend::QuantBatch& qb = quant_batch();
            const std::size_t tslices =
                op.mt_safe ? std::min<std::size_t>(mt_fanout(), n) : 1;
            if (tslices <= 1) {
                op.q8k_batch_quantize(w, x_batch, 0, n, qb);
            } else {
                // Token cuts on multiples of 4, so a backend that packs
                // 4-token groups as it quantizes finds each group in
                // one slice (i#1320); each token's quants do not depend
                // on its slice.
                const auto cut = [&](std::size_t i) {
                    return i >= tslices
                               ? n
                               : static_cast<std::uint32_t>(n * i / tslices) &
                                     ~3u;
                };
                sys::ThreadPool::instance().parallel_for(
                    tslices, [&](std::size_t i) {
                        op.q8k_batch_quantize(w, x_batch, cut(i),
                                              cut(i + 1), qb);
                    });
            }
            for_row_slices(
                op, oc, [&](std::uint32_t r0, std::uint32_t r1) {
                    const Mat sub = backend::mat_rows(w, r0, r1 - r0);
                    // i#1323: written token major in place, no transpose.
                    if (op.matvec_q8k_batch_pre_tm != nullptr &&
                        op.matvec_q8k_batch_pre_tm(sub, qb,
                                                   out_batch.data() + r0,
                                                   oc, n)) {
                        return;
                    }
                    thread_local std::vector<float> rt;
                    rt.resize(static_cast<std::size_t>(r1 - r0) * n);
                    op.matvec_q8k_batch_pre(sub, qb, rt, n);
                    for (std::uint32_t t = 0; t < n; ++t) {
                        float* o =
                            out_batch.data() +
                            static_cast<std::size_t>(t) * oc + r0;
                        for (std::uint32_t r = 0; r < r1 - r0; ++r) {
                            o[r] = rt[static_cast<std::size_t>(r) * n + t];
                        }
                    }
                });
            return;
        }
        if (op.matvec_q8k_batch != nullptr && !op.self_parallel) {
            // Each slice transposes its own rows into the token-major
            // output, so no thread waits on a serial transpose.
            for_row_slices(
                op, oc, [&](std::uint32_t r0, std::uint32_t r1) {
                    const Mat sub = backend::mat_rows(w, r0, r1 - r0);
                    thread_local std::vector<float> rt;
                    rt.resize(static_cast<std::size_t>(r1 - r0) * n);
                    op.matvec_q8k_batch(sub, x_batch, rt, n);
                    for (std::uint32_t t = 0; t < n; ++t) {
                        float* o =
                            out_batch.data() +
                            static_cast<std::size_t>(t) * oc + r0;
                        for (std::uint32_t r = 0; r < r1 - r0; ++r) {
                            o[r] = rt[static_cast<std::size_t>(r) * n + t];
                        }
                    }
                });
            return;
        }
        for (std::uint32_t t = 0; t < n; ++t) {
            matvec_mt(op, w,
                      x_batch.subspan(static_cast<std::size_t>(t) * xc,
                                      xc),
                      out_batch.subspan(
                          static_cast<std::size_t>(t) * oc, oc));
        }
        return;
    }
    if (batch_dequant_enabled()) {
        matvec_batch_deq(op, w, x_batch, out_batch, n);
        return;
    }
    if (op.matvec_batch != nullptr) {
        // R11: the backend's register-blocked kernel reads each
        // weight block once and reuses it across all n tokens. Its
        // output is row-major ([row r, token t] at r*n + t), so a
        // row-slice is a contiguous span we can thread. Then
        // transpose back to the token-major layout downstream wants.
        std::vector<float> rt(static_cast<std::size_t>(oc) * n);
        if (op.self_parallel) {
            // A GPU kernel grids over all rows in one launch: hand it
            // the whole matrix rather than fanning slices across CPU
            // threads (which would issue one launch per slice).
            op.matvec_batch(w, x_batch, rt, n);
        } else {
            for_row_slices(
                op, oc, [&](std::uint32_t r0, std::uint32_t r1) {
                    const Mat sub = backend::mat_rows(w, r0, r1 - r0);
                    op.matvec_batch(
                        sub, x_batch,
                        {rt.data() +
                             static_cast<std::size_t>(r0) * n,
                         static_cast<std::size_t>(r1 - r0) * n},
                        n);
                });
        }
        for (std::uint32_t r = 0; r < oc; ++r) {
            for (std::uint32_t t = 0; t < n; ++t) {
                out_batch[static_cast<std::size_t>(t) * oc + r] =
                    rt[static_cast<std::size_t>(r) * n + t];
            }
        }
        return;
    }
    const auto per_token = [&](std::uint32_t r0, std::uint32_t r1) {
        const Mat sub = backend::mat_rows(w, r0, r1 - r0);
        for (std::uint32_t t = 0; t < n; ++t) {
            op.matvec(
                sub,
                x_batch.subspan(static_cast<std::size_t>(t) * xc,
                                xc),
                out_batch.subspan(
                    static_cast<std::size_t>(t) * oc + r0,
                    r1 - r0));
        }
    };
    // for_row_slices splits on mt_safe alone (it also fans out CPU
    // dequant work); backend calls follow splits_rows.
    if (backend::splits_rows(op)) {
        for_row_slices(op, oc, per_token);
    } else {
        per_token(0u, oc);
    }
}

std::vector<std::pair<std::uint32_t, float>> moe_select(
    const Hparams& hp, const TransformerModel::Layer& lay,
    std::span<float> router) {
    // kolibri1 selects by the raw logit plus the bias.
    std::vector<float> sel;
    if (hp.bias_on_logit) {
        sel.assign(router.begin(), router.end());
    }
    if (hp.gating == GatingFunc::kSoftmax) {
        backend::softmax_inplace(router);
    } else {
        for (float& v : router) {
            v = 1.0f / (1.0f + std::exp(-v));
        }
    }
    // Selection scores add the V3/K2 correction bias (weights do
    // not; with bias_on_logit it adds to the logit); group-limited
    // routing masks all but the best groups, each scored by the sum
    // of its top-2 selection scores.
    if (!hp.bias_on_logit) {
        sel.assign(router.begin(), router.end());
    }
    if (!lay.exp_probs_b.empty()) {
        for (std::uint32_t e = 0; e < hp.n_expert; ++e) {
            sel[e] += lay.exp_probs_b[e];
        }
    }
    if (hp.n_group > 1) {
        const std::uint32_t per = hp.n_expert / hp.n_group;
        std::vector<float> gscore(hp.n_group);
        for (std::uint32_t gi = 0; gi < hp.n_group; ++gi) {
            float top1 = -1e30f, top2 = -1e30f;
            for (std::uint32_t e = gi * per;
                 e < (gi + 1) * per; ++e) {
                if (sel[e] > top1) {
                    top2 = top1;
                    top1 = sel[e];
                } else if (sel[e] > top2) {
                    top2 = sel[e];
                }
            }
            gscore[gi] = top1 + (per > 1 ? top2 : 0.0f);
        }
        std::vector<bool> keep(hp.n_group, false);
        for (std::uint32_t k = 0; k < hp.n_group_used; ++k) {
            std::uint32_t best = hp.n_group;
            for (std::uint32_t gi = 0; gi < hp.n_group; ++gi) {
                if (!keep[gi] && (best == hp.n_group ||
                                  gscore[gi] > gscore[best])) {
                    best = gi;
                }
            }
            keep[best] = true;
        }
        for (std::uint32_t e = 0; e < hp.n_expert; ++e) {
            if (!keep[e / per]) {
                sel[e] = -1e30f;
            }
        }
    }
    std::vector<std::uint32_t> picked;
    for (std::uint32_t k = 0; k < hp.n_expert_used; ++k) {
        std::uint32_t best = hp.n_expert;
        for (std::uint32_t e = 0; e < hp.n_expert; ++e) {
            const bool taken =
                std::find(picked.begin(), picked.end(), e) !=
                picked.end();
            if (!taken && (best == hp.n_expert ||
                           sel[e] > sel[best])) {
                best = e;
            }
        }
        picked.push_back(best);
    }
    float wsum = 1.0f;
    if (hp.expert_weights_norm) {
        wsum = 0.0f;
        for (auto e : picked) {
            wsum += router[e];
        }
    }
    std::vector<std::pair<std::uint32_t, float>> out;
    out.reserve(picked.size());
    for (auto e : picked) {
        out.emplace_back(
            e, router[e] / wsum * hp.expert_weights_scale);
    }
    return out;
}

void TransformerModel::apply_norm(std::span<const float> x,
                            std::span<const float> w, float eps,
                            std::span<float> out) const {
    if (hp_.norm_type == NormType::kLayerNorm) {
        backend::layernorm(x, w, eps, out);
    } else {
        backend::rmsnorm(x, w, eps, out);
    }
}

bool moe_hybrid_wanted(const char* env, bool pooled, std::uint64_t weights,
                       std::uint64_t room) {
    if (!pooled) {
        return false;
    }
    if (env != nullptr && *env != '\0') {
        return std::string_view(env) != "0";
    }
    return weights > room;
}

bool TransformerModel::moe_hybrid_on() const {
    return moe_hybrid() != nullptr;
}

MoeHybrid* TransformerModel::moe_hybrid() const {
    MoeHybrid* h = moe_hybrid_.get();
    if (h == nullptr) {
        return nullptr;
    }
    std::call_once(h->once, [&] {
        // Decided once, with the hot zone: the pool budget follows the
        // free VRAM, so a second look could disagree.
        const backend::Ops& op = backend_->ops;
        const bool pooled = op.prefetch != nullptr && op.evict != nullptr &&
                            op.pool_budget != nullptr;
        const auto hybrid_env = sys::env_str("LOCUS_MOE_HYBRID");
        if (!moe_hybrid_wanted(hybrid_env ? hybrid_env->c_str() : nullptr,
                               pooled,
                               weight_bytes_,
                               pooled ? op.pool_budget() / 10 * 9 : 0)) {
            return;
        }
        std::uint32_t n_moe = 0;
        std::uint64_t expert_bytes = 0, routed_bytes = 0;
        for (std::uint32_t l = layer_begin_; l < layer_end_; ++l) {
            const Layer& lay = layers_[l];
            if (!lay.is_moe()) {
                continue;
            }
            const std::uint64_t one = lay.gate_exps.expert_bytes +
                                      lay.up_exps.expert_bytes +
                                      lay.down_exps.expert_bytes;
            expert_bytes = std::max(expert_bytes, one);
            routed_bytes += one * hp_.n_expert;
            ++n_moe;
        }
        if (n_moe == 0 || expert_bytes == 0) {
            return;
        }
        const std::uint64_t slots_max =
            static_cast<std::uint64_t>(n_moe) * hp_.n_expert;
        std::uint64_t slots =
            sys::env_u64("LOCUS_MOE_HYBRID_SLOTS", UINT64_MAX);
        if (slots == UINT64_MAX) {
            // Non-expert weights first (the embedding too: an
            // overestimate when it stays on the host).
            const std::uint64_t room = op.pool_budget() / 10 * 9;
            const std::uint64_t dense = weight_bytes_ - routed_bytes;
            slots = room > dense ? (room - dense) / expert_bytes : 0;
        }
        slots = std::min(slots, slots_max);
        const auto step =
            static_cast<std::uint32_t>(sys::env_u64("LOCUS_MOE_STEP", 16));
        h->gpu = backend_;
        h->cpu = &backend::best_backend();
        if (h->cpu->ops.self_parallel || !h->cpu->ops.mt_safe) {
            h->cpu = backend::find_backend("scalar");
        }
        h->cache = std::make_unique<ExpertCache>(
            hp_.n_layers, hp_.n_expert, static_cast<std::uint32_t>(slots),
            step);
        std::fprintf(stderr,
                     "[moe-hybrid] hot zone %llu of %llu experts (%.1f%%), "
                     "step %u, cold experts on %.*s\n",
                     static_cast<unsigned long long>(slots),
                     static_cast<unsigned long long>(slots_max),
                     100.0 * static_cast<double>(slots) /
                         static_cast<double>(slots_max),
                     h->cache->step(),
                     static_cast<int>(h->cpu->name.size()),
                     h->cpu->name.data());
    });
    return h->cache != nullptr && h->gpu == backend_ ? h : nullptr;
}

bool TransformerModel::moe_hybrid_touch(MoeHybrid& hy,
                                        const backend::Ops& op,
                                        const Layer& lay, std::uint32_t layer,
                                        std::uint32_t e,
                                        std::string_view gpu_api) const {
    const ExpertCache::Touch t = hy.cache->touch(layer, e);
    if (t.evicted) {
        const Layer& el = layers_[t.evicted_layer];
        const std::uint32_t ee = t.evicted_expert;
        op.evict(el.gate_exps.expert(ee));
        op.evict(el.up_exps.expert(ee));
        op.evict(el.down_exps.expert(ee));
        hy.evicted.fetch_add(1, std::memory_order_relaxed);
    }
    if (t.promoted) {
        op.prefetch(lay.gate_exps.expert(e));
        op.prefetch(lay.up_exps.expert(e));
        op.prefetch(lay.down_exps.expert(e));
        hy.promoted.fetch_add(1, std::memory_order_relaxed);
    }
    (t.hot ? hy.hot : hy.cold).fetch_add(1, std::memory_order_relaxed);
    const std::string_view api = t.hot ? gpu_api : hy.cpu->name;
    ExpertCalls::record(layer, e, hp_.n_layers, hp_.n_expert, t.hot, api);
    if (file_backed_ && disk_bytes_on()) {
        ExpertCalls::record_disk(layer, e, hp_.n_layers, hp_.n_expert,
                                 t.hot, api, expert_disk_bytes(lay, e));
    }
    return t.hot;
}

namespace {

/** One SwiGLU expert on xb into out: gate and up (one pool dispatch),
 *  silu, down; gate and up hold its ff floats. The per-pick step of
 *  moe_ffn and of expert_out. */
void swiglu_expert(const backend::Ops& op, const backend::Mat& wg,
                   const backend::Mat& wu, const backend::Mat& wd,
                   std::uint32_t ff, std::span<const float> xb,
                   std::span<float> gate, std::span<float> up,
                   std::span<float> out) {
    const MatvecJob gu[] = {{wg, xb, gate.first(ff)},
                            {wu, xb, up.first(ff)}};
    matvec_mt_group(op, gu);
    backend::silu_mul(gate.first(ff), up.first(ff), gate.first(ff));
    matvec_mt(op, wd, gate.first(ff), out);
}

}  // namespace

void TransformerModel::expert_out(std::uint32_t layer, std::uint32_t expert,
                                  std::span<const float> xb,
                                  std::span<float> d, Workspace& ws) const {
    if (layer < layer_begin_ || layer >= layer_end_ ||
        layers_[layer].gate_exps.base.rows == 0) {
        throw std::out_of_range("expert_out: no MoE layer " +
                                std::to_string(layer));
    }
    if (expert >= hp_.n_expert) {
        throw std::out_of_range("expert_out: no expert " +
                                std::to_string(expert));
    }
    if (xb.size() != hp_.n_embd || d.size() != hp_.n_embd) {
        throw std::invalid_argument("expert_out: xb and d take n_embd");
    }
    const Layer& lay = layers_[layer];
    const backend::Ops op = effective_ops(backend_, q8k_activations());
    swiglu_expert(op, lay.gate_exps.expert(expert),
                  lay.up_exps.expert(expert), lay.down_exps.expert(expert),
                  hp_.n_ff_exp, xb, ws.gate, ws.up, d);
}

void TransformerModel::expert_out_on(const backend::Backend& b,
                                     std::uint32_t layer,
                                     std::uint32_t expert,
                                     std::span<const float> xb,
                                     std::span<float> gate,
                                     std::span<float> up,
                                     std::span<float> d) const {
    if (layer < layer_begin_ || layer >= layer_end_ ||
        layers_[layer].gate_exps.base.rows == 0) {
        throw std::out_of_range("expert_out_on: no MoE layer " +
                                std::to_string(layer));
    }
    if (expert >= hp_.n_expert) {
        throw std::out_of_range("expert_out_on: no expert " +
                                std::to_string(expert));
    }
    if (xb.size() != hp_.n_embd || d.size() != hp_.n_embd ||
        gate.size() < hp_.n_ff_exp || up.size() < hp_.n_ff_exp) {
        throw std::invalid_argument(
            "expert_out_on: xb and d take n_embd, gate and up n_ff_exp");
    }
    const Layer& lay = layers_[layer];
    const backend::Ops op = effective_ops(&b, q8k_activations_for(&b));
    swiglu_expert(op, lay.gate_exps.expert(expert),
                  lay.up_exps.expert(expert), lay.down_exps.expert(expert),
                  hp_.n_ff_exp, xb, gate, up, d);
}

void TransformerModel::record_expert_disk(std::uint32_t layer,
                                          std::uint32_t expert, bool gpu,
                                          std::string_view api) const {
    if (!file_backed_ || !disk_bytes_on() || layer < layer_begin_ ||
        layer >= layer_end_ || layers_[layer].gate_exps.base.rows == 0 ||
        expert >= hp_.n_expert) {
        return;
    }
    ExpertCalls::record_disk(layer, expert, hp_.n_layers, hp_.n_expert, gpu,
                             api, expert_disk_bytes(layers_[layer], expert));
}

void TransformerModel::expert_out_batch(std::uint32_t layer,
                                        std::uint32_t expert,
                                        std::span<const float> xs,
                                        std::uint32_t m,
                                        std::span<float> ds) const {
    if (layer < layer_begin_ || layer >= layer_end_ ||
        layers_[layer].gate_exps.base.rows == 0) {
        throw std::out_of_range("expert_out_batch: no MoE layer " +
                                std::to_string(layer));
    }
    if (expert >= hp_.n_expert) {
        throw std::out_of_range("expert_out_batch: no expert " +
                                std::to_string(expert));
    }
    const std::size_t E = hp_.n_embd, ff = hp_.n_ff_exp;
    if (xs.size() != m * E || ds.size() != m * E) {
        throw std::invalid_argument(
            "expert_out_batch: xs and ds take m x n_embd");
    }
    if (m == 0) {
        return;
    }
    const Layer& lay = layers_[layer];
    const backend::Ops op = effective_ops(backend_, q8k_activations());
    // As moe_ffn_batch's per-expert step: matvec_batch matches m
    // matvecs, so each row keeps expert_out's bits on the CPU.
    std::vector<float> g(m * ff), u(m * ff);
    matvec_batch(op, lay.gate_exps.expert(expert), xs, g, m);
    matvec_batch(op, lay.up_exps.expert(expert), xs, u, m);
    for (std::size_t q = 0; q < m; ++q) {
        backend::silu_mul({g.data() + q * ff, ff}, {u.data() + q * ff, ff},
                          {g.data() + q * ff, ff});
    }
    matvec_batch(op, lay.down_exps.expert(expert), g, ds, m);
}

void TransformerModel::moe_ffn(const Layer& lay, Workspace& ws,
                         std::uint32_t layer) const {
    using namespace locus::backend;
    const Ops op = effective_ops(backend_, q8k_activations());
    const std::uint32_t n_ff = hp_.n_ff_exp;

    op.matvec(lay.gate_inp, ws.xb, ws.router);
    auto picked = moe_select(hp_, lay, ws.router);
    if (MoeStats::enabled()) {
        for (const auto& [e, wgt] : picked) {
            MoeStats::record(layer, e, hp_.n_layers,
                             hp_.n_expert);
        }
    }
    MoeHybrid* const hy = moe_hybrid();
    // Hybrid: picks outside the hot zone move to cold and run on the
    // CPU backend; promotions upload, evictions free.
    std::vector<std::pair<std::uint32_t, float>> cold;
    bool gpu = false;
    const std::string_view api = expert_api(backend_->name, gpu);
    if (hy != nullptr) {
        std::vector<std::pair<std::uint32_t, float>> hot;
        for (const auto& [e, wgt] : picked) {
            (moe_hybrid_touch(*hy, op, lay, layer, e, api) ? hot : cold)
                .emplace_back(e, wgt);
        }
        picked = std::move(hot);
    } else {
        for (const auto& [e, wgt] : picked) {
            // Another host's experts are its calls, not this host's.
            if (remote_experts_ != nullptr &&
                remote_experts_->remote(layer, e)) {
                continue;
            }
            ExpertCalls::record(layer, e, hp_.n_layers, hp_.n_expert, gpu,
                                api);
            // Its weights not in RAM, before the readahead hint below.
            if (file_backed_ && disk_bytes_on()) {
                ExpertCalls::record_disk(layer, e, hp_.n_layers,
                                         hp_.n_expert, gpu, api,
                                         expert_disk_bytes(lay, e));
            }
        }
    }
    // An expert run's host-clock time (CPU and CUDA, i#1219), around
    // the call on this thread.
    const bool timing = ExpertCalls::timed(api);
    const auto run = [&](std::uint32_t e, auto&& f) {
        if (!timing) {
            f();
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        f();
        ExpertCalls::record_run(layer, e, hp_.n_layers, hp_.n_expert, gpu,
                                api, 1, ns_since(t0));
    };
    // The cold experts run on the CPU backend while the GPU runs the
    // hot ones; ws.xb is read-only until both are done. The CPU reads
    // them from the model file whatever its size, so ask for them all
    // before it starts: on a cold page cache the reads then overlap.
    std::vector<float> cold_acc;
    std::future<void> cold_done;
    if (!cold.empty()) {
        if (readahead_enabled()) {
            for (const auto& [e, wgt] : cold) {
                advise_expert(lay, e);
            }
        }
        cold_acc.assign(hp_.n_embd, 0.0f);
        // The caller's pool (an executor's own, i#45) follows the work
        // to the helper thread, which would otherwise take the global
        // one and oversubscribe the cores.
        sys::ThreadPool& caller_pool = sys::ThreadPool::instance();
        // The helper thread runs under the caller's phase (i#1219).
        const RunPhase phase = run_phase();
        cold_done = std::async(std::launch::async, [&, phase] {
            const sys::ThreadPool::Scope scope(caller_pool);
            const RunPhaseScope ph(phase);
            const Ops cop =
                effective_ops(hy->cpu, q8k_activations_for(hy->cpu));
            std::vector<float> g(n_ff), u(n_ff), d(hp_.n_embd);
            for (const auto& [e, wgt] : cold) {
                const auto t0 = std::chrono::steady_clock::now();
                const MatvecJob gu[] = {
                    {lay.gate_exps.expert(e), ws.xb, g},
                    {lay.up_exps.expert(e), ws.xb, u}};
                matvec_mt_group(cop, gu);
                silu_mul(g, u, g);
                matvec_mt(cop, lay.down_exps.expert(e), g, d);
                ExpertCalls::record_run(layer, e, hp_.n_layers,
                                        hp_.n_expert, false, hy->cpu->name,
                                        1, ns_since(t0));
                for (std::uint32_t i = 0; i < hp_.n_embd; ++i) {
                    cold_acc[i] += wgt * d[i];
                }
            }
        });
    }
    // Expert parallelism (#781): which picks another host computes.
    // Filled only when a RemoteExperts is set, so the all-local path
    // allocates nothing.
    RemoteExperts* const rx = remote_experts_;
    std::vector<char> is_remote;
    bool any_remote = false;
    if (rx != nullptr) {
        is_remote.assign(picked.size(), 0);
        for (std::size_t i = 0; i < picked.size(); ++i) {
            is_remote[i] = rx->remote(layer, picked[i].first) ? 1 : 0;
            any_remote = any_remote || is_remote[i] != 0;
        }
    }
    const auto remote_pick = [&](std::size_t i) {
        return !is_remote.empty() && is_remote[i] != 0;
    };
    // Start them first, so their hosts work while this one computes.
    for (std::size_t i = 0; i < picked.size(); ++i) {
        if (remote_pick(i)) {
            rx->start(layer, picked[i].first, ws.xb);
        }
    }
    // R8 expert readahead: overlap the SSD reads of every routed
    // expert before the sequential per-expert matmuls fault them
    // in one by one (not the remote ones: this host never reads them).
    if (readahead_enabled()) {
        for (std::size_t i = 0; i < picked.size(); ++i) {
            if (remote_pick(i)) {
                continue;
            }
            const std::uint32_t e = picked[i].first;
            if (advise_weights_) {
                sys::advise_willneed(lay.gate_exps.expert(e).data,
                                     lay.gate_exps.expert_bytes);
                sys::advise_willneed(lay.up_exps.expert(e).data,
                                     lay.up_exps.expert_bytes);
                sys::advise_willneed(lay.down_exps.expert(e).data,
                                     lay.down_exps.expert_bytes);
            }
            // Pager tier: expert(e) yields the same .data the
            // matmuls below pass to matvec -- the page key.
            if (op.prefetch != nullptr) {
                op.prefetch(lay.gate_exps.expert(e));
                op.prefetch(lay.up_exps.expert(e));
                op.prefetch(lay.down_exps.expert(e));
            }
        }
    }
    std::fill(ws.moe_acc.begin(), ws.moe_acc.end(), 0.0f);
    auto swiglu_into_acc = [&](const Mat& wg, const Mat& wu,
                               const Mat& wd, std::uint32_t ff,
                               float wgt) {
        swiglu_expert(op, wg, wu, wd, ff, ws.xb, ws.gate, ws.up, ws.xb2);
        for (std::uint32_t i = 0; i < hp_.n_embd; ++i) {
            ws.moe_acc[i] += wgt * ws.xb2[i];
        }
    };
    if (!any_remote) {
        for (const auto& [e, wgt] : picked) {
            run(e, [&] {
                swiglu_into_acc(lay.gate_exps.expert(e),
                                lay.up_exps.expert(e),
                                lay.down_exps.expert(e), n_ff, wgt);
            });
        }
    } else {
        // Each pick's d, local ones computed while the remote ones run,
        // then the remote replies in start order; then the weighted
        // adds in pick order, the adds the loop above makes.
        std::vector<std::vector<float>> d(picked.size(),
                                          std::vector<float>(hp_.n_embd));
        for (std::size_t p = 0; p < picked.size(); ++p) {
            if (is_remote[p] == 0) {
                const std::uint32_t e = picked[p].first;
                run(e, [&] {
                    swiglu_expert(op, lay.gate_exps.expert(e),
                                  lay.up_exps.expert(e),
                                  lay.down_exps.expert(e), n_ff, ws.xb,
                                  ws.gate, ws.up, d[p]);
                });
            }
        }
        for (std::size_t p = 0; p < picked.size(); ++p) {
            if (is_remote[p] != 0) {
                rx->finish(d[p]);
            }
        }
        for (std::size_t p = 0; p < picked.size(); ++p) {
            const float wgt = picked[p].second;
            for (std::uint32_t i = 0; i < hp_.n_embd; ++i) {
                ws.moe_acc[i] += wgt * d[p][i];
            }
        }
    }
    // Weight window (opt-in): drop this layer's routed experts
    // right after use. Routing rarely repeats an expert on the
    // next token, and statics/shared experts are never dropped,
    // so the re-read cost is small while the resident set stays
    // flat -- streamed models stop building memory pressure.
    // file_backed_ gate: DONTNEED on an in-memory (anonymous)
    // image would DISCARD the weights, not just evict them.
    if (file_backed_ && sys::env_flag("LOCUS_WEIGHT_WINDOW", false)) {
        for (const auto& [e, wgt] : picked) {
            sys::advise_dontneed(lay.gate_exps.expert(e).data,
                                 lay.gate_exps.expert_bytes);
            sys::advise_dontneed(lay.up_exps.expert(e).data,
                                 lay.up_exps.expert_bytes);
            sys::advise_dontneed(lay.down_exps.expert(e).data,
                                 lay.down_exps.expert_bytes);
        }
    }
    if (hp_.n_expert_shared > 0) {
        const std::uint32_t shexp_ff =
            hp_.n_ff_shexp > 0 ? hp_.n_ff_shexp
                               : n_ff * hp_.n_expert_shared;
        // qwen2moe gates the shared output by sigmoid(w_gate . x);
        // deepseek2 (no gate tensor) keeps the ungated 1.0 scale.
        float g = 1.0f;
        if (lay.gate_inp_shexp.rows > 0) {
            float logit = 0.0f;
            op.matvec(lay.gate_inp_shexp, ws.xb, {&logit, 1});
            g = 1.0f / (1.0f + std::exp(-logit));
        }
        swiglu_into_acc(lay.gate_shexp, lay.up_shexp,
                        lay.down_shexp, shexp_ff, g);
    }
    if (cold_done.valid()) {
        cold_done.get();
        for (std::uint32_t i = 0; i < hp_.n_embd; ++i) {
            ws.moe_acc[i] += cold_acc[i];
        }
    }
}

void TransformerModel::moe_ffn_batch(const Layer& lay,
                               std::uint32_t layer,
                               const std::vector<float>& xbf,
                               std::vector<float>& x,
                               std::uint32_t n, Workspace& ws) const {
    using namespace locus::backend;
    const Ops op = effective_ops(backend_, q8k_activations());
    const std::uint32_t E = hp_.n_embd;
    const std::uint32_t ff = hp_.n_ff_exp;
    const std::uint32_t k = hp_.n_expert_used;

    // Expert parallelism (#781): the remote picks of all n tokens go to
    // the expert hosts as one batched call each (i#1186, phase 3). With
    // the MoE hybrid on as well, each token goes through moe_ffn, a
    // token at a time (i#1185). The same bits either way: this function
    // matches n moe_ffn calls.
    RemoteExperts* const rx = remote_experts_;
    if (rx != nullptr && moe_hybrid() != nullptr) {
        for (std::uint32_t t = 0; t < n; ++t) {
            const std::size_t o = static_cast<std::size_t>(t) * E;
            std::copy_n(xbf.data() + o, E, ws.xb.data());
            moe_ffn(lay, ws, layer);
            add_residual(x.data() + o, ws.moe_acc.data(), E);
        }
        return;
    }

    // Phase 1: route each token (byte-identical to moe_ffn).
    std::vector<std::vector<std::pair<std::uint32_t, float>>>
        picked(n);
    bool gpu = false;
    const std::string_view api = expert_api(backend_->name, gpu);
    for (std::uint32_t t = 0; t < n; ++t) {
        op.matvec(
            lay.gate_inp,
            {xbf.data() + static_cast<std::size_t>(t) * E, E},
            ws.router);
        picked[t] = moe_select(hp_, lay, ws.router);
        if (MoeStats::enabled()) {
            for (const auto& [e, wgt] : picked[t]) {
                MoeStats::record(layer, e, hp_.n_layers,
                                 hp_.n_expert);
            }
        }
    }

    // Hybrid: each pick, in token order, moves the hot zone as in
    // decode; a pick outside it runs on the CPU backend.
    MoeHybrid* const hy = moe_hybrid();
    std::vector<std::uint8_t> on_cpu(static_cast<std::size_t>(n) * k, 0);
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t s = 0;
             s < static_cast<std::uint32_t>(picked[t].size()); ++s) {
            const std::uint32_t e = picked[t][s].first;
            if (hy != nullptr) {
                on_cpu[static_cast<std::size_t>(t) * k + s] =
                    !moe_hybrid_touch(*hy, op, lay, layer, e, api);
            } else if (rx == nullptr || !rx->remote(layer, e)) {
                // Another host's experts are its calls, not this host's.
                ExpertCalls::record(layer, e, hp_.n_layers, hp_.n_expert,
                                    gpu, api);
            }
        }
    }

    // Group (token, slot) by expert so each expert's weights are
    // read once across the tokens that picked it; the CPU uses apart.
    struct Use {
        std::uint32_t e, t, s;
    };
    // The remote picks (far) stay in (token, slot) order.
    std::vector<Use> uses, cold, far;
    uses.reserve(static_cast<std::size_t>(n) * k);
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t s = 0;
             s < static_cast<std::uint32_t>(picked[t].size());
             ++s) {
            const std::uint32_t e = picked[t][s].first;
            if (rx != nullptr && rx->remote(layer, e)) {
                far.push_back({e, t, s});
                continue;
            }
            (on_cpu[static_cast<std::size_t>(t) * k + s] ? cold : uses)
                .push_back({e, t, s});
        }
    }
    const auto by_expert = [](const Use& a, const Use& b) {
        return a.e < b.e;
    };
    std::sort(uses.begin(), uses.end(), by_expert);
    std::sort(cold.begin(), cold.end(), by_expert);

    // Each picked expert's weights not in RAM, once a call, before the
    // readahead hint (i#1219); the hybrid counted its picks in
    // moe_hybrid_touch.
    if (file_backed_ && hy == nullptr && disk_bytes_on()) {
        std::uint32_t prev = UINT32_MAX;
        for (const auto& u : uses) {
            if (u.e == prev) {
                continue;
            }
            prev = u.e;
            ExpertCalls::record_disk(layer, u.e, hp_.n_layers, hp_.n_expert,
                                     gpu, api, expert_disk_bytes(lay, u.e));
        }
    }

    // Readahead the union once (first appearance of each expert).
    if (readahead_enabled()) {
        std::uint32_t prev = UINT32_MAX;
        for (const auto& u : uses) {
            if (u.e == prev) {
                continue;
            }
            prev = u.e;
            const Mat g = lay.gate_exps.expert(u.e);
            const Mat up = lay.up_exps.expert(u.e);
            const Mat d = lay.down_exps.expert(u.e);
            if (advise_weights_) {
                sys::advise_willneed(g.data, lay.gate_exps.expert_bytes);
                sys::advise_willneed(up.data, lay.up_exps.expert_bytes);
                sys::advise_willneed(d.data, lay.down_exps.expert_bytes);
            }
            if (op.prefetch != nullptr) {
                op.prefetch(g);
                op.prefetch(up);
                op.prefetch(d);
            }
        }
        // The CPU side reads its experts from the model file whatever
        // its size (no prefetch: they stay on the host).
        prev = UINT32_MAX;
        for (const auto& c : cold) {
            if (c.e != prev) {
                prev = c.e;
                advise_expert(lay, c.e);
            }
        }
    }

    // Phase 3: weight-stationary swiglu -> res[(t*k + s)*E].
    std::vector<float> res(static_cast<std::size_t>(n) * k * E);
    // The remote picks first, as one batched call per host, so the
    // hosts work while this one computes the local picks below.
    std::vector<std::uint32_t> far_ids(far.size());
    std::vector<float> far_xs(far.size() * E);
    if (!far.empty()) {
        for (std::size_t q = 0; q < far.size(); ++q) {
            far_ids[q] = far[q].e;
            std::copy_n(xbf.data() + static_cast<std::size_t>(far[q].t) * E,
                        E, far_xs.data() + q * E);
        }
        rx->start_batch(layer, far_ids, far_xs);
    }
    // The CPU uses run on the CPU backend while the GPU runs the rest;
    // each writes only its own res slots.
    std::future<void> cold_done;
    if (!cold.empty()) {
        // The caller's pool follows the work (i#45), as above.
        sys::ThreadPool& caller_pool = sys::ThreadPool::instance();
        // The helper thread runs under the caller's phase (i#1219).
        const RunPhase phase = run_phase();
        cold_done = std::async(std::launch::async, [&, phase] {
            const sys::ThreadPool::Scope scope(caller_pool);
            const RunPhaseScope ph(phase);
            const Ops cop =
                effective_ops(hy->cpu, q8k_activations_for(hy->cpu));
            std::vector<float> g(ff), u(ff), d(E);
            for (const auto& c : cold) {
                const auto t0 = std::chrono::steady_clock::now();
                const float* xin =
                    xbf.data() + static_cast<std::size_t>(c.t) * E;
                const MatvecJob gu[] = {
                    {lay.gate_exps.expert(c.e), {xin, E}, g},
                    {lay.up_exps.expert(c.e), {xin, E}, u}};
                matvec_mt_group(cop, gu);
                silu_mul(g, u, g);
                matvec_mt(cop, lay.down_exps.expert(c.e), g, d);
                // A run a token: the CPU side does not batch them.
                ExpertCalls::record_run(layer, c.e, hp_.n_layers,
                                        hp_.n_expert, false, hy->cpu->name,
                                        1, ns_since(t0));
                const float wgt = picked[c.t][c.s].second;
                float* r = res.data() +
                           (static_cast<std::size_t>(c.t) * k + c.s) * E;
                for (std::uint32_t i = 0; i < E; ++i) {
                    r[i] = wgt * d[i];
                }
            }
        });
    }
    // Each expert's uses (sorted by expert) as one batch: its weights are
    // read once for all its tokens (i#1077), not once per token.
    // matvec_batch is byte-identical to the per-token matvecs, so the
    // res slots get the same bits.
    std::vector<float> xg, gg, ug, dg;
    const bool timing = ExpertCalls::timed(api);
    for (std::size_t i = 0; i < uses.size();) {
        const std::uint32_t e = uses[i].e;
        std::size_t j = i;
        while (j < uses.size() && uses[j].e == e) {
            ++j;
        }
        const auto m = static_cast<std::uint32_t>(j - i);
        // One run of e over its m tokens (i#1219).
        const auto t0 = std::chrono::steady_clock::now();
        xg.resize(static_cast<std::size_t>(m) * E);
        gg.resize(static_cast<std::size_t>(m) * ff);
        ug.resize(static_cast<std::size_t>(m) * ff);
        dg.resize(static_cast<std::size_t>(m) * E);
        for (std::uint32_t q = 0; q < m; ++q) {
            std::copy_n(xbf.data() + static_cast<std::size_t>(uses[i + q].t) *
                                         E,
                        E, xg.data() + static_cast<std::size_t>(q) * E);
        }
        matvec_batch(op, lay.gate_exps.expert(e), xg, gg, m);
        matvec_batch(op, lay.up_exps.expert(e), xg, ug, m);
        for (std::uint32_t q = 0; q < m; ++q) {
            const std::size_t o = static_cast<std::size_t>(q) * ff;
            silu_mul({gg.data() + o, ff}, {ug.data() + o, ff},
                     {gg.data() + o, ff});
        }
        matvec_batch(op, lay.down_exps.expert(e), gg, dg, m);
        if (timing) {
            ExpertCalls::record_run(layer, e, hp_.n_layers, hp_.n_expert,
                                    gpu, api, m, ns_since(t0));
        }
        for (std::uint32_t q = 0; q < m; ++q) {
            const auto& u = uses[i + q];
            const float wgt = picked[u.t][u.s].second;
            const float* dq = dg.data() + static_cast<std::size_t>(q) * E;
            float* r = res.data() +
                       (static_cast<std::size_t>(u.t) * k + u.s) * E;
            for (std::uint32_t c = 0; c < E; ++c) {
                r[c] = wgt * dq[c];
            }
        }
        i = j;
    }
    // The replies into their res slots, weighted as the local ones.
    if (!far.empty()) {
        std::vector<float> far_d(far.size() * E);
        rx->finish_batch(far_d, static_cast<std::uint32_t>(far.size()));
        for (std::size_t q = 0; q < far.size(); ++q) {
            const float wgt = picked[far[q].t][far[q].s].second;
            const float* dq = far_d.data() + q * E;
            float* r = res.data() +
                       (static_cast<std::size_t>(far[q].t) * k + far[q].s) * E;
            for (std::uint32_t c = 0; c < E; ++c) {
                r[c] = wgt * dq[c];
            }
        }
    }

    if (cold_done.valid()) {
        cold_done.get();
        uses.insert(uses.end(), cold.begin(), cold.end());
        std::sort(uses.begin(), uses.end(), by_expert);
    }

    // Weight window on the union (opt-in), after routed use.
    if (file_backed_ && sys::env_flag("LOCUS_WEIGHT_WINDOW", false)) {
        std::uint32_t prev = UINT32_MAX;
        for (const auto& u : uses) {
            if (u.e == prev) {
                continue;
            }
            prev = u.e;
            sys::advise_dontneed(lay.gate_exps.expert(u.e).data,
                                 lay.gate_exps.expert_bytes);
            sys::advise_dontneed(lay.up_exps.expert(u.e).data,
                                 lay.up_exps.expert_bytes);
            sys::advise_dontneed(lay.down_exps.expert(u.e).data,
                                 lay.down_exps.expert_bytes);
        }
    }

    // Phase 4: per-token mixture in moe_select order, then shared,
    // then into the residual -- byte-identical to moe_ffn's
    // moe_acc accumulation followed by x += moe_acc.
    std::vector<float> acc(E);
    const std::uint32_t ffs =
        hp_.n_ff_shexp > 0 ? hp_.n_ff_shexp
                           : ff * hp_.n_expert_shared;
    // The shared experts over all n tokens at once (i#1077), byte-
    // identical to a swiglu per token: their weights are read once.
    std::vector<float> sh;
    if (hp_.n_expert_shared > 0) {
        std::vector<float> sg(static_cast<std::size_t>(n) * ffs),
            su(static_cast<std::size_t>(n) * ffs);
        sh.resize(static_cast<std::size_t>(n) * E);
        matvec_batch(op, lay.gate_shexp, xbf, sg, n);
        matvec_batch(op, lay.up_shexp, xbf, su, n);
        for (std::uint32_t t = 0; t < n; ++t) {
            const std::size_t o = static_cast<std::size_t>(t) * ffs;
            silu_mul({sg.data() + o, ffs}, {su.data() + o, ffs},
                     {sg.data() + o, ffs});
        }
        matvec_batch(op, lay.down_shexp, sg, sh, n);
    }
    for (std::uint32_t t = 0; t < n; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (std::uint32_t s = 0;
             s < static_cast<std::uint32_t>(picked[t].size());
             ++s) {
            const float* r =
                res.data() +
                (static_cast<std::size_t>(t) * k + s) * E;
            for (std::uint32_t i = 0; i < E; ++i) {
                acc[i] += r[i];
            }
        }
        if (hp_.n_expert_shared > 0) {
            const float* xt_in =
                xbf.data() + static_cast<std::size_t>(t) * E;
            float g = 1.0f;
            if (lay.gate_inp_shexp.rows > 0) {
                float logit = 0.0f;
                op.matvec(lay.gate_inp_shexp, {xt_in, E},
                          {&logit, 1});
                g = 1.0f / (1.0f + std::exp(-logit));
            }
            const float* st = sh.data() + static_cast<std::size_t>(t) * E;
            for (std::uint32_t i = 0; i < E; ++i) {
                acc[i] += g * st[i];
            }
        }
        add_residual(x.data() + static_cast<std::size_t>(t) * E, acc.data(),
                     E);
    }
}

tok::TokenId argmax(std::span<const float> logits) {
    // The index the plain loop `if (x[i] > x[best]) best = i` gives (the
    // first of tied maxima, and 0 when x[0] is NaN, which nothing
    // exceeds), in two passes that vectorize (i#1332: the plain loop's
    // running index does not, about 0.27 ms a token over Llama's 128256
    // logits): the max over kL independent lanes, then the first index
    // holding it.
    const std::size_t n = logits.size();
    if (n == 0) {
        return 0;
    }
    const float* x = logits.data();
    const float x0 = x[0];
    if (x0 != x0) {
        return 0;
    }
    constexpr std::size_t kL = 16;
    float lane[kL];
    for (float& v : lane) {
        v = x0;
    }
    std::size_t i = 0;
    for (; i + kL <= n; i += kL) {
        for (std::size_t j = 0; j < kL; ++j) {
            lane[j] = x[i + j] > lane[j] ? x[i + j] : lane[j];
        }
    }
    float top = x0;
    for (const float v : lane) {
        top = v > top ? v : top;
    }
    for (; i < n; ++i) {
        top = x[i] > top ? x[i] : top;
    }
    // top is one of the values and not NaN, so some x[k] == top; the
    // first such k (signed zeros compare equal, as the loop's > treats
    // them) is the loop's best.
    std::size_t k = 0;
    for (; k + kL <= n; k += kL) {
        bool hit = false;
        for (std::size_t j = 0; j < kL; ++j) {
            hit |= x[k + j] == top;
        }
        if (hit) {
            break;
        }
    }
    for (; k < n; ++k) {
        if (x[k] == top) {
            return static_cast<tok::TokenId>(k);
        }
    }
    return 0;
}

}  // namespace locus::model
