#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/metrics/stage_metrics.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::model {

/** Model architecture families the runtime implements. */
enum class Arch {
    kLlama,
    kDeepseek2,
};

/** MoE gating functions (deepseek2.expert_gating_func values). */
enum class GatingFunc : std::uint32_t {
    kSoftmax = 1,
    kSigmoid = 2,
};

/** Pre-attention / pre-FFN / final normalization kind. */
enum class NormType {
    kRmsNorm,    /**< default: llama/deepseek2/glm/qwen */
    kLayerNorm,  /**< weight-only LayerNorm (dbrx) */
};

/** Llama-family hyperparameters read from GGUF metadata. */
struct Hparams {
    Arch arch = Arch::kLlama;
    std::uint32_t n_embd = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t n_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t n_ff = 0;
    std::uint32_t n_vocab = 0;
    std::uint32_t head_dim = 0;
    /** MoE: expert count (0 = dense FFN). */
    std::uint32_t n_expert = 0;
    /** MoE: experts activated per token. */
    std::uint32_t n_expert_used = 0;
    /** MoE: always-on shared experts (deepseek2). */
    std::uint32_t n_expert_shared = 0;
    /** MoE: first layers that use the dense FFN (deepseek2). */
    std::uint32_t n_dense_lead = 0;
    /** MoE: per-expert FFN width (deepseek2; else n_ff). */
    std::uint32_t n_ff_exp = 0;
    /** MoE: shared-expert FFN width when it differs from the routed
     * width (qwen2moe); 0 falls back to n_ff_exp * n_expert_shared. */
    std::uint32_t n_ff_shexp = 0;
    /** MoE: routed-expert weight multiplier. */
    float expert_weights_scale = 1.0f;
    /** MoE: renormalize the top-k weights. */
    bool expert_weights_norm = false;
    GatingFunc gating = GatingFunc::kSoftmax;
    /** MoE: the selection bias (exp_probs_b) adds to the raw router
     * logit rather than the gated score (kolibri1); the weights are
     * still the gated scores. */
    bool bias_on_logit = false;
    /** MoE: routing groups (V3/K2 group-limited routing). */
    std::uint32_t n_group = 1;
    std::uint32_t n_group_used = 1;
    /** MLA: query compression rank (0 = direct wq). */
    std::uint32_t q_lora_rank = 0;
    /** MLA (deepseek2): latent and per-head dims. */
    std::uint32_t kv_lora_rank = 0;
    std::uint32_t qk_nope_dim = 0;
    std::uint32_t qk_rope_dim = 0;
    /** DSA lightning indexer (glm-dsa; 0 heads = no indexer). */
    std::uint32_t idx_heads = 0;
    std::uint32_t idx_dim = 0;
    std::uint32_t idx_top_k = 0;
    std::uint32_t v_head_dim = 0;
    /** Attention score scale (arch-dependent; yarn mscale^2). */
    float kq_scale = 0.0f;
    /** GQA rope pairs (x[i], x[i + head_dim/2]) (NEOX: Qwen2 /
     * Qwen3) instead of interleaved (x[2i], x[2i+1]). */
    bool rope_neox = false;
    /** M-RoPE (qwen2vl): rope pairs per (t, h, w) position section,
     * e.g. 16, 24, 24 of head_dim / 2 = 64; all 0 for plain rope. A
     * token with a 3D position turns pair i by the position of its
     * section; without one, every section takes the cache slot. */
    std::uint32_t rope_sections[3] = {0, 0, 0};
    /** The M-RoPE sections' pairs interleave (qwen3vl, i#1476): see
     * backend::rope_mrope. */
    bool rope_interleaved = false;
    /** YARN rope correction (freq_scale 1 = off). */
    backend::Yarn yarn;
    /** The arch REQUIRES the quantized-activation (R16) mode on every
     * backend: its goldens are llama.cpp's (muse-spark, deepseek41).
     * Other arches follow the backend's Ops::prefers_q8k. */
    bool q8k_default = false;
    /** Max context the model was trained for. */
    std::uint32_t n_ctx = 0;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    /** Normalization kind for attn/ffn/output norms (default RMS). */
    NormType norm_type = NormType::kRmsNorm;
    /** The arch runs its own layer body (ArchSpec::layer:
     * muse-spark). Only the CPU single-token forward implements it:
     * no batch paths, no GPU full forward. */
    bool custom_layer = false;
    /** A custom_layer arch the Vulkan single-token forward runs too
     * (kolibri1: sliding-window / NoPE layers, post norms, routing on
     * the raw logit); its batch paths stay off. */
    bool custom_layer_gpu = false;
    /** Weightless RMS norm of the token embedding (muse-spark). */
    bool embd_norm = false;
    /** Token embedding multiplier (granite embedding_scale; 1 = off). */
    float embd_scale = 1.0f;
    /** Multiplier of each attention and FFN output before its residual
     * add (granite residual_scale; 1 = off). */
    float residual_scale = 1.0f;
    /** Logits multiplier, then tanh softcap at +/- this (0 = off). */
    float logit_scale = 1.0f;
    float final_logit_softcap = 0.0f;

    /**
     * @returns Why the GPU full forwards (CUDA, Metal, Vulkan) do not take
     *     the model: they apply neither the embedding nor the residual
     *     scale, so a model that sets one runs per op. Null when neither
     *     is set.
     */
    const char* gpu_scales_why_not() const {
        if (embd_scale != 1.0f || residual_scale != 1.0f) {
            return "the embedding and residual scales (granite)";
        }
        return nullptr;
    }
    /** Epsilon of the weightless post-branch norms (muse-spark). */
    float post_norm_eps = 1e-6f;
    /** Sliding-window attention: the window (0 = none) and which
     * layers use it (muse-spark: those rope at rope_freq_base_swa;
     * the others attend globally without rope). */
    std::uint32_t swa_window = 0;
    std::vector<bool> swa_layers;
    float rope_freq_base_swa = 10000.0f;
    /** Latent MoE: the width experts read and write (muse-spark
     * moe_latent_size; 0 = n_embd). */
    std::uint32_t moe_latent = 0;

    /** deepseek41 (DeepSeek-V4.1): see deepseek41.cpp. */
    struct Ds41 {
        /** Per layer: compression ratio (0 = window only), the layer
         * whose compressed rows it reads, and the layer whose top-k
         * it reuses (-1 when the ratio is 0). */
        std::vector<std::uint32_t> ratio;
        std::vector<std::int32_t> kv_src, topk_src;
        std::uint32_t window = 0;
        float compress_rope_base = 0.0f;
        std::uint32_t rope_dims = 0;
        std::uint32_t idx_heads = 0, idx_dim = 0, idx_top_k = 0;
        std::int32_t cand_src = -1;
        std::uint32_t cand_blocks = 0, cand_block_size = 0;
        std::uint32_t out_groups = 0, out_rank = 0;
        std::uint32_t hc = 0, sinkhorn_iters = 0;
        float hc_eps = 0.0f;
        std::vector<float> clamp_exp, clamp_shexp;
        /** Engram: layers, n-gram size, heads per n-gram, row width,
         * per-layer multipliers / bucket offsets / bucket counts, pad
         * id and the token -> compressed-id map. */
        std::vector<std::uint32_t> engram_layers;
        std::uint32_t ngram = 0, ngram_heads = 0, engram_dim = 0;
        std::vector<std::uint64_t> engram_mult, engram_off, engram_size;
        std::uint32_t engram_pad = 0;
        std::vector<std::int32_t> token_map;
        /** Cache layer of kv-source layer l's compressed rows. */
        std::vector<std::int32_t> comp_slot;
    };
    Ds41 ds41;
};

/**
 * Output-head rows a forward computes: logits [begin, end) only, the
 * rest -inf. The default (end 0) is every row. A caller that can only
 * sample a known token range (speech: the audio band) skips the rest of
 * the head, which for a large vocabulary is a big share of the weights
 * read per token.
 */
struct LogitRows {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;  ///< one past the last row; 0 = all rows
};

/**
 * One sequence's position for TransformerModel::forward_embeddings: the
 * same inputs and outputs as forward_embedding, per sequence.
 */
struct EmbedStep {
    tok::TokenId token = 0;          ///< ignored when embd_in is set
    std::span<const float> embd_in;  ///< empty, or n_embd floats
    kv::PagedKvCache::Seq* seq = nullptr;
    std::span<float> logits;      ///< n_vocab floats
    std::span<float> normed_out;  ///< n_embd floats
};

/** One token's M-RoPE position: (t, h, w). */
using MropePos = std::array<std::uint32_t, 3>;

/** Which rows a forward_batch chunk's tokens attend to (base: the
 *  first position of the chunk, n: its tokens). */
enum class ChunkAttend {
    /** Token t sees rows 0..base + t: a prompt. */
    kCausal,
    /** Every token sees rows 0..base + n - 1, the whole chunk too:
     *  HiDream-O1's image tokens (i#1484). */
    kBidirectional,
    /** Every token sees rows 0..base - 1 only, not the chunk's (its own
     *  either): right-padding a masked prompt, FLUX.2's pad tokens
     *  (i#1503). Needs base >= 2. */
    kPrefix,
};

/**
 * Qwen2-VL's rope positions for a prompt with one image (transformers'
 * get_rope_index): n_before text tokens at t = h = w = 0 .. n_before -
 * 1, then the image's grid_h x grid_w merged tokens (row-major) at (s,
 * s + row, s + col) with s = n_before, then n_after text tokens from
 * the image's largest position + 1.
 *
 * @param grid_h Merged-token rows (patch rows / 2).
 * @param grid_w Merged-token columns.
 */
std::vector<MropePos> mrope_positions(std::uint32_t n_before,
                                      std::uint32_t grid_h,
                                      std::uint32_t grid_w,
                                      std::uint32_t n_after);

/**
 * MoE experts that other hosts compute (expert parallelism, #781).
 * For each token, moe_ffn starts every remote pick before it computes
 * the local ones, then takes the replies in start order and adds all
 * picks in pick order, so the output is one host's bits when the
 * remote d equals TransformerModel::expert_out's.
 */
class RemoteExperts {
  public:
    virtual ~RemoteExperts() = default;
    /** @returns Whether expert `e` of `layer` runs on another host. */
    virtual bool remote(std::uint32_t layer, std::uint32_t e) const = 0;
    /** Starts expert `e` of `layer` on `xb` (n_embd floats). */
    virtual void start(std::uint32_t layer, std::uint32_t e,
                       std::span<const float> xb) = 0;
    /**
     * Waits for the oldest started call and writes its d (n_embd
     * floats).
     *
     * @throws std::runtime_error when the reply cannot be had.
     */
    virtual void finish(std::span<float> d) = 0;

    /**
     * Starts n calls of `layer` at once (a batched forward, i#1186):
     * expert `experts[i]` on hidden state i of `xs` (n x n_embd). Every
     * single call must be finished first, and `xs` must stay valid
     * until finish_batch returns. The default starts each one; an
     * implementation may group them.
     */
    virtual void start_batch(std::uint32_t layer,
                             std::span<const std::uint32_t> experts,
                             std::span<const float> xs) {
        const std::size_t E = experts.empty() ? 0 : xs.size() / experts.size();
        for (std::size_t i = 0; i < experts.size(); ++i) {
            start(layer, experts[i], xs.subspan(i * E, E));
        }
    }
    /**
     * Waits for the batch start_batch began and writes output i into row
     * i of `ds` (n x n_embd), in call order.
     *
     * @throws std::runtime_error when a reply cannot be had.
     */
    virtual void finish_batch(std::span<float> ds, std::uint32_t n) {
        const std::size_t E = n == 0 ? 0 : ds.size() / n;
        for (std::size_t i = 0; i < n; ++i) {
            finish(ds.subspan(i * E, E));
        }
    }
};

/**
 * Llama-family runtime over the scalar CPU backend, reading and
 * writing KV state through the paged cache so any number of
 * sequences can interleave (DESIGN.md M2/M3). Weights stay in the
 * GGUF mapping; the GgufFile must outlive the model.
 */
class TransformerModel {
  public:
    /**
     * Wires up weights and validates shapes against hyperparams.
     *
     * For slice-only loading (multi-server, DESIGN.md R15+) a pipeline
     * stage loads only the layers it owns: pass [layer_begin, layer_end)
     * and only those transformer blocks are wired up (their pages are
     * the only per-layer weights that ever fault in). layer_end == 0
     * (the default) means the whole model, so the single-process path is
     * unchanged. Layers stay indexed by absolute number; a skipped
     * layer's slot is a default-constructed (empty) Layer, so reading
     * one is silent rather than loud -- forward_layers' range check is
     * what turns an out-of-range run into a clear error. make_cache
     * sizes the KV cache to the loaded range.
     *
     * @param g A parsed model with general.architecture "llama".
     * @param layer_begin First layer to load (inclusive; default 0).
     * @param layer_end One past the last layer to load; 0 (default) or
     *     past the end means all layers.
     * @throws gguf::Error on missing tensors or shape mismatches; Error
     *     on an empty/inverted layer range.
     */
    static TransformerModel load(const gguf::GgufFile& g,
                           std::uint32_t layer_begin = 0,
                           std::uint32_t layer_end = 0);

    const Hparams& hparams() const { return hp_; }

    /**
     * Routes heavy ops through the given backend (default: the
     * best available at load time; see backend::backends()).
     * @throws std::invalid_argument when `b` is not available on this
     *     machine (a SIMD variant the CPU lacks: built in, listed by
     *     backend::backends(), but its kernels would fault), as
     *     backend::resolve_backend() refuses it.
     */
    void use_backend(const backend::Backend& b);

    /** @returns Bytes of the load-time block-32 copies (i#1243), 0 if
     *  none. */
    std::uint64_t packed_bytes() const;

    /** @returns Whether metal_forward takes this model on its backend
     *  (any cache conditions aside): the batched paths then run it a
     *  token at a time, so they match the per-token forward. */
    bool metal_forward_supported() const;

    /** @returns Whether the CUDA whole-model forward takes this model
     *  (cuda_forward_supported). Asking settles the weight pool's
     *  budget and the prefill GEMM's switch from the free VRAM
     *  (Ops::pool_expect), as the first forward would; the disk prefix
     *  key asks at startup (i#1410). */
    bool cuda_forward_on() const { return cuda_forward_supported(); }

    /** @returns Why metal_forward does not take this model on its
     *  backend ("" when it does): the gate's first failing condition,
     *  e.g. "qwen2vl's M-RoPE" (the boot line names it, i#867). */
    std::string metal_forward_why_not() const;

    /**
     * Picks this model's backend and uses it (i#867). An explicit
     * choice (--backend, else LOCUS_BACKEND) is resolve_backend's. The
     * default: on a host with Metal, Metal when its whole-token forward
     * takes this model with a cache of kv_type (metal_forward takes
     * f32 and f16), else Vulkan where it is usable (not Metal's
     * per-op path), else best_backend(); on a host with a usable CUDA
     * device, CUDA when cuda_forward takes this model with a cache of
     * kv_type (f32 only, its weights within the pool's budget: i#1253),
     * else best_backend(); elsewhere best_backend().
     *
     * @param choice The --backend value, empty for none.
     * @param kv_type The KV cache type the model will run with.
     * @param why Set, when not null, to why this backend: "--backend",
     *     "LOCUS_BACKEND", or for the default what decided it, e.g.
     *     "default; metal_forward takes this model", or "default;
     *     metal_forward does not take this model: <reason>; metal would
     *     be used if it did" (the boot line prints it).
     * @returns The backend picked.
     * @throws std::invalid_argument for an unknown or unusable choice.
     */
    const backend::Backend& use_backend_for(
        std::string_view choice, kv::KvType kv_type = kv::KvType::kF32,
        std::string* why = nullptr);

    /** @returns The backend currently doing the math. */
    const backend::Backend& active_backend() const {
        return *backend_;
    }

    /**
     * @returns The wall time per (layer, stage) of this model's CPU-side
     *     forward steps (i#285), shared by copies of the model; null for
     *     a model not built by load().
     */
    metrics::StageMetrics* stage_metrics() const {
        return stage_metrics_.get();
    }

    /**
     * The ggml-parity mode (DESIGN.md R16): QK_K weight matmuls
     * integer-dot a Q8_K-quantized activation, and block-32 weights
     * (Q8_0 / Q4_0 / IQ4_NL) a Q8_0-quantized one (llama.cpp's
     * algorithm), via Ops::matvec_q8k. Unless set here, it is on when
     * the arch requires it (Hparams::q8k_default) or the backend's Q8
     * dot is its fast path (Ops::prefers_q8k: neon, sse4, scalar),
     * and off with LOCUS_F32_ACTIVATIONS set to anything but "0" or
     * empty -- the f32-activation dot, the reference for exactness
     * checks. Calling this overrides all of that.
     */
    void use_q8k_activations(bool on) { q8k_override_ = on ? 1 : 0; }

    /** @returns Whether the Q8-activation mode is in effect. */
    bool q8k_activations() const;

    /** @returns How many tokens the Metal forward (i#866) has run in
     *  this process (tests: whether the GPU path was taken). */
    static std::uint64_t metal_forward_tokens();
    /** @returns How many of those tokens ran several sequences at once
     *  (i#1184; tests). */
    static std::uint64_t metal_multi_tokens();
    /**
     * @returns Whether Metal decode is batch-invariant for this model
     *     (i#1184, as Vulkan's #432): a lone sequence takes the batched
     *     forward too, and every matrix one kernel at any sequence
     *     count, so a request's logits are bit-identical alone and
     *     batched. backend::metal::set_batch_invariant or
     *     LOCUS_METAL_BATCH_INVARIANT sets it; else it is on unless the
     *     model has Q4_K or Q6_K weights. For those the fastest kernels
     *     differ with the count (metal_forward alone, Q6_K's columns
     *     kernel from 4 sequences), as on Vulkan.
     */
    bool metal_batch_invariant() const;

    /**
     * Settles where the routed experts run (i#654) and returns it. On
     * Vulkan that depends on the free device memory when first asked,
     * and the backend keeps the answer for this model, so the disk
     * prefix cache can key on it. Call it after the KV cache exists,
     * on a thread bound to the device the forwards will run on (the
     * decision is per device).
     * @returns true when some MoE layer would route its experts on the
     *     GPU (they fit; a model on the per-op path still says true);
     *     false for a dense model or another backend.
     */
    bool experts_on_gpu() const;

    /**
     * Settles, like experts_on_gpu, whether some MoE layer routes on
     * the host with its picks on the CPU (Vulkan, experts that do not
     * fit the device, i#1174); the disk prefix key holds it (i#1179).
     * @returns false for a dense model or another backend.
     */
    bool experts_on_host_cpu() const;

    /**
     * @returns Whether the MoE hybrid (hot experts on the GPU, the rest
     *     on the CPU) runs for this model: moe_hybrid() is set up
     *     (moe_hybrid_wanted() on the first call's backend, i#652). The
     *     disk prefix key hashes it, since it changes the K/V bits; a
     *     first call from there sizes the hot zone as a forward would.
     */
    bool moe_hybrid_on() const;

    /**
     * @returns The active backend's ops as the forward uses them:
     *     Ops::matvec_q8k cleared unless Q8_K-activation mode is on.
     *     Arch hooks take these, never the backend's raw ops, so
     *     use_q8k_activations holds for every arch (a test greps
     *     src/locus/model for the raw accessor).
     */
    backend::Ops ops() const;

    /** Reusable per-thread scratch buffers (no sequence state). */
    struct Workspace {
        std::vector<float> x, xb, xb2, q, att, gate, up, out;
        /** MoE: router probabilities and expert accumulator. */
        std::vector<float> router, moe_acc;
        /** MLA: kv_a projection, absorbed q, weighted latent,
         * compressed query. */
        std::vector<float> kv_a, q_abs, latent, q_a;
        /** MLA's cache rows as its attention reads them (i#63): row t
         *  of the layer for t in [0, pos]; on a quantized cache, the
         *  current row built before its store, and the decoded rows. */
        std::vector<const float*> mla_ptr;
        std::vector<float> mla_cur, mla_mat;
        /** DSA indexer: per-head queries, head weights, scores
         * over cached positions, selected positions. */
        std::vector<float> idx_q, idx_w, idx_scores;
        std::vector<std::uint32_t> idx_sel;
        /** M-RoPE: the current token's (t, h, w) position, or nullptr
         * to rope with its cache slot (Hparams::rope_sections). */
        const std::uint32_t* mrope_pos = nullptr;
        /** forward_batch's layer taps (i#1503): empty, or layer counts
         * in increasing order whose residual stream goes to tap_out. */
        std::span<const std::uint32_t> taps;
        std::span<float> tap_out;
        /** forward_batch's deepstack (i#1512): empty, or the chunk rows
         *  (increasing) that get deepstack_add's rows added to their
         *  residual after the first layers. */
        std::span<const std::uint32_t> deepstack_rows;
        /** k blocks of deepstack_rows.size() * n_embd floats: block l is
         *  added after layer l, for l < k. */
        std::span<const float> deepstack_add;
    };

    /** @returns A workspace sized for this model. */
    Workspace make_workspace() const;

    /**
     * One routed MoE expert on xb: gate and up, silu, then down into d,
     * the steps moe_ffn takes for each pick before weighting it, so d
     * has the bits moe_ffn adds. An expert host serves this for a
     * remote token (expert parallelism, #781).
     *
     * @param layer An MoE layer of the loaded range.
     * @param expert Its routed expert, below n_expert.
     * @param xb The normed hidden state, n_embd floats.
     * @param d Output, n_embd floats.
     * @throws std::out_of_range for a layer or expert the model lacks.
     */
    void expert_out(std::uint32_t layer, std::uint32_t expert,
                    std::span<const float> xb, std::span<float> d,
                    Workspace& ws) const;

    /**
     * expert_out on backend `b`'s ops instead of the model's, with the
     * caller's scratch: a GPU forward that routes on the host computes
     * the picks on the CPU this way (i#1174).
     *
     * @param b The backend whose matvecs run (a CPU one).
     * @param gate Scratch, at least n_ff_exp floats.
     * @param up Scratch, at least n_ff_exp floats.
     * @param d Output, n_embd floats.
     * @throws std::out_of_range for a layer or expert the model lacks.
     */
    void expert_out_on(const backend::Backend& b, std::uint32_t layer,
                       std::uint32_t expert, std::span<const float> xb,
                       std::span<float> gate, std::span<float> up,
                       std::span<float> d) const;

    /**
     * Adds a picked expert's bytes not in RAM to
     * locus_moe_expert_disk_bytes_total (i#1219), as moe_ffn does: on
     * a file-backed model with LOCUS_MOE_DISK_BYTES=1, else nothing.
     * Called before the pick runs, by a forward that routes on the
     * host (Vulkan's host-routed layer).
     * @param gpu Whether the pick runs on the GPU.
     * @param api The interface that runs it (outlives the process).
     */
    void record_expert_disk(std::uint32_t layer, std::uint32_t expert,
                            bool gpu, std::string_view api) const;

    /**
     * expert_out over m hidden states at once (an expert host's batched
     * call, i#1186): the expert's weights are read once for all of them
     * (matvec_batch for gate and up, silu, down), so on a CPU backend
     * row i of ds has the bits expert_out gives row i of xs.
     *
     * @param xs m hidden states, m x n_embd floats.
     * @param ds Output, m x n_embd floats.
     * @throws std::out_of_range for a layer or expert the model lacks.
     */
    void expert_out_batch(std::uint32_t layer, std::uint32_t expert,
                          std::span<const float> xs, std::uint32_t m,
                          std::span<float> ds) const;

    /**
     * Sends the experts `r` names to other hosts from moe_ffn (single
     * calls) and moe_ffn_batch (one batched call per host, i#1186),
     * whatever their backend's ops; null computes them all here. Not
     * owned; it must outlive the forwards that use it. The whole-layer
     * GPU forwards decline a model with remote experts, and under the
     * MoE hybrid a cold pick runs on its CPU here even if `r` names it
     * (each host maps the whole file, so the result is the same).
     */
    void set_remote_experts(RemoteExperts* r) { remote_experts_ = r; }

    /** @returns Whether an MoE model has experts on other hosts
     *  (set_remote_experts): a GPU whole-token forward, which never
     *  calls moe_ffn, must decline it then (i#1185). */
    bool has_remote_experts() const {
        return remote_experts_ != nullptr && hp_.n_expert > 0;
    }

    /** @returns Paged-cache layers: the loaded slice, or the arch's
     * own count (ArchSpec::cache_layers). */
    std::uint32_t cache_layer_count() const;

    /**
     * @param n_blocks Pool size in blocks; 0 sizes the pool for
     *     one full context window.
     * @param kv_type KV storage precision (DESIGN.md R14). kF32 is
     *     the default; kQ8/kQ4 shrink the resident cache and require
     *     a CPU backend (GPU external KV storage is F32-only).
     * @returns A paged cache with this model's geometry.
     */
    kv::PagedKvCache make_cache(
        std::uint32_t n_blocks = 0,
        kv::KvType kv_type = kv::KvType::kF32) const;

    /**
     * Bytes the paged KV pool for this model would occupy at `n_blocks`
     * (0 = the make_cache default), WITHOUT allocating it. Lets a caller
     * budget memory before constructing caches -- e.g. the stage server
     * refusing a --workers x --kv-blocks request that would exceed
     * available RAM. Mirrors make_cache's geometry exactly, so the number
     * matches what make_cache(n_blocks, kv_type) then allocates.
     *
     * Measures the HOST pool. When a backend provides its own KV
     * allocator (Vulkan's alloc_kv), make_cache takes the pool from the
     * device instead, and this host figure would not reflect it -- moot
     * today, since pipeline stages run CPU/CUDA and never take that path.
     * @returns the pool size in bytes.
     */
    /**
     * @returns the positions make_cache(n_blocks) would hold (0 = its
     *     default), without allocating: its geometry's blocks x block
     *     tokens (i#1754: the speech route checks a prompt fits first).
     */
    std::uint32_t cache_tokens(std::uint32_t n_blocks = 0) const;

    std::size_t kv_pool_bytes(
        std::uint32_t n_blocks = 0,
        kv::KvType kv_type = kv::KvType::kF32) const;

    /**
     * Runs one token at position seq.n_tokens, appending K/V to
     * seq and advancing it. Routed to the GPU when the active
     * backend provides a full forward (vulkan); CPU ops
     * otherwise.
     *
     * @param token In-vocab token id.
     * @param cache Cache the sequence lives in; capacity for one
     *     more position must already be ensured.
     * @param logits Out; n_vocab floats.
     * @param rows Head rows to compute; logits outside them are -inf
     *     on every backend (default: all rows).
     * @throws std::invalid_argument on vocab/context misuse or a bad
     *     row range.
     */
    void forward(tok::TokenId token, kv::PagedKvCache& cache,
                 kv::PagedKvCache::Seq& seq, Workspace& ws,
                 std::span<float> logits, LogitRows rows = {}) const;

    /**
     * Runs the transformer layers [layer_begin, layer_end) for one
     * token at position seq.n_tokens. This is the building block for
     * pipeline-parallel execution: each pipeline stage owns a
     * contiguous layer range and calls this for its slice.
     *
     * Input: when layer_begin == 0 the first stage embeds `token`;
     * otherwise `hidden_in` (n_embd floats) is the residual stream
     * handed over from the previous stage and `token` is ignored.
     *
     * Output: when layer_end == n_layers the last stage applies the
     * final norm + output projection and `out` receives the logits
     * (n_vocab floats); otherwise `out` receives the residual stream
     * (n_embd floats) to hand to the next stage.
     *
     * seq.n_tokens advances only when layer_end == n_layers (the
     * token is not fully consumed until the last layer runs), so the
     * whole stack run as [0,k) then [k,n_layers) against one shared
     * cache/seq is byte-identical to a single forward(). The KV cache
     * is indexed by absolute layer number, so `cache` must cover the
     * layers this call runs. CPU/CUDA backends only (the Vulkan
     * full-forward does not surface the hidden state); forward()
     * keeps the Vulkan path.
     *
     * @param token In-vocab token id (used only when layer_begin==0).
     * @param hidden_in Residual stream from the previous stage, n_embd
     *     floats, when layer_begin > 0. At layer_begin == 0 it is empty
     *     (embed `token`) or an n_embd input embedding used instead of
     *     the token's row (Janus image tokens; not for arches with their
     *     own forward).
     * @param layer_begin First layer to run (inclusive).
     * @param layer_end One past the last layer to run.
     * @param out n_vocab floats when layer_end==n_layers, else n_embd.
     * @param rows Head rows the last stage computes (see forward());
     *     here only a hint: rows outside it are left unspecified.
     * @throws std::invalid_argument on a bad range, vocab/context
     *     misuse, or wrong hidden_in / out size.
     */
    void forward_layers(tok::TokenId token,
                        std::span<const float> hidden_in,
                        std::uint32_t layer_begin,
                        std::uint32_t layer_end, kv::PagedKvCache& cache,
                        kv::PagedKvCache::Seq& seq, Workspace& ws,
                        std::span<float> out, LogitRows rows = {}) const;

    /**
     * One position through the whole model, like forward(), with two
     * additions for models that feed embeddings and read the hidden
     * state (Janus image codes, i#247): an optional input embedding in
     * place of `token`'s row, and the final normed hidden state (what
     * the head reads) copied out. Runs the fused Vulkan forward when
     * the backend is Vulkan and supports the model, else
     * forward_layers, so the CPU result is unchanged.
     *
     * @param token The token (ignored when embd_in is set).
     * @param embd_in Empty, or n_embd floats used instead of the
     *     token's embedding row.
     * @param logits n_vocab floats; rows outside `rows` are
     *     unspecified.
     * @param rows Head rows to compute (see forward()).
     * @param normed_out n_embd floats that receive the normed hidden
     *     state.
     * @throws std::invalid_argument on a wrong embd_in / normed_out
     *     size, a token out of vocab (when embd_in is empty), a bad
     *     row range, or an input embedding for an arch with its own
     *     forward.
     */
    void forward_embedding(tok::TokenId token,
                           std::span<const float> embd_in,
                           kv::PagedKvCache& cache,
                           kv::PagedKvCache::Seq& seq, Workspace& ws,
                           std::span<float> logits, LogitRows rows,
                           std::span<float> normed_out) const;

    /**
     * forward_embedding for several sequences of one cache, one
     * position each (Janus's two CFG sequences, i#267). On the vulkan
     * backend a dense model takes vulkan_forward_multi: one command
     * batch, each weight read once for all the sequences. Otherwise,
     * or when that path declines, each step runs forward_embedding in
     * turn.
     *
     * @param steps Distinct sequences, each with capacity ensured.
     * @param rows Head rows to compute, for every step.
     * @throws std::invalid_argument as forward_embedding, per step.
     */
    void forward_embeddings(std::span<const EmbedStep> steps,
                            kv::PagedKvCache& cache, Workspace& ws,
                            LogitRows rows) const;

    /**
     * Computes a sentence embedding for `tokens`: runs them through
     * the layer stack (updating seq's KV) and returns the final
     * normed hidden state of the LAST token (last-token pooling),
     * n_embd floats, unnormalized. The caller L2-normalizes if it
     * wants unit vectors.
     *
     * CPU/CUDA backends only -- the Vulkan full-forward does not
     * surface the hidden state.
     *
     * With supports_batch_prefill(), all tokens but the last run
     * through forward_batch in prefill_chunk() chunks with no head,
     * and the last through forward() (which leaves the hidden state);
     * else one forward() a token (i#1746). The batched result is not
     * bit-equal to the per-token one (DESIGN.md 16).
     *
     * @param out n_embd floats.
     * @param alive Empty, or polled before each chunk: false stops
     *     the run (the seq keeps what ran; the caller releases it).
     * @param hidden_only true: the last token's head computes one row,
     *     not n_vocab (a caller that reads only the hidden state, such
     *     as the stream guard's heads); out is the same either way.
     * @returns false when alive stopped the run (out unset).
     * @throws std::invalid_argument on an empty batch, wrong `out`
     *     size, or a backend without a CPU-driver forward.
     * @throws std::runtime_error when the cache has no room
     *     ("embed: cache exhausted").
     */
    bool embed(std::span<const tok::TokenId> tokens,
               kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
               Workspace& ws, std::span<float> out,
               const std::function<bool()>& alive = {},
               bool hidden_only = false) const;

    /**
     * Runs N tokens of one sequence in a single pass (R10 batched
     * forward): each weight is applied to all N tokens before the
     * next weight, so a streamed weight is read once per layer,
     * not once per token. Byte-identical to N sequential forward()
     * calls (weight-stationary, not a GEMM). Only the last token's
     * logits are produced (prefill semantics). Currently the dense
     * llama path only; MLA/MoE archs fall back is the caller's job.
     * On the Vulkan backend the chunk runs as GPU matmuls
     * (vulkan_forward_batch): token-exact, not byte-identical.
     *
     * @param tokens In-vocab token ids; capacity for tokens.size()
     *     more positions must already be ensured on seq.
     * @param logits Out; n_vocab floats for the LAST token, or
     *     n * n_vocab (one per position, in order) when all_logits.
     *     Empty (all_logits and hidden_only false): no head, for a
     *     prompt chunk before its last, whose logits nobody reads.
     * @param all_logits Emit every position's logits (speculative
     *     verify) instead of only the last (prefill).
     * @param embd Empty, or one entry per token: nullptr to embed the
     *     token, or n_embd floats used instead of its row (Janus image
     *     slots, as forward_layers' input embedding; that token is
     *     ignored). With any embedding on the Vulkan backend the chunk
     *     runs one forward_embedding per position (on the GPU).
     * @param mrope Empty, or one (t, h, w) rope position per token
     *     (mrope_positions()) for an arch with M-RoPE sections
     *     (qwen2vl); the cache slots stay seq's next n. CPU backends
     *     only.
     * @param hidden_only Write every position's hidden state after the
     *     final norm into logits (n * n_embd floats) and skip the head:
     *     a text encoder's last hidden states (i#574). CPU backends
     *     only; all_logits must be false.
     * @param attend Which rows the chunk's tokens see (ChunkAttend).
     *     Anything but kCausal: CPU backends, dense GQA archs (plain,
     *     qwen2, qwen3) only.
     * @throws std::invalid_argument on misuse or unsupported arch.
     *
     * With ws.taps set (i#1503), the residual stream after each listed
     * layer count (k: after layers 0..k - 1, transformers'
     * hidden_states[k]) is copied for every token of the chunk into
     * ws.tap_out: taps.size() blocks of n * n_embd floats, in taps'
     * order. hidden_only must be true then. The layers after the last
     * tap are skipped: logits gets the normed residual at the last tap,
     * and the seq's cache rows of the skipped layers stay unwritten (an
     * encoder's use: do not decode on that seq after).
     *
     * With ws.deepstack_rows set (i#1512), after layer l (l < k, k
     * blocks in ws.deepstack_add) each listed row's residual gets block
     * l's matching row added: Qwen3-VL's deepstack, which feeds the
     * vision tower's features into the first layers at the image
     * tokens. The taps then see the sum. supports_bidirectional() must
     * hold (the CPU layer loop).
     */
    void forward_batch(std::span<const tok::TokenId> tokens,
                       kv::PagedKvCache& cache,
                       kv::PagedKvCache::Seq& seq, Workspace& ws,
                       std::span<float> logits,
                       bool all_logits = false,
                       std::span<const float* const> embd = {},
                       std::span<const MropePos> mrope = {},
                       bool hidden_only = false,
                       ChunkAttend attend = ChunkAttend::kCausal) const;

    /** @returns true when the batched forwards support this model
     * (every CPU/CUDA backend + arch; Vulkan opts out). */
    bool supports_batch() const;

    /** @returns true when forward_batch runs chunks that are not causal
     * (ChunkAttend kBidirectional or kPrefix):
     * a CPU backend (not Vulkan, CUDA or a self-parallel one) and a
     * dense GQA arch (plain, qwen2, qwen3) without its own forward or
     * layer body (i#1492). */
    bool supports_bidirectional() const;

    /** @returns Whether the CPU attention can read an f16 KV cache's
     * rows as stored for this model (i#1365): GQA attention (plain,
     * qwen2 or qwen3), head size a multiple of 8, K / V rows of
     * n_kv_heads * head_dim floats, a multiple of kv::kKvBlock. The
     * backend decides the rest (attend_f16_rows). */
    bool f16_kv_rows() const;

    /** @returns true when forward_batch_decode runs: every
     * supports_batch() backend, plus Vulkan, which runs the step
     * through its multi-sequence forward (forward_embeddings). */
    bool supports_batch_decode() const;

    /** @returns true when forward_batch_layers runs: every
     * supports_batch() backend, plus Vulkan, which runs a stage's
     * sequences through its multi-sequence forward (i#566). */
    bool supports_batch_layers() const;

    /** @returns true when forward_batch can ingest a prompt chunk:
     * every supports_batch() backend, plus Vulkan, which runs the
     * chunk through its GPU batched forward (one token at a time
     * when that path does not support the model). */
    bool supports_batch_prefill() const;

    /** @returns The prompt tokens per batched forward this backend
     * prefers: 512 on Vulkan (a GPU matmul needs many token rows to
     * fill the device; 2048 for MoE), 2048 on Metal's GPU forward, 64
     * elsewhere. */
    std::uint32_t prefill_chunk() const;

    /**
     * Decodes one token from each of N DIFFERENT sequences in a
     * single pass (R10 step 4b, continuous-batch decode): token i
     * belongs to seqs[i] and attends to its own KV cache, while
     * the weight-bearing ops are batched across all N so each
     * weight is read once per layer instead of once per sequence.
     * Byte-identical to N separate forward() calls (the sequences
     * are independent). Produces logits for every token
     * (n * n_vocab, token-major) and advances each seq by one.
     *
     * @param tokens One in-vocab token id per sequence.
     * @param seqs   Sequence per token; each must have capacity
     *     for one more position ensured.
     * @param logits Out; n * n_vocab floats, token i at [i*n_vocab].
     */
    void forward_batch_decode(
        std::span<const tok::TokenId> tokens,
        kv::PagedKvCache& cache,
        std::span<kv::PagedKvCache::Seq* const> seqs,
        Workspace& ws, std::span<float> logits) const;

    /**
     * Batched, layer-range counterpart of forward_layers (event-loop
     * executor, DESIGN.md i#24): runs N DIFFERENT sequences through
     * layers [layer_begin, layer_end) in one pass -- each token or
     * activation attends to its own seq, while the weight-bearing ops are
     * batched across all N so each weight is read once per layer. The
     * batched analog of a pipeline stage's step, byte-identical to N
     * separate forward_layers calls.
     *
     * Role mirrors forward_layers. First stage (layer_begin == 0) embeds
     * tokens[i]; a later stage loads hidden_in[i*n_embd ...]. Last stage
     * (layer_end == n_layers) emits logits[i*n_vocab ...] and advances
     * each seq by one; a non-final stage emits the residual stream into
     * out[i*n_embd ...] and leaves the seqs (the final stage consumes the
     * token). Advancing matches forward_layers, so the caller for a
     * non-final stage bumps its seqs itself, exactly as PipelineStage
     * does for the single path.
     *
     * @param tokens One in-vocab id per sequence (first stage); empty
     *     when !first.
     * @param hidden_in n*n_embd residual-stream floats (later stage);
     *     empty when first.
     * @param seqs One sequence per batch slot; each needs capacity for
     *     one more position ensured.
     * @param out n*n_vocab (last) or n*n_embd (otherwise), token-major.
     * @throws std::invalid_argument on misuse, a bad or outside-slice
     *     layer range, or an unsupported backend.
     */
    void forward_batch_layers(
        std::span<const tok::TokenId> tokens,
        std::span<const float> hidden_in, std::uint32_t layer_begin,
        std::uint32_t layer_end, kv::PagedKvCache& cache,
        std::span<kv::PagedKvCache::Seq* const> seqs, Workspace& ws,
        std::span<float> out) const;

    /**
     * A 3-D expert tensor: n_expert equally-sized matrices,
     * contiguous in the mapped file.
     */
    struct ExpertMat {
        backend::Mat base;
        std::uint64_t expert_bytes = 0;

        /** @returns Expert e's matrix view. */
        backend::Mat expert(std::uint32_t e) const {
            backend::Mat m = base;
            m.data = base.data + e * expert_bytes;
            return m;
        }
    };

    /** Per-layer weights (read by GPU backends; else internal). */
    struct Layer {
        std::span<const float> attn_norm, ffn_norm;
        backend::Mat wq, wk, wv, wo;
        /** Optional attention q/k/v biases (qwen2moe); empty spans
         * on arches without them (llama/deepseek2/glm) -> no-op. */
        std::span<const float> wq_bias, wk_bias, wv_bias;
        /** Optional per-head q/k RMS norm weights, head_dim wide
         * (qwen3moe); empty on arches without them. */
        std::span<const float> attn_q_norm, attn_k_norm;

        /** @returns Whether any q/k/v projection bias is present. */
        bool has_qkv_bias() const {
            return !wq_bias.empty() || !wk_bias.empty() ||
                   !wv_bias.empty();
        }

        /** @returns Whether both per-head q and k norms are present
         * (qwen3moe); one without the other is not a known arch. */
        bool has_qk_norm() const {
            return !attn_q_norm.empty() && !attn_k_norm.empty();
        }

        /**
         * @returns Whether q, k and v are separate projections of the
         *     GQA shapes (n_heads * head_dim and n_kv_heads * head_dim
         *     rows). False for dbrx's fused qkv (held in wq, wk and wv
         *     empty) and for MLA layers (no wk / wv).
         */
        bool has_separate_qkv(const Hparams& hp) const {
            const std::uint64_t kv =
                std::uint64_t{hp.n_kv_heads} * hp.head_dim;
            return wq.rows == std::uint64_t{hp.n_heads} * hp.head_dim &&
                   wk.rows == kv && wv.rows == kv;
        }

        /** Dense FFN (unused when the layer is MoE). */
        backend::Mat w_gate, w_up, w_down;
        /** MoE router and expert tensors. */
        backend::Mat gate_inp;
        ExpertMat gate_exps, up_exps, down_exps;
        /** MoE shared experts (deepseek2; fused matrices). */
        backend::Mat gate_shexp, up_shexp, down_shexp;
        /** MoE gated shared expert (qwen2moe): [n_embd->1] logit;
         * empty when the shared expert is ungated (deepseek2). */
        backend::Mat gate_inp_shexp;
        /** MLA (deepseek2): latent projections and norms. The
         * decompression weights come fused (wkv_b) in older
         * conversions or split (wk_b/wv_b, k_b pre-transposed)
         * in MLA-cache-era GGUFs. */
        backend::Mat wkv_a, wkv_b, wk_b, wv_b;
        std::span<const float> kv_a_norm;
        /** MLA: compressed-query path (q_lora_rank > 0). */
        backend::Mat wq_a, wq_b;
        std::span<const float> q_a_norm;
        /** MoE: selection bias (V3/K2 e_score_correction). */
        std::span<const float> exp_probs_b;
        /** DSA indexer (glm-dsa): head weights, shared key,
         * per-head queries from the q latent, key layernorm. */
        backend::Mat idx_proj, idx_k, idx_q_b;
        std::span<const float> idx_k_norm, idx_k_norm_b;

        /** muse-spark: attention output gate [n_embd -> q_dim]
         * (sigmoid), norm-preserving residual scales (stream alpha,
         * branch beta), latent-MoE projections and norms, and the
         * post-FFN norm weight. Empty on other arches. */
        backend::Mat attn_gate;
        std::span<const float> attn_resid_alpha, attn_resid_beta;
        std::span<const float> ffn_resid_alpha, ffn_resid_beta;
        backend::Mat ffn_latent_down, ffn_latent_up;
        std::span<const float> ffn_pre_exp_norm, ffn_post_exp_norm;
        std::span<const float> post_ffw_norm;
        /** kolibri1: RMS norm weight on the attention output, before
         *  the residual (its FFN one is post_ffw_norm). */
        std::span<const float> post_attn_norm;
        /** gpt-oss: the attention output bias, the router bias and
         *  the expert biases (one row per expert: n_ff_exp wide for
         *  gate and up, n_embd for down; any float type). The sinks
         *  are attn_sinks; the pre-FFN norm (post_attention_norm in
         *  the GGUF) is ffn_norm. */
        std::span<const float> wo_bias, gate_inp_bias;
        backend::Mat gate_exps_bias, up_exps_bias, down_exps_bias;

        /** deepseek41: attention sinks, grouped output LoRA, mHC
         * mixes (fn / base / scale per sublayer), the KV compressor
         * (kv-source layers) and the Engram embedding (its layers;
         * engram_table is the shared per_layer_token_embd). The q
         * LoRA, kv projection and indexer reuse wq_a / q_a_norm /
         * wq_b, wkv_a / kv_a_norm and idx_*. */
        std::span<const float> attn_sinks;
        backend::Mat attn_out_a, attn_out_b;
        backend::Mat hc_attn_fn, hc_ffn_fn;
        std::span<const float> hc_attn_base, hc_attn_scale;
        std::span<const float> hc_ffn_base, hc_ffn_scale;
        backend::Mat comp_kv, comp_gate;
        std::span<const float> comp_norm;
        backend::Mat engram_kv, engram_gate, engram_table;

        /** @returns true when this layer routes experts. */
        bool is_moe() const { return gate_inp.rows > 0; }
    };

    const std::vector<Layer>& layers() const { return layers_; }
    /** First absolute layer index this model loaded (0 for a full
     * load; a stage's slice start under slice-only loading). */
    std::uint32_t layer_begin() const { return layer_begin_; }
    /** One past the last absolute layer index this model loaded
     * (n_layers for a full load). */
    std::uint32_t layer_end() const { return layer_end_; }
    /** Empty (no data, 0 rows) on a stage that is not first, unless
     * it is last and the head is tied to the embedding. The output
     * norm and weight are empty on a stage that is not last. */
    const backend::Mat& embedding() const { return embd_; }
    const backend::Mat& output_weight() const { return out_w_; }
    std::span<const float> output_norm() const {
        return out_norm_;
    }

    /**
     * @returns llama3 rope-scaling divisors (head_dim/2 floats,
     *     from rope_freqs.weight), or empty when unscaled.
     */
    std::span<const float> rope_factors() const {
        return rope_factors_;
    }

  private:
    /**
     * CUDA forward of a plain llama model (i#517): n tokens, token t at
     * position pos[t] of *seqs[t], with every layer's activations on the
     * GPU (rmsnorm, q / k / v, RoPE, the K/V rows into the device mirror,
     * the attention, wo, the FFN and the residual adds), one upload of
     * the embeddings and one download of the logits and of the new K/V
     * rows for the host pool. Each token gets the same bits however many
     * share the call, so decode, batched decode and prefill agree. Past
     * its K/V rows, the last layer (q, attention, wo, FFN) runs only for
     * the tokens with logits (i#1446, i#1448).
     *
     * @param logits n * n_vocab floats when all_logits, else n_vocab (the
     *     last token's), or empty for no head (a prompt chunk before its
     *     last; all_logits must then be false).
     * @param embd Empty, or one entry per token: nullptr to embed the
     *     token, or n_embd floats used instead of its row (Janus image
     *     slots, as forward_batch's embd); that token is then ignored.
     * @param rows_out The head rows to compute (default: all); each
     *     token's other logits are -inf (speech, i#689).
     * @returns false when it cannot run here (not CUDA, not plain llama,
     *     no mirror, a weight the device cannot hold, a CUDA error, or
     *     LOCUS_CUDA_FORWARD=0); the caller then takes the host path.
     *     The sequences are not advanced either way.
     */
    bool cuda_forward(std::span<const tok::TokenId> toks,
                      std::span<kv::PagedKvCache::Seq* const> seqs,
                      std::span<const std::uint32_t> pos,
                      kv::PagedKvCache& cache, Workspace& ws,
                      std::span<float> logits, bool all_logits,
                      std::span<const float* const> embd = {},
                      LogitRows rows_out = {}) const;

    /** @returns Whether cuda_forward takes this model on its backend
     *  (the cache, the tokens and the positions aside): CUDA ops with a
     *  KV attention, a plain llama with every layer here, no MoE layer,
     *  and LOCUS_CUDA_FORWARD not 0. */
    bool cuda_forward_supported() const;

    /**
     * Metal forward of a plain llama model (i#866): one token at
     * position pos of seq, every layer on the GPU in one command batch
     * (rmsnorm, q / k / v with k and v written straight into the KV
     * pool, RoPE, the attention over the pool, wo, the FFN and the
     * residual adds), then the head rows of rows_out. The KV pool must
     * be a Metal one (Ops.alloc_kv); the weights are uploaded once, on
     * the first call, into buffers the model owns.
     *
     * @param embd nullptr to embed the token, or n_embd floats used
     *     instead of its row.
     * @returns false when it cannot run here (not Metal, not plain
     *     llama, a weight type without a kernel, a pool that is not a
     *     Metal one, or LOCUS_METAL_FORWARD=0); the caller then takes
     *     the host path. seq is not advanced either way.
     */
    bool metal_forward(tok::TokenId token, const float* embd,
                       kv::PagedKvCache::Seq& seq, std::uint32_t pos,
                       kv::PagedKvCache& cache, Workspace& ws,
                       std::span<float> logits, LogitRows rows_out) const;

    /** @returns 1 when the Metal forwards pair RoPE NEOX-style (qwen2's
     *  and Qwen3's attention: qwen3moe and dense qwen3), else 0. */
    std::uint32_t metal_neox() const;

    /**
     * One decode token from each of up to kMultiMax sequences through
     * the Metal forward together (i#1184): every matrix read once for
     * all of them (a matvec over the rows' columns where its type has
     * one), each sequence's RoPE, KV write and attention its own.
     * Dense models only (a MoE row's picks differ per sequence).
     *
     * @param toks One token a sequence.
     * @param seqs The sequences, each with room for one more position;
     *     each advanced by one on success.
     * @param logits seqs.size() rows of n_vocab, scaled.
     * @param hidden Empty, or seqs.size() rows of n_embd: each
     *     sequence's hidden state after the final norm, as forward()
     *     leaves it in ws.xb (i#1821). Only forward()'s lone-token
     *     branch passes it; the batched decode does not, so it adds
     *     no copy per step.
     * @returns false, with nothing advanced, when it does not apply or
     *     the device fails: the caller runs a forward a sequence.
     */
    bool metal_forward_multi(std::span<const tok::TokenId> toks,
                             std::span<kv::PagedKvCache::Seq* const> seqs,
                             kv::PagedKvCache& cache,
                             std::span<float> logits,
                             std::span<float> hidden = {}) const;
    /** The most sequences metal_forward_multi takes at once. */
    static constexpr std::uint32_t kMultiMax = 8;

    /**
     * metal_forward over a prompt chunk (i#866): the tokens at
     * seq.n_tokens on, in sub-chunks of up to 256, each one command
     * batch with the projections as matmuls (Q4_K; per-token matvecs
     * for other types), causal attention over the pool and the head
     * for the last token (every token with all_logits). Token-exact,
     * not byte-identical, to the per-token forward (matmul and matvec
     * add in different orders). Advances seq on success.
     * @param embd Empty, or one entry per token: nullptr to embed the
     *     token, else n_embd floats used instead.
     * @returns false, before any state changes, when it cannot run
     *     (what metal_forward declines, a context past 4096 positions,
     *     a single token, or an all_logits chunk of fewer than 32
     *     tokens, which keeps the per-token bits: a speculative
     *     verify); the caller then runs the tokens one at a time.
     */
    bool metal_forward_batch(std::span<const tok::TokenId> toks,
                             std::span<const float* const> embd,
                             kv::PagedKvCache::Seq& seq,
                             kv::PagedKvCache& cache, Workspace& ws,
                             std::span<float> logits, bool all_logits) const;

    /** Applies the model's norm (RMS or LayerNorm per hp_.norm_type)
     * to x scaled by w, into out; uses hp_.rms_eps. */
    /** Applies hp_.logit_scale and the final logit softcap in place
     * (custom_layer arches and granite set them). */
    void scale_logits(std::span<float> logits) const;
    /** Multiplies a token's embedding row by hp_.embd_scale (granite). */
    void scale_embedding(std::span<float> x) const;
    /**
     * Adds a layer branch's output to the residual stream:
     * x[i] += hp_.residual_scale * d[i] (granite), else x[i] += d[i].
     * @param x The residual row(s), n floats.
     * @param d The attention or FFN output, n floats.
     * @param n Floats to add.
     */
    void add_residual(float* x, const float* d, std::size_t n) const;

    void apply_norm(std::span<const float> x,
                    std::span<const float> w, float eps,
                    std::span<float> out) const;

    /** Amortized LM-head projection shared by the batched-forward paths
     * (i#52): normalizes n token hidden states and projects them through
     * out_w_ with one matvec_batch instead of n per-token passes. See
     * the definition for the layout and byte-exactness contract. */
    void project_head_batch(const backend::Ops& op,
                            std::span<const float> x,
                            std::span<float> xbf,
                            std::span<float> logits,
                            std::uint32_t n) const;

    void moe_ffn(const Layer& lay, Workspace& ws,
                 std::uint32_t layer) const;

    /** @returns The MoE hybrid state, or nullptr when the mode is off
     *  (see MoeHybrid in transformer.cpp). The hot zone is sized once,
     *  for the backend of the first call; after use_backend() moves to
     *  another backend the mode stays off. */
    struct MoeHybrid* moe_hybrid() const;
    /**
     * Records one pick of expert `e` in the hybrid hot zone: frees the
     * expert it pushes out, starts the upload of a promoted one, and
     * counts the call.
     * @returns Whether `e` runs on the GPU (it was hot before the pick).
     */
    bool moe_hybrid_touch(MoeHybrid& hy, const backend::Ops& op,
                          const Layer& lay, std::uint32_t layer,
                          std::uint32_t e, std::string_view gpu_api) const;
    /** q8k_activations() as if `b` were the model's backend. */
    bool q8k_activations_for(const backend::Backend* b) const;

    /**
     * Batched MoE (R10 step 3b): routes n tokens (ffn-normed
     * inputs in xbf, n*n_embd), then applies the routed experts
     * WEIGHT-STATIONARY -- each expert's gate/up/down is read once
     * across the tokens that picked it -- accumulating into the
     * residual x (n*n_embd). Byte-identical to n moe_ffn() calls:
     * each token's mixture is summed in moe_select order (routed
     * then shared) before adding to x.
     */
    void moe_ffn_batch(const Layer& lay, std::uint32_t layer,
                       const std::vector<float>& xbf,
                       std::vector<float>& x, std::uint32_t n,
                       Workspace& ws) const;

    /** The n tokens' buffers of a batched CPU forward, each n rows:
     * the residual x, the normed input xbf, the projection out xb2,
     * the FFN gate and up; q, k and v only for plain attention. */
    struct BatchBufs {
        BatchBufs(std::uint32_t n, std::uint32_t embd, std::uint32_t ff)
            : x(std::size_t{n} * embd), xbf(x.size()), xb2(x.size()),
              gate(std::size_t{n} * ff), up(gate.size()) {}
        std::vector<float> x, xbf, xb2, gate, up, q, k, v;
    };

    /**
     * One token's attention step: the norm, the arch's attention, wo
     * and the residual add, with a lap after the norm and at the end.
     * @param x The token's residual (n_embd), updated in place.
     */
    void attend_one(const backend::Ops& op, const Layer& lay,
                    std::uint32_t l, kv::PagedKvCache& cache,
                    kv::PagedKvCache::Seq& seq, std::uint32_t pos,
                    std::span<float> x, Workspace& ws,
                    metrics::StageLap& lap) const;

    /**
     * Plain llama attention over n sequences, F32 cache: q, k, v and wo
     * as batched matvecs (each weight read once), RoPE, the cache rows
     * and the attention per sequence. Byte-identical to attend_one.
     */
    void attend_plain_batch(const backend::Ops& op, const Layer& lay,
                            std::uint32_t l, kv::PagedKvCache& cache,
                            std::span<kv::PagedKvCache::Seq* const> seqs,
                            std::span<const std::uint32_t> pos,
                            BatchBufs& b, metrics::StageLap& lap) const;

    /** The FFN step of one token on ws.x: the norm, then the dense FFN
     * or the MoE, and the residual add. */
    void ffn_one(const backend::Ops& op, const Layer& lay, std::uint32_t l,
                 Workspace& ws, metrics::StageLap& lap) const;

    /** The FFN step of n tokens on b.x: the norms, then the dense FFN
     * as batched matvecs or moe_ffn_batch, and the residual add.
     * Byte-identical to n ffn_one calls. */
    void ffn_batch(const backend::Ops& op, const Layer& lay,
                   std::uint32_t l, BatchBufs& b, std::uint32_t n,
                   Workspace& ws, metrics::StageLap& lap) const;

    /**
     * Layer readahead before layer l runs: pages in layer l+1's
     * static weights, or the output head after a final stage's last
     * layer (madvise and, with a weight pager, op.prefetch).
     * @param head The head view the step multiplies by: out_w_, or its
     *     requested rows. Prefetching the whole head for a row view
     *     made the pool swap the two pages each token, and a tied
     *     model re-upload its embedding table (i#1899).
     */
    void prefetch_after(const backend::Ops& op, std::uint32_t l,
                        std::uint32_t layer_end, bool last,
                        const backend::Mat& head) const;

    /** forward_batch_layers on Vulkan: multi-sequence passes of at most
     * 8, else one GPU forward per sequence; all or nothing on the seq
     * positions. */
    void vulkan_batch_layers(std::span<const tok::TokenId> toks,
                             std::span<const float> hidden_in,
                             std::uint32_t layer_begin,
                             std::uint32_t layer_end, kv::PagedKvCache& cache,
                             std::span<kv::PagedKvCache::Seq* const> seqs,
                             Workspace& ws, std::span<float> out) const;

    Hparams hp_;
    const struct ArchSpec* spec_ = nullptr;
    const backend::Backend* backend_ = nullptr;
    std::shared_ptr<metrics::StageMetrics> stage_metrics_;
    /** LOCUS_MOE_HYBRID state, set up on the first MoE layer. */
    std::shared_ptr<struct MoeHybrid> moe_hybrid_;
    /** The Metal forward's weight buffers (i#866), uploaded on its
     *  first call and freed with the model. */
    mutable std::shared_ptr<struct MetalWeights> metal_weights_;
    /** The loaded range's tensor bytes (stage_weight_bytes): decides
     *  the hybrid and sizes its hot zone. */
    std::uint64_t weight_bytes_ = 0;
    /** Names this model to the CUDA weight pool (cuda_pool_expect,
     *  i#1436); a model's copies share it, and the last one going drops
     *  the model's claim (cuda_pool_forget). */
    struct PoolClaim {
        PoolClaim() = default;
        PoolClaim(const PoolClaim&) = delete;
        PoolClaim& operator=(const PoolClaim&) = delete;
        ~PoolClaim();
    };
    std::shared_ptr<PoolClaim> pool_claim_ = std::make_shared<PoolClaim>();
    /** use_q8k_activations' choice: -1 none (the default rule), 0 off,
     * 1 on. */
    int q8k_override_ = -1;
    /** Weights live in a read-only file mapping; gates the
     * LOCUS_WEIGHT_WINDOW DONTNEED policy (see gguf.hpp). */
    bool file_backed_ = false;
    /** R8 madvise readahead runs per token (see weights_stream). */
    bool advise_weights_ = false;
    std::span<const float> rope_factors_;
    backend::Mat embd_;
    std::span<const float> out_norm_;
    backend::Mat out_w_;
    std::vector<Layer> layers_;
    /** The load-time Q8_0, Q4_0 and Q4_K copies (i#1243), shared by
     * copies of the model; null when none were made. */
    struct PackedSet;
    std::shared_ptr<const PackedSet> packed_;
    /** Makes packed_ when backend_ reads it (Ops::packs_block32) and the
     * model is not streamed, frees it when backend_ does not; called by
     * use_backend, idempotent. */
    void prepare_cpu_layout();
    /** Loaded layer range [layer_begin_, layer_end_) under slice-only
     * loading; [0, n_layers) for a normal full load. layers_ is still
     * sized to n_layers and indexed absolutely; entries outside this
     * range are default-constructed and never accessed. */
    std::uint32_t layer_begin_ = 0;
    std::uint32_t layer_end_ = 0;
    /** set_remote_experts: experts other hosts compute, or null. */
    RemoteExperts* remote_experts_ = nullptr;
};

/** @returns The index of the largest logit (greedy sampling). */
tok::TokenId argmax(std::span<const float> logits);

/**
 * MoE expert selection shared by the CPU and GPU forwards:
 * applies the gating function to raw router logits, adds the
 * V3/K2 selection bias, applies group-limited routing, picks the
 * top-k, and returns (expert, mixing weight) pairs with
 * normalization and expert_weights_scale applied.
 */
std::vector<std::pair<std::uint32_t, float>> moe_select(
    const Hparams& hp, const TransformerModel::Layer& lay,
    std::span<float> router_logits);

/**
 * Whether a model's weights are expected to stream from storage while
 * it runs, which is when the per-token R8 madvise readahead pays: more
 * than half of RAM, or RAM unknown. A model that fits stays resident
 * after its first pass, and madvise on resident pages is not free (on
 * macOS a 3B model's per-layer hints cost ~4.5 ms per token).
 *
 * @param weight_bytes Total tensor bytes of the model.
 * @param ram_bytes Physical RAM (sys::total_ram_bytes(); 0 = unknown).
 */
bool weights_stream(std::uint64_t weight_bytes, std::uint64_t ram_bytes);

/**
 * The MoE hybrid's switch (i#252, i#652). On a GPU without the whole
 * model in its pool, every missed expert is uploaded before its
 * matvec, which on a 2 GB GTX 750 Ti ran at or below CPU speed, while
 * the hybrid ran 2 to 2.5x faster than both (PR#397).
 *
 * @param env LOCUS_MOE_HYBRID's value, or null when unset: "0" turns
 *     the hybrid off, any other non-empty value on.
 * @param pooled Whether the backend has a weight pool with prefetch,
 *     evict and a budget (CUDA); without one the hybrid is off.
 * @param weights The model's tensor bytes.
 * @param room The pool bytes the weights may use (90% of its budget).
 * @returns With env unset: whether the weights exceed the room.
 */
bool moe_hybrid_wanted(const char* env, bool pooled, std::uint64_t weights,
                       std::uint64_t room);

/**
 * The tensor bytes a pipeline stage loads, so a stage that owns part of
 * a model sizes the hybrid by its own weights, not the whole file's.
 * @param g The model.
 * @param layer_begin The stage's first layer.
 * @param layer_end One past its last layer (n_layers for the last
 *     stage).
 * @param n_layers The model's layer count.
 * @returns The bytes of the stage's blk.N tensors, the embedding on the
 *     first stage (or the last, when the head is tied to it), and the
 *     other model-level tensors (output norm, head) on the last; for
 *     the whole model, every tensor.
 */
std::uint64_t stage_weight_bytes(const gguf::GgufFile& g,
                                 std::uint32_t layer_begin,
                                 std::uint32_t layer_end,
                                 std::uint32_t n_layers);

/**
 * @returns How many pool threads model-level parallel loops may use:
 *     the performance-core count on heterogeneous CPUs, else the pool
 *     width; an explicit LOCUS_THREADS overrides it, up to the pool
 *     (1 runs inline).
 */
std::size_t mt_fanout();

/**
 * Row-split matvec across the R9 thread pool: slices w into row
 * ranges dispatched through the SAME backend kernel into
 * disjoint spans of out, so logits are bit-identical for every
 * thread count. LOCUS_THREADS caps the fan-out (default:
 * hardware cores; 1 runs inline). Small matrices stay inline.
 */
void matvec_mt(const backend::Ops& op, const backend::Mat& w,
               std::span<const float> x, std::span<float> out);

/** One matvec of a matvec_mt_group: out = w * x. */
struct MatvecJob {
    const backend::Mat& w;
    std::span<const float> x;
    std::span<float> out;
};

/**
 * Several independent matvecs (q / k / v, gate / up) in ONE thread
 * pool dispatch: their rows are sliced together, each job getting
 * slices in proportion to its rows, so the pool wakes once instead of
 * once per matrix. Each row is computed by the same kernel as
 * matvec_mt, so outputs are bit-identical to issuing the jobs one by
 * one.
 */
void matvec_mt_group(const backend::Ops& op,
                     std::span<const MatvecJob> jobs);

/**
 * Weight-stationary batched matvec (R10): applies w to each of
 * the n input vectors (x_batch is n * w.cols contiguous) into
 * out_batch (n * w.rows contiguous). The batch loop is inside so
 * w is touched once and stays hot in cache / page cache across
 * the n tokens. Byte-identical to n matvec() calls -- the win is
 * fewer weight reads, not different arithmetic.
 *
 * With LOCUS_BATCH_DEQUANT set, dispatches instead to a dequant-
 * amortized kernel that dequantizes each weight row to f32 once and
 * dots it against all n columns (cuts dequant work n-fold). That
 * path is token-exact but not byte-identical to the fused matvec,
 * so it is opt-in and covered by its own approximate-equality test.
 */
void matvec_batch(const backend::Ops& op, const backend::Mat& w,
                  std::span<const float> x_batch,
                  std::span<float> out_batch, std::uint32_t n);

/**
 * Dequant-amortized batched matvec (R10 step 5): dequantizes each
 * weight row to f32 once via op.dequant_row, then dots it against
 * all n token columns in plain scalar f32. Cuts dequant work from
 * once-per-(row,token) to once-per-row. Token-exact and
 * deterministic, but not byte-identical to the fused matvec, so
 * matvec_batch only routes here when LOCUS_BATCH_DEQUANT is set.
 * Exposed for its dedicated approximate-equality test.
 */
void matvec_batch_deq(const backend::Ops& op, const backend::Mat& w,
                      std::span<const float> x_batch,
                      std::span<float> out_batch, std::uint32_t n);

/**
 * DSA lightning-indexer score for one cached position:
 * sum over heads h of w[h] * relu(dot(q[h*d .. h*d+d), k)).
 * Global scale factors are omitted -- they do not change the
 * top-k order the score exists to produce.
 */
float dsa_index_score(std::span<const float> q,
                      std::span<const float> w,
                      std::span<const float> k);

}  // namespace locus::model
