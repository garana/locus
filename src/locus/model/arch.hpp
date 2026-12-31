#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/model/transformer.hpp"

namespace locus::model {

/**
 * Per-architecture behavior (DESIGN.md R6). The model runtime is
 * shared; what varies per architecture -- metadata keys, attention
 * tensors, the attention computation, and the KV row width -- is
 * captured here. Adding an architecture means adding one registry
 * entry plus its hooks; the loader, FFN/MoE block, engine, and
 * server are untouched.
 */
struct ArchSpec {
    /** Value of general.architecture this spec handles. */
    std::string_view name;
    std::string_view description;

    /**
     * Reads arch-specific hyperparameters (dims, yarn, gating,
     * kq_scale) after the shared keys are in.
     *
     * @throws gguf::Error on unsupported configurations.
     */
    void (*load_hparams)(const gguf::GgufFile& g,
                         const std::string& prefix, Hparams& hp);

    /** Loads one layer's attention tensors ("blk.N." prefix). */
    void (*load_attention)(const gguf::GgufFile& g,
                           const std::string& bp,
                           const Hparams& hp,
                           TransformerModel::Layer& lay);

    /**
     * Computes one token's attention for layer l at pos: reads
     * ws.xb (post-norm activations), writes ws.out, and appends
     * this position's K/V (or latent) row to the cache.
     */
    void (*attention)(const TransformerModel& m,
                      const TransformerModel::Layer& lay,
                      kv::PagedKvCache& cache,
                      kv::PagedKvCache::Seq& seq,
                      TransformerModel::Workspace& ws, std::uint32_t l,
                      std::uint32_t pos);

    /** @returns Paged-cache row width in floats. */
    std::uint32_t (*kv_dim)(const Hparams& hp);

    /**
     * Optional whole-layer body (archs with hp.custom_layer): runs
     * layer l at pos on ws.x in place -- attention, FFN and both
     * residuals -- instead of the shared norm / attention / FFN
     * sequence. nullptr for every other arch.
     */
    void (*layer)(const TransformerModel& m,
                  const TransformerModel::Layer& lay,
                  kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                  TransformerModel::Workspace& ws, std::uint32_t l,
                  std::uint32_t pos) = nullptr;

    /**
     * Optional whole-token forward (archs with hp.custom_layer whose
     * residual state spans layers: deepseek41's hyper-connections):
     * embeds `token` at seq's next position (seq.n_tokens), runs
     * every layer and writes logits; the caller then advances seq.
     * Full-model, single-stage only.
     */
    void (*forward)(const TransformerModel& m, tok::TokenId token,
                    kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                    TransformerModel::Workspace& ws,
                    std::span<float> logits) = nullptr;

    /** Optional paged-cache layer count (0 / nullptr = n_layers):
     * archs that keep extra per-position rows (deepseek41). */
    std::uint32_t (*cache_layers)(const Hparams& hp) = nullptr;

    /**
     * Whether `attention` is the plain llama computation (q / k / v
     * projections without bias, rope_norm on q and k, GQA attention,
     * output wo): forward_batch then runs the projections as batched
     * matvecs over the chunk, byte-identical to the per-token path.
     * It says nothing of the FFN: the whole-token GPU forwards
     * (cuda_forward, metal_forward) also assume the shared SwiGLU FFN
     * with no custom layer body or post-norms (metal_forward checks).
     */
    bool plain_attention = false;
    /**
     * Whether `attention` is qwen2moe_attention: the plain computation
     * plus q / k / v biases and NEOX rope (M-RoPE where a token has a
     * (t, h, w) position). forward_batch batches its projections as
     * plain_attention's (i#671).
     */
    bool qwen2_attention = false;

    /**
     * Optional batched `layer` (i#739): runs layer l for n tokens at
     * positions base .. base + n - 1 on x (their n * n_embd rows,
     * token-major) in place, each token as `layer` would. With it the
     * CPU forward_batch prefills the arch in chunks; nullptr: one token
     * at a time.
     */
    void (*layer_batch)(const TransformerModel& m,
                        const TransformerModel::Layer& lay,
                        kv::PagedKvCache& cache, kv::PagedKvCache::Seq& seq,
                        TransformerModel::Workspace& ws, std::uint32_t l,
                        std::uint32_t base, std::uint32_t n,
                        std::span<float> x) = nullptr;

    /**
     * Whether `attention` is qwen3moe_attention: the plain computation
     * (no biases) with q wider than n_embd (n_heads * head_dim), a
     * per-head RMS norm on q and k after their projections, and NEOX
     * rope. forward_batch batches its projections as plain_attention's
     * (i#1106), byte-identical to the per-token path.
     */
    bool qwen3_attention = false;
};

/**
 * gpt-oss's routing: the top n_expert_used of the biased router logits
 * (the lowest index on a tie), weighed by a softmax over those logits
 * alone, times expert_weights_scale.
 *
 * @param hp The model's hparams (n_expert, n_expert_used, scale).
 * @param logits The n_expert router logits, bias included.
 * @param idx Out: the picked experts, best first.
 * @param wgt Out: their weights.
 */
void gpt_oss_route(const Hparams& hp, std::span<const float> logits,
                   std::vector<std::uint32_t>& idx,
                   std::vector<float>& wgt);

/**
 * gpt-oss's clamped SwiGLU in place: with x = min(gate, 7) and
 * y = clamp(up, -7, 7), gate = x * sigmoid(1.702 x) * (y + 1).
 *
 * @param gate The gate projection (bias in); the output.
 * @param up The up projection (bias in), as long as gate.
 */
void gpt_oss_swiglu(std::span<float> gate, std::span<const float> up);

/** @returns All implemented architectures. */
std::span<const ArchSpec> archs();

/** @returns The spec for `name`, or nullptr. */
const ArchSpec* find_arch(std::string_view name);

}  // namespace locus::model
