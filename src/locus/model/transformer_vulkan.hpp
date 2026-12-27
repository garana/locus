#pragma once

#include <cstdint>
#include <span>

#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::backend {

/**
 * @returns Whether the full GPU forward implements a model with
 *     these hparams: no custom layer body (muse-spark), RMSNorm, no
 *     DSA indexer, and head width (for MLA also the latent rank)
 *     within the attention kernels' stage.
 *     The hparam half of vulkan_forward_supported.
 */
bool vulkan_hparams_supported(const model::Hparams& hp);

/**
 * @returns Whether the full GPU forward (vulkan_forward and
 *     vulkan_forward_batch) implements m: its hparams
 *     (vulkan_hparams_supported), every layer's attention shape, and
 *     its weight types. Device-independent and the same decision both
 *     forwards make from the model: false means they always decline
 *     m; true leaves only device, cache and KV-type conditions (a
 *     GPU-mapped pool, the KV types each path reads).
 */
bool vulkan_forward_supported(const model::TransformerModel& m);

/**
 * The first reason vulkan_forward_layers would decline m on cache, from
 * its decline predicate, for tests and diagnostics. The reason is the
 * text its fallback counter (vulkan, per_op) counts. These three
 * calls need a usable Vulkan device (vulkan_backend_usable).
 * @param m The model.
 * @param cache A KV cache of m.
 * @throws std::logic_error without a usable Vulkan device.
 * @returns The reason, or nullptr when the forward would run.
 */
const char* vulkan_decode_decline(const model::TransformerModel& m,
                                  const kv::PagedKvCache& cache);

/**
 * The first reason vulkan_forward_multi_layers would decline n
 * sequences of m on cache over layers [layer_begin, layer_end), as
 * vulkan_decode_decline. The reason is the text of its trace line,
 * but "no layer to run" (an empty range), which it returns quietly.
 * @param m The model.
 * @param cache A KV cache of m.
 * @param n The sequence count.
 * @param layer_begin The first layer.
 * @param layer_end One past the last.
 * @throws std::invalid_argument when the range is outside the loaded
 *     slice.
 * @returns The reason, or nullptr when the forward would run.
 */
const char* vulkan_multi_decline(const model::TransformerModel& m,
                                 const kv::PagedKvCache& cache,
                                 std::uint32_t n, std::uint32_t layer_begin,
                                 std::uint32_t layer_end);

/**
 * The first reason vulkan_forward_batch would decline a chunk of n
 * tokens of m on cache, as vulkan_decode_decline. The reason is the
 * text of its fallback counter (vulkan, per_token), but three it
 * returns quietly: "custom layer on the CPU", "no token or model
 * unsupported" and "a stage's slice".
 * @param m The model.
 * @param cache A KV cache of m.
 * @param n The chunk's token count.
 * @returns The reason, or nullptr when the forward would run.
 */
const char* vulkan_batch_decline(const model::TransformerModel& m,
                                 const kv::PagedKvCache& cache,
                                 std::uint32_t n);

/**
 * Settles where m's routed experts run on the calling thread's device
 * and returns it (i#654). The decision depends on the free device
 * memory when it is first made, and the device keeps it for m's life,
 * so later forwards route the same way. Call it once the KV pool is
 * allocated, as a forward would find the device.
 * @returns true when at least one MoE layer would route its experts on
 *     the GPU (they fit, even if the model takes the per-op path);
 *     false for a dense model or without a usable device.
 */
bool vulkan_moe_gpu_route(const model::TransformerModel& m);

/**
 * Settles, as vulkan_moe_gpu_route does, whether some MoE layer of m
 * routes on the host and runs its picks on the CPU (i#1174: the
 * experts do not fit the device), rather than uploading them for the
 * GPU. The two give other K/V bits, so the disk prefix key holds it
 * (i#1179).
 * @returns true when such a layer exists; false for a dense model or
 *     without a usable device.
 */
bool vulkan_moe_host_cpu_picks(const model::TransformerModel& m);

/**
 * Runs one full token forward on the GPU: all matmuls (F32/Q8_0
 * shaders), rmsnorm, RoPE, SwiGLU, and paged attention reading
 * K/V straight from the GPU-mapped cache pool, recorded as one
 * command batch per token (DESIGN.md M5).
 *
 * @param row_begin First output-head row to compute.
 * @param row_end One past the last (0: every row). Logits outside the
 *     range are left unspecified; TransformerModel::forward sets them.
 * @param embd_in When not empty, the n_embd input embedding used
 *     instead of token's row (Janus image codes, i#247); token is then
 *     ignored.
 * @param normed_out When not empty, receives the n_embd normed hidden
 *     state after the final norm (what the head reads).
 * @returns true when it ran (seq advanced, logits filled); false
 *     when unsupported -- weights in types without shaders, or a
 *     cache whose pool is not GPU-mapped -- so the caller falls
 *     back to the CPU path.
 */
bool vulkan_forward(const model::TransformerModel& m, tok::TokenId token,
                    kv::PagedKvCache& cache,
                    kv::PagedKvCache::Seq& seq,
                    std::span<float> logits, std::uint32_t row_begin = 0,
                    std::uint32_t row_end = 0,
                    std::span<const float> embd_in = {},
                    std::span<float> normed_out = {});

/**
 * vulkan_forward over layers [layer_begin, layer_end) only (i#565), the
 * GPU counterpart of TransformerModel::forward_layers for a pipeline
 * stage. Layer indices are absolute; the cache may hold only a slice
 * starting at its geometry's layer_base.
 *
 * @param hidden_in At layer 0, an optional input embedding (as
 *     vulkan_forward's embd_in); after it, the n_embd residual stream
 *     from the previous stage.
 * @param out The logits when layer_end is the model's last layer
 *     (seq advances); otherwise the n_embd residual stream, before the
 *     final norm, for the next stage (seq does not advance).
 * @throws std::invalid_argument when the range is outside the cache's
 *     slice or hidden_in has the wrong size.
 * @returns false when unsupported, as vulkan_forward.
 */
bool vulkan_forward_layers(const model::TransformerModel& m,
                           tok::TokenId token,
                           std::span<const float> hidden_in,
                           std::uint32_t layer_begin, std::uint32_t layer_end,
                           kv::PagedKvCache& cache,
                           kv::PagedKvCache::Seq& seq, std::span<float> out,
                           std::uint32_t row_begin = 0,
                           std::uint32_t row_end = 0,
                           std::span<float> normed_out = {});

/**
 * Runs one position for each of several sequences of one cache in a
 * single command batch (i#267: Janus's two CFG sequences). Every
 * projection reads its weights once for all the sequences (the
 * matvec_*_n kernels, up to 8 rows); rope, the KV store and attention
 * run per sequence over its own pages. Each step is what
 * vulkan_forward would do with the same inputs.
 *
 * Dense llama-family models only: no MLA, no MoE, no q / k norm or
 * qkv bias, an F32 KV cache, and every weight F32, F16, BF16 or Q8_0
 * (the types with a short-batch kernel; K-quant models are faster as
 * one vulkan_forward per sequence). The caller has checked every step
 * (TransformerModel::forward_embeddings).
 *
 * @param row_begin First head row to compute (row_end > row_begin).
 * @returns true when it ran (each seq advanced; logits[row_begin,
 *     row_end) and normed_out filled); false when unsupported, before
 *     any state changes, so the caller runs the steps one at a time.
 */
bool vulkan_forward_multi(const model::TransformerModel& m,
                          std::span<const model::EmbedStep> steps,
                          kv::PagedKvCache& cache, std::uint32_t row_begin,
                          std::uint32_t row_end);

/**
 * vulkan_forward_multi over layers [layer_begin, layer_end) only
 * (i#566), for a pipeline stage that batches its sequences; the cache
 * may hold only a slice, as in vulkan_forward_layers.
 *
 * Per step, after layer 0 embd_in carries the previous stage's n_embd
 * residual stream (required). Before the last layer, logits receives
 * this stage's residual stream (n_embd floats, before the final norm)
 * and the seqs do not advance; at the last layer it is as
 * vulkan_forward_multi (logits rows, normed_out, seqs advance).
 *
 * @throws std::invalid_argument when the range is outside the cache's
 *     or the model's loaded slice, or a hidden stream is not n_embd.
 * @returns false when unsupported, before any state changes.
 */
bool vulkan_forward_multi_layers(const model::TransformerModel& m,
                                 std::span<const model::EmbedStep> steps,
                                 std::uint32_t layer_begin,
                                 std::uint32_t layer_end,
                                 kv::PagedKvCache& cache,
                                 std::uint32_t row_begin,
                                 std::uint32_t row_end);

/**
 * Runs N tokens of one sequence (a prefill chunk) through the GPU
 * in one command batch: every projection is a tiled matmul over
 * the chunk's token rows, so each weight is read once per chunk
 * instead of once per token, and attention runs one workgroup per
 * (head, token). Token-exact, not byte-identical, to N
 * vulkan_forward() calls (matmul and matvec sum in different
 * orders).
 *
 * @param tokens The chunk; capacity for tokens.size() more
 *     positions must already be ensured on seq.
 * @param logits n_vocab floats for the last token, or n * n_vocab
 *     (one row per token) when all_logits.
 * @param embd Optional, one entry per token: a non-null entry is that
 *     position's input embedding (n_embd floats), used in place of the
 *     token's embedding row (Janus image slots, i#257); empty means
 *     every position is a token.
 * @returns true when it ran (seq advanced, logits filled); false
 *     when unsupported -- what vulkan_forward rejects, a quantized
 *     KV cache, or MoE experts that cannot route on the GPU -- so
 *     the caller runs the tokens one at a time instead.
 * @throws std::invalid_argument on a wrong logits size, missing
 *     capacity, or an embd span of the wrong length.
 */
bool vulkan_forward_batch(const model::TransformerModel& m,
                          std::span<const tok::TokenId> tokens,
                          kv::PagedKvCache& cache,
                          kv::PagedKvCache::Seq& seq,
                          std::span<float> logits, bool all_logits,
                          std::span<const float* const> embd = {});

}  // namespace locus::backend
