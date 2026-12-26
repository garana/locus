#pragma once

#include <cstdint>
#include <span>

#include "locus/backend/vulkan/forward_state.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/metrics/stage_metrics.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

/**
 * Internal to the Vulkan transformer forwards: the helpers that
 * transformer_vulkan.cpp, transformer_vulkan_multi.cpp and
 * transformer_vulkan_batch.cpp share. Not a public API. The functions
 * are defined in transformer_vulkan.cpp; their comments are there.
 */
namespace locus::backend::vkfwd {

using namespace vkf;

void mark(State& s, metrics::Stage st);
std::uint32_t shexp_ff(const model::Hparams& hp);
void trace_decline(const char* path, std::uint32_t n, const char* why);
void trace_step(State& s, const char* path, std::uint32_t n);
void trace_seq(std::uint32_t pos, tok::TokenId token,
               std::span<const float> out);
bool batch_declined(const char* why);
bool kv_check();
bool gpu_route_ok(State& s, const model::TransformerModel& m,
                  const model::TransformerModel::Layer& lay);
void rec_moe_routed(State& s, const model::Hparams& hp,
                    const model::TransformerModel::Layer& lay,
                    std::uint32_t n, VulkanContext::Buffer bx,
                    VulkanContext::Buffer bxb, VulkanContext::Buffer bgate,
                    VulkanContext::Buffer bup);

/**
 * The paged KV pool's layout, as the GPU forwards index it: the one
 * place that holds the pool's stride math. A float or F16 pool block
 * holds, per cache layer, block_tokens K rows then block_tokens V rows
 * of kv_dim elements (MLA: one latent row, no V plane). A Q8 / Q4
 * pool has the same order in bytes.
 */
struct KvGeom {
    std::uint32_t block_tokens = 0;
    std::uint32_t kv_dim = 0;
    /** The cache's first model layer (a pipeline stage's slice). */
    std::uint32_t layer_base = 0;
    /** Pool elements (floats or halves) of one layer in a block. */
    std::uint32_t layer_stride = 0;
    /** Pool elements of one block: the cache's layers, not the
     * model's (they differ under slice-only loading). */
    std::uint32_t block_stride = 0;
    /** Q8 / Q4 pool bytes: one row, one layer, one block. Zero for
     * other pools. */
    std::uint32_t q_row_b = 0, q_layer_b = 0, q_block_b = 0;
    /** kv_store_q / attn_paged_q codec: 1 for Q8, else 2 (Q4). */
    std::uint32_t kv_code = 0;
    /** F16 pool: the float layout, elements are halves. */
    bool f16 = false;
    /** Q8 / Q4 pool: the block-codec byte layout. */
    bool qblk = false;

    /**
     * @param l A model layer.
     * @returns The cache's index of layer l: l - layer_base.
     */
    std::uint32_t rel(std::uint32_t l) const { return l - layer_base; }
    /**
     * @param rel A cache layer index.
     * @returns The pool offset of that layer's K plane in a block.
     */
    std::uint32_t layer_off(std::uint32_t rel) const {
        return rel * layer_stride;
    }
    /** @returns The pool distance from a K row to its V row. */
    std::uint32_t v_plane() const { return layer_stride / 2; }
    /**
     * @param block A pool block id.
     * @param rel A cache layer index.
     * @param in_block A position within the block.
     * @returns The pool offset of that position's K row.
     */
    std::uint32_t row_off(std::uint32_t block, std::uint32_t rel,
                          std::uint32_t in_block) const {
        return block * block_stride + layer_off(rel) + in_block * kv_dim;
    }
    /**
     * @param rel A cache layer index.
     * @returns The byte offset of that layer's K plane in a Q8 / Q4
     * block.
     */
    std::uint32_t q_layer_off(std::uint32_t rel) const {
        return rel * q_layer_b;
    }
    /** @returns The Q8 / Q4 bytes from a K row to its V row. */
    std::uint32_t q_v_plane() const { return block_tokens * q_row_b; }
    /**
     * @param block A pool block id.
     * @param rel A cache layer index.
     * @param in_block A position within the block.
     * @returns The byte offset of that position's Q8 / Q4 K row.
     */
    std::uint32_t q_row_off(std::uint32_t block, std::uint32_t rel,
                            std::uint32_t in_block) const {
        return block * q_block_b + q_layer_off(rel) + in_block * q_row_b;
    }
};

/**
 * @param cache The KV cache the forward writes.
 * @returns The cache's pool layout.
 */
KvGeom kv_geom(const kv::PagedKvCache& cache);

/** Which planes of a layer one KV store writes. */
enum class KvPlane { kK, kV, kKV };

/**
 * Source rows of one KV store: row t of plane z starts at
 * off + t * stride + z * plane in buf.
 */
struct KvSrc {
    VulkanContext::Buffer buf{};
    /** Floats per row. */
    std::uint32_t width = 0;
    std::uint32_t off = 0, stride = 0, plane = 0;
};

/**
 * Records the store of n rows of one layer into a float or F16 pool
 * (kv_scatter): row t goes to position pos0 + t through table.
 * @param s The device state.
 * @param g The pool layout.
 * @param pool The pool buffer.
 * @param table The sequence's block table.
 * @param rel The cache's layer index (KvGeom::rel).
 * @param pos0 The position of row 0.
 * @param n The row count.
 * @param src The source rows.
 * @param which K, V, or both in one dispatch (src.plane apart).
 */
void rec_kv_store(State& s, const KvGeom& g, VulkanContext::Buffer pool,
                  VulkanContext::Buffer table, std::uint32_t rel,
                  std::uint32_t pos0, std::uint32_t n, const KvSrc& src,
                  KvPlane which);

/**
 * Records the store of one K or V row into a Q8 / Q4 pool
 * (kv_store_q), at a position whose block the host knows.
 * @param s The device state.
 * @param g The pool layout.
 * @param src The row's floats, from offset 0.
 * @param pool The byte pool buffer.
 * @param block The position's block id.
 * @param rel The cache's layer index (KvGeom::rel).
 * @param in_block The position within the block.
 * @param v true for the V row, false for the K row.
 */
void rec_kv_store_q(State& s, const KvGeom& g, VulkanContext::Buffer src,
                    VulkanContext::Buffer pool, std::uint32_t block,
                    std::uint32_t rel, std::uint32_t in_block, bool v);

/**
 * Records the store of n K or V rows into a Q8 / Q4 pool
 * (kv_store_q_b): row t (kv_dim floats apart in src) goes to position
 * pos0 + t through table.
 * @param s The device state.
 * @param g The pool layout.
 * @param src The rows' floats, from offset 0.
 * @param pool The byte pool buffer.
 * @param table The sequence's block table.
 * @param rel The cache's layer index (KvGeom::rel).
 * @param pos0 The position of row 0.
 * @param n The row count.
 * @param v true for the V rows, false for the K rows.
 */
void rec_kv_store_qb(State& s, const KvGeom& g, VulkanContext::Buffer src,
                     VulkanContext::Buffer pool, VulkanContext::Buffer table,
                     std::uint32_t rel, std::uint32_t pos0, std::uint32_t n,
                     bool v);

}  // namespace locus::backend::vkfwd
