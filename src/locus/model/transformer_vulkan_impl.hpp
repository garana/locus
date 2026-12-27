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
 * Why a GPU forward hands its work back, from its decline predicate
 * (decode_decline, multi_decline, batch_decline).
 */
struct Decline {
    /** The reason, word for word as the fallback counter or the trace
     * line names it; nullptr when the path runs. */
    const char* why = nullptr;
    /** Decode: the text of its trace line, when it prints one; else
     * nullptr. */
    const char* trace = nullptr;
    /** The forward returns false with no counter and no trace line;
     * why then only names the check. */
    bool quiet = false;
    /** The forward acts on it only after its argument checks, which
     * throw first (decode's Q8 / Q4 rope rule, batch's stage slice). */
    bool late = false;

    /** @returns Whether the path declines. */
    explicit operator bool() const { return why != nullptr; }
};

/** The reason every path gives for a pool not mapped on this device;
 * the forwards compare Decline::why with it (one address). */
inline constexpr char kPoolUnmapped[] = "KV pool not GPU-mapped";

/** The three GPU forwards, for the checks whose rules differ by path. */
enum class VkPath { kDecode, kMulti, kBatch };

const void* kv_pool_key(const kv::PagedKvCache& cache);
bool kv_pool_gpu_mapped(const State& s, const kv::PagedKvCache& cache);
bool qblk_cache(const kv::PagedKvCache& cache);
bool mla_model(const model::Hparams& hp);
bool expert_matmuls_ok(const model::TransformerModel::Layer& lay);
bool whole_model(const model::TransformerModel& m,
                 const kv::PagedKvCache& cache);
const char* qcache_decline(VkPath p, const State& s,
                           const model::Hparams& hp,
                           const kv::PagedKvCache& cache, std::uint32_t n);
Decline decode_decline(const State& s, const model::TransformerModel& m,
                       const kv::PagedKvCache& cache);
Decline multi_decline(State& s, const model::TransformerModel& m,
                      const kv::PagedKvCache& cache, std::uint32_t n,
                      std::uint32_t layer_begin, std::uint32_t layer_end);
Decline batch_decline(State& s, const model::TransformerModel& m,
                      const kv::PagedKvCache& cache, std::uint32_t n);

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

/**
 * @param g The pool layout.
 * @param pool The pool buffer.
 * @param table The sequence's block table.
 * @returns The pool as the attention kernels read it: KV rows of
 * g.kv_dim, F16 when g.f16.
 */
PagedPool paged_pool(const KvGeom& g, VulkanContext::Buffer pool,
                     VulkanContext::Buffer table);

/** The GQA attention shape of a model's layers. */
struct GqaShape {
    std::uint32_t heads = 0;
    /** Query heads per KV head. */
    std::uint32_t group = 1;
    /** Floats per head. */
    std::uint32_t hd = 0;
    /** Floats of one token's q row: heads * hd. */
    std::uint32_t q_dim = 0;
};

/**
 * @param hp The model's hyperparameters.
 * @returns The GQA attention shape (group 1 when n_kv_heads is 0).
 */
GqaShape gqa_shape(const model::Hparams& hp);

/**
 * @param hp The model's hyperparameters.
 * @param l A model layer.
 * @returns The layer's sliding window in positions: swa_window on a
 * sliding layer, 0 (every position) otherwise.
 */
std::uint32_t attn_window(const model::Hparams& hp, std::uint32_t l);

/**
 * The query side of one layer's attention: n query tokens at positions
 * base .. base + n - 1, their q rows in q, the scores scratch, and the
 * output rows.
 */
struct AttnIo {
    VulkanContext::Buffer q{}, scores{}, out{};
    std::uint32_t n = 1, base = 0;
};

/**
 * Records the GQA attention of one layer over a float or F16 pool
 * (rec_attn_gqa: the decode kernels for one query, else the query
 * sub-blocks of paged matmuls).
 * @param s The device state.
 * @param g The pool layout.
 * @param pp The pool (paged_pool).
 * @param sh The attention shape.
 * @param io The queries and outputs.
 * @param rel The cache's layer index (KvGeom::rel).
 * @param window The layer's window (attn_window), or 0.
 */
void rec_attn_gqa_layer(State& s, const KvGeom& g, const PagedPool& pp,
                        const GqaShape& sh, const AttnIo& io,
                        std::uint32_t rel, std::uint32_t window);

/**
 * Records the GQA attention of one layer over a Q8 / Q4 pool
 * (attn_paged_q), in query sub-blocks that keep the scores within
 * attn_block's cap; one dispatch for one query. No window: the kernel
 * reads from position 0.
 * @param s The device state.
 * @param g The pool layout.
 * @param pp The pool (paged_pool); its pool and table are read.
 * @param sh The attention shape.
 * @param io The queries and outputs.
 * @param rel The cache's layer index (KvGeom::rel).
 * @param q_stride The push constant for the floats between two query
 * tokens' q rows (decode passes 0: one token).
 */
void rec_attn_q_layer(State& s, const KvGeom& g, const PagedPool& pp,
                      const GqaShape& sh, const AttnIo& io,
                      std::uint32_t rel, std::uint32_t q_stride);

/**
 * Records the MLA attention of one layer over a float or F16 latent
 * pool (rec_attn_mla), with the model's heads, latent rank, nope and
 * rope widths and kq_scale. No window.
 * @param s The device state.
 * @param g The pool layout.
 * @param pp The pool (paged_pool).
 * @param hp The model's hyperparameters.
 * @param io The queries (q rows of nope + rope floats a head), the
 * scores scratch and the latent output rows.
 * @param q_abs The absorbed queries (rank floats a head).
 * @param rel The cache's layer index (KvGeom::rel).
 */
void rec_attn_mla_layer(State& s, const KvGeom& g, const PagedPool& pp,
                        const model::Hparams& hp, const AttnIo& io,
                        VulkanContext::Buffer q_abs, std::uint32_t rel);

/**
 * Rows of one RMS norm (rmsnorm_b): row r reads width floats from
 * in_off + r * in_stride and writes them at out_off + r * out_stride.
 */
struct NormRows {
    std::uint32_t width = 0;
    std::uint32_t rows = 1;
    std::uint32_t in_off = 0, in_stride = 0;
    std::uint32_t out_off = 0, out_stride = 0;

    /**
     * @param width Floats per row.
     * @param rows The row count.
     * @returns Rows packed width apart, from offset 0.
     */
    static NormRows plain(std::uint32_t width, std::uint32_t rows) {
        return {width, rows, 0, width, 0, width};
    }
    /**
     * @param hd Floats per head.
     * @param heads The head count.
     * @param at The first head's offset.
     * @returns The heads of one q or k row, hd apart from at, in place.
     */
    static NormRows heads_at(std::uint32_t hd, std::uint32_t heads,
                             std::uint32_t at) {
        return {hd, heads, at, hd, at, hd};
    }
};

/**
 * Records the RMS norm of r.rows rows (rmsnorm_b, one workgroup row
 * per row), each scaled by w.
 * @param s The device state.
 * @param w The norm weights (width floats).
 * @param in The input rows.
 * @param out The output rows (may be in).
 * @param eps_bits The bits of the norm epsilon (fbits).
 * @param r Where the rows sit.
 */
void rec_norm_rows(State& s, std::span<const float> w,
                   VulkanContext::Buffer in, VulkanContext::Buffer out,
                   std::uint32_t eps_bits, const NormRows& r);

/**
 * Records the add of bias b to n rows in place (bias_rows): row t has
 * dim floats from off + t * stride.
 * @param s The device state.
 * @param b The bias (dim floats). The call records it even when empty.
 * @param o The rows' buffer.
 * @param dim Floats per row.
 * @param n The row count.
 * @param off The offset of row 0.
 * @param stride The floats between two rows.
 */
void rec_bias_rows(State& s, std::span<const float> b,
                   VulkanContext::Buffer o, std::uint32_t dim,
                   std::uint32_t n, std::uint32_t off, std::uint32_t stride);

/** The yarn push constants of a rope: none (freq scale 1) by default. */
struct YarnBits {
    std::uint32_t fs = fbits(1.0f), lo = 0, hi = 0;
};

/**
 * @param hp The model's hyperparameters.
 * @param mla true for an MLA model.
 * @returns The bits of hp.yarn.freq_scale, and of the yarn correction
 * range over qk_rope_dim for MLA (zeros otherwise).
 */
YarnBits yarn_bits(const model::Hparams& hp, bool mla);

/** How one layer ropes its q and k rows. */
struct LayerRope {
    /** false on a global layer of a sliding-window arch: no rope. */
    bool on = true;
    /** The rope base bits: rope_freq_base_swa on a sliding layer. */
    std::uint32_t base_bits = 0;
};

/**
 * @param hp The model's hyperparameters.
 * @param l A model layer.
 * @returns The layer's rope. With swa_window 0 every layer ropes at
 * rope_freq_base.
 */
LayerRope layer_rope(const model::Hparams& hp, std::uint32_t l);

/**
 * The heads one rope dispatch rotates: head h has dim rotated floats
 * from off + h * stride, at base base_bits, with yarn.
 */
struct RopeSpec {
    std::uint32_t heads = 0, dim = 0, off = 0, stride = 0;
    std::uint32_t base_bits = 0;
    YarnBits yarn{};
};

/**
 * Records the rope of one token's heads (rope or rope_neox, one
 * workgroup a head).
 * @param s The device state.
 * @param neox true for NEOX pairs, false for interleaved pairs.
 * @param buf The rows to rotate in place.
 * @param divisors The rope divisors (State::rope_divisors).
 * @param r The heads and the base.
 * @param pos The token's position.
 */
void rec_rope(State& s, bool neox, VulkanContext::Buffer buf,
              VulkanContext::Buffer divisors, const RopeSpec& r,
              std::uint32_t pos);

/**
 * Records the rope of n tokens' heads (rope_b or rope_neox_b, one
 * workgroup a head and token): token t at position pos0 + t, its row
 * row_stride floats after token t - 1's.
 * @param s The device state.
 * @param neox true for NEOX pairs, false for interleaved pairs.
 * @param buf The rows to rotate in place.
 * @param divisors The rope divisors (State::rope_divisors).
 * @param r The heads of one token and the base.
 * @param pos0 The position of token 0.
 * @param row_stride The floats between two tokens' rows.
 * @param n The token count.
 */
void rec_rope_rows(State& s, bool neox, VulkanContext::Buffer buf,
                   VulkanContext::Buffer divisors, const RopeSpec& r,
                   std::uint32_t pos0, std::uint32_t row_stride,
                   std::uint32_t n);

/**
 * Records silu_mul over count floats: gate = silu(gate) * up.
 * @param s The device state.
 * @param gate The gate rows, overwritten with the product.
 * @param up The up rows.
 * @param count The float count.
 * @param capped true: the group count capped by stride_groups (the
 * batched forwards; the kernel is grid-stride); false: one group per
 * 64 floats (decode).
 */
void rec_silu_mul(State& s, VulkanContext::Buffer gate,
                  VulkanContext::Buffer up, std::uint64_t count,
                  bool capped);

/**
 * Records silu_mul_sg over count floats: silu_mul with each row of ff
 * floats also scaled by sigmoid of its row's logit (qwen2moe's gated
 * shared expert).
 * @param s The device state.
 * @param gate The gate rows, overwritten with the product.
 * @param up The up rows.
 * @param logit One logit per row.
 * @param count The float count (rows * ff).
 * @param ff Floats per row.
 * @param capped As rec_silu_mul.
 */
void rec_silu_mul_sg(State& s, VulkanContext::Buffer gate,
                     VulkanContext::Buffer up, VulkanContext::Buffer logit,
                     std::uint64_t count, std::uint32_t ff, bool capped);

/**
 * Records the save of the residual rows before a post-FFN norm
 * (kolibri1): x is copied to res, then zeros to x, so the FFN branch
 * accumulates into cleared rows (two copy dispatches).
 * @param s The device state.
 * @param x The residual rows.
 * @param res The rows that keep the saved residual.
 * @param zeros At least count zero floats.
 * @param count Floats to copy (rows * n_embd).
 */
void rec_save_clear(State& s, VulkanContext::Buffer x,
                    VulkanContext::Buffer res, VulkanContext::Buffer zeros,
                    std::uint32_t count);

/**
 * @param lay A MoE layer.
 * @returns The gate of the layer's shared expert (qwen2moe's
 * gate_inp_shexp), or nullptr when the layer has none.
 */
const Mat* shexp_gate(const model::TransformerModel::Layer& lay);

/** One routed expert's gate, up and down matrices at width ff. */
struct ExpertMats {
    Mat g, u, d;
};

/**
 * @param lay A MoE layer.
 * @param ff The routed expert width (n_ff_exp).
 * @returns Expert 0's gate and up with ff rows and its down with ff
 * columns: the shape the batched expert kernels read for every expert.
 */
ExpertMats expert_mats(const model::TransformerModel::Layer& lay,
                       std::uint32_t ff);

/**
 * Records moe_route for one token: the top-k experts and their weights
 * from n_splits partial-logit planes in router, into route.
 * @param s The device state.
 * @param hp The model's hyperparameters (gating, groups, scale).
 * @param lay The MoE layer (its exp_probs_b bias, if any).
 * @param router The router logits.
 * @param route The picked ids and weights.
 * @param splits The partial-logit planes in router (>= 1).
 */
void rec_moe_route(State& s, const model::Hparams& hp,
                   const model::TransformerModel::Layer& lay,
                   VulkanContext::Buffer router, VulkanContext::Buffer route,
                   std::uint32_t splits);

/**
 * Records moe_route_b for n token rows: row t's logits at t * 2 *
 * n_expert in router (one plane), its picks at t * 2 * n_expert_used
 * in route.
 * @param s The device state.
 * @param hp The model's hyperparameters.
 * @param lay The MoE layer.
 * @param router The router logit rows.
 * @param route The picked id and weight rows.
 * @param n The row count.
 */
void rec_moe_route_rows(State& s, const model::Hparams& hp,
                        const model::TransformerModel::Layer& lay,
                        VulkanContext::Buffer router,
                        VulkanContext::Buffer route, std::uint32_t n);

/**
 * The rows and buffers of the FFN of n tokens (multi and batch): the
 * residual rows x, the normed rows xb (n_embd floats apart) and the
 * gate and up scratch rows.
 */
struct FfnRows {
    VulkanContext::Buffer x{}, xb{}, gate{}, up{};
    std::uint32_t n = 0;
    /** Multi: gate, up and silu_mul in one short-batch dispatch when
     * gate and up are both Q8_0 or both Q4_K and n <= kSmallBatch. */
    bool short_glu = false;
    /** Batch: the down weights upload at their stored width; else at
     * width ff, as the down matmul reads them. */
    bool down_stored = false;
};

/**
 * Records a SwiGLU of width ff over the normed rows, added into the
 * residual rows: the dense FFN, or a MoE layer's shared expert. Gate
 * and up by matmuls (or the short-batch GLU kernel, io.short_glu),
 * silu_mul, then the down matmul.
 * @param s The device state.
 * @param hp The model's hyperparameters.
 * @param io The rows and buffers.
 * @param wg The gate weights.
 * @param wu The up weights.
 * @param wd The down weights.
 * @param ff The FFN width.
 * @param sh_gate A shared expert's gate (shexp_gate), or nullptr:
 * each row's activation is then also scaled by sigmoid(sh_gate . x),
 * through silu_mul_sg.
 */
void rec_ffn_rows(State& s, const model::Hparams& hp, const FfnRows& io,
                  const Mat& wg, const Mat& wu, const Mat& wd,
                  std::uint32_t ff, const Mat* sh_gate);

/**
 * Records a MoE layer over n token rows: the routed experts
 * (rec_moe_routed), then the shared expert (rec_ffn_rows) when the
 * model has one.
 * @param s The device state.
 * @param hp The model's hyperparameters.
 * @param lay The MoE layer.
 * @param io The rows and buffers.
 */
void rec_moe_rows(State& s, const model::Hparams& hp,
                  const model::TransformerModel::Layer& lay,
                  const FfnRows& io);

}  // namespace locus::backend::vkfwd
