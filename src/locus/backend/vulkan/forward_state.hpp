#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "iq_grids.h"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/backend/vulkan/limits.hpp"
#include "locus/backend/vulkan/q8_layout.hpp"
#include "locus/backend/vulkan/weight_pool.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/sys/mmap_file.hpp"

/**
 * Internal to the Vulkan backend: the per-device State and the kernel
 * recorders that the GPU transformer forwards share with the per-op
 * entry points (matvec_vulkan.cpp). Not a public API. The functions
 * declared here are defined in matvec_vulkan.cpp; their comments are
 * there.
 */
namespace locus::backend::vkf {

using vk::Kernel;
using vk::VulkanContext;

inline std::uint32_t fbits(float v) {
    return std::bit_cast<std::uint32_t>(v);
}

std::size_t weight_bytes(const Mat& w);
bool gpu_bytes_fit(std::uint64_t bytes);
bool gpu_weight_fits(const Mat& w);
bool gpu_weight_slices(const Mat& w);
Kernel matvec_kernel(const Mat& w);
Kernel batched_kernel(const Mat& w);
std::uint32_t w_off_units(const Mat& w, std::uint64_t bytes);

using WeightPool = WeightPoolT<VulkanContext::Buffer>;

/** One State per Vulkan device (i#573), up to this many devices. */
constexpr int kMaxDevices = 8;

/**
 * Process-lifetime GPU state: one context, a weight pager for
 * weights and norm vectors (keyed by their mmap pointers, stable
 * for the model's lifetime), grow-only activation scratch, and
 * the GPU-mapped KV pools handed to PagedKvCache.
 *
 * Single-threaded by contract: ops are called only from the
 * engine/model thread.
 */
struct State {
    VulkanContext ctx;
    /** The device index this State runs on. */
    int device = 0;
    WeightPool pool;
    /**
     * A KV pool: the host-mapped buffer the cache's pointer is, and on
     * a split_memory device a device-local mirror the kernels bind
     * instead (i#1687). With a mirror the GPU holds the current
     * contents; the host copy is current only for the ranges pulled.
     */
    struct KvPool {
        VulkanContext::Buffer host;
        VulkanContext::Buffer mirror;
        std::size_t bytes = 0;
        /** @returns The buffer kernels bind. */
        VulkanContext::Buffer bind() const {
            return mirror.impl != nullptr ? mirror : host;
        }
    };
    std::unordered_map<const void*, KvPool> kv_pools;
    VulkanKvStats kv_stats;
    /** vulkan_kv_mirror_reserve: the next caches' model's weights. */
    std::uint64_t kv_weight_reserve = 0;
    /** --prefill-f16: matmuls take their f16-staging variants. */
    bool prefill_f16 = false;
    /** Per-model GPU-routing verdict (memory fit), decided once. */
    std::unordered_map<const void*, bool> moe_gpu_fits;
    /** vulkan_moe_misfit_for_test: every model's experts misfit. */
    bool moe_misfit_for_test = false;

    explicit State(int d);
    ~State();

    /**
     * Destroys every GPU buffer this owns (weight pool, activation and
     * chunk scratch, buffers retired mid-batch, the IQ grid tables,
     * and with kv the KV pools), leaving ctx untouched. A reset between
     * models keeps the KV pools: each belongs to a live cache, which
     * frees it (i#428), so a cache that outlives the reset still owns a
     * valid pool and cannot free a newer one at the same address
     * (i#445). ~State frees them too, before ctx destroys the VkDevice.
     */
    void free_buffers(bool kv = true);

    /**
     * Frees kp's device-local mirror, if any, and gives its bytes back
     * to a bounded weight budget (i#1687). The caller pulls first when
     * the host copy must stay current.
     */
    void drop_kv_mirror(KvPool& kp);

    /** Image-model attention (vulkan_attention): Q, per-head K, per-head
     *  V^T, scores and output. Scratch rewritten every call, never in
     *  the weight pool. */
    VulkanContext::Buffer img_q{}, img_k{}, img_v{}, img_s{}, img_o{};
    std::size_t img_q_n = 0, img_k_n = 0, img_v_n = 0, img_s_n = 0,
                img_o_n = 0;
    /** VulkanSeq's activation slots, and its per-batch copies of
     *  biases and norm weights (scratch). */
    VulkanContext::Buffer seq[VulkanSeq::kSlots]{}, seq_consts{};
    std::size_t seq_n[VulkanSeq::kSlots]{}, seq_consts_n = 0;
    /** conv2d_vulkan's input and output (scratch). */
    VulkanContext::Buffer conv_in{}, conv_out{};
    std::size_t conv_in_n = 0, conv_out_n = 0;

    /** kolibri1's post norms (i#714): the residual saved across a
     *  normed branch, and zeros to clear the stream with. */
    VulkanContext::Buffer res{}, zeros{};
    std::size_t res_n = 0, zeros_n = 0;

    /** Activation buffers, sized on first use per model dims. */
    VulkanContext::Buffer x{}, xb{}, q{}, gate{}, up{}, attout{},
        att{}, logits{}, table{}, ones{}, kv_a{}, q_abs{},
        latent{}, q_a{}, router{}, route{}, attn_part{}, attn_round{};
    std::size_t x_n = 0, xb_n = 0, q_n = 0, gate_n = 0, up_n = 0,
                attout_n = 0, att_n = 0, logits_n = 0,
                table_n = 0, ones_n = 0, kv_a_n = 0, q_abs_n = 0,
                latent_n = 0, q_a_n = 0, router_n = 0, route_n = 0,
                attn_part_n = 0, attn_round_n = 0;

    /**
     * Uploads the first w.rows rows of weight matrix w, keyed by
     * w.data. Q8_0 rows go up in the split GPU layout
     * (q8_layout.hpp), other types as stored.
     */
    VulkanContext::Buffer upload_w(const Mat& w) {
        return upload_rows(w.data, w, weight_bytes(w));
    }

    /**
     * Uploads same-width Q8_0 matrices stacked by rows (each row in
     * the split GPU layout) as one buffer, keyed three bytes into the
     * first one's tensor (upload_kb_t and upload_f32 own +1 and +2).
     * Matrix i starts at the sum of the earlier weight_bytes.
     */
    VulkanContext::Buffer upload_cat(std::span<const Mat* const> ms) {
        std::uint64_t total = 0;
        for (const Mat* w : ms) {
            total += weight_bytes(*w);
        }
        const std::size_t n = static_cast<std::size_t>(total);
        const std::size_t alloc = vk::gpu_alloc_bytes(n);
        return pool.acquire(
            static_cast<const std::byte*>(ms[0]->data) + 3, alloc,
            [&](VulkanContext::Buffer b) {
                auto* dst = static_cast<std::byte*>(ctx.mapped(b));
                for (const Mat* w : ms) {
                    vk::q8_0_split_rows(
                        static_cast<const std::byte*>(w->data), dst,
                        w->rows, w->cols);
                    dst += weight_bytes(*w);
                }
                std::memset(dst, 0, alloc - n);
            });
    }

    /**
     * Uploads exactly `bytes` of w's rows from w.data under pool key
     * `key`, repacking whole Q8_0 rows, into a gpu_alloc_bytes(bytes)
     * buffer with the tail zeroed. Rows stored as the GPU reads them
     * (every type but Q8_0) of at least kImportMin bytes, inside a
     * model file's mapping, are imported in place instead where the
     * device can (#317): the mmap'd weights are not copied. Only
     * tensors whose size is already a multiple of 16 import, so an
     * imported buffer is exactly the tensor, with no padding tail that
     * would hold the next tensor's bytes instead of zeros. The unmap
     * hook drops imports before their mapping goes away.
     */
    VulkanContext::Buffer upload_rows(const void* key, const Mat& w,
                                      std::uint64_t bytes) {
        const std::size_t n = static_cast<std::size_t>(bytes);
        const std::size_t alloc = vk::gpu_alloc_bytes(n);
        constexpr std::size_t kImportMin = std::size_t{64} << 10;
        if (w.type != gguf::TensorType::kQ8_0 && n >= kImportMin &&
            alloc == n && ctx.host_import() &&
            sys::in_file_mapping(w.data, n)) {
            auto b = pool.acquire_external(
                key, w.data, [&]() -> std::optional<VulkanContext::Buffer> {
                    auto ib = ctx.import_host(w.data, alloc, n);
                    if (ib.impl == nullptr) {
                        return std::nullopt;
                    }
                    return ib;
                });
            if (b) {
                return *b;
            }
        }
        return pool.acquire(
            key, alloc,
            [&](VulkanContext::Buffer b) {
                const auto* src = static_cast<const std::byte*>(w.data);
                auto* dst = static_cast<std::byte*>(ctx.mapped(b));
                if (w.type == gguf::TensorType::kQ8_0) {
                    const std::size_t row_bytes = (w.cols / 32) * 34;
                    vk::q8_0_split_rows(src, dst, n / row_bytes, w.cols);
                } else {
                    std::memcpy(dst, src, n);
                }
                std::memset(dst + n, 0, alloc - n);
            },
            w.data);
    }

    VulkanContext::Buffer upload(const void* ptr,
                                 std::size_t bytes) {
        return upload_keyed(ptr, ptr, bytes);
    }

    /**
     * Uploads exactly `bytes` from src into a pooled buffer keyed by
     * `key`, allocated gpu_alloc_bytes(bytes) with the tail zeroed
     * (never reads past the tensor on the host or the buffer on the
     * GPU).
     */
    VulkanContext::Buffer upload_keyed(const void* key, const void* src,
                                       std::size_t bytes) {
        const std::size_t alloc = vk::gpu_alloc_bytes(bytes);
        return pool.acquire(key, alloc, [&](VulkanContext::Buffer b) {
            auto* dst = static_cast<std::byte*>(ctx.mapped(b));
            std::memcpy(dst, src, bytes);
            std::memset(dst + bytes, 0, alloc - bytes);
        });
    }

    /**
     * Uploads w dequantized to F32 (any CPU-supported type), keyed
     * apart from w.data (upload_w's key for the same matrix as
     * stored) -- like upload_kb_t's +1 key.
     */
    VulkanContext::Buffer upload_f32(const Mat& w) {
        const std::size_t bytes =
            static_cast<std::size_t>(w.rows) * w.cols * 4;
        return pool.acquire(
            static_cast<const std::byte*>(w.data) + 2, bytes,
            [&](VulkanContext::Buffer b) {
                std::vector<float> host(
                    static_cast<std::size_t>(w.rows) * w.cols);
                for (std::uint32_t r = 0; r < w.rows; ++r) {
                    dequant_row(
                        w, r,
                        {host.data() +
                             static_cast<std::size_t>(r) * w.cols,
                         w.cols});
                }
                ctx.write_buffer(
                    b, std::as_bytes(
                           std::span<const float>(host)));
            });
    }

    /**
     * Uploads MLA's fused wkv_b dequantized to F32 with each head's
     * W_uk block transposed to rank x nope (row-major), so the
     * batched absorption q_abs = W_uk^T q_nope is a plain matmul.
     * Keyed one byte into the tensor: no weight starts there, and
     * upload_f32 already owns the tensor's own address.
     */
    VulkanContext::Buffer upload_kb_t(const Mat& w, std::uint32_t heads,
                                      std::uint32_t nope, std::uint32_t vd,
                                      std::uint32_t rank) {
        const std::size_t n =
            static_cast<std::size_t>(heads) * rank * nope;
        return pool.acquire(
            static_cast<const std::byte*>(w.data) + 1, n * 4,
            [&](VulkanContext::Buffer b) {
                std::vector<float> host(n);
                std::vector<float> row(rank);
                for (std::uint32_t h = 0; h < heads; ++h) {
                    for (std::uint32_t j = 0; j < nope; ++j) {
                        dequant_row(w, h * (nope + vd) + j, row);
                        for (std::uint32_t i = 0; i < rank; ++i) {
                            host[(static_cast<std::size_t>(h) * rank +
                                  i) * nope + j] = row[i];
                        }
                    }
                }
                ctx.write_buffer(
                    b, std::as_bytes(std::span<const float>(host)));
            });
    }

    /** Scratch for the batched (prefill) forward, per chunk. */
    enum Chunk {
        kCX,       // residual rows, n x n_embd
        kCXb,      // normed rows
        kCQ,       // queries
        kCK,       // llama: roped K rows before the pool scatter
        kCV,
        kCGate,    // FFN gate (routed: one row per token, slot)
        kCUp,
        kCAttOut,  // attention output rows (wo input)
        kCAtt,     // attention scores, n x heads x n_pos
        kCQa,      // MLA: q_a rows (q_lora_rank > 0)
        kCKva,     // MLA: kv_a rows, normed + roped in place
        kCQAbs,    // MLA: absorbed queries, n x heads x rank
        kCLat,     // MLA: attention latents, n x heads x rank
        kCRouter,  // MoE: logits + selection scratch, n x 2E
        kCRoute,   // MoE: ids + weights, n x 2k
        kCIds,     // MoE: per-expert pair lists (moe_group)
        kCDown,    // MoE: routed down outputs, n*k x n_embd
        kCLogits,
        kCSplit,   // split-K partial planes (decode attention)
        kCRes,     // kolibri1: the residual rows saved across a branch
        kChunkCount_
    };
    VulkanContext::Buffer chunk[kChunkCount_]{};
    std::size_t chunk_n[kChunkCount_]{};

    /** vulkan_forward_multi: one block table per sequence. */
    static constexpr std::size_t kMultiMax = 8;
    VulkanContext::Buffer mtable[kMultiMax]{};
    std::size_t mtable_n[kMultiMax]{};

    /** @returns Chunk buffer c, grown to at least n_floats. */
    VulkanContext::Buffer chunk_buf(Chunk c, std::size_t n_floats) {
        grow(chunk[c], chunk_n[c], std::max<std::size_t>(n_floats, 1));
        return chunk[c];
    }

    /**
     * Grows scratch buffer b to n_floats. The old buffer is retired,
     * not destroyed: dispatches already recorded in the open batch
     * may still reference it (e.g. a later, larger split-K plane in
     * the same batch). end_batch() frees retired buffers.
     */
    void grow(VulkanContext::Buffer& b, std::size_t& cap,
              std::size_t n_floats) {
        if (n_floats > cap) {
            // Allocate first: when it throws (the device is out of
            // memory), b and cap still name the live old buffer. Retired
            // before the allocation, the old one was freed by the
            // abandoned batch while b kept it, and the next grow retired
            // it again: a double free (i#976).
            VulkanContext::Buffer nb = ctx.create_buffer(n_floats * 4);
            if (cap != 0) {
                retired.push_back(b);
            }
            b = nb;
            cap = n_floats;
        }
    }

    std::vector<VulkanContext::Buffer> retired;

    /**
     * Drops the open batch unsubmitted and releases what it pinned,
     * as end_batch would (an exception escaped mid-forward).
     */
    void abandon_batch() {
        ctx.abandon_batch();
        pool.on_batch_end();
        for (auto b : retired) {
            ctx.destroy_buffer(b);
        }
        retired.clear();
    }

    /**
     * Abandons the batch still open when the scope unwinds, so an
     * exception escaping a forward never leaves a batch open with its
     * weights pinned (on_unmap would then abort when the model
     * unloads). A no-op once end_batch has run.
     */
    struct BatchScope {
        State& s;
        explicit BatchScope(State& st) : s(st) {}
        BatchScope(const BatchScope&) = delete;
        BatchScope& operator=(const BatchScope&) = delete;
        ~BatchScope() {
            if (s.ctx.batch_open()) {
                s.abandon_batch();
            }
        }
    };

    /** Submits the open batch, then releases what it no longer needs. */
    void end_batch() {
        ctx.end_batch();
        pool.on_batch_end();
        for (auto b : retired) {
            ctx.destroy_buffer(b);
        }
        retired.clear();
    }

    // IQ grid+signs tables (SSBO 3), uploaded once: the grid then
    // ksigns_iq2xs (128 B) at the grid's end. iq2xxs_grid is 2048 B
    // (256 u64), iq3xxs_grid is 1024 B (256 u32).
    VulkanContext::Buffer iq2xxs_tbl{}, iq3xxs_tbl{}, iq2s_tbl{};
    bool iq2xxs_tbl_ready = false, iq3xxs_tbl_ready = false,
         iq2s_tbl_ready = false;

    template <typename Grid>
    VulkanContext::Buffer grid_table(VulkanContext::Buffer& buf,
                                     bool& ready, const Grid& grid) {
        if (!ready) {
            const std::size_t gsz = sizeof(grid);
            const std::size_t ssz = sizeof(::ksigns_iq2xs);
            buf = ctx.create_buffer(gsz + ssz, MemKind::kTable);
            auto* p = static_cast<std::byte*>(ctx.mapped(buf));
            std::memcpy(p, &grid[0], gsz);
            std::memcpy(p + gsz, ::ksigns_iq2xs, ssz);
            ready = true;
        }
        return buf;
    }

    /** The extra SSBO an IQ kernel binds (grid+signs), or null. */
    VulkanContext::Buffer grid_for(Kernel k) {
        if (k == Kernel::kMatvecIQ2_XXS || k == Kernel::kMatvecIQ2_XXSB ||
            k == Kernel::kMatmulIQ2_XXS || k == Kernel::kMatmulIQ2_XXSId) {
            return grid_table(iq2xxs_tbl, iq2xxs_tbl_ready,
                              ::iq2xxs_grid);
        }
        if (k == Kernel::kMatvecIQ2_S || k == Kernel::kMatvecIQ2_SB ||
            k == Kernel::kMatmulIQ2_S || k == Kernel::kMatmulIQ2_SId) {
            // The grid alone is read (signs are inline); grid_table
            // appends ksigns_iq2xs regardless.
            return grid_table(iq2s_tbl, iq2s_tbl_ready, ::iq2s_grid);
        }
        if (k == Kernel::kMatvecIQ3_XXS) {
            return grid_table(iq3xxs_tbl, iq3xxs_tbl_ready,
                              ::iq3xxs_grid);
        }
        return {};
    }

    /** Rope divisor buffer: factors when scaled, else 1.0s. */
    VulkanContext::Buffer rope_divisors(
        std::span<const float> factors, std::uint32_t half_dim) {
        if (!factors.empty()) {
            return upload(factors.data(), factors.size() * 4);
        }
        if (half_dim > ones_n) {
            if (ones_n != 0) {
                ctx.destroy_buffer(ones);
            }
            ones = ctx.create_buffer(half_dim * 4, MemKind::kTable);
            auto* p = static_cast<float*>(ctx.mapped(ones));
            for (std::uint32_t i = 0; i < half_dim; ++i) {
                p[i] = 1.0f;
            }
            ones_n = half_dim;
        }
        return ones;
    }
};

/**
 * A device's state lock: recursive, and counting per thread which
 * devices that thread holds, so the paths that reach another device's
 * State (vulkan_free_kv, on_unmap) can see whether taking its lock
 * could cross with a thread doing the same the other way round (i#620).
 */
class DeviceMutex {
  public:
    void lock() {
        mu_.lock();
        ++held()[index()];
    }
    void unlock() {
        --held()[index()];
        mu_.unlock();
    }

    /** @returns Whether the calling thread holds a device lock other
     *  than device d's. */
    static bool holds_other(int d) {
        for (int e = 0; e < kMaxDevices; ++e) {
            if (e != d && held()[e] > 0) return true;
        }
        return false;
    }

  private:
    static int* held() {
        thread_local int h[kMaxDevices] = {};
        return h;
    }
    int index() const;
    std::recursive_mutex mu_;
};

State& state();
DeviceMutex& state_mu();
void check_pool_device(const void* p);

void dispatch_rows(VulkanContext& ctx, Kernel k,
                   std::span<const VulkanContext::Buffer> bufs,
                   std::span<const std::uint32_t> push, std::uint32_t rows,
                   std::uint32_t gy = 1);
void rec_matvec(State& s, const Mat& w, VulkanContext::Buffer x,
                VulkanContext::Buffer out,
                std::uint32_t out_offset, bool accumulate,
                std::uint64_t w_byte_off = 0,
                std::uint32_t x_off = 0, float scale = 1.0f,
                VulkanContext::Buffer* whole = nullptr);
bool seg_ok(std::span<const Mat* const> ms);

/**
 * Epilogue rope for rec_matvec_seg (matvec_q8_0.comp SEGMENTS): rows
 * of ms[0] (seg 0) and ms[1] (seg 1) are heads of hs rows whose rd
 * rows from ro on rotate at pos, rope.comp style. rd 0 = no rope;
 * hs, ro and rd must be even.
 */
struct SegRope {
    std::uint32_t hs0 = 1, ro0 = 0, rd0 = 0;
    std::uint32_t hs1 = 1, ro1 = 0, rd1 = 0;
    std::uint32_t pos = 0;
    std::uint32_t base_bits = 0, fs_bits = 0, lo_bits = 0, hi_bits = 0;
    VulkanContext::Buffer divisors{};
};

void rec_matvec_seg(State& s, std::span<const Mat* const> ms,
                    VulkanContext::Buffer x, VulkanContext::Buffer out,
                    std::uint32_t out_off, VulkanContext::Buffer out2,
                    std::uint32_t off1, std::uint32_t off2,
                    const SegRope& rope = {});
std::size_t q4k_seg_count(const Mat& q, const Mat& k, const Mat& v);
void rec_matvec_q4k_seg(State& s, std::span<const Mat* const> ms,
                        VulkanContext::Buffer x, VulkanContext::Buffer out,
                        std::uint32_t out_off, VulkanContext::Buffer out2,
                        std::uint32_t off1, std::uint32_t off2,
                        const SegRope& rope = {});

/** Batched matvec mode bits (matvec*.comp, -DBATCHED). */
constexpr std::uint32_t kRouteIds = 1;  // slot -> route[slot] id
constexpr std::uint32_t kSlotSum = 2;   // weighted sum of slots

void rec_matvec_b(State& s, const Mat& w, VulkanContext::Buffer wb,
                  VulkanContext::Buffer x, VulkanContext::Buffer out,
                  std::uint32_t out_offset, bool accumulate,
                  std::uint64_t w_byte_off, std::uint32_t x_off,
                  std::uint64_t w_stride_bytes, std::uint32_t x_stride,
                  std::uint32_t out_stride, std::uint32_t slots,
                  std::uint32_t mode, VulkanContext::Buffer route,
                  std::uint32_t row_stride = 0);

/** Token rows up to which a batched forward takes matvec-style
 * kernels (matvec_q8_0_n.comp NT; MoE pair matvecs) over matmuls. */
constexpr std::uint32_t kSmallBatch = 8;

/** matmul.comp tile sizes: weight rows and tokens per workgroup
 * (the MOE_ID variant's token tile is narrower). */
constexpr std::uint32_t kMatmulRows = VulkanContext::kMatmulTileRows;
constexpr std::uint32_t kMatmulToks = VulkanContext::kMatmulTileToks;
constexpr std::uint32_t kMatmulToksId = VulkanContext::kMatmulTileToks;

Kernel matmul_id_kernel(const Mat& w);
Kernel small_batch_kernel(const Mat& w, std::uint32_t n_tok);
Kernel q8n_variant(const VulkanContext& ctx, Kernel k, std::uint32_t n);

/** Token-row layout of one prefill matmul operand set. */
struct MatmulRows {
    std::uint32_t n_tok;
    std::uint32_t x_off = 0, x_stride = 0;
    std::uint32_t out_off = 0, out_stride = 0;
    /** Batches (MLA heads): each shifts W / X / out by these. */
    std::uint32_t n_batch = 1;
    std::uint64_t w_bstride_bytes = 0;
    std::uint32_t x_bstride = 0, out_bstride = 0;
    /** Batches sharing one weight slice (W moves every w_bdiv). */
    std::uint32_t w_bdiv = 1;
    /** Two-level token rows (GQA): token t is (t / div, t % div),
     * the inner index stepping X / out by these. */
    std::uint32_t div = 1, x_inner = 0, out_inner = 0;
};

void rec_matmul(State& s, const Mat& w, VulkanContext::Buffer wb,
                VulkanContext::Buffer x, VulkanContext::Buffer out,
                const MatmulRows& r, bool accumulate,
                std::uint64_t w_byte_off = 0, float scale = 1.0f);
void rec_bias(State& s, std::span<const float> bias,
              VulkanContext::Buffer out, std::uint32_t out_off);
void rec_kv_scatter(State& s, bool f16,
                    std::span<const VulkanContext::Buffer> bufs,
                    std::span<const std::uint32_t, 10> p,
                    std::uint32_t rows, std::uint32_t planes);
std::uint32_t moe_tiles_max(std::uint32_t n_tok, std::uint32_t k,
                            std::uint32_t n_expert);
void rec_matmul_id(State& s, const Mat& w, VulkanContext::Buffer wb,
                   VulkanContext::Buffer x, VulkanContext::Buffer out,
                   VulkanContext::Buffer ids, std::uint32_t n_tok,
                   std::uint32_t k, std::uint32_t n_expert,
                   std::uint64_t expert_bytes, std::uint32_t x_stride,
                   std::uint32_t x_div, std::uint32_t out_stride);

/** The paged KV pool as a matmul weight operand. */
struct PagedPool {
    VulkanContext::Buffer pool, table;
    std::uint32_t block_tokens, block_stride, row_w;
    /** F16 pool (opt-in, #105): same layout, halves for floats. */
    bool f16 = false;
};

std::uint32_t attn_block(std::uint32_t n, std::uint32_t heads,
                         std::uint32_t n_pos,
                         std::uint64_t limit_bytes = UINT64_MAX);
std::uint32_t stride_groups(const VulkanContext& ctx, std::uint64_t groups,
                            std::uint32_t cap = 65535);
void rec_attn_gqa(State& s, const PagedPool& pp, VulkanContext::Buffer q,
                  VulkanContext::Buffer scores, VulkanContext::Buffer out,
                  std::uint32_t n, std::uint32_t base, std::uint32_t heads,
                  std::uint32_t group, std::uint32_t hd, std::uint32_t q_dim,
                  std::uint32_t layer_off, std::uint32_t v_offset,
                  std::uint32_t window = 0);
void rec_attn_mla(State& s, const PagedPool& pp, VulkanContext::Buffer q,
                  VulkanContext::Buffer q_abs, VulkanContext::Buffer scores,
                  VulkanContext::Buffer lat, std::uint32_t n,
                  std::uint32_t base, std::uint32_t heads, std::uint32_t rank,
                  std::uint32_t nope, std::uint32_t rope_d,
                  std::uint32_t layer_off, float kq_scale);

int batch_invariant_state();

}  // namespace locus::backend::vkf
