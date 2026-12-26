#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/backend/gpu_metrics.hpp"

namespace locus::backend::vk {

/** Compute kernels compiled into the binary as SPIR-V. */
enum class Kernel {
    kMatvecF32,
    kMatvecF16,
    kMatvecQ8_0,
    kMatvecQ4_0,
    kMatvecQ5_0,
    kMatvecQ4_K,
    kMatvecQ5_K,
    kMatvecQ6_K,
    kMatvecQ2_K,
    kMatvecIQ2_XXS,
    kMatvecIQ3_XXS,
    kMatvecIQ4_XS,
    kMatvecT,
    kRmsNorm,
    kRope,
    kSiluMul,
    kAttnPagedQ,
    kKvStoreQ,
    /** Batched (-DBATCHED) matvecs: one dispatch, several matrices. */
    kMatvecF32B,
    kMatvecF16B,
    kMatvecQ8_0B,
    kMoeRoute,
    /** Prefill (batched forward over a chunk of tokens). */
    kMatmulQ8_0,
    kMatmulF32,
    kMatmulQ8_0Id,
    kKvScatter,
    kMoeGroup,
    kMoeCombine,
    /** -DBATCHED variants: workgroup y = token row of the chunk. */
    kRmsNormB,
    kRopeB,
    kMoeRouteB,
    /** Attention as matmuls: W read from the paged KV pool. */
    kMatmulPagedF32,
    kMatmulPagedTF32,
    kAttnSoftmax,
    kSumSplits,
    kMatvecTQ8,
    /** Fused SwiGLU Q8_0 matvecs: silu(W x) * (WU x). */
    kMatvecQ8_0Glu,
    kMatvecQ8_0GluB,
    /** Decode (one query token) flash attention and its merge. */
    kAttnDecode,
    kAttnCombine,
    /** Q8_0 matvec over stacked matrices, rows to two outputs. */
    kMatvecQ8_0Seg,
    /** MoE batched matvecs with the shared experts as extra work. */
    kMatvecQ8_0ShB,
    kMatvecQ8_0GluShB,
    /** attn_decode reading each K/V row once for a head group. */
    kAttnDecodeGrp,
    /** Prefill matmuls with f16 operand staging (--prefill-f16). */
    kMatmulQ8_0H,
    kMatmulF32H,
    kMatmulQ8_0IdH,
    kMatmulPagedF32H,
    kMatmulPagedTF32H,
    /** Q8_0 matvec over a short batch of token rows (<= 8). */
    kMatvecQ8_0N,
    /** Short-batch routed MoE: (token, expert) pair matvecs. */
    kMatvecQ8_0P,
    kMatvecQ8_0GluP,
    /** The same for Q4_K / Q6_K experts (i#623; Q6_K down only). */
    kMatvecQ4_KP,
    kMatvecQ4_KGluP,
    kMatvecQ6_KP,
    /** F32 counterpart of kMatvecQ8_0N. */
    kMatvecF32N,
    /** F16 KV pool (opt-in, #105) readers / writer. */
    kMatmulPagedF16,
    kMatmulPagedTF16,
    kAttnDecodeF16,
    kKvScatterF16,
    kAttnDecodeGrpF16,
    /** NEOX-pair rope (Qwen2 / Qwen3): decode and prefill rows. */
    kRopeNeox,
    kRopeNeoxB,
    /** Batched (route-id / slot-sum) Q4_K and Q6_K matvecs. */
    kMatvecQ4_KB,
    kMatvecQ6_KB,
    /** K-quant prefill matmuls (dense and MoE expert-id). */
    kMatmulQ4_K,
    kMatmulQ6_K,
    kMatmulQ4_KId,
    kMatmulQ6_KId,
    /** silu_mul scaled per row by sigmoid(logit) (qwen2moe's gated
     * shared expert). */
    kSiluMulSg,
    /** Neural-codec decoder ops (generative media): 1D convolution,
     * its transpose (upsample), and the SNAC Snake activation. */
    kConv1d,
    kConv1dTranspose,
    kSnake1d,
    /** Fused routed gate / up / silu over Q4_K experts. */
    kMatvecQ4_KGluB,
    /** 2D convolution for the image VQ decoder (i#222). */
    kConv2d,
    /** attn_decode_grp with 8 heads per workgroup (GQA group <= 8). */
    kAttnDecodeGrp8,
    kAttnDecodeGrp8F16,
    /** matvec_f16 with -DBF16: bfloat16 weights (Janus-Pro, i#247). */
    kMatvecBF16,
    kMatvecBF16B,
    /** matvec_q8_0_n over F16 / BF16 rows (i#267); the N2 builds
     * take at most 2 tokens, with a lighter token loop. */
    kMatvecF16N,
    kMatvecBF16N,
    kMatvecF16N2,
    kMatvecBF16N2,
    /** Plain float copy between buffer offsets (copy.comp, i#267). */
    kCopy,
    /** Per-head q / k RMS norm and rope in one dispatch (qwen3). */
    kQkNormRope,
    /** matvec_q4_k over q / k / v from separate buffers (SEGMENTS). */
    kMatvecQ4_KSeg,
    /** Bias added to each of n rows (bias_rows.comp: prefill q/k/v). */
    kBiasRows,
    /** Prefill matmuls over Q5_0 weights (matmul.comp TYPE_Q5_0). */
    kMatmulQ5_0,
    kMatmulQ5_0Id,
    /** Batched (MoE slot) matvec over Q5_0 weights. */
    kMatvecQ5_0B,
    /** Prefill matmul and batched matvec over Q4_0 weights (matmul.comp
     *  TYPE_Q4_0, matvec_q5_0.comp TYPE_Q4_0; i#1595). */
    kMatmulQ4_0,
    kMatvecQ4_0B,
    /** Prefill matmuls over F16 / BF16 weights (matmul.comp TYPE_F16,
     *  TYPE_BF16). */
    kMatmulF16,
    kMatmulBF16,
    /** FLUX ops (i#372): modulated LayerNorm, per-head RMS norm plus
     *  table RoPE, per-head planes for attention, gated residual and
     *  tanh GELU. */
    kLnMod,
    kHeadNormRope,
    kHeadSplit,
    kGatedAdd,
    kGeluTanh,
    /** The Janus tower's exact GELU and affine LayerNorm. */
    kGeluErf,
    /** FLUX.2's feed-forward gate: silu(x) * y (i#1517). */
    kSwiglu,
    kLayerNorm,
    /** Ideogram 4.6 (i#1556): an RMS norm times m, plus m; and the
     *  per-head RMS norm with rotate-half RoPE. */
    kRmsMod,
    kHeadNormRopeHalf,
    /** conv2d as a tiled implicit GEMM (groups == 1). */
    kConv2dGemm,
    /** matvec_q8_0_n with SwiGLU: gate, up and silu_mul in one. */
    kMatvecQ8_0NGlu,
    /** The two above without the dead-plane guards (i#471). */
    kMatvecQ8_0NNg,
    kMatvecQ8_0NGluNg,
    /** The NT 2 builds of matvec_q8_0_n / _glu (#432), for n <= 2. */
    kMatvecQ8_0N2,
    kMatvecQ8_0N2Glu,
    /** The NT 1 builds (i#511): a lone sequence, matvec_q8_0's loop. */
    kMatvecQ8_0N1,
    kMatvecQ8_0N1Glu,
    /** matvec_q8_0_n over Q4_K / Q6_K rows (matvec_k_n.comp, #436);
     * the N2 builds for n <= 2. */
    kMatvecQ4_KN,
    kMatvecQ4_KN2,
    kMatvecQ6_KN,
    kMatvecQ6_KN2,
    /** matvec_q4_k_n with SwiGLU, NT 8 and NT 2. */
    kMatvecQ4_KNGlu,
    kMatvecQ4_KN2Glu,
    /** The NT 4 builds of matvec_q8_0_n / _glu (#516), for n = 3, 4. */
    kMatvecQ8_0N4,
    kMatvecQ8_0N4Glu,
    /** The NT 4 builds of matvec_k_n (#541), for n = 3 or 4. */
    kMatvecQ4_KN4,
    kMatvecQ4_KN4Glu,
    kMatvecQ6_KN4,
    /** Unmasked multi-head attention in one pass (flash_attn.comp,
     *  i#640): the image transformers' joint attention. */
    kFlashAttn,
    /** One token's Q4_K gate, up and silu_mul in one dispatch (i#688). */
    kMatvecQ4_KGlu,
    /** attn_combine's round merge: one partial per round of blocks
     *  (attn_combine_part, i#116). */
    kAttnCombinePart,
    /** Q3_K and IQ2_S matvecs, and batched (MoE slot) Q3_K, IQ2_S and
     *  IQ2_XXS (i#718). */
    kMatvecQ3_K,
    kMatvecIQ2_S,
    kMatvecQ3_KB,
    kMatvecIQ2_SB,
    kMatvecIQ2_XXSB,
    /** RMS norm added to a residual (rmsnorm.comp RESID): kolibri1's
     *  post-attention and post-FFN norms (i#714). */
    kRmsNormRes,
    /** Prefill matmuls (dense and expert-id) over Q3_K, Q5_K, IQ2_S
     *  and IQ2_XXS weights (matmul.comp, i#729). */
    kMatmulQ3_K,
    kMatmulQ3_KId,
    kMatmulQ5_K,
    kMatmulQ5_KId,
    kMatmulIQ2_S,
    kMatmulIQ2_SId,
    kMatmulIQ2_XXS,
    kMatmulIQ2_XXSId,
    /** rmsnorm_res over a prefill chunk's rows (BATCHED, i#730). */
    kRmsNormResB,
    /** Expert-id prefill matmul over F32 experts (i#730). */
    kMatmulF32Id,
    /** One token's Q3_K gate, up and silu_mul, and the Q3_K q / k / v
     *  in one dispatch (matvec_q4_k.comp TYPE_Q3K, i#173). */
    kMatvecQ3_KGlu,
    kMatvecQ3_KSeg,
    /** kv_store_q over a prefill chunk's rows: one workgroup per (row,
     *  K / V), each row's block from the block table (i#1827). */
    kKvStoreQB,
    kCount_,
};

/**
 * Synchronous Vulkan compute context: one device, one compute
 * queue, one pipeline per Kernel, SPIR-V embedded at compile time
 * (a header per shader: glslangValidator --vn, or glslc -mfmt=c
 * wrapped by cmake/wrap_spv.cmake).
 *
 * Work is recorded in batches: begin_batch(), any number of
 * dispatch() calls (a memory barrier separates consecutive
 * dispatches, except where the driver serializes them anyway --
 * see serial_dispatch()), end_batch() submits once and waits. The full GPU
 * forward records one batch per token, which is what makes the
 * backend usable -- a submit per op was ~20x slower.
 *
 * Buffers are host-visible and coherent; on Apple unified memory
 * that is also the device-fast path. Only available when the
 * build found the Vulkan SDK and a shader compiler
 * (LOCUS_HAS_VULKAN_KERNELS); otherwise construction throws
 * std::runtime_error.
 */
class VulkanContext {
  public:
    /** @returns true when built with kernels and a device exists. */
    static bool available();

    /**
     * @returns Whether `device` (as the constructor takes it) opens:
     *     the constructor's instance, device, queue and feature steps,
     *     with no pipeline built, so no shader is compiled. A driver
     *     that fails only on a pipeline passes here and throws at
     *     construction.
     */
    static bool probe(int device = -1);

    /**
     * Per-process batch timing, collected when LOCUS_VK_PROFILE is
     * set (GPU time via timestamp queries). host_ms covers
     * begin_batch .. end_batch on the CPU (recording plus any host
     * work between), wait_ms the submit + vkQueueWaitIdle, gpu_ms
     * the device time between the batch's first and last command.
     * With LOCUS_VK_PROFILE=2, kernel_ms splits that per kernel (a
     * timestamp after each dispatch, which the inter-dispatch
     * barrier serializes; costs host time on some drivers).
     */
    struct Profile {
        std::uint64_t tokens = 0;
        std::uint64_t batches = 0;
        std::uint64_t dispatches = 0;
        double host_ms = 0.0;
        double wait_ms = 0.0;
        double gpu_ms = 0.0;
        double kernel_ms[static_cast<int>(Kernel::kCount_)] = {};
        std::uint64_t kernel_n[static_cast<int>(Kernel::kCount_)] =
            {};
    };

    /**
     * Workgroup count covering `rows` output rows of a matvec kernel
     * (kMatvec*, not kMatvecT): row-parallel kernels map 4 rows to a
     * workgroup, the older one-thread-per-row kernels 64.
     *
     * @returns The X group count to pass to dispatch().
     */
    static std::uint32_t matvec_groups(Kernel k, std::uint32_t rows);

    /**
     * The x and z group counts covering `rows` rows of a matvec kernel
     * (i#1770). Within the device's x limit it is {matvec_groups, 1},
     * the grid as before; past it the row groups run as z slices of
     * row_groups_z() groups each (a 262,144-token head needs 65536
     * groups, one past V3D's and llvmpipe's limit).
     *
     * @returns {x, z} for dispatch(); the kernel's y stays the caller's.
     */
    std::array<std::uint32_t, 2> matvec_grid(Kernel k,
                                             std::uint32_t rows) const;

    /**
     * The row groups of one z slice: the matvec shaders' specialization
     * constant ROW_GROUPS_Z, min(32768, the device's x limit), set when
     * the pipelines are built.
     * @returns The groups per slice.
     */
    std::uint32_t row_groups_z() const;

    /**
     * Sets row_groups_z() for every context built after the call, so a
     * test reaches the z slices with a small head; 0 restores the
     * default.
     * @param n The groups per slice (at most the device's x limit).
     */
    static void set_row_groups_z_for_test(std::uint32_t n);

    /**
     * The device's maxComputeWorkGroupCount on x, y and z (65535 each
     * on V3D and llvmpipe; x is 2^31 - 1 on NVIDIA), or the lower test
     * limits of set_max_groups_for_test. dispatch() refuses a grid past
     * them (i#1685).
     * @returns {x, y, z}.
     */
    std::array<std::uint32_t, 3> max_groups() const;

    /**
     * Lowers the group limits for tests, each to at most the device's;
     * {0, 0, 0} restores the device's. row_groups_z() is fixed when the
     * pipelines are built: an x limit below it makes matvec_grid's
     * slices too wide, so set set_row_groups_z_for_test first.
     * @param lim The limits on x, y and z.
     */
    void set_max_groups_for_test(std::array<std::uint32_t, 3> lim);

    /**
     * The device's maxStorageBufferRange: the most bytes one storage
     * buffer binding may cover (1 GiB on V3D, 128 MiB on llvmpipe), or
     * the lower test limit of set_max_storage_range_for_test. A
     * uint32_t in Vulkan, so a buffer within it also keeps every byte
     * offset under 2^32 (i#1673).
     * @returns The limit in bytes.
     */
    std::uint64_t max_storage_range() const;

    /**
     * Lowers max_storage_range() for tests, to at most the device's; 0
     * restores the device's.
     * @param bytes The limit.
     */
    void set_max_storage_range_for_test(std::uint64_t bytes);

    /**
     * The most workgroups one V3D job of kernel `name` may run: on V3D a
     * larger grid is recorded as several dispatches (i#682: the kernel's
     * v3d driver can reset a long job and drop its last workgroups).
     * LOCUS_VK_SPLIT=N overrides it with N for every kernel.
     *
     * @param name A kernel's profile name (kernel_name).
     * @returns 1024 for a one-token matvec build (decode, NT 1), 512 for
     *     NT 2, 256 for NT 4, 128 for NT 8 and the batched, pair,
     *     shared-expert and transposed builds; 32 for every other kernel,
     *     a matvec build this does not know included.
     */
    static std::uint32_t v3d_split_budget(std::string_view name);

    /** @returns true when LOCUS_VK_PROFILE is set. */
    static bool profiling();

    /**
     * @returns true when LOCUS_VK_TRACE is set and not "0": the
     * forwards then print a vk-trace line per step to stderr (i#682).
     */
    static bool tracing();

    /**
     * @returns The count of Vulkan validation errors seen so far in
     * this process. Nonzero only when LOCUS_VK_VALIDATION enabled the
     * Khronos validation layer (with GPU-assisted validation) at
     * instance creation; 0 otherwise and in a build without kernels.
     * Used by the out-of-bounds (F2) regression test.
     */
    static std::uint32_t validation_errors();

    /**
     * matmul.comp tile: weight rows and tokens per workgroup (the
     * shader's BM = 16 TM and BN = 16 TN; keep them in sync).
     */
    static constexpr std::uint32_t kMatmulTileRows = 128;
    static constexpr std::uint32_t kMatmulTileToks = 64;

    /**
     * matmul.comp columns staged per K step (the shader's BK). The
     * default tile's shared stage is 25088 bytes; on a device whose
     * maxComputeSharedMemorySize cannot fit it, the context builds the
     * matmul pipelines from the BK16 variant instead (12800 bytes),
     * which keeps the GPU prefill path on tight devices (e.g. V3DV,
     * 16384). These must match matmul.comp's BK default and BK16
     * override.
     */
    static constexpr std::uint32_t kMatmulBK = 32;
    static constexpr std::uint32_t kMatmulBKSmall = 16;

    /**
     * flash_attn.comp: queries per workgroup (its BR), for the default
     * and the SMALL variant, and the widest head it takes (HD_MAX);
     * keep them in sync with the shader's defines.
     */
    static constexpr std::uint32_t kFlashAttnRows = 64;
    static constexpr std::uint32_t kFlashAttnRowsSmall = 32;
    static constexpr std::uint32_t kFlashAttnHdMax = 128;

    /** Widest head qk_norm_rope.comp takes (its HD_MAX). */
    static constexpr std::uint32_t kQkNormRopeHdMax = 512;

    /**
     * Device memory this context can still allocate, per
     * memory_available_from() (mem_fit.hpp): VK_EXT_memory_budget
     * when the device has it, else 3/4 of the heap minus this
     * context's allocations (the heap backing its host-visible
     * buffers, or on a discrete GPU the device-local heap its weights
     * use).
     *
     * @returns Available bytes (0 when exhausted).
     */
    std::uint64_t memory_available() const;

    /**
     * Device memory this process holds on that heap: the budget
     * extension's heapUsage when the device has it, else this
     * context's allocations. Unlike memory_available(), other
     * processes do not move it (a UMA budget follows system free
     * memory).
     *
     * @returns Bytes in use.
     */
    std::uint64_t memory_used() const;

    /**
     * Whether dispatch() skips the barrier between dispatches
     * because the driver already serializes them (MoltenVK; unless
     * LOCUS_VK_BARRIERS is set).
     *
     * @returns true when barriers are elided.
     */
    bool serial_dispatch() const;

    /** @returns true when the driver is MoltenVK (Vulkan on Metal). */
    bool moltenvk() const;

    /** @returns true when the pipelines were built from the on-disk
     *  pipeline cache's data (i#1704). */
    bool pipeline_cache_loaded() const;

    /** @returns true when init wrote the on-disk pipeline cache. */
    bool pipeline_cache_saved() const;

    /** @returns true when kernel k was built from its smaller-shared-
     *  memory variant (the device's limit, or LOCUS_VK_MATMUL_SMALL). */
    bool small_variant(Kernel k) const;

    /**
     * Whether the device does f16 shader arithmetic (shaderFloat16,
     * enabled at device creation): the kernels that need it
     * (kernel_needs_f16) exist only then.
     *
     * @returns true when the f16 kernels can be dispatched.
     */
    bool has_f16() const;

    /** @returns The device's name (VkPhysicalDeviceProperties). */
    const std::string& device_name() const;

    /** PCI vendor id of NVIDIA (VkPhysicalDeviceProperties::vendorID). */
    static constexpr std::uint32_t kVendorNvidia = 0x10DE;

    /** @returns The device's PCI vendor id (VkPhysicalDeviceProperties). */
    std::uint32_t vendor_id() const;

    /**
     * @returns Whether the quantized matmuls prefetch the next stage
     * into registers: on except on V3D, LOCUS_VK_MATMUL_PREFETCH=0 or
     * 1 overrides. Same bits either way.
     */
    bool matmul_prefetch() const;

    /** @returns Whether kernel k needs has_f16(). */
    static bool kernel_needs_f16(Kernel k);

    /** Counts one forwarded token toward the profile. */
    void note_token();

    /**
     * @returns The kernels dispatched since the last call, each once,
     * by name in kernel order, comma separated; clears that record.
     * Kept only while tracing(); empty otherwise.
     */
    std::string take_traced_kernels();

    /** @returns The profile collected so far. */
    const Profile& profile() const;

    /** Prints the per-token profile to stderr (when profiling). */
    void report_profile() const;

    /** A physical device with a compute queue (i#572). */
    struct DeviceInfo {
        std::string name;
        /** "discrete", "integrated", "virtual", "cpu" or "other". */
        std::string type;
    };

    /** @returns The devices with a compute queue, in the order a
     *  device index counts them; empty when none (or no Vulkan). Builds
     *  no pipelines. */
    static std::vector<DeviceInfo> devices();

    /**
     * @param device Index into devices(); -1 (the default) takes the
     *     first.
     * @throws std::out_of_range for an index past devices();
     *     std::runtime_error when no usable device.
     */
    explicit VulkanContext(int device = -1);
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    /**
     * Opaque handle to a device buffer (host-visible; on Apple
     * unified memory this is also device-fast). Buffers live
     * until destroy_buffer or context destruction.
     */
    struct Buffer {
        void* impl = nullptr;
    };

    /**
     * Bytes past the asked size of every create_buffer VkBuffer
     * (i#1814): llvmpipe misreads a 16-byte load that ends at a
     * buffer's last byte, which a weight whose size is a multiple of
     * 16 does. The slack is never written or read on purpose.
     */
    static constexpr std::size_t kBufferSlack = 16;

    /**
     * @param bytes A create_buffer size.
     * @returns The range a VK_WHOLE_SIZE binding of that buffer covers:
     *     compare it, not `bytes`, to maxStorageBufferRange.
     */
    static constexpr std::size_t bound_bytes(std::size_t bytes) {
        return bytes + kBufferSlack;
    }

    /**
     * One buffer of a dispatch bound at (offset, range) instead of
     * whole (i#1845): a weight past maxStorageBufferRange is bound in
     * row slices, each within the limit.
     */
    struct BindSlice {
        /** The buffer's index in the dispatch's list; ~0u: none, every
         *  buffer is bound whole. */
        std::uint32_t index = ~0u;
        /** Bytes past the buffer's start: a multiple of
         *  minStorageBufferOffsetAlignment. */
        std::uint64_t offset = 0;
        /** Bytes the binding covers: within the buffer's bound range
         *  and max_storage_range(). */
        std::uint64_t range = 0;
    };

    /**
     * @returns The range a VK_WHOLE_SIZE binding of `b` covers: at least
     *     bound_bytes of its asked size.
     */
    std::size_t bound_range(Buffer b) const;

    /**
     * @returns The device's maxMemoryAllocationSize: the largest buffer
     *     create_buffer can make (1 GiB on V3D, 2 GiB on llvmpipe), so
     *     the largest weight that row slices can keep on the GPU.
     */
    std::uint64_t max_alloc_bytes() const;

    /**
     * @param bytes Buffer size.
     * @param kind What it holds, for the memory-by-kind metrics. A
     *     kWeights or kTable buffer on a discrete GPU is filled through
     *     mapped() before the next call on this context: its staging
     *     copy may be submitted at that call (i#1686).
     * @throws std::runtime_error when allocation fails.
     */
    Buffer create_buffer(std::size_t bytes,
                         MemKind kind = MemKind::kScratch);

    /**
     * Test seam (i#976): the next `n` create_buffer calls throw, as a
     * failed vkAllocateMemory does; 0 clears it.
     */
    void fail_allocations_for_test(int n);

    /**
     * Test seam (i#1137): the next `n` end_batch calls throw at the
     * submit, as a failed vkQueueSubmit does; 0 clears it.
     */
    void fail_submits_for_test(int n);

    /**
     * Test seam (i#1142): the next `n` begin_batch calls throw at
     * vkBeginCommandBuffer, as a failed one does; 0 clears it.
     */
    void fail_begins_for_test(int n);

    /** @returns Command buffers allocated and not yet freed (tests:
     *  a failed batch must leave none behind, i#1140). */
    int command_buffers_for_test() const;

    /**
     * Test seam (i#1686): the next `n` staging allocations of a
     * device-local buffer fail, as a full host would; 0 clears it.
     */
    void fail_staging_for_test(int n);

    /**
     * Test seam (i#1686): the staging bytes a batch may hold before its
     * pending copies go in a one-shot submit (LOCUS_VK_STAGE_CAP_MB,
     * default 256 MB).
     * @param bytes The new cap.
     */
    void set_stage_cap_for_test(std::size_t bytes);

    /** @returns The staging cap in bytes (i#1686). */
    std::size_t stage_cap() const;

    /** @returns The most staging bytes held at once since the context
     *  began or reset_stage_peak_for_test (i#1686). */
    std::size_t stage_peak_bytes() const;

    /** Test seam (i#1686): the staging high-water mark restarts from
     *  what is held now. */
    void reset_stage_peak_for_test();

    /**
     * Wraps host memory [ptr, ptr + bytes) as a buffer without copying
     * (VK_EXT_external_memory_host: on unified memory the GPU reads the
     * mmap'd weights in place). Imports the whole pages from ptr's page
     * through the page holding byte ptr + `mapped` - 1, which the caller
     * guarantees are mapped. The buffer starts at ptr and doesn't count
     * toward memory_available(). Never written by the GPU.
     *
     * @param ptr Start of the range (read-only is fine).
     * @param bytes Buffer size; ptr + bytes must stay in those pages.
     * @param mapped Bytes from ptr known to be mapped (<= bytes).
     * @returns The buffer, or an empty Buffer (impl == nullptr) when the
     *          device can't import, the alignment doesn't fit, or bytes
     *          runs past the last mapped page.
     */
    Buffer import_host(const void* ptr, std::size_t bytes,
                       std::size_t mapped);

    /** @returns Whether import_host can work on this device. */
    bool host_import() const;

    /**
     * @returns Whether weights and tables live in device-local memory,
     *     filled through a staging buffer (a discrete GPU, i#1121):
     *     mapped() of such a buffer is valid until the batch that
     *     copies it completes.
     */
    bool device_local_weights() const;

    /**
     * @returns Whether `b` lives in device-local memory; false for a
     *     weights buffer that fell back to mappable (pinned system)
     *     memory because the device heap was full (i#1164).
     */
    bool device_local(Buffer b) const;

    /**
     * @returns Whether `b` is in mappable memory because its staging
     *     buffer could not be allocated (i#1686), not because the device
     *     heap was full: the weight pool must not read it as a full
     *     device.
     */
    bool staging_failed(Buffer b) const;

    /**
     * Test seam (i#1814).
     * @returns The range a VK_WHOLE_SIZE binding of `b` covers.
     */
    std::size_t bound_range_for_test(Buffer b) const;

    /** @returns Whether the opened device is a CPU driver (llvmpipe). */
    bool cpu_device() const;

    /**
     * @returns Whether batches can carry GPU timestamps (device time):
     *     every batch under LOCUS_VK_PROFILE, else about 1 in 16.
     */
    bool timestamps() const;

    void destroy_buffer(Buffer b);
    void write_buffer(Buffer b, std::span<const std::byte> data);
    void read_buffer(Buffer b, std::span<std::byte> out);

    /** @returns The host mapping of b (coherent; UMA-fast). */
    void* mapped(Buffer b);

    /** Opens a command batch; dispatches record until end_batch. */
    void begin_batch();

    /** @returns Whether a batch is open (begin_batch .. end_batch). */
    bool batch_open() const;

    /**
     * Drops the open batch without submitting it (its recorded work
     * is discarded): the unwind path when an exception escapes between
     * begin_batch and end_batch. A no-op when none is open.
     */
    void abandon_batch();

    /**
     * Records one compute dispatch into the open batch.
     *
     * @param k Kernel to run; buffer count must match its layout.
     * @param push Raw push constants (floats bit-cast to uint32).
     * @param groups_x X workgroup count.
     * @param groups_y Y workgroup count (batched slots / heads).
     * @param groups_z Z workgroup count (planes).
     */
    void dispatch(Kernel k, std::span<const Buffer> buffers,
                  std::span<const std::uint32_t> push,
                  std::uint32_t groups_x, std::uint32_t groups_y = 1,
                  std::uint32_t groups_z = 1);

    /**
     * Records one compute dispatch as above, with buffer slice.index
     * bound at (slice.offset, slice.range) and the others whole
     * (i#1845). The descriptor-set cache keys the slice, so a cached
     * set never binds another slice.
     *
     * @throws std::runtime_error when the slice leaves its buffer,
     *     passes max_storage_range(), or starts unaligned.
     */
    void dispatch(Kernel k, std::span<const Buffer> buffers,
                  std::span<const std::uint32_t> push,
                  const BindSlice& slice, std::uint32_t groups_x,
                  std::uint32_t groups_y = 1, std::uint32_t groups_z = 1);

    /**
     * Timed batches (timestamps()) that also time their stages: 1 in
     * kStageEvery, every one under LOCUS_VK_PROFILE. Each stage mark
     * costs a barrier and a timestamp, which split the compute encoder
     * on MoltenVK; on every timed batch they cost about 1.3% of decode
     * speed on an M2 Pro.
     */
    static constexpr std::uint32_t kStageEvery = 4;

    /**
     * Ends a stage of the open batch: on a staged batch, writes a GPU
     * timestamp, and end_batch adds the device time since the previous
     * mark (or the batch start) to GpuMetrics::stage_ns[stage]. Time
     * after the last mark goes to unmarked_ns. A no-op on any other
     * batch.
     *
     * @param stage The stage's index, below GpuMetrics::kStageSlots.
     */
    void mark_stage(std::uint32_t stage);

    /** Submits the batch and waits for completion. */
    void end_batch();

    /**
     * Records a buffer copy into the open batch, fenced against
     * surrounding compute dispatches.
     */
    void copy_buffer(Buffer src, std::size_t src_off, Buffer dst,
                     std::size_t dst_off, std::size_t bytes);

    /**
     * A device-local buffer only the GPU reads and writes (a KV mirror,
     * i#1687): no host mapping (mapped() is null) and no staging.
     *
     * @param bytes Buffer size.
     * @param kind What it holds, for the memory-by-kind metrics.
     * @returns The buffer, or an empty Buffer (impl == nullptr) when
     *     the device has no separate device-local memory
     *     (device_local_weights() false) or it is full.
     */
    Buffer create_device_buffer(std::size_t bytes, MemKind kind);

    /**
     * Records a zero fill of b's first `bytes` (a multiple of 4) into
     * the open batch, fenced against surrounding dispatches.
     */
    void fill_zero(Buffer b, std::size_t bytes);

    /**
     * GPU f32 matvec over resident buffers:
     * out[r] = dot(w row r, x). One-dispatch batch (synchronous);
     * persistent weights avoid per-call uploads.
     */
    void matvec_f32(Buffer w, std::uint32_t rows,
                    std::uint32_t cols, Buffer x, Buffer out);

    /**
     * Convenience overload copying host spans through scratch
     * buffers (tests/one-shot use).
     */
    void matvec_f32(std::span<const float> w, std::uint32_t rows,
                    std::uint32_t cols, std::span<const float> x,
                    std::span<float> out);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace locus::backend::vk
