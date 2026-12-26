#include "locus/backend/vulkan/context.hpp"

#include "locus/backend/vulkan/mem_fit.hpp"
#include "locus/backend/gpu_profile.hpp"
#include "locus/metrics/expert_metrics.hpp"
#include "locus/sys/env.hpp"

#include <algorithm>
#include <iterator>
#include <string_view>
#include <thread>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace locus::backend::vk {

namespace {

/**
 * Most workgroups one V3D job may run (i#682). The kernel's v3d driver
 * reset the GPU for a "hang" about once in 30 runs of a 338-workgroup,
 * 274 ms conv dispatch, and the rest of that job never ran; split into
 * jobs of 32, 300 rounds showed no reset and no wrong result, at the
 * same speed. Also the budget of any kernel v3d_split_budget does not
 * know.
 */
constexpr std::uint32_t kV3dSplitGroups = 32;

}  // namespace

std::uint32_t VulkanContext::v3d_split_budget(std::string_view name) {
    // The one-token matvec builds (decode, and NT 1): on V3D one 1B
    // head workgroup runs about 10 us (32064 of them take 331 ms whole),
    // so 1024 run about 11 ms; 32 cost a 1B decode 10%, 1024 nothing.
    // The budgets count workgroups, and a matvec workgroup's time grows
    // with its row length: they assume rows of up to about 8k columns
    // (a 70B's 8192 makes a 1024 piece about 45 ms, still far under the
    // driver's 500 ms).
    constexpr std::uint32_t kOneToken = 1024;
    if (!name.starts_with("matvec_")) {
        return kV3dSplitGroups;
    }
    // Each part after "matvec" must be a type's or a known build's; the
    // multi-token builds scale the budget down by their work per
    // workgroup, so a piece stays near a one-token one (an NT 8
    // dispatch ran 76 ms on average whole on the 1B).
    std::uint32_t budget = kOneToken;
    std::size_t at = name.find('_');
    while (at != std::string_view::npos) {
        const std::size_t end = name.find('_', at + 1);
        const std::string_view part = name.substr(
            at + 1, end == std::string_view::npos ? end : end - at - 1);
        constexpr std::string_view kTypeParts[] = {
            "f32", "f16", "bf16", "q8", "q4", "q5", "q6", "q2", "q3",
            "0",   "k",   "iq2",  "iq3", "iq4", "xxs", "xs", "s"};
        constexpr std::string_view kOneTokenParts[] = {"glu", "seg", "n1",
                                                        "ng"};
        if (part == "n2") {
            budget = std::min<std::uint32_t>(budget, 512);
        } else if (part == "n4") {
            budget = std::min<std::uint32_t>(budget, 256);
        } else if (part == "n" || part == "b" || part == "p" ||
                   part == "sh" || part == "t") {
            budget = std::min<std::uint32_t>(budget, 128);
        } else if (std::ranges::find(kTypeParts, part) ==
                       std::end(kTypeParts) &&
                   std::ranges::find(kOneTokenParts, part) ==
                       std::end(kOneTokenParts)) {
            return kV3dSplitGroups;  // a build this does not know
        }
        at = end;
    }
    return budget;
}

bool VulkanContext::kernel_needs_f16(Kernel k) {
    switch (k) {
        case Kernel::kMatmulQ8_0H:
        case Kernel::kMatmulF32H:
        case Kernel::kMatmulQ8_0IdH:
        case Kernel::kMatmulPagedF32H:
        case Kernel::kMatmulPagedTF32H:
            return true;
        default:
            return false;
    }
}

std::uint32_t VulkanContext::matvec_groups(Kernel k,
                                           std::uint32_t rows) {
    switch (k) {
        case Kernel::kMatvecF32:
        case Kernel::kMatvecF16:
        case Kernel::kMatvecBF16:
        case Kernel::kMatvecQ8_0:
        case Kernel::kMatvecF32B:
        case Kernel::kMatvecF16B:
        case Kernel::kMatvecBF16B:
        case Kernel::kMatvecQ8_0B:
        case Kernel::kMatvecQ8_0Glu:
        case Kernel::kMatvecQ8_0GluB:
        case Kernel::kMatvecQ8_0Seg:
        case Kernel::kMatvecQ8_0ShB:
        case Kernel::kMatvecQ8_0GluShB:
        case Kernel::kMatvecQ8_0N:
        case Kernel::kMatvecQ8_0NGlu:
        case Kernel::kMatvecQ8_0NNg:
        case Kernel::kMatvecQ8_0NGluNg:
        case Kernel::kMatvecQ8_0N2:
        case Kernel::kMatvecQ8_0N2Glu:
        case Kernel::kMatvecQ8_0N1:
        case Kernel::kMatvecQ8_0N1Glu:
        case Kernel::kMatvecQ8_0N4:
        case Kernel::kMatvecQ8_0N4Glu:
        case Kernel::kMatvecQ8_0P:
        case Kernel::kMatvecQ8_0GluP:
        case Kernel::kMatvecF32N:
        case Kernel::kMatvecF16N:
        case Kernel::kMatvecBF16N:
        case Kernel::kMatvecF16N2:
        case Kernel::kMatvecBF16N2:
        case Kernel::kMatvecQ5_0:
        case Kernel::kMatvecQ5_0B:
        case Kernel::kMatvecQ4_0B:
        case Kernel::kMatvecIQ2_S:
        case Kernel::kMatvecIQ2_SB:
        case Kernel::kMatvecIQ2_XXS:
        case Kernel::kMatvecIQ2_XXSB:
            return (rows + 3) / 4;
        case Kernel::kMatvecQ4_K:  // 8 rows of 16 lanes
        case Kernel::kMatvecQ4_KB:
        case Kernel::kMatvecQ4_KGluB:
        case Kernel::kMatvecQ4_KGlu:
        case Kernel::kMatvecQ4_KP:
        case Kernel::kMatvecQ4_KGluP:
        case Kernel::kMatvecQ6_KP:
        case Kernel::kMatvecQ4_KSeg:
        case Kernel::kMatvecQ6_K:
        case Kernel::kMatvecQ6_KB:
        case Kernel::kMatvecQ4_KN:
        case Kernel::kMatvecQ4_KN2:
        case Kernel::kMatvecQ6_KN:
        case Kernel::kMatvecQ6_KN2:
        case Kernel::kMatvecQ4_KNGlu:
        case Kernel::kMatvecQ4_KN2Glu:
        case Kernel::kMatvecQ4_KN4:
        case Kernel::kMatvecQ4_KN4Glu:
        case Kernel::kMatvecQ6_KN4:
        case Kernel::kMatvecQ3_K:  // matvec_q4_k's 8 x 16 layout (i#173)
        case Kernel::kMatvecQ3_KB:
        case Kernel::kMatvecQ3_KGlu:
        case Kernel::kMatvecQ3_KSeg:
            return (rows + 7) / 8;
        default:
            return (rows + 63) / 64;
    }
}

bool VulkanContext::profiling() {
    static const bool on = sys::env_flag("LOCUS_VK_PROFILE", false);
    return on;
}

bool VulkanContext::tracing() {
    static const bool on = sys::env_flag("LOCUS_VK_TRACE", false);
    return on;
}

/**
 * @returns Kernel k's profile label (its kernel table row; a
 * placeholder in builds without Vulkan kernels, which never profile).
 */
const char* kernel_name(Kernel k);

void VulkanContext::report_profile() const {
    const Profile& p = profile();
    if (!profiling() || p.batches == 0) {
        return;
    }
    const double per = p.tokens > 0 ? static_cast<double>(p.tokens) : 1.0;
    std::fprintf(stderr,
                 "vk-profile: %llu tokens, %llu batches, %llu "
                 "dispatches; per token: %.2f batches, %.1f "
                 "dispatches, host %.2f ms, submit+wait %.2f ms, "
                 "gpu %.2f ms\n",
                 (unsigned long long)p.tokens,
                 (unsigned long long)p.batches,
                 (unsigned long long)p.dispatches,
                 static_cast<double>(p.batches) / per,
                 static_cast<double>(p.dispatches) / per,
                 p.host_ms / per, p.wait_ms / per, p.gpu_ms / per);
    constexpr int kKernels = static_cast<int>(Kernel::kCount_);
    int order[kKernels];
    for (int k = 0; k < kKernels; ++k) {
        order[k] = k;
    }
    std::sort(std::begin(order), std::end(order), [&](int a, int b) {
        return p.kernel_ms[a] > p.kernel_ms[b];
    });
    for (int k : order) {
        if (p.kernel_n[k] == 0) {
            continue;
        }
        std::fprintf(stderr,
                     "vk-profile:   %-14s %8.3f ms/token  %6.1f "
                     "dispatches/token  %7.1f us each\n",
                     kernel_name(static_cast<Kernel>(k)),
                     p.kernel_ms[k] / per,
                     static_cast<double>(p.kernel_n[k]) / per,
                     1e3 * p.kernel_ms[k] /
                         static_cast<double>(p.kernel_n[k]));
    }
}

}  // namespace locus::backend::vk

#if defined(LOCUS_HAS_VULKAN_KERNELS)

#include "locus/backend/vulkan/limits.hpp"
#include "locus/backend/vulkan/pipeline_cache.hpp"

// The shaders were compiled with the limits CMake extracted from
// limits.hpp; the host must use the same values.
static_assert(locus::backend::vk::kAttnPartMax ==
                  LOCUS_VK_SHADER_ATTN_PART_MAX,
              "kAttnPartMax differs from the shaders' ATTN_PART_MAX");
static_assert(locus::backend::vk::kAttnDecodeQMax ==
                  LOCUS_VK_SHADER_ATTN_DECODE_Q_MAX,
              "kAttnDecodeQMax differs from the shaders' "
              "ATTN_DECODE_Q_MAX");
static_assert(locus::backend::vk::kAttnGrpDvMax ==
                  LOCUS_VK_SHADER_ATTN_GRP_DV_MAX,
              "kAttnGrpDvMax differs from the shaders' ATTN_GRP_DV_MAX");

#include <vulkan/vulkan.h>

#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <optional>
#include <unordered_map>
#include <vector>

#include "attn_paged_q_spv.h"
#include "attn_softmax_spv.h"
#include "kv_scatter_spv.h"
#include "kv_store_q_spv.h"
#include "matmul_f32_small_spv.h"
#include "matmul_f32_spv.h"
#include "matmul_paged_f32_small_spv.h"
#include "matmul_paged_f32_spv.h"
#include "matmul_paged_t_f32_small_spv.h"
#include "matmul_paged_t_f32_spv.h"
#include "matmul_q8_0_id_small_spv.h"
#include "matmul_q8_0_id_spv.h"
#include "matmul_q8_0_small_spv.h"
#include "matmul_q8_0_spv.h"
#include "matvec_b_spv.h"
#include "matvec_f16_b_spv.h"
#include "matvec_f16_spv.h"
#include "matvec_q4_0_spv.h"
#include "matvec_q5_0_spv.h"
#include "matvec_q4_k_spv.h"
#include "matvec_q5_k_spv.h"
#include "matvec_q6_k_spv.h"
#include "matvec_q2_k_spv.h"
#include "matvec_iq2_xxs_spv.h"
#include "matvec_q3_k_spv.h"
#include "matvec_iq2_s_spv.h"
#include "matvec_q3_k_b_spv.h"
#include "matvec_q3_k_glu_spv.h"
#include "matvec_q3_k_seg_spv.h"
#include "matvec_iq2_s_b_spv.h"
#include "matvec_iq2_xxs_b_spv.h"
#include "rmsnorm_res_spv.h"
#include "rmsnorm_res_b_spv.h"
#include "matmul_f32_id_spv.h"
#include "matmul_f32_id_small_spv.h"
#include "matmul_q3_k_spv.h"
#include "matmul_q3_k_small_spv.h"
#include "matmul_q3_k_id_spv.h"
#include "matmul_q3_k_id_small_spv.h"
#include "matmul_q5_k_spv.h"
#include "matmul_q5_k_small_spv.h"
#include "matmul_q5_k_id_spv.h"
#include "matmul_q5_k_id_small_spv.h"
#include "matmul_iq2_s_spv.h"
#include "matmul_iq2_s_small_spv.h"
#include "matmul_iq2_s_id_spv.h"
#include "matmul_iq2_s_id_small_spv.h"
#include "matmul_iq2_xxs_spv.h"
#include "matmul_iq2_xxs_small_spv.h"
#include "matmul_iq2_xxs_id_spv.h"
#include "matmul_iq2_xxs_id_small_spv.h"
#include "matvec_iq3_xxs_spv.h"
#include "matvec_iq4_xs_spv.h"
#include "matvec_q8_0_b_spv.h"
#include "matvec_q8_0_spv.h"
#include "moe_combine_spv.h"
#include "moe_group_spv.h"
#include "moe_route_b_spv.h"
#include "moe_route_spv.h"
#include "matvec_spv.h"
#include "matvec_t_spv.h"
#include "rmsnorm_b_spv.h"
#include "rmsnorm_spv.h"
#include "rope_b_spv.h"
#include "rope_spv.h"
#include "silu_mul_spv.h"
#include "sum_splits_spv.h"
#include "matvec_t_q8_spv.h"
#include "matvec_q8_0_glu_spv.h"
#include "matvec_q8_0_glu_b_spv.h"
#include "attn_decode_spv.h"
#include "attn_combine_spv.h"
#include "attn_combine_part_spv.h"
#include "matvec_q8_0_seg_spv.h"
#include "matvec_q8_0_sh_b_spv.h"
#include "matvec_q8_0_glu_sh_b_spv.h"
#include "attn_decode_grp_spv.h"
#include "matmul_q8_0_h_spv.h"
#include "matmul_f32_h_spv.h"
#include "matmul_q8_0_id_h_spv.h"
#include "matmul_paged_f32_h_spv.h"
#include "matmul_paged_t_f32_h_spv.h"
#include "matvec_q8_0_n_spv.h"
#include "matvec_q8_0_p_spv.h"
#include "matvec_q8_0_glu_p_spv.h"
#include "matvec_q4_k_p_spv.h"
#include "matvec_q4_k_glu_p_spv.h"
#include "matvec_q4_k_glu_spv.h"
#include "matvec_q6_k_p_spv.h"
#include "matvec_f32_n_spv.h"
#include "matmul_paged_f16_spv.h"
#include "matmul_paged_t_f16_spv.h"
#include "matmul_paged_f16_small_spv.h"
#include "matmul_paged_t_f16_small_spv.h"
#include "attn_decode_f16_spv.h"
#include "kv_scatter_f16_spv.h"
#include "kv_store_q_b_spv.h"
#include "attn_decode_grp_f16_spv.h"
#include "attn_decode_grp8_spv.h"
#include "attn_decode_grp8_f16_spv.h"
#include "matvec_bf16_b_spv.h"
#include "matvec_bf16_spv.h"
#include "matvec_f16_n_spv.h"
#include "matvec_bf16_n_spv.h"
#include "matvec_f16_n2_spv.h"
#include "matvec_q4_k_n_spv.h"
#include "matvec_q4_k_n2_spv.h"
#include "matvec_q6_k_n_spv.h"
#include "matvec_q6_k_n2_spv.h"
#include "matvec_q4_k_n_glu_spv.h"
#include "matvec_q4_k_n2_glu_spv.h"
#include "matvec_q4_k_n4_spv.h"
#include "matvec_q4_k_n4_glu_spv.h"
#include "matvec_q6_k_n4_spv.h"
#include "matvec_bf16_n2_spv.h"
#include "copy_spv.h"
#include "qk_norm_rope_spv.h"
#include "matvec_q4_k_seg_spv.h"
#include "bias_rows_spv.h"
#include "matmul_q5_0_spv.h"
#include "matmul_q5_0_id_spv.h"
#include "matmul_q5_0_small_spv.h"
#include "matmul_q5_0_id_small_spv.h"
#include "matvec_q5_0_b_spv.h"
#include "matmul_q4_0_spv.h"
#include "matmul_q4_0_small_spv.h"
#include "matvec_q4_0_b_spv.h"
#include "matmul_f16_spv.h"
#include "matmul_f16_small_spv.h"
#include "matmul_bf16_spv.h"
#include "matmul_bf16_small_spv.h"
#include "ln_mod_spv.h"
#include "head_norm_rope_spv.h"
#include "head_split_spv.h"
#include "flash_attn_spv.h"
#include "flash_attn_small_spv.h"
#include "gated_add_spv.h"
#include "gelu_tanh_spv.h"
#include "gelu_erf_spv.h"
#include "swiglu_spv.h"
#include "layer_norm_spv.h"
#include "rms_mod_spv.h"
#include "head_norm_rope_half_spv.h"
#include "conv2d_gemm_spv.h"
#include "matvec_q8_0_n_glu_spv.h"
#include "matvec_q8_0_n_ng_spv.h"
#include "matvec_q8_0_n_glu_ng_spv.h"
#include "matvec_q8_0_n2_spv.h"
#include "matvec_q8_0_n2_glu_spv.h"
#include "matvec_q8_0_n1_spv.h"
#include "matvec_q8_0_n1_glu_spv.h"
#include "matvec_q8_0_n4_spv.h"
#include "matvec_q8_0_n4_glu_spv.h"
#include "rope_neox_spv.h"
#include "rope_neox_b_spv.h"
#include "matvec_q4_k_b_spv.h"
#include "matvec_q6_k_b_spv.h"
#include "matvec_q4_k_glu_b_spv.h"
#include "matmul_q4_k_spv.h"
#include "matmul_q6_k_spv.h"
#include "matmul_q4_k_id_spv.h"
#include "matmul_q6_k_id_spv.h"
#include "matmul_q4_k_small_spv.h"
#include "matmul_q6_k_small_spv.h"
#include "matmul_q4_k_id_small_spv.h"
#include "matmul_q6_k_id_small_spv.h"
#include "silu_mul_sg_spv.h"
#include "conv1d_spv.h"
#include "conv1d_transpose_spv.h"
#include "snake1d_spv.h"
#include "conv2d_spv.h"

namespace locus::backend::vk {

namespace {

/** The memory budget query's sTypes (names past 80 columns inline). */
constexpr VkStructureType kBudgetSType =
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
constexpr VkStructureType kProps2SType =
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        throw std::runtime_error(std::string("vulkan: ") + what +
                                 " (VkResult " +
                                 std::to_string(static_cast<int>(r)) + ")");
    }
}

/**
 * Validation errors seen through the debug messenger (opt-in, see
 * LOCUS_VK_VALIDATION in Impl::init). Process-wide: the layer runs on
 * one instance at a time in the test that enables it.
 */
std::atomic<std::uint32_t> g_validation_errors{0};

/** set_row_groups_z_for_test's value (0: the default), read when a
 *  context builds its pipelines. */
std::atomic<std::uint32_t> g_row_groups_z_for_test{0};

/**
 * Debug-messenger callback: counts error-severity messages (a
 * GPU-assisted out-of-bounds buffer access is reported as an error)
 * and echoes every warning and error to stderr so a failing test
 * shows what the layer found.
 */
VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        g_validation_errors.fetch_add(1, std::memory_order_relaxed);
    }
    std::fprintf(stderr, "[vk-validation] %s\n",
                 data != nullptr && data->pMessage != nullptr
                     ? data->pMessage
                     : "(no message)");
    return VK_FALSE;
}

/**
 * Static description of each kernel's interface: one row per Kernel,
 * in enum order (kDescs; the order is checked at compile time).
 */
struct KernelDesc {
    Kernel kernel;
    /** Profile label (LOCUS_VK_PROFILE=2). */
    const char* name;
    const std::uint32_t* spv;
    std::size_t spv_bytes;
    std::uint32_t n_buffers;
    std::uint32_t push_bytes;
    /**
     * Smaller-shared-memory variant, used when the device's
     * maxComputeSharedMemorySize cannot fit `shared_bytes`. Null for
     * kernels with no variant; `shared_bytes` 0 then means the kernel
     * fits any device.
     */
    const std::uint32_t* alt_spv = nullptr;
    std::size_t alt_spv_bytes = 0;
    std::uint32_t shared_bytes = 0;
    std::uint32_t alt_shared_bytes = 0;
};

/**
 * Workgroup (shared) memory the tiled matmul (matmul.comp) declares
 * for a given BK: ws[BK][BM/4] + xs[BK][BN/4] as vec4 (16 B each) +
 * rows_x[BN] + rows_o[BN] (uint). Mirrors the shader's shared block;
 * the static_asserts pin the two tiles so a change here or in the
 * shader's BM/BN/BK forces a conscious update of both.
 */
constexpr std::uint32_t matmul_shared_bytes(std::uint32_t bk) {
    constexpr std::uint32_t bm = VulkanContext::kMatmulTileRows;
    constexpr std::uint32_t bn = VulkanContext::kMatmulTileToks;
    return bk * (bm / 4u) * 16u + bk * (bn / 4u) * 16u + bn * 4u * 2u;
}
static_assert(matmul_shared_bytes(VulkanContext::kMatmulBK) == 25088);
static_assert(matmul_shared_bytes(VulkanContext::kMatmulBKSmall) == 12800);

/** flash_attn.comp's shared block: region A (the Q and K stages, then
 *  P) and region B (row reductions, then the V stage), for BR queries,
 *  BK stage columns and VC staged keys (BC = 64 keys per tile). */
constexpr std::uint32_t flash_shared_bytes(std::uint32_t br, std::uint32_t bk,
                                           std::uint32_t vc) {
    constexpr std::uint32_t bc = 64, hd = VulkanContext::kFlashAttnHdMax;
    return 4u * (std::max(bk * (br + bc), bc * br) +
                 std::max(br * 16u, vc * hd));
}
static_assert(flash_shared_bytes(VulkanContext::kFlashAttnRows, 32, 16) ==
              24576);
static_assert(flash_shared_bytes(VulkanContext::kFlashAttnRowsSmall, 16,
                                 8) == 12288);

/**
 * Every kernel's interface, row i describing Kernel(i). One table
 * instead of parallel enum / name / descriptor lists, so a misordered
 * or missing row is a compile error (below), not a silent shift of
 * every later kernel's SPIR-V, buffer count and push size.
 */
constexpr KernelDesc kDescs[] = {
    {Kernel::kMatvecF32, "matvec_f32", locus_matvec_spv,
     sizeof(locus_matvec_spv), 3, 28},
    {Kernel::kMatvecF16, "matvec_f16", locus_matvec_f16_spv,
     sizeof(locus_matvec_f16_spv), 3, 28},
    {Kernel::kMatvecQ8_0, "matvec_q8_0", locus_matvec_q8_0_spv,
     sizeof(locus_matvec_q8_0_spv), 3, 28},
    {Kernel::kMatvecQ4_0, "matvec_q4_0", locus_matvec_q4_0_spv,
     sizeof(locus_matvec_q4_0_spv), 3, 28},
    {Kernel::kMatvecQ5_0, "matvec_q5_0", locus_matvec_q5_0_spv,
     sizeof(locus_matvec_q5_0_spv), 3, 28},
    {Kernel::kMatvecQ4_K, "matvec_q4_k", locus_matvec_q4_k_spv,
     sizeof(locus_matvec_q4_k_spv), 3, 28},
    {Kernel::kMatvecQ5_K, "matvec_q5_k", locus_matvec_q5_k_spv,
     sizeof(locus_matvec_q5_k_spv), 3, 28},
    {Kernel::kMatvecQ6_K, "matvec_q6_k", locus_matvec_q6_k_spv,
     sizeof(locus_matvec_q6_k_spv), 3, 28},
    {Kernel::kMatvecQ2_K, "matvec_q2_k", locus_matvec_q2_k_spv,
     sizeof(locus_matvec_q2_k_spv), 3, 28},
    {Kernel::kMatvecIQ2_XXS, "matvec_iq2_xxs", locus_matvec_iq2_xxs_spv,
     sizeof(locus_matvec_iq2_xxs_spv), 4, 28},
    {Kernel::kMatvecIQ3_XXS, "matvec_iq3_xxs", locus_matvec_iq3_xxs_spv,
     sizeof(locus_matvec_iq3_xxs_spv), 4, 28},
    {Kernel::kMatvecIQ4_XS, "matvec_iq4_xs", locus_matvec_iq4_xs_spv,
     sizeof(locus_matvec_iq4_xs_spv), 3, 28},
    {Kernel::kMatvecT, "matvec_t", locus_matvec_t_spv,
     sizeof(locus_matvec_t_spv), 3, 32},
    {Kernel::kRmsNorm, "rmsnorm", locus_rmsnorm_spv, sizeof(locus_rmsnorm_spv),
     3, 16},
    {Kernel::kRope, "rope", locus_rope_spv, sizeof(locus_rope_spv), 2, 36},
    {Kernel::kSiluMul, "silu_mul", locus_silu_mul_spv,
     sizeof(locus_silu_mul_spv), 3, 4},
    {Kernel::kAttnPagedQ, "attn_paged_q", locus_attn_paged_q_spv,
     sizeof(locus_attn_paged_q_spv), 5, 56},
    {Kernel::kKvStoreQ, "kv_store_q", locus_kv_store_q_spv,
     sizeof(locus_kv_store_q_spv), 2, 16},
    {Kernel::kMatvecF32B, "matvec_f32_b", locus_matvec_b_spv,
     sizeof(locus_matvec_b_spv), 4, 52},
    {Kernel::kMatvecF16B, "matvec_f16_b", locus_matvec_f16_b_spv,
     sizeof(locus_matvec_f16_b_spv), 4, 52},
    {Kernel::kMatvecQ8_0B, "matvec_q8_0_b", locus_matvec_q8_0_b_spv,
     sizeof(locus_matvec_q8_0_b_spv), 4, 52},
    {Kernel::kMoeRoute, "moe_route", locus_moe_route_spv,
     sizeof(locus_moe_route_spv), 3, 36},
    {Kernel::kMatmulQ8_0, "matmul_q8_0", locus_matmul_q8_0_spv,
     sizeof(locus_matmul_q8_0_spv), 3, 96, locus_matmul_q8_0_small_spv,
     sizeof(locus_matmul_q8_0_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulF32, "matmul_f32", locus_matmul_f32_spv,
     sizeof(locus_matmul_f32_spv), 3, 96, locus_matmul_f32_small_spv,
     sizeof(locus_matmul_f32_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ8_0Id, "matmul_q8_0_id", locus_matmul_q8_0_id_spv,
     sizeof(locus_matmul_q8_0_id_spv), 4, 96, locus_matmul_q8_0_id_small_spv,
     sizeof(locus_matmul_q8_0_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kKvScatter, "kv_scatter", locus_kv_scatter_spv,
     sizeof(locus_kv_scatter_spv), 3, 40},
    {Kernel::kMoeGroup, "moe_group", locus_moe_group_spv,
     sizeof(locus_moe_group_spv), 2, 20},
    {Kernel::kMoeCombine, "moe_combine", locus_moe_combine_spv,
     sizeof(locus_moe_combine_spv), 3, 8},
    {Kernel::kRmsNormB, "rmsnorm_b", locus_rmsnorm_b_spv,
     sizeof(locus_rmsnorm_b_spv), 3, 24},
    {Kernel::kRopeB, "rope_b", locus_rope_b_spv, sizeof(locus_rope_b_spv), 2,
     40},
    {Kernel::kMoeRouteB, "moe_route_b", locus_moe_route_b_spv,
     sizeof(locus_moe_route_b_spv), 3, 44},
    {Kernel::kMatmulPagedF32, "matmul_paged", locus_matmul_paged_f32_spv,
     sizeof(locus_matmul_paged_f32_spv), 4, 96,
     locus_matmul_paged_f32_small_spv, sizeof(locus_matmul_paged_f32_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulPagedTF32, "matmul_paged_t", locus_matmul_paged_t_f32_spv,
     sizeof(locus_matmul_paged_t_f32_spv), 4, 96,
     locus_matmul_paged_t_f32_small_spv,
     sizeof(locus_matmul_paged_t_f32_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kAttnSoftmax, "attn_softmax", locus_attn_softmax_spv,
     sizeof(locus_attn_softmax_spv), 1, 24},
    {Kernel::kSumSplits, "sum_splits", locus_sum_splits_spv,
     sizeof(locus_sum_splits_spv), 2, 16},
    {Kernel::kMatvecTQ8, "matvec_t_q8", locus_matvec_t_q8_spv,
     sizeof(locus_matvec_t_q8_spv), 3, 32},
    {Kernel::kMatvecQ8_0Glu, "matvec_q8_0_glu", locus_matvec_q8_0_glu_spv,
     sizeof(locus_matvec_q8_0_glu_spv), 4, 28},
    {Kernel::kMatvecQ8_0GluB, "matvec_q8_0_glu_b", locus_matvec_q8_0_glu_b_spv,
     sizeof(locus_matvec_q8_0_glu_b_spv), 5, 52},
    {Kernel::kAttnDecode, "attn_decode", locus_attn_decode_spv,
     sizeof(locus_attn_decode_spv), 6, 76},
    {Kernel::kAttnCombine, "attn_combine", locus_attn_combine_spv,
     sizeof(locus_attn_combine_spv), 2, 16},
    {Kernel::kMatvecQ8_0Seg, "matvec_q8_0_seg", locus_matvec_q8_0_seg_spv,
     sizeof(locus_matvec_q8_0_seg_spv), 5, 88},
    {Kernel::kMatvecQ8_0ShB, "matvec_q8_0_sh_b", locus_matvec_q8_0_sh_b_spv,
     sizeof(locus_matvec_q8_0_sh_b_spv), 5, 60},
    {Kernel::kMatvecQ8_0GluShB, "matvec_q8_0_glu_sh_b",
     locus_matvec_q8_0_glu_sh_b_spv, sizeof(locus_matvec_q8_0_glu_sh_b_spv), 7,
     60},
    {Kernel::kAttnDecodeGrp, "attn_decode_grp", locus_attn_decode_grp_spv,
     sizeof(locus_attn_decode_grp_spv), 6, 76},
    {Kernel::kMatmulQ8_0H, "matmul_q8_0_h", locus_matmul_q8_0_h_spv,
     sizeof(locus_matmul_q8_0_h_spv), 3, 96},
    {Kernel::kMatmulF32H, "matmul_f32_h", locus_matmul_f32_h_spv,
     sizeof(locus_matmul_f32_h_spv), 3, 96},
    {Kernel::kMatmulQ8_0IdH, "matmul_q8_0_id_h", locus_matmul_q8_0_id_h_spv,
     sizeof(locus_matmul_q8_0_id_h_spv), 4, 96},
    {Kernel::kMatmulPagedF32H, "matmul_paged_h", locus_matmul_paged_f32_h_spv,
     sizeof(locus_matmul_paged_f32_h_spv), 4, 96},
    {Kernel::kMatmulPagedTF32H, "matmul_paged_t_h",
     locus_matmul_paged_t_f32_h_spv, sizeof(locus_matmul_paged_t_f32_h_spv), 4,
     96},
    {Kernel::kMatvecQ8_0N, "matvec_q8_0_n", locus_matvec_q8_0_n_spv,
     sizeof(locus_matvec_q8_0_n_spv), 3, 52},
    {Kernel::kMatvecQ8_0P, "matvec_q8_0_p", locus_matvec_q8_0_p_spv,
     sizeof(locus_matvec_q8_0_p_spv), 4, 60},
    {Kernel::kMatvecQ8_0GluP, "matvec_q8_0_glu_p", locus_matvec_q8_0_glu_p_spv,
     sizeof(locus_matvec_q8_0_glu_p_spv), 5, 60},
    {Kernel::kMatvecQ4_KP, "matvec_q4_k_p", locus_matvec_q4_k_p_spv,
     sizeof(locus_matvec_q4_k_p_spv), 4, 60},
    {Kernel::kMatvecQ4_KGluP, "matvec_q4_k_glu_p", locus_matvec_q4_k_glu_p_spv,
     sizeof(locus_matvec_q4_k_glu_p_spv), 5, 60},
    {Kernel::kMatvecQ6_KP, "matvec_q6_k_p", locus_matvec_q6_k_p_spv,
     sizeof(locus_matvec_q6_k_p_spv), 4, 60},
    {Kernel::kMatvecF32N, "matvec_f32_n", locus_matvec_f32_n_spv,
     sizeof(locus_matvec_f32_n_spv), 3, 52},
    // F16-KV pool readers stage in f32 like the F32 ones, so they
    // step down to BK16 on tight devices the same way.
    {Kernel::kMatmulPagedF16, "matmul_paged_f16", locus_matmul_paged_f16_spv,
     sizeof(locus_matmul_paged_f16_spv), 4, 96,
     locus_matmul_paged_f16_small_spv, sizeof(locus_matmul_paged_f16_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulPagedTF16, "matmul_paged_t_f16",
     locus_matmul_paged_t_f16_spv, sizeof(locus_matmul_paged_t_f16_spv), 4, 96,
     locus_matmul_paged_t_f16_small_spv,
     sizeof(locus_matmul_paged_t_f16_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kAttnDecodeF16, "attn_decode_f16", locus_attn_decode_f16_spv,
     sizeof(locus_attn_decode_f16_spv), 6, 76},
    {Kernel::kKvScatterF16, "kv_scatter_f16", locus_kv_scatter_f16_spv,
     sizeof(locus_kv_scatter_f16_spv), 3, 40},
    {Kernel::kAttnDecodeGrpF16, "attn_decode_grp_f16",
     locus_attn_decode_grp_f16_spv, sizeof(locus_attn_decode_grp_f16_spv), 6,
     76},
    {Kernel::kRopeNeox, "rope_neox", locus_rope_neox_spv,
     sizeof(locus_rope_neox_spv), 2, 36},
    {Kernel::kRopeNeoxB, "rope_neox_b", locus_rope_neox_b_spv,
     sizeof(locus_rope_neox_b_spv), 2, 40},
    {Kernel::kMatvecQ4_KB, "matvec_q4_k_b", locus_matvec_q4_k_b_spv,
     sizeof(locus_matvec_q4_k_b_spv), 4, 52},
    {Kernel::kMatvecQ6_KB, "matvec_q6_k_b", locus_matvec_q6_k_b_spv,
     sizeof(locus_matvec_q6_k_b_spv), 4, 52},
    {Kernel::kMatmulQ4_K, "matmul_q4_k", locus_matmul_q4_k_spv,
     sizeof(locus_matmul_q4_k_spv), 3, 96, locus_matmul_q4_k_small_spv,
     sizeof(locus_matmul_q4_k_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ6_K, "matmul_q6_k", locus_matmul_q6_k_spv,
     sizeof(locus_matmul_q6_k_spv), 3, 96, locus_matmul_q6_k_small_spv,
     sizeof(locus_matmul_q6_k_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ4_KId, "matmul_q4_k_id", locus_matmul_q4_k_id_spv,
     sizeof(locus_matmul_q4_k_id_spv), 4, 96, locus_matmul_q4_k_id_small_spv,
     sizeof(locus_matmul_q4_k_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ6_KId, "matmul_q6_k_id", locus_matmul_q6_k_id_spv,
     sizeof(locus_matmul_q6_k_id_spv), 4, 96, locus_matmul_q6_k_id_small_spv,
     sizeof(locus_matmul_q6_k_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kSiluMulSg, "silu_mul_sg", locus_silu_mul_sg_spv,
     sizeof(locus_silu_mul_sg_spv), 4, 8},
    {Kernel::kConv1d, "conv1d", locus_conv1d_spv,
     sizeof(locus_conv1d_spv), 4, 40},
    {Kernel::kConv1dTranspose, "conv1d_transpose",
     locus_conv1d_transpose_spv, sizeof(locus_conv1d_transpose_spv), 4, 40},
    {Kernel::kSnake1d, "snake1d", locus_snake1d_spv,
     sizeof(locus_snake1d_spv), 2, 12},
    {Kernel::kMatvecQ4_KGluB, "matvec_q4_k_glu_b",
     locus_matvec_q4_k_glu_b_spv, sizeof(locus_matvec_q4_k_glu_b_spv), 5, 52},
    {Kernel::kConv2d, "conv2d", locus_conv2d_spv, sizeof(locus_conv2d_spv),
     4, 52},
    {Kernel::kAttnDecodeGrp8, "attn_decode_grp8",
     locus_attn_decode_grp8_spv, sizeof(locus_attn_decode_grp8_spv), 6, 76},
    {Kernel::kAttnDecodeGrp8F16, "attn_decode_grp8_f16",
     locus_attn_decode_grp8_f16_spv,
     sizeof(locus_attn_decode_grp8_f16_spv), 6, 76},
    {Kernel::kMatvecBF16, "matvec_bf16", locus_matvec_bf16_spv,
     sizeof(locus_matvec_bf16_spv), 3, 28},
    {Kernel::kMatvecBF16B, "matvec_bf16_b", locus_matvec_bf16_b_spv,
     sizeof(locus_matvec_bf16_b_spv), 4, 52},
    {Kernel::kMatvecF16N, "matvec_f16_n", locus_matvec_f16_n_spv,
     sizeof(locus_matvec_f16_n_spv), 3, 52},
    {Kernel::kMatvecBF16N, "matvec_bf16_n", locus_matvec_bf16_n_spv,
     sizeof(locus_matvec_bf16_n_spv), 3, 52},
    {Kernel::kMatvecF16N2, "matvec_f16_n2", locus_matvec_f16_n2_spv,
     sizeof(locus_matvec_f16_n2_spv), 3, 52},
    {Kernel::kMatvecBF16N2, "matvec_bf16_n2", locus_matvec_bf16_n2_spv,
     sizeof(locus_matvec_bf16_n2_spv), 3, 52},
    {Kernel::kCopy, "copy", locus_copy_spv, sizeof(locus_copy_spv), 2, 12},
    {Kernel::kQkNormRope, "qk_norm_rope", locus_qk_norm_rope_spv,
     sizeof(locus_qk_norm_rope_spv), 5, 32},
    {Kernel::kMatvecQ4_KSeg, "matvec_q4_k_seg", locus_matvec_q4_k_seg_spv,
     sizeof(locus_matvec_q4_k_seg_spv), 7, 88},
    {Kernel::kBiasRows, "bias_rows", locus_bias_rows_spv,
     sizeof(locus_bias_rows_spv), 2, 20},
    {Kernel::kMatmulQ5_0, "matmul_q5_0", locus_matmul_q5_0_spv,
     sizeof(locus_matmul_q5_0_spv), 3, 96, locus_matmul_q5_0_small_spv,
     sizeof(locus_matmul_q5_0_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ5_0Id, "matmul_q5_0_id", locus_matmul_q5_0_id_spv,
     sizeof(locus_matmul_q5_0_id_spv), 4, 96,
     locus_matmul_q5_0_id_small_spv, sizeof(locus_matmul_q5_0_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatvecQ5_0B, "matvec_q5_0_b", locus_matvec_q5_0_b_spv,
     sizeof(locus_matvec_q5_0_b_spv), 4, 52},
    {Kernel::kMatmulQ4_0, "matmul_q4_0", locus_matmul_q4_0_spv,
     sizeof(locus_matmul_q4_0_spv), 3, 96, locus_matmul_q4_0_small_spv,
     sizeof(locus_matmul_q4_0_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatvecQ4_0B, "matvec_q4_0_b", locus_matvec_q4_0_b_spv,
     sizeof(locus_matvec_q4_0_b_spv), 4, 52},
    {Kernel::kMatmulF16, "matmul_f16", locus_matmul_f16_spv,
     sizeof(locus_matmul_f16_spv), 3, 96, locus_matmul_f16_small_spv,
     sizeof(locus_matmul_f16_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulBF16, "matmul_bf16", locus_matmul_bf16_spv,
     sizeof(locus_matmul_bf16_spv), 3, 96, locus_matmul_bf16_small_spv,
     sizeof(locus_matmul_bf16_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kLnMod, "ln_mod", locus_ln_mod_spv, sizeof(locus_ln_mod_spv), 3,
     36},
    {Kernel::kHeadNormRope, "head_norm_rope", locus_head_norm_rope_spv,
     sizeof(locus_head_norm_rope_spv), 4, 32},
    {Kernel::kHeadSplit, "head_split", locus_head_split_spv,
     sizeof(locus_head_split_spv), 2, 24},
    {Kernel::kGatedAdd, "gated_add", locus_gated_add_spv,
     sizeof(locus_gated_add_spv), 3, 28},
    {Kernel::kGeluTanh, "gelu_tanh", locus_gelu_tanh_spv,
     sizeof(locus_gelu_tanh_spv), 3, 28},
    {Kernel::kGeluErf, "gelu_erf", locus_gelu_erf_spv,
     sizeof(locus_gelu_erf_spv), 3, 28},
    {Kernel::kSwiglu, "swiglu", locus_swiglu_spv, sizeof(locus_swiglu_spv),
     3, 28},
    {Kernel::kLayerNorm, "layer_norm", locus_layer_norm_spv,
     sizeof(locus_layer_norm_spv), 3, 36},
    {Kernel::kRmsMod, "rms_mod", locus_rms_mod_spv, sizeof(locus_rms_mod_spv),
     3, 36},
    {Kernel::kHeadNormRopeHalf, "head_norm_rope_half",
     locus_head_norm_rope_half_spv, sizeof(locus_head_norm_rope_half_spv),
     4, 32},
    {Kernel::kConv2dGemm, "conv2d_gemm", locus_conv2d_gemm_spv,
     sizeof(locus_conv2d_gemm_spv), 4, 52},
    {Kernel::kMatvecQ8_0NGlu, "matvec_q8_0_n_glu",
     locus_matvec_q8_0_n_glu_spv, sizeof(locus_matvec_q8_0_n_glu_spv), 4,
     52},
    {Kernel::kMatvecQ8_0NNg, "matvec_q8_0_n_ng", locus_matvec_q8_0_n_ng_spv,
     sizeof(locus_matvec_q8_0_n_ng_spv), 3, 52},
    {Kernel::kMatvecQ8_0NGluNg, "matvec_q8_0_n_glu_ng",
     locus_matvec_q8_0_n_glu_ng_spv, sizeof(locus_matvec_q8_0_n_glu_ng_spv),
     4, 52},
    {Kernel::kMatvecQ8_0N2, "matvec_q8_0_n2", locus_matvec_q8_0_n2_spv,
     sizeof(locus_matvec_q8_0_n2_spv), 3, 52},
    {Kernel::kMatvecQ8_0N2Glu, "matvec_q8_0_n2_glu",
     locus_matvec_q8_0_n2_glu_spv, sizeof(locus_matvec_q8_0_n2_glu_spv), 4,
     52},
    {Kernel::kMatvecQ8_0N1, "matvec_q8_0_n1", locus_matvec_q8_0_n1_spv,
     sizeof(locus_matvec_q8_0_n1_spv), 3, 52},
    {Kernel::kMatvecQ8_0N1Glu, "matvec_q8_0_n1_glu",
     locus_matvec_q8_0_n1_glu_spv, sizeof(locus_matvec_q8_0_n1_glu_spv), 4,
     52},
    {Kernel::kMatvecQ4_KN, "matvec_q4_k_n", locus_matvec_q4_k_n_spv,
     sizeof(locus_matvec_q4_k_n_spv), 3, 52},
    {Kernel::kMatvecQ4_KN2, "matvec_q4_k_n2", locus_matvec_q4_k_n2_spv,
     sizeof(locus_matvec_q4_k_n2_spv), 3, 52},
    {Kernel::kMatvecQ6_KN, "matvec_q6_k_n", locus_matvec_q6_k_n_spv,
     sizeof(locus_matvec_q6_k_n_spv), 3, 52},
    {Kernel::kMatvecQ6_KN2, "matvec_q6_k_n2", locus_matvec_q6_k_n2_spv,
     sizeof(locus_matvec_q6_k_n2_spv), 3, 52},
    {Kernel::kMatvecQ4_KNGlu, "matvec_q4_k_n_glu", locus_matvec_q4_k_n_glu_spv,
     sizeof(locus_matvec_q4_k_n_glu_spv), 4, 52},
    {Kernel::kMatvecQ4_KN2Glu, "matvec_q4_k_n2_glu",
     locus_matvec_q4_k_n2_glu_spv, sizeof(locus_matvec_q4_k_n2_glu_spv), 4,
     52},
    {Kernel::kMatvecQ8_0N4, "matvec_q8_0_n4", locus_matvec_q8_0_n4_spv,
     sizeof(locus_matvec_q8_0_n4_spv), 3, 52},
    {Kernel::kMatvecQ8_0N4Glu, "matvec_q8_0_n4_glu",
     locus_matvec_q8_0_n4_glu_spv, sizeof(locus_matvec_q8_0_n4_glu_spv), 4,
     52},
    {Kernel::kMatvecQ4_KN4, "matvec_q4_k_n4", locus_matvec_q4_k_n4_spv,
     sizeof(locus_matvec_q4_k_n4_spv), 3, 52},
    {Kernel::kMatvecQ4_KN4Glu, "matvec_q4_k_n4_glu",
     locus_matvec_q4_k_n4_glu_spv, sizeof(locus_matvec_q4_k_n4_glu_spv), 4,
     52},
    {Kernel::kMatvecQ6_KN4, "matvec_q6_k_n4", locus_matvec_q6_k_n4_spv,
     sizeof(locus_matvec_q6_k_n4_spv), 3, 52},
    {Kernel::kFlashAttn, "flash_attn", locus_flash_attn_spv,
     sizeof(locus_flash_attn_spv), 4, 48, locus_flash_attn_small_spv,
     sizeof(locus_flash_attn_small_spv),
     flash_shared_bytes(VulkanContext::kFlashAttnRows, 32, 16),
     flash_shared_bytes(VulkanContext::kFlashAttnRowsSmall, 16, 8)},
    {Kernel::kMatvecQ4_KGlu, "matvec_q4_k_glu", locus_matvec_q4_k_glu_spv,
     sizeof(locus_matvec_q4_k_glu_spv), 5, 28},
    {Kernel::kAttnCombinePart, "attn_combine_part",
     locus_attn_combine_part_spv, sizeof(locus_attn_combine_part_spv), 2,
     24},
    {Kernel::kMatvecQ3_K, "matvec_q3_k", locus_matvec_q3_k_spv,
     sizeof(locus_matvec_q3_k_spv), 3, 28},
    {Kernel::kMatvecIQ2_S, "matvec_iq2_s", locus_matvec_iq2_s_spv,
     sizeof(locus_matvec_iq2_s_spv), 4, 28},
    {Kernel::kMatvecQ3_KB, "matvec_q3_k_b", locus_matvec_q3_k_b_spv,
     sizeof(locus_matvec_q3_k_b_spv), 4, 52},
    {Kernel::kMatvecIQ2_SB, "matvec_iq2_s_b", locus_matvec_iq2_s_b_spv,
     sizeof(locus_matvec_iq2_s_b_spv), 5, 52},
    {Kernel::kMatvecIQ2_XXSB, "matvec_iq2_xxs_b", locus_matvec_iq2_xxs_b_spv,
     sizeof(locus_matvec_iq2_xxs_b_spv), 5, 52},
    {Kernel::kRmsNormRes, "rmsnorm_res", locus_rmsnorm_res_spv,
     sizeof(locus_rmsnorm_res_spv), 4, 16},
    {Kernel::kMatmulQ3_K, "matmul_q3_k", locus_matmul_q3_k_spv,
     sizeof(locus_matmul_q3_k_spv), 3, 96,
     locus_matmul_q3_k_small_spv, sizeof(locus_matmul_q3_k_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ3_KId, "matmul_q3_k_id", locus_matmul_q3_k_id_spv,
     sizeof(locus_matmul_q3_k_id_spv), 4, 96,
     locus_matmul_q3_k_id_small_spv, sizeof(locus_matmul_q3_k_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ5_K, "matmul_q5_k", locus_matmul_q5_k_spv,
     sizeof(locus_matmul_q5_k_spv), 3, 96,
     locus_matmul_q5_k_small_spv, sizeof(locus_matmul_q5_k_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulQ5_KId, "matmul_q5_k_id", locus_matmul_q5_k_id_spv,
     sizeof(locus_matmul_q5_k_id_spv), 4, 96,
     locus_matmul_q5_k_id_small_spv, sizeof(locus_matmul_q5_k_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulIQ2_S, "matmul_iq2_s", locus_matmul_iq2_s_spv,
     sizeof(locus_matmul_iq2_s_spv), 4, 96,
     locus_matmul_iq2_s_small_spv, sizeof(locus_matmul_iq2_s_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulIQ2_SId, "matmul_iq2_s_id", locus_matmul_iq2_s_id_spv,
     sizeof(locus_matmul_iq2_s_id_spv), 5, 96,
     locus_matmul_iq2_s_id_small_spv, sizeof(locus_matmul_iq2_s_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulIQ2_XXS, "matmul_iq2_xxs", locus_matmul_iq2_xxs_spv,
     sizeof(locus_matmul_iq2_xxs_spv), 4, 96,
     locus_matmul_iq2_xxs_small_spv, sizeof(locus_matmul_iq2_xxs_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatmulIQ2_XXSId, "matmul_iq2_xxs_id",
     locus_matmul_iq2_xxs_id_spv, sizeof(locus_matmul_iq2_xxs_id_spv), 5, 96,
     locus_matmul_iq2_xxs_id_small_spv,
     sizeof(locus_matmul_iq2_xxs_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kRmsNormResB, "rmsnorm_res_b", locus_rmsnorm_res_b_spv,
     sizeof(locus_rmsnorm_res_b_spv), 4, 24},
    {Kernel::kMatmulF32Id, "matmul_f32_id", locus_matmul_f32_id_spv,
     sizeof(locus_matmul_f32_id_spv), 4, 96, locus_matmul_f32_id_small_spv,
     sizeof(locus_matmul_f32_id_small_spv),
     matmul_shared_bytes(VulkanContext::kMatmulBK),
     matmul_shared_bytes(VulkanContext::kMatmulBKSmall)},
    {Kernel::kMatvecQ3_KGlu, "matvec_q3_k_glu", locus_matvec_q3_k_glu_spv,
     sizeof(locus_matvec_q3_k_glu_spv), 5, 28},
    {Kernel::kMatvecQ3_KSeg, "matvec_q3_k_seg", locus_matvec_q3_k_seg_spv,
     sizeof(locus_matvec_q3_k_seg_spv), 7, 88},
    {Kernel::kKvStoreQB, "kv_store_q_b", locus_kv_store_q_b_spv,
     sizeof(locus_kv_store_q_b_spv), 3, 44},
};

/** @returns Whether row i of kDescs is Kernel(i), for every kernel. */
constexpr bool descs_in_enum_order() {
    if (std::size(kDescs) != static_cast<std::size_t>(Kernel::kCount_)) {
        return false;
    }
    for (std::size_t i = 0; i < std::size(kDescs); ++i) {
        if (kDescs[i].kernel != static_cast<Kernel>(i)) {
            return false;
        }
    }
    return true;
}
static_assert(descs_in_enum_order(),
              "kDescs rows must list every Kernel, in enum order");

const KernelDesc& kernel_desc(Kernel k) {
    return kDescs[static_cast<int>(k)];
}

/**
 * @returns Whether SPIR-V `spv` (`bytes` long) reads the NumWorkgroups
 * built-in (gl_NumWorkGroups): a grid-stride kernel, whose grid must
 * stay one dispatch.
 */
bool spv_reads_num_workgroups(const std::uint32_t* spv, std::size_t bytes) {
    constexpr std::uint32_t kOpDecorate = 71, kBuiltIn = 11,
                            kNumWorkgroups = 24;
    const std::size_t n = bytes / 4;
    for (std::size_t i = 5; i < n;) {  // after the 5-word header
        const std::uint32_t words = spv[i] >> 16;
        if (words == 0) {
            break;
        }
        if ((spv[i] & 0xffffu) == kOpDecorate && words >= 4 && i + 3 < n &&
            spv[i + 2] == kBuiltIn && spv[i + 3] == kNumWorkgroups) {
            return true;
        }
        i += words;
    }
    return false;
}

/**
 * Records a gx x gy x gz grid. With a budget `split` (V3D) it goes as
 * vkCmdDispatchBase pieces of at most `split` workgroups each, x first,
 * then y; budget 0 (a kernel that reads gl_NumWorkGroups, or another
 * device) and a grid within the budget go as one dispatch. z is never
 * split: every kernel's grid has gz 1. Each piece sees the same
 * gl_WorkGroupID as in the whole grid, so the results are the same.
 */
void record_grid(VkCommandBuffer cmd, std::uint32_t split, std::uint32_t gx,
                 std::uint32_t gy, std::uint32_t gz) {
    const std::uint64_t column = std::uint64_t{gy} * gz;  // one x step
    if (split == 0 || column * gx <= split) {
        vkCmdDispatch(cmd, gx, gy, gz);
        return;
    }
    if (column <= split) {
        const auto cx = static_cast<std::uint32_t>(split / column);
        for (std::uint32_t x0 = 0; x0 < gx; x0 += cx) {
            vkCmdDispatchBase(cmd, x0, 0, 0, std::min(cx, gx - x0), gy, gz);
        }
        return;
    }
    // One x step is over the budget: split y too, z stays whole.
    const std::uint32_t cy = std::max<std::uint32_t>(1, split / gz);
    for (std::uint32_t x0 = 0; x0 < gx; ++x0) {
        for (std::uint32_t y0 = 0; y0 < gy; y0 += cy) {
            vkCmdDispatchBase(cmd, x0, y0, 0, 1, std::min(cy, gy - y0), gz);
        }
    }
}

}  // namespace

const char* kernel_name(Kernel k) { return kernel_desc(k).name; }

/** @returns phys's minImportedHostPointerAlignment. */
static VkDeviceSize host_import_align(VkPhysicalDevice phys) {
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};
    hp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &hp;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    return hp.minImportedHostPointerAlignment;
}

struct VulkanContext::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    /** Signaled by each batch's submit when spin_wait: end_batch
     *  polls it for up to kSpinBudget before blocking (i#697). */
    VkFence batch_fence = VK_NULL_HANDLE;
    /** Wait for a batch by polling its fence rather than
     *  vkQueueWaitIdle: on MoltenVK by default (LOCUS_VK_SPIN_WAIT=0
     *  or 1 overrides), where the blocking wait's wake-up cost about
     *  0.4 ms a token (Llama 3.2 1B Q4_K_M decode 255 -> 279 tok/s on
     *  an M4 Max). */
    bool spin_wait = false;
    static constexpr std::chrono::milliseconds kSpinBudget{20};

    /** matmul.comp's register prefetch for the quantized weights
     *  (its specialization constant 0): on by default (+7% prefill on
     *  an M4 Max), off on V3D, where it lost 4-5%
     *  (LOCUS_VK_MATMUL_PREFETCH=0 or 1 overrides). Either way the
     *  same values and summation order. */
    bool matmul_prefetch = true;
    /** On V3D a grid of more workgroups than this is recorded as several
     *  dispatches, each its own job (i#682): the kernel's v3d driver
     *  resets the GPU when it takes a long compute job for a hang, and
     *  that job's remaining workgroups are lost without an error. 0:
     *  whole grids (other devices). LOCUS_VK_SPLIT=N overrides, for
     *  every kernel (`split_forced`); else each kernel takes
     *  v3d_split_budget's. */
    std::uint32_t split_groups = 0;
    bool split_forced = false;

    /**
     * Descriptor sets cached by (kernel, buffers): a decode token
     * replays the same dispatch sequence, so after the first token
     * every set is a hit and recording skips the allocate + write.
     * Sets come from a growing list of pools. Destroying any buffer
     * drops the map at once (a recycled VkBuffer handle must never
     * hit a stale set) and frees the pools at the next end_batch,
     * when no recorded command can still reference them.
     */
    static constexpr std::size_t kMaxBufs = 8;
    struct SetKey {
        int kernel;
        std::array<VkBuffer, kMaxBufs> bufs;
        /** The buffer bound as a slice (BindSlice, i#1845): ~0u for
         *  none. A slice of one buffer must not hit another's set. */
        std::uint32_t slice_index = ~0u;
        VkDeviceSize slice_off = 0, slice_range = 0;
        bool operator==(const SetKey&) const = default;
    };
    struct SetKeyHash {
        std::size_t operator()(const SetKey& k) const {
            std::size_t h = static_cast<std::size_t>(k.kernel);
            for (VkBuffer b : k.bufs) {
                h = h * 1000003u ^ std::hash<const void*>{}(b);
            }
            h = h * 1000003u ^ k.slice_index;
            h = h * 1000003u ^ static_cast<std::size_t>(k.slice_off);
            return h * 1000003u ^ static_cast<std::size_t>(k.slice_range);
        }
    };
    std::unordered_map<SetKey, VkDescriptorSet, SetKeyHash> sets;
    std::vector<VkDescriptorPool> dpools;
    std::size_t sets_live = 0;
    bool sets_stale = false;

    VkDescriptorPool new_dpool() {
        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 8192;
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 2048;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &dps;
        VkDescriptorPool p;
        check(vkCreateDescriptorPool(device, &dpi, nullptr, &p),
              "create descriptor pool");
        dpools.push_back(p);
        return p;
    }

    VkDescriptorSet alloc_set(VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsa{};
        dsa.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsa.descriptorSetCount = 1;
        dsa.pSetLayouts = &dsl;
        dsa.descriptorPool = dpools.back();
        VkDescriptorSet ds;
        if (vkAllocateDescriptorSets(device, &dsa, &ds) != VK_SUCCESS) {
            dsa.descriptorPool = new_dpool();
            check(vkAllocateDescriptorSets(device, &dsa, &ds),
                  "allocate descriptor set");
        }
        ++sets_live;
        return ds;
    }

    /** Frees every cached set; only when no batch is pending. */
    void reset_sets() {
        sets.clear();
        for (std::size_t i = 1; i < dpools.size(); ++i) {
            vkDestroyDescriptorPool(device, dpools[i], nullptr);
        }
        dpools.resize(1);
        check(vkResetDescriptorPool(device, dpools[0], 0),
              "reset descriptor pool");
        sets_live = 0;
        sets_stale = false;
    }

    struct Pipe {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        bool small = false;  ///< built from the kernel's alt_spv
        /** This kernel's split budget (record_grid): 0 when its shader
         *  reads gl_NumWorkGroups (a grid-stride loop) or the split is
         *  off. */
        std::uint32_t split = 0;
    };
    Pipe pipes[static_cast<int>(Kernel::kCount_)];

    /** Open batch state (begin_batch .. end_batch). */
    VkCommandBuffer batch_cmd = VK_NULL_HANDLE;
    bool batch_is_open = false;

    /**
     * Timestamps of a timed batch: slot 0 at its begin, one per stage
     * mark (mark_stage) and, under LOCUS_VK_PROFILE=2 or while
     * gpu_profile() records, one after each dispatch, then one at its
     * end. ts_tag[i] names slot i + 1: a kernel (>= 0) or a stage mark
     * (-1 - stage).
     */
    static constexpr std::uint32_t kMaxTs = 4096;
    Profile prof;
    std::vector<int> ts_tag;
    bool per_kernel = false;  // LOCUS_VK_PROFILE=2
    /** This batch reports its dispatches to gpu_profile() (i#1394): it
     *  is timed whole, like under profiling(), but with no barrier
     *  added. batch_phase is its run phase, for the stacks. */
    bool batch_gp = false;
    const char* batch_phase = "";
    /** GPU ticks to host ns for gpu_profile(): a batch is seen done no
     *  earlier than it ended, so each one bounds the offset; the
     *  smallest over the current and previous 10 s is the estimate. */
    double gp_cur = 0.0;
    double gp_prev = 0.0;
    bool gp_have_cur = false;
    bool gp_have_prev = false;
    std::uint64_t gp_epoch_ns = 0;

    /**
     * Reports a timed batch's dispatches to gpu_profile() (i#1394):
     * dispatch i runs from slot i to slot i + 1 (its own timestamp, after
     * it); a stage mark's slot is not a dispatch. Device ticks go to the
     * host clock through the offset estimate, updated by this batch.
     * @param ts The batch's timestamps, slots 0 .. last.
     * @param last The batch's end slot.
     * @param mask The timestamps' valid bits.
     * @param seen_ns Steady-clock ns when the batch was seen done.
     */
    void report_gpu_profile(GpuProfile& gp, const std::uint64_t* ts,
                            std::uint32_t last, std::uint64_t mask,
                            std::uint64_t seen_ns) {
        const auto dev_ns = [&](std::uint64_t t) {
            return static_cast<double>(t & mask) * ts_period_ns;
        };
        constexpr std::uint64_t kEpochNs = 10'000'000'000;
        if (seen_ns - gp_epoch_ns >= kEpochNs) {
            gp_prev = gp_cur;
            gp_have_prev = gp_have_cur;
            gp_have_cur = false;
            gp_epoch_ns = seen_ns;
        }
        const double obs = static_cast<double>(seen_ns) - dev_ns(ts[last]);
        if (!gp_have_cur || obs < gp_cur) {
            gp_cur = obs;
            gp_have_cur = true;
        }
        const double off = gp_have_prev ? std::min(gp_cur, gp_prev) : gp_cur;
        const std::string device = "vulkan " + device_name;
        std::string stack;
        for (std::size_t i = 0; i < ts_tag.size(); ++i) {
            if (ts_tag[i] < 0) {
                continue;  // a stage mark
            }
            const double a = dev_ns(ts[i]) + off;
            const double b = dev_ns(ts[i + 1]) + off;
            if (a <= 0 || b <= a) {
                continue;  // a wrapped or unordered pair
            }
            stack = batch_phase;
            stack += ';';
            stack += kernel_name(static_cast<Kernel>(ts_tag[i]));
            gp.add(device, stack, static_cast<std::uint64_t>(a),
                   static_cast<std::uint64_t>(b));
        }
    }
    VkQueryPool qpool = VK_NULL_HANDLE;
    double ts_period_ns = 0.0;
    /** The queue's timestampValidBits (0: no timestamps). */
    std::uint32_t ts_valid_bits = 0;

    /** Device maxComputeSharedMemorySize (bytes), read at init. */
    std::uint32_t max_shared_mem = 0;
    /** Device maxComputeWorkGroupCount (x, y, z), read at init; the
     *  spec's minimum until then. */
    std::array<std::uint32_t, 3> dev_groups{65535, 65535, 65535};
    /** The limits dispatch() checks: dev_groups, or lower in a test. */
    std::array<std::uint32_t, 3> max_groups{65535, 65535, 65535};
    /** Device maxStorageBufferRange (bytes), read at init; the spec's
     *  minimum (2^27) until then. */
    std::uint64_t dev_storage_range = std::uint64_t{1} << 27;
    /** The limit vulkan_alloc_kv checks: dev_storage_range, or lower
     *  in a test (i#1673). */
    std::uint64_t max_storage_range = std::uint64_t{1} << 27;
    /** Device maxMemoryAllocationSize (Vulkan 1.1), read at init; the
     *  storage range until then (i#1845). */
    std::uint64_t max_alloc = std::uint64_t{1} << 27;
    /** The matvec shaders' ROW_GROUPS_Z (i#1770): min(32768, the x
     *  limit), or the test value, fixed when the pipelines are built. */
    std::uint32_t row_groups_z = 32768;
    std::string device_name;  ///< VkPhysicalDeviceProperties::deviceName
    std::uint32_t vendor_id = 0;  ///< VkPhysicalDeviceProperties::vendorID
    /** The pipeline cache (i#1704); VK_NULL_HANDLE when off. */
    VkPipelineCache pcache = VK_NULL_HANDLE;
    /** Its folder and file name; no folder when the cache is off. */
    std::optional<std::filesystem::path> pcache_dir;
    std::string pcache_name;
    /** Bytes the file gave the cache at init (0: started empty). */
    std::size_t pcache_loaded_bytes = 0;
    /** Whether the cache started from the file, and was written. */
    bool pcache_loaded = false;
    bool pcache_saved = false;
    /** Whether the matmul smaller-tile step-down has been logged. */
    bool matmul_stepdown_logged = false;
    std::chrono::steady_clock::time_point batch_t0;
    /**
     * Device time samples about 1 batch in kTimeEvery (every batch
     * under LOCUS_VK_PROFILE) and scales it: on MoltenVK each timestamp
     * splits the compute encoder, about 0.5% of a decode token. The
     * pick is pseudo-random (xorshift32, fixed seed), so a workload
     * with a fixed batch pattern per token is not always sampled at the
     * same batch.
     */
    static constexpr std::uint32_t kTimeEvery = 16;
    std::uint32_t sample_rng = 0x9e3779b9u;
    bool batch_timed = false;  ///< the open batch carries timestamps
    /** The timed batch also times its stages (mark_stage): 1 timed
     *  batch in VulkanContext::kStageEvery, every one under
     *  LOCUS_VK_PROFILE. */
    bool batch_staged = false;

    /** Records a barrier: the next dispatch sees the writes of the
     *  ones before it. */
    void barrier() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(batch_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
    }

    /** @returns true for about 1 call in `every`. */
    bool sample_batch(std::uint32_t every = kTimeEvery) {
        sample_rng ^= sample_rng << 13;
        sample_rng ^= sample_rng >> 17;
        sample_rng ^= sample_rng << 5;
        return sample_rng % every == 0;
    }
    /** Dispatches recorded in the open batch (added to the metrics at
     *  end_batch, one atomic add per batch). */
    std::uint64_t batch_dispatches = 0;
    /** Kernels dispatched since take_traced_kernels (tracing only). */
    bool traced[static_cast<int>(Kernel::kCount_)]{};

    struct HostBuffer {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* map = nullptr;
        VkDeviceSize bytes = 0;
        /** Host memory imported in place (import_host): not mapped
         *  through Vulkan, not counted in `allocated`. */
        bool imported = false;
        /** What it holds, for the memory-by-kind metrics. */
        MemKind kind = MemKind::kScratch;
        /** Where the data starts in buf: descriptors and copies add
         *  it (an import binds buf below the tensor, at the memory
         *  alignment, and starts here). */
        VkDeviceSize desc_off = 0;
        /** buf's size past desc_off: what a VK_WHOLE_SIZE binding
         *  covers, at least VulkanContext::bound_bytes of the asked
         *  size (i#1814). */
        VkDeviceSize range = 0;
        /** mem is device-local, not mappable (split_memory weights). */
        bool local = false;
        /** While a local buffer's first copy is not recorded: the
         *  host-visible buffer `map` points into, `stage_bytes` long. */
        VkBuffer stage_buf = VK_NULL_HANDLE;
        VkDeviceMemory stage_mem = VK_NULL_HANDLE;
        VkDeviceSize stage_bytes = 0;
        /** In mappable memory because its staging buffer could not be
         *  allocated, not because the device is full (i#1686). */
        bool staging_failed = false;
    };

    /**
     * The mappable memory is not the device's own (a discrete GPU): its
     * first HOST_VISIBLE and HOST_COHERENT type is not DEVICE_LOCAL, and
     * a DEVICE_LOCAL type exists. Weights and tables then live in
     * device-local memory, filled through a staging buffer (i#1121).
     * LOCUS_VK_HOST_WEIGHTS=1 keeps them in mappable memory.
     */
    bool split_memory = false;
    /** The DEVICE_LOCAL memory type's heap (split_memory). */
    std::uint32_t local_heap = ~0u;
    /** Local buffers whose staging copy is not recorded yet. */
    std::vector<HostBuffer*> pending_stage;
    /** Local buffers whose copy is recorded in the open batch: their
     *  staging is freed once it completes (end_batch), and they go back
     *  to pending_stage if it is abandoned. */
    std::vector<HostBuffer*> stage_in_flight;
    /** Bytes of device-local memory held (split_memory), for
     *  memory_available() without VK_EXT_memory_budget. */
    VkDeviceSize local_allocated = 0;

    /** VK_EXT_external_memory_host enabled: import_host works. */
    bool has_host_import = false;
    /** minImportedHostPointerAlignment (page size on Apple). */
    VkDeviceSize import_align = 0;
    /** minStorageBufferOffsetAlignment: a descriptor's offset step. */
    VkDeviceSize storage_align = 0;

    /** VK_EXT_memory_budget present (and enabled). */
    bool has_budget = false;
    /**
     * The driver runs dispatches in submission order with writes
     * visible to later ones (MoltenVK), so dispatch() records no
     * compute-to-compute barrier.
     */
    bool serial_dispatch = false;
    /** The driver is MoltenVK (VK_DRIVER_ID_MOLTENVK). */
    bool moltenvk = false;
    /** shaderFloat16 supported and enabled (f16 kernels built). */
    bool has_f16 = false;
    /** Bytes currently allocated through make_buffer. */
    VkDeviceSize allocated = 0;
    /** fail_allocations_for_test: make_buffer calls left to fail. */
    int fail_allocations = 0;
    /** fail_submits_for_test: end_batch submits left to fail. */
    int fail_submits = 0;
    /** fail_begins_for_test: begin_batch command buffers left to fail
     *  to begin. */
    int fail_begins = 0;
    /** fail_staging_for_test: staging allocations left to fail. */
    int fail_staging = 0;
    /**
     * The staging bytes a batch may hold in flight (i#1686): past it,
     * pending copies go in a one-shot submit and their staging is freed
     * at once. LOCUS_VK_STAGE_CAP_MB, default 256 MB; set_stage_cap_for
     * _test overrides.
     */
    VkDeviceSize stage_cap = [] {
        const std::uint64_t v = sys::env_u64("LOCUS_VK_STAGE_CAP_MB", 0);
        return static_cast<VkDeviceSize>(v != 0 ? v : 256) << 20;
    }();
    /** Staging bytes held now (pending and in flight), and their high
     *  water mark (stage_peak_bytes). */
    VkDeviceSize staged_bytes = 0;
    VkDeviceSize stage_peak = 0;
    /** Staging bytes of the copies recorded in the open batch. */
    VkDeviceSize inflight_bytes = 0;
    /** A weight fell back to mappable memory after a staging failure
     *  (logged once). */
    bool staging_fallback_logged = false;
    /** The heap of the memory type make_buffer last allocated from;
     *  ~0u before the first buffer (i#364). */
    std::uint32_t buffer_heap = ~0u;

    /**
     * @returns The heap the buffers live in: the one make_buffer's
     *     memory type uses, once a buffer exists (i#364: on a discrete
     *     GPU with resizable BAR the first host-visible coherent type
     *     in the table may not be one a storage buffer allows); before
     *     that, the first host-visible coherent type's heap.
     */
    std::uint32_t host_heap() const {
        if (buffer_heap != ~0u) {
            return buffer_heap;
        }
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(phys, &props);
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((props.memoryTypes[i].propertyFlags & want) == want) {
                return props.memoryTypes[i].heapIndex;
            }
        }
        return 0;
    }

    /** Installs the debug messenger that feeds debug_callback. */
    void create_debug_messenger() {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance,
                                  "vkCreateDebugUtilsMessengerEXT"));
        if (create == nullptr) {
            return;
        }
        VkDebugUtilsMessengerCreateInfoEXT ci{};
        ci.sType =
            VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        ci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        ci.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        ci.pfnUserCallback = debug_callback;
        create(instance, &ci, nullptr, &messenger);
    }

    /** A physical device with a compute queue: its first such family. */
    struct Candidate {
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        std::uint32_t family = 0;
        std::uint32_t ts_bits = 0;
    };

    static std::vector<Candidate> candidates(VkInstance inst) {
        std::uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        std::vector<Candidate> out;
        for (auto d : devs) {
            std::uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qs(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qs.data());
            for (std::uint32_t i = 0; i < qn; ++i) {
                if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    out.push_back({d, i, qs[i].timestampValidBits});
                    break;
                }
            }
        }
        return out;
    }

    /** A bare instance (no layers), enough to list the devices. */
    static VkInstance bare_instance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "locus";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
#if defined(__APPLE__)
        const char* ext = "VK_KHR_portability_enumeration";
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &ext;
        ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return inst;
    }

    /** @param want The device index (devices()), or -1 for the first. */
    /**
     * Opens device `want`. With pipelines false (probe()), it stops
     * after the device, queue, command pool and fence: no pipeline,
     * descriptor pool or query pool, so the driver compiles no shader.
     */
    void init(int want, bool pipelines = true) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "locus";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        std::vector<const char*> ilayers;
        std::vector<const char*> iexts;
#if defined(__APPLE__)
        iexts.push_back("VK_KHR_portability_enumeration");
        ici.flags =
            VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
        // Opt-in validation (LOCUS_VK_VALIDATION): turn on the
        // Khronos validation layer with GPU-assisted validation, so
        // the layer bounds-checks shader buffer access on the device
        // and reports an out-of-range SSBO read (e.g. a whole-word
        // Q8_0 read past an under-sized weight buffer) through the
        // debug messenger. Off, and zero cost, by default.
        const bool validate = sys::env_flag("LOCUS_VK_VALIDATION", false);
        const VkValidationFeatureEnableEXT gpu_av[] = {
            VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT};
        VkValidationFeaturesEXT vf{};
        if (validate) {
            ilayers.push_back("VK_LAYER_KHRONOS_validation");
            iexts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            vf.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
            vf.enabledValidationFeatureCount = 1;
            vf.pEnabledValidationFeatures = gpu_av;
            vf.pNext = ici.pNext;
            ici.pNext = &vf;
        }
        ici.enabledLayerCount =
            static_cast<std::uint32_t>(ilayers.size());
        ici.ppEnabledLayerNames = ilayers.data();
        ici.enabledExtensionCount =
            static_cast<std::uint32_t>(iexts.size());
        ici.ppEnabledExtensionNames = iexts.data();
        check(vkCreateInstance(&ici, nullptr, &instance),
              "create instance");
        if (validate) {
            create_debug_messenger();
        }

        std::uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance, &n, nullptr);
        if (n == 0) {
            throw std::runtime_error("vulkan: no devices");
        }
        // The devices with a compute queue, in enumeration order; the
        // index a caller picks (i#572) counts these only.
        const std::vector<Candidate> cands = candidates(instance);
        if (cands.empty()) {
            throw std::runtime_error("vulkan: no compute queue");
        }
        const std::size_t pick = want < 0 ? 0 : static_cast<std::size_t>(want);
        if (pick >= cands.size()) {
            throw std::out_of_range(
                "vulkan: no device " + std::to_string(want) + " (" +
                std::to_string(cands.size()) + " with a compute queue)");
        }
        phys = cands[pick].phys;
        queue_family = cands[pick].family;
        ts_valid_bits = cands[pick].ts_bits;

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        std::vector<const char*> dexts;
        // Enabled through dci.pNext when the device has it.
        VkPhysicalDeviceShaderFloat16Int8Features f16f{};
        f16f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
#if defined(__APPLE__)
        dexts.push_back("VK_KHR_portability_subset");
#endif
        {
            std::uint32_t en = 0;
            vkEnumerateDeviceExtensionProperties(phys, nullptr, &en,
                                                 nullptr);
            std::vector<VkExtensionProperties> exts(en);
            vkEnumerateDeviceExtensionProperties(phys, nullptr, &en,
                                                 exts.data());
            bool has_driver_props = false;
            bool has_f16_ext = false;
            for (const auto& e : exts) {
                has_f16_ext =
                    has_f16_ext ||
                    std::strcmp(e.extensionName,
                                VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) ==
                        0;
                if (std::strcmp(e.extensionName,
                                VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) ==
                    0) {
                    has_budget = true;
                    dexts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                }
                // LOCUS_VK_NO_IMPORT=1 keeps copying weights (to check
                // the copy path, or compare).
                if (std::strcmp(e.extensionName,
                                VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) ==
                        0 &&
                    !sys::env_flag("LOCUS_VK_NO_IMPORT", false)) {
                    import_align = host_import_align(phys);
                    VkPhysicalDeviceProperties pp;
                    vkGetPhysicalDeviceProperties(phys, &pp);
                    storage_align =
                        pp.limits.minStorageBufferOffsetAlignment;
                    has_host_import = import_align > 0;
                    if (has_host_import) {
                        dexts.push_back(
                            VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
                    }
                }
                has_driver_props =
                    has_driver_props ||
                    std::strcmp(e.extensionName,
                                VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME) ==
                        0;
            }
            // LOCUS_VK_NO_F16=1 takes the no-shaderFloat16 path on any
            // device (to check the fallback).
            if (has_f16_ext && !sys::env_flag("LOCUS_VK_NO_F16", false)) {
                // The f16 kernels (--prefill-f16) need shaderFloat16;
                // without it they are not built and the flag is a
                // no-op.
                VkPhysicalDeviceFeatures2 f2{};
                f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                f2.pNext = &f16f;
                vkGetPhysicalDeviceFeatures2(phys, &f2);
                has_f16 = f16f.shaderFloat16 == VK_TRUE;
                if (has_f16) {
                    dexts.push_back(
                        VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
                    f16f.shaderInt8 = VK_FALSE;
                    f16f.pNext = nullptr;
                    dci.pNext = &f16f;
                }
            }
            if (has_driver_props) {
                VkPhysicalDeviceDriverProperties dp{};
                dp.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                VkPhysicalDeviceProperties2 p2{};
                p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p2.pNext = &dp;
                vkGetPhysicalDeviceProperties2(phys, &p2);
                // MoltenVK records compute into serial Metal compute
                // encoders: each dispatch completes, writes visible,
                // before the next starts. A pipeline barrier there
                // only splits the encoder (~19 us each on an M4 Max),
                // so skip them; LOCUS_VK_BARRIERS=1 keeps them.
                moltenvk = dp.driverID == VK_DRIVER_ID_MOLTENVK;
                serial_dispatch =
                    moltenvk && !sys::env_flag("LOCUS_VK_BARRIERS", false);
                // NVIDIA's driver fails to import a file mapping
                // (VK_ERROR_OUT_OF_DEVICE_MEMORY), and after one failed
                // import every later allocation of the device fails the
                // same way (i#1122): copy the weights there instead.
                if (dp.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
                    has_host_import = false;
                }
            }
        }
        {
            spin_wait = sys::env_str("LOCUS_VK_SPIN_WAIT")
                            ? sys::env_flag("LOCUS_VK_SPIN_WAIT", true)
                            : moltenvk;
        }
        dci.enabledExtensionCount =
            static_cast<std::uint32_t>(dexts.size());
        dci.ppEnabledExtensionNames = dexts.data();
        check(vkCreateDevice(phys, &dci, nullptr, &device),
              "create device");
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        {
            VkPhysicalDeviceMemoryProperties mp;
            vkGetPhysicalDeviceMemoryProperties(phys, &mp);
            const VkMemoryPropertyFlags host =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            bool host_is_local = false;
            for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((mp.memoryTypes[i].propertyFlags & host) == host) {
                    host_is_local = (mp.memoryTypes[i].propertyFlags &
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) !=
                                    0;
                    break;
                }
            }
            for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((mp.memoryTypes[i].propertyFlags &
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    local_heap = mp.memoryTypes[i].heapIndex;
                    break;
                }
            }
            split_memory = !host_is_local && local_heap != ~0u &&
                           !sys::env_flag("LOCUS_VK_HOST_WEIGHTS", false);
        }

        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = queue_family;
        check(vkCreateCommandPool(device, &cpi, nullptr, &pool),
              "create command pool");
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device, &fci, nullptr, &batch_fence),
              "create fence");
        if (!pipelines) {
            return;
        }

        {
            VkPhysicalDeviceProperties pp;
            vkGetPhysicalDeviceProperties(phys, &pp);
            max_shared_mem = pp.limits.maxComputeSharedMemorySize;
            for (int a = 0; a < 3; ++a) {
                dev_groups[a] = pp.limits.maxComputeWorkGroupCount[a];
            }
            max_groups = dev_groups;
            dev_storage_range = pp.limits.maxStorageBufferRange;
            max_storage_range = dev_storage_range;
            // Without Vulkan 1.1, no weight past the storage range is
            // made (the storage range stands for the allocation cap).
            max_alloc = dev_storage_range;
            if (pp.apiVersion >= VK_API_VERSION_1_1) {
                VkPhysicalDeviceMaintenance3Properties m3{};
                m3.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
                VkPhysicalDeviceProperties2 p2{};
                p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p2.pNext = &m3;
                vkGetPhysicalDeviceProperties2(phys, &p2);
                max_alloc = m3.maxMemoryAllocationSize;
            }
            const std::uint32_t rgz = g_row_groups_z_for_test.load();
            row_groups_z =
                std::min(rgz != 0 ? rgz : 32768u, dev_groups[0]);
            device_name = pp.deviceName;
            vendor_id = pp.vendorID;
            matmul_prefetch =
                sys::env_str("LOCUS_VK_MATMUL_PREFETCH")
                    ? sys::env_flag("LOCUS_VK_MATMUL_PREFETCH", true)
                    : device_name.find("V3D") == std::string::npos;
            // Set but not a number: 0, no split, as before.
            split_forced = sys::env_str("LOCUS_VK_SPLIT").has_value();
            split_groups =
                split_forced
                    ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                          sys::env_u64("LOCUS_VK_SPLIT", 0), UINT32_MAX))
                : device_name.find("V3D") != std::string::npos
                    ? kV3dSplitGroups
                    : 0;
        }
        if (!has_f16) {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr,
                             "locus: Vulkan device has no shaderFloat16: "
                             "f16 kernels skipped (--prefill-f16 off)\n");
            }
        }
        open_pipeline_cache();
        for (int k = 0; k < static_cast<int>(Kernel::kCount_);
             ++k) {
            if (has_f16 ||
                !VulkanContext::kernel_needs_f16(static_cast<Kernel>(k))) {
                create_pipe(static_cast<Kernel>(k));
            }
        }
        save_pipeline_cache();

        new_dpool();

        // Timestamps on a sampled batch (the device time metric; every
        // batch under LOCUS_VK_PROFILE): its two ends and each stage
        // mark; LOCUS_VK_PROFILE=2 adds one per dispatch.
        VkPhysicalDeviceProperties pp;
        vkGetPhysicalDeviceProperties(phys, &pp);
        if (VulkanContext::profiling() ||
            (ts_valid_bits > 0 && pp.limits.timestampPeriod > 0.0f)) {
            ts_period_ns = pp.limits.timestampPeriod;
            VkQueryPoolCreateInfo qpi{};
            qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpi.queryCount = kMaxTs;
            per_kernel = sys::env_u64("LOCUS_VK_PROFILE", 0) >= 2;
            check(vkCreateQueryPool(device, &qpi, nullptr, &qpool),
                  "create query pool");
        }
    }

    /**
     * Makes pcache (i#1704), seeded from this device's file when its
     * header matches. Every pipeline is built through it; on MoltenVK it
     * keeps the SPIR-V to Metal conversion, which no driver cache does.
     * A context with the cache off, or whose cache cannot be made,
     * builds with no cache, as before. Two GPUs, or two drivers, read
     * and write different files (pipeline_cache_file_name).
     */
    void open_pipeline_cache() {
        std::string why_off;
        pcache_dir = pipeline_cache_dir(why_off);
        if (!pcache_dir) {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr,
                             "locus: Vulkan pipeline cache off (%s)\n",
                             why_off.c_str());
            }
            return;
        }
        VkPhysicalDeviceProperties pp;
        vkGetPhysicalDeviceProperties(phys, &pp);
        PipelineCacheKey key;
        key.vendor = pp.vendorID;
        key.device = pp.deviceID;
        key.driver = pp.driverVersion;
        std::memcpy(key.uuid.data(), pp.pipelineCacheUUID, key.uuid.size());
        pcache_name = pipeline_cache_file_name(key);
        std::vector<std::uint8_t> data =
            read_pipeline_cache(*pcache_dir / pcache_name);
        if (!data.empty() && !pipeline_cache_header_ok(data, key)) {
            data.clear();  // another device's or a cut file: start empty
        }
        VkPipelineCacheCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pci.initialDataSize = data.size();
        pci.pInitialData = data.empty() ? nullptr : data.data();
        if (vkCreatePipelineCache(device, &pci, nullptr, &pcache) !=
            VK_SUCCESS) {
            pcache = VK_NULL_HANDLE;
            pci.initialDataSize = 0;
            pci.pInitialData = nullptr;
            if (data.empty() ||
                vkCreatePipelineCache(device, &pci, nullptr, &pcache) !=
                    VK_SUCCESS) {
                pcache = VK_NULL_HANDLE;
                pcache_dir.reset();
                return;
            }
            data.clear();
        }
        pcache_loaded_bytes = data.size();
        pcache_loaded = !data.empty();
    }

    /**
     * Writes pcache's data to its file when it differs in size from
     * what was loaded (a warm start writes nothing). Another context
     * of the same device may write the same file at the same time:
     * each write is whole (write_pipeline_cache), and the last wins. A
     * failure logs one line; the context goes on.
     */
    void save_pipeline_cache() {
        if (pcache == VK_NULL_HANDLE || !pcache_dir) {
            return;
        }
        std::size_t size = 0;
        if (vkGetPipelineCacheData(device, pcache, &size, nullptr) !=
                VK_SUCCESS ||
            size == pcache_loaded_bytes || size > kPipelineCacheMaxBytes) {
            return;
        }
        std::vector<std::uint8_t> data(size);
        if (vkGetPipelineCacheData(device, pcache, &size, data.data()) !=
            VK_SUCCESS) {
            return;
        }
        data.resize(size);
        std::string error;
        if (!write_pipeline_cache(*pcache_dir, pcache_name, data, error)) {
            std::fprintf(stderr,
                         "locus: Vulkan pipeline cache not saved: %s\n",
                         error.c_str());
            return;
        }
        pcache_saved = true;
    }

    void create_pipe(Kernel k) {
        const KernelDesc& kd = kernel_desc(k);
        Pipe& p = pipes[static_cast<int>(k)];

        std::vector<VkDescriptorSetLayoutBinding> binds(
            kd.n_buffers);
        for (std::uint32_t i = 0; i < kd.n_buffers; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType =
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = kd.n_buffers;
        dli.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout(device, &dli, nullptr,
                                          &p.dsl),
              "create dsl");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.size = kd.push_bytes;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &p.dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device, &pli, nullptr,
                                     &p.layout),
              "create pipeline layout");

        // Pick the smaller-tile variant when the device's shared
        // memory cannot fit this kernel's default stage (LOCUS_VK_
        // MATMUL_SMALL forces it so a roomy device can test the
        // variant too). Keeps the GPU path on tight devices instead
        // of failing pipeline creation or vanishing to the CPU.
        const std::uint32_t* spv = kd.spv;
        std::size_t spv_bytes = kd.spv_bytes;
        if (kd.alt_spv != nullptr) {
            const bool over = kd.shared_bytes > max_shared_mem;
            const bool forced = sys::env_flag("LOCUS_VK_MATMUL_SMALL", false);
            if (over || forced) {
                p.small = true;
                spv = kd.alt_spv;
                spv_bytes = kd.alt_spv_bytes;
                if (!matmul_stepdown_logged) {
                    matmul_stepdown_logged = true;
                    if (over) {
                        std::fprintf(
                            stderr,
                            "locus: Vulkan matmul tile needs %u B "
                            "shared memory, over this device's "
                            "maxComputeSharedMemorySize %u B; using "
                            "the smaller-tile variant (%u B).\n",
                            kd.shared_bytes, max_shared_mem,
                            kd.alt_shared_bytes);
                    } else {
                        std::fprintf(
                            stderr,
                            "locus: LOCUS_VK_MATMUL_SMALL set; using "
                            "the smaller-tile matmul variant (%u B).\n",
                            kd.alt_shared_bytes);
                    }
                }
            }
        }

        VkShaderModuleCreateInfo smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv_bytes;
        smi.pCode = spv;
        VkShaderModule sm;
        check(vkCreateShaderModule(device, &smi, nullptr, &sm),
              "create shader module");

        VkComputePipelineCreateInfo cpci{};
        cpci.sType =
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        // matmul.comp's constant 0, and the matvec shaders' constant 1
        // (ROW_GROUPS_Z, i#1770). An entry for a constant a shader does
        // not declare has no effect (Vulkan spec), so every pipeline
        // gets constant 1.
        struct {
            VkBool32 prefetch;
            std::uint32_t row_groups_z;
        } const spec_data{matmul_prefetch ? VK_TRUE : VK_FALSE,
                          row_groups_z};
        const VkSpecializationMapEntry spec_entries[2] = {
            {0, 0, sizeof(VkBool32)},
            {1, sizeof(VkBool32), sizeof(std::uint32_t)}};
        const bool matmul = std::string_view(kd.name).starts_with("matmul_");
        VkSpecializationInfo spec{};
        spec.mapEntryCount = matmul ? 2 : 1;
        spec.pMapEntries = matmul ? spec_entries : spec_entries + 1;
        spec.dataSize = sizeof(spec_data);
        spec.pData = &spec_data;
        cpci.stage.pSpecializationInfo = &spec;
        cpci.layout = p.layout;
        if (split_groups > 0) {
            cpci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        }
        p.split = split_groups == 0 || spv_reads_num_workgroups(spv, spv_bytes)
                      ? 0
                  : split_forced ? split_groups
                                 : v3d_split_budget(kd.name);
        check(vkCreateComputePipelines(device, pcache, 1,
                                       &cpci, nullptr,
                                       &p.pipeline),
              "create pipeline");
        vkDestroyShaderModule(device, sm, nullptr);
    }

    /**
     * A device-local buffer of `size` bytes and the host-visible
     * staging buffer its first fill goes through (split_memory): `map`
     * points into the staging buffer until record_staged copies it.
     *
     * @param size The bytes.
     * @param kind What it holds (weights or a table).
     * @param staging_failed Set when the device buffer fit but its
     *     staging buffer did not (i#1686): the device is not full.
     * @param stage False for a buffer only the GPU fills (a KV mirror,
     *     i#1687): no staging buffer and no host mapping.
     * @returns The buffer, or one with no `buf` when either allocation
     *     fails (out of device memory), with nothing left behind.
     */
    HostBuffer make_local(VkDeviceSize size, MemKind kind,
                          bool& staging_failed, bool stage = true) {
        staging_failed = false;
        HostBuffer b;
        b.kind = kind;
        b.local = true;
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(phys, &props);
        const auto pick = [&](std::uint32_t bits,
                              VkMemoryPropertyFlags want) {
            for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
                if ((bits & (1u << i)) &&
                    (props.memoryTypes[i].propertyFlags & want) == want) {
                    return i;
                }
            }
            return ~0u;
        };
        // One buffer and its memory; false (nothing kept) on failure.
        const auto make = [&](VkDeviceSize bsize, VkBufferUsageFlags usage,
                              VkMemoryPropertyFlags want, VkBuffer& buf,
                              VkDeviceMemory& mem, VkDeviceSize& bytes) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = bsize;
            bci.usage = usage;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(device, &bci, nullptr, &buf) != VK_SUCCESS) {
                buf = VK_NULL_HANDLE;
                return false;
            }
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device, buf, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = pick(req.memoryTypeBits, want);
            if (mai.memoryTypeIndex == ~0u ||
                vkAllocateMemory(device, &mai, nullptr, &mem) != VK_SUCCESS) {
                mem = VK_NULL_HANDLE;
                vkDestroyBuffer(device, buf, nullptr);
                buf = VK_NULL_HANDLE;
                return false;
            }
            if (vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS) {
                vkFreeMemory(device, mem, nullptr);
                vkDestroyBuffer(device, buf, nullptr);
                buf = VK_NULL_HANDLE;
                mem = VK_NULL_HANDLE;
                return false;
            }
            bytes = req.size;
            return true;
        };
        VkDeviceSize stage_alloc = 0;
        // The device buffer takes the tail slack; its staging buffer,
        // copied from, holds only the asked bytes.
        if (!make(VulkanContext::bound_bytes(size),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b.buf, b.mem,
                  b.bytes)) {
            return HostBuffer{};
        }
        if (!stage) {
            b.range = VulkanContext::bound_bytes(size);
            local_allocated += b.bytes;
            gpu_metrics(GpuApi::kVulkan)
                .add_bytes(kind, static_cast<std::int64_t>(b.bytes));
            return b;
        }
        // The staging buffer, mapped; false (nothing kept) on failure.
        const auto make_stage = [&] {
            if (fail_staging > 0) {
                --fail_staging;  // fail_staging_for_test
                return false;
            }
            if (!make(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      b.stage_buf, b.stage_mem, stage_alloc)) {
                return false;
            }
            if (vkMapMemory(device, b.stage_mem, 0, VK_WHOLE_SIZE, 0,
                            &b.map) != VK_SUCCESS) {
                vkFreeMemory(device, b.stage_mem, nullptr);
                vkDestroyBuffer(device, b.stage_buf, nullptr);
                b.stage_buf = VK_NULL_HANDLE;
                b.stage_mem = VK_NULL_HANDLE;
                b.map = nullptr;
                return false;
            }
            return true;
        };
        // Bound the staging held (i#1686): past the cap, the copies not
        // yet recorded go now and free their staging.
        if (staged_bytes + size > stage_cap) {
            flush_pending_now();
        }
        // A failed staging allocation may be host memory that pending
        // staging holds: flush that and try once more.
        bool staged = make_stage();
        if (!staged && !pending_stage.empty()) {
            flush_pending_now();
            staged = make_stage();
        }
        if (!staged) {
            vkFreeMemory(device, b.mem, nullptr);
            vkDestroyBuffer(device, b.buf, nullptr);
            staging_failed = true;
            return HostBuffer{};
        }
        b.stage_bytes = size;
        b.range = VulkanContext::bound_bytes(size);
        staged_bytes += size;
        stage_peak = std::max(stage_peak, staged_bytes);
        local_allocated += b.bytes;
        gpu_metrics(GpuApi::kVulkan)
            .add_bytes(kind, static_cast<std::int64_t>(b.bytes));
        return b;
    }

    /** Frees a staging buffer (and unmaps it). */
    void free_stage(VkBuffer buf, VkDeviceMemory mem) {
        vkUnmapMemory(device, mem);
        vkFreeMemory(device, mem, nullptr);
        vkDestroyBuffer(device, buf, nullptr);
    }

    /** hb's staging buffer, freed; its `map` cleared. */
    void drop_stage(HostBuffer& hb) {
        if (hb.stage_buf != VK_NULL_HANDLE) {
            free_stage(hb.stage_buf, hb.stage_mem);
            staged_bytes -= hb.stage_bytes;
        }
        hb.stage_buf = VK_NULL_HANDLE;
        hb.stage_mem = VK_NULL_HANDLE;
        hb.map = nullptr;
    }

    /** The batch that copied stage_in_flight completed: free their
     *  staging. */
    void finish_staged() {
        for (HostBuffer* hb : stage_in_flight) {
            drop_stage(*hb);
        }
        stage_in_flight.clear();
        inflight_bytes = 0;
    }

    /**
     * Copies every pending staged buffer into its local one in a
     * one-shot command buffer, submitted and waited for now, then frees
     * their staging (i#1686). It runs ahead of the open batch, which is
     * submitted later on the same queue: queue submission order plus
     * the transfer-to-compute barrier here make the copies visible to
     * that batch's dispatches. That holds only because both go to the
     * one queue; a separate transfer queue would need a semaphore.
     * A pending buffer is always filled already: create_buffer's
     * callers fill a weight or table buffer before the next context
     * call.
     * @throws std::runtime_error when the submit fails; the buffers then
     *     stay pending, their staging kept, for the next record.
     */
    void flush_pending_now() {
        if (pending_stage.empty()) {
            return;
        }
        VkCommandBufferAllocateInfo cba{};
        cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cba.commandPool = pool;
        cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cba.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device, &cba, &cb),
              "allocate command buffer");
        ++live_cmds;
        VkFence fence = VK_NULL_HANDLE;
        // Frees the command buffer and fence however this ends; after a
        // submit, only once the queue no longer reads the buffer.
        struct Cleanup {
            Impl& im;
            VkCommandBuffer& cb;
            VkFence& fence;
            bool submitted = false;
            ~Cleanup() {
                if (submitted && fence != VK_NULL_HANDLE) {
                    vkWaitForFences(im.device, 1, &fence, VK_TRUE,
                                    UINT64_MAX);
                }
                if (fence != VK_NULL_HANDLE) {
                    vkDestroyFence(im.device, fence, nullptr);
                }
                vkFreeCommandBuffers(im.device, im.pool, 1, &cb);
                --im.live_cmds;
            }
        } cleanup{*this, cb, fence};
        VkCommandBufferBeginInfo cbb{};
        cbb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &cbb), "begin cmd");
        for (HostBuffer* hb : pending_stage) {
            const VkBufferCopy region{0, 0, hb->stage_bytes};
            vkCmdCopyBuffer(cb, hb->stage_buf, hb->buf, 1, &region);
        }
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cb), "end cmd");
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device, &fci, nullptr, &fence), "create fence");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue, 1, &si, fence), "submit");
        cleanup.submitted = true;
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX),
              "wait fence");
        for (HostBuffer* hb : pending_stage) {
            drop_stage(*hb);
        }
        pending_stage.clear();
    }

    /** Command buffers allocated and not yet freed (batch_cmd), for
     *  command_buffers_for_test(). */
    int live_cmds = 0;

    /** Frees batch_cmd (which the GPU must no longer be reading). */
    void free_batch_cmd() {
        vkFreeCommandBuffers(device, pool, 1, &batch_cmd);
        batch_cmd = VK_NULL_HANDLE;
        --live_cmds;
    }

    /** The batch that recorded stage_in_flight's copies did not run (or
     *  may not have): copy them again in the next one. Their staging is
     *  still there, so a second copy is harmless. */
    void requeue_staged() {
        pending_stage.insert(pending_stage.end(), stage_in_flight.begin(),
                             stage_in_flight.end());
        stage_in_flight.clear();
        inflight_bytes = 0;
    }

    /**
     * Records the copy of every pending staged buffer into its local
     * one, then one transfer-to-compute barrier, in the open batch. The
     * buffers stay in stage_in_flight with their staging until the
     * batch completes (finish_staged frees it and clears `map`: a local
     * buffer is written once), or go back to pending_stage if it is
     * abandoned, so an abandoned batch never leaves a buffer unfilled.
     * When the batch would then hold more staging than stage_cap, the
     * copies go in a one-shot submit instead (flush_pending_now), so a
     * first forward never holds staging for the whole model (i#1686).
     */
    void record_staged() {
        VkDeviceSize pending_bytes = 0;
        for (const HostBuffer* hb : pending_stage) {
            pending_bytes += hb->stage_bytes;
        }
        if (inflight_bytes + pending_bytes > stage_cap) {
            flush_pending_now();
            return;
        }
        for (HostBuffer* hb : pending_stage) {
            const VkBufferCopy region{0, 0, hb->stage_bytes};
            vkCmdCopyBuffer(batch_cmd, hb->stage_buf, hb->buf, 1, &region);
            stage_in_flight.push_back(hb);
        }
        inflight_bytes += pending_bytes;
        pending_stage.clear();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(batch_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
    }

    HostBuffer make_buffer(VkDeviceSize size, MemKind kind) {
        if (fail_allocations > 0) {
            // fail_allocations_for_test: fail as the device would.
            --fail_allocations;
            throw std::runtime_error("vulkan: allocate memory");
        }
        bool staging_failed = false;
        if (split_memory &&
            (kind == MemKind::kWeights || kind == MemKind::kTable)) {
            HostBuffer lb = make_local(size, kind, staging_failed);
            if (lb.buf != VK_NULL_HANDLE) {
                return lb;
            }
            // The device's memory is full, or the host refused the
            // staging buffer: mappable memory, as before.
        }
        HostBuffer b;
        b.kind = kind;
        b.staging_failed = staging_failed;
        if (staging_failed && !staging_fallback_logged) {
            // It stays in mappable memory until it is evicted and
            // loaded again; the next weights still try the device.
            staging_fallback_logged = true;
            std::fprintf(stderr,
                         "locus: vulkan: no host memory for a %llu-byte "
                         "staging buffer; that weight stays in system "
                         "memory (later weights still go to the GPU)\n",
                         static_cast<unsigned long long>(size));
        }
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = VulkanContext::bound_bytes(size);
        // Transfer usage: copy_buffer may copy to or from it (a KV
        // mirror's pulls and pushes, i#1687).
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bci, nullptr, &b.buf),
              "create buffer");
        b.range = bci.size;
        try {
            fill_buffer(b, size, kind);
        } catch (...) {
            // A failed allocation (out of device memory), bind or map
            // leaves no buffer or memory behind (i#976).
            if (b.mem != VK_NULL_HANDLE) {
                if (b.map != nullptr) {
                    vkUnmapMemory(device, b.mem);
                }
                vkFreeMemory(device, b.mem, nullptr);
                allocated -= b.bytes;
                gpu_metrics(GpuApi::kVulkan)
                    .add_bytes(kind, -static_cast<std::int64_t>(b.bytes));
            }
            vkDestroyBuffer(device, b.buf, nullptr);
            throw;
        }
        return b;
    }

    /** make_buffer's allocation, binding and mapping of b.buf. */
    void fill_buffer(HostBuffer& b, VkDeviceSize size, MemKind kind) {

        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.buf, &req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(phys, &props);
        std::uint32_t type = ~0u;
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (std::uint32_t i = 0;
             i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (props.memoryTypes[i].propertyFlags & want) ==
                    want) {
                type = i;
                break;
            }
        }
        if (type == ~0u) {
            throw std::runtime_error(
                "vulkan: no host-visible memory");
        }
        buffer_heap = props.memoryTypes[type].heapIndex;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        // Into a local: a failed call leaves its output undefined, and
        // make_buffer's cleanup reads b.mem.
        VkDeviceMemory mem = VK_NULL_HANDLE;
        const VkResult got = vkAllocateMemory(device, &mai, nullptr, &mem);
        if (got != VK_SUCCESS) {
            // Which allocation, from which heap, with how much of this
            // context's already out (i#1164: a full suite failed here
            // with the device-local budget far from spent).
            const auto mb = [](VkDeviceSize n) {
                return std::to_string(n >> 20) + " MB";
            };
            std::string what =
                "allocate memory (" + mb(req.size) + " host-visible, type " +
                std::to_string(type) + ", heap " +
                std::to_string(buffer_heap) + " of " +
                mb(props.memoryHeaps[buffer_heap].size) +
                "; this context has " + mb(allocated);
            if (has_budget) {
                // The budget extension's view of that heap: the
                // process's usage and what the driver allows.
                VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{};
                bud.sType = kBudgetSType;
                VkPhysicalDeviceMemoryProperties2 p2{};
                p2.sType = kProps2SType;
                p2.pNext = &bud;
                vkGetPhysicalDeviceMemoryProperties2(phys, &p2);
                what += "; heap usage " + mb(bud.heapUsage[buffer_heap]) +
                        " of budget " + mb(bud.heapBudget[buffer_heap]);
            }
            what += ")";
            check(got, what.c_str());
        }
        b.mem = mem;
        b.bytes = req.size;
        allocated += req.size;
        gpu_metrics(GpuApi::kVulkan)
            .add_bytes(kind, static_cast<std::int64_t>(req.size));
        check(vkBindBufferMemory(device, b.buf, b.mem, 0),
              "bind memory");
        void* map = nullptr;
        check(vkMapMemory(device, b.mem, 0, size, 0, &map), "map memory");
        b.map = map;
    }

    /**
     * import_host's work: the pages around [ptr, ptr + mapped) as
     * imported host memory, a buffer of `bytes` bound at ptr.
     * @returns The buffer, or an empty one (b.buf null) on any
     *          mismatch.
     */
    HostBuffer import_buffer(const void* ptr, VkDeviceSize bytes,
                             VkDeviceSize mapped) {
        HostBuffer b;
        if (!has_host_import || bytes == 0 || mapped == 0 ||
            mapped > bytes) {
            return b;
        }
        const auto p = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uintptr_t base = p / import_align * import_align;
        const std::uintptr_t end =
            (p + mapped + import_align - 1) / import_align * import_align;
        if (p + VulkanContext::bound_bytes(bytes) > end) {
            // The padding or the tail slack (i#1814) would reach an
            // unmapped page: the caller copies instead.
            return b;
        }
        auto props_fn =
            reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device,
                                    "vkGetMemoryHostPointerPropertiesEXT"));
        if (props_fn == nullptr) {
            return b;
        }
        VkMemoryHostPointerPropertiesEXT hpp{};
        hpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (props_fn(device,
                     VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                     reinterpret_cast<void*>(base), &hpp) != VK_SUCCESS) {
            return b;
        }
        VkExternalMemoryBufferCreateInfo ebci{};
        ebci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ebci.handleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        // The buffer is bound at the memory alignment below ptr (MoltenVK
        // wants 256 for imports; GGUF tensors are 32-aligned) and its
        // descriptors start at the remainder.
        const VkDeviceSize off = p - base;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ebci;
        bci.size = bytes + 256;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &b.buf) != VK_SUCCESS) {
            b.buf = VK_NULL_HANDLE;
            return b;
        }
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.buf, &req);
        const VkDeviceSize bind = off / req.alignment * req.alignment;
        const VkDeviceSize rem = off - bind;
        if (req.alignment <= 256) {
            // Now the alignment is known: rem + bytes and the slack.
            vkDestroyBuffer(device, b.buf, nullptr);
            bci.size = rem + VulkanContext::bound_bytes(bytes);
            if (vkCreateBuffer(device, &bci, nullptr, &b.buf) !=
                VK_SUCCESS) {
                return HostBuffer{};
            }
            vkGetBufferMemoryRequirements(device, b.buf, &req);
        }
        if (bind % req.alignment != 0) {
            vkDestroyBuffer(device, b.buf, nullptr);
            return HostBuffer{};
        }
        std::uint32_t type = ~0u;
        const std::uint32_t bits = req.memoryTypeBits & hpp.memoryTypeBits;
        for (std::uint32_t i = 0; i < 32; ++i) {
            if ((bits & (1u << i)) != 0) {
                type = i;
                break;
            }
        }
        if (type == ~0u || req.alignment > 256 || storage_align == 0 ||
            rem % storage_align != 0 || bind + req.size > end - base) {
            vkDestroyBuffer(device, b.buf, nullptr);
            return HostBuffer{};
        }
        VkImportMemoryHostPointerInfoEXT imp{};
        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        imp.handleType =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = reinterpret_cast<void*>(base);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &imp;
        mai.allocationSize = end - base;
        mai.memoryTypeIndex = type;
        if (vkAllocateMemory(device, &mai, nullptr, &b.mem) != VK_SUCCESS ||
            vkBindBufferMemory(device, b.buf, b.mem, bind) != VK_SUCCESS) {
            if (b.mem != VK_NULL_HANDLE) {
                vkFreeMemory(device, b.mem, nullptr);
            }
            vkDestroyBuffer(device, b.buf, nullptr);
            return HostBuffer{};
        }
        b.map = const_cast<void*>(ptr);
        b.bytes = end - base;
        b.imported = true;
        b.kind = MemKind::kMapped;
        b.desc_off = rem;
        b.range = bci.size - rem;
        gpu_metrics(GpuApi::kVulkan)
            .add_bytes(b.kind, static_cast<std::int64_t>(b.bytes));
        return b;
    }

    void destroy_buffer(HostBuffer& b) {
        if (b.mem != VK_NULL_HANDLE) {
            gpu_metrics(GpuApi::kVulkan)
                .add_bytes(b.kind, -static_cast<std::int64_t>(b.bytes));
        }
        if (b.local) {
            // Still staged: off its list, with its staging buffer.
            std::erase(pending_stage, &b);
            if (std::erase(stage_in_flight, &b) > 0 &&
                b.stage_buf != VK_NULL_HANDLE) {
                inflight_bytes -= b.stage_bytes;
            }
            drop_stage(b);
            if (b.mem != VK_NULL_HANDLE) {
                local_allocated -= b.bytes;
                vkFreeMemory(device, b.mem, nullptr);
            }
        } else if (b.mem != VK_NULL_HANDLE && b.imported) {
            vkFreeMemory(device, b.mem, nullptr);
        } else if (b.mem != VK_NULL_HANDLE) {
            allocated -= b.bytes;
            vkUnmapMemory(device, b.mem);
            vkFreeMemory(device, b.mem, nullptr);
        }
        if (b.buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, b.buf, nullptr);
        }
        b = {};
    }

    ~Impl() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            for (HostBuffer* hb : pending_stage) {
                drop_stage(*hb);
            }
            pending_stage.clear();
            finish_staged();
            if (qpool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(device, qpool, nullptr);
            }
            for (VkDescriptorPool p : dpools) {
                vkDestroyDescriptorPool(device, p, nullptr);
            }
            if (pcache != VK_NULL_HANDLE) {
                vkDestroyPipelineCache(device, pcache, nullptr);
            }
            for (const Pipe& p : pipes) {
                vkDestroyPipeline(device, p.pipeline, nullptr);
                vkDestroyPipelineLayout(device, p.layout,
                                        nullptr);
                vkDestroyDescriptorSetLayout(device, p.dsl,
                                             nullptr);
            }
            vkDestroyFence(device, batch_fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger != VK_NULL_HANDLE) {
            auto destroy =
                reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                    vkGetInstanceProcAddr(
                        instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy != nullptr) {
                destroy(instance, messenger, nullptr);
            }
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

bool VulkanContext::available() {
    try {
        VulkanContext ctx;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::uint32_t VulkanContext::validation_errors() {
    return g_validation_errors.load(std::memory_order_relaxed);
}

bool VulkanContext::probe(int device) {
    try {
        const std::unique_ptr<Impl> impl(new Impl);
        impl->init(device, false);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

VulkanContext::VulkanContext(int device) : impl_(new Impl) {
    impl_->init(device);
}

std::vector<VulkanContext::DeviceInfo> VulkanContext::devices() {
    std::vector<DeviceInfo> out;
    VkInstance inst = Impl::bare_instance();
    if (inst == VK_NULL_HANDLE) {
        return out;
    }
    for (const auto& c : Impl::candidates(inst)) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(c.phys, &p);
        const char* type = "other";
        switch (p.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: type = "discrete"; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                type = "integrated";
                break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: type = "virtual"; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: type = "cpu"; break;
            default: break;
        }
        out.push_back({p.deviceName, type});
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

VulkanContext::~VulkanContext() = default;

VulkanContext::Buffer VulkanContext::create_buffer(std::size_t bytes,
                                                   MemKind kind) {
    auto* hb = new Impl::HostBuffer(impl_->make_buffer(bytes, kind));
    if (hb->stage_buf != VK_NULL_HANDLE) {
        impl_->pending_stage.push_back(hb);  // copied at the next record
    }
    return Buffer{hb};
}

void VulkanContext::fail_allocations_for_test(int n) {
    impl_->fail_allocations = n;
}

void VulkanContext::fail_submits_for_test(int n) {
    impl_->fail_submits = n;
}

void VulkanContext::fail_begins_for_test(int n) {
    impl_->fail_begins = n;
}

int VulkanContext::command_buffers_for_test() const {
    return impl_->live_cmds;
}

VulkanContext::Buffer VulkanContext::import_host(const void* ptr,
                                                 std::size_t bytes,
                                                 std::size_t mapped) {
    Impl::HostBuffer hb = impl_->import_buffer(ptr, bytes, mapped);
    if (hb.buf == VK_NULL_HANDLE) {
        return Buffer{};
    }
    return Buffer{new Impl::HostBuffer(hb)};
}

bool VulkanContext::host_import() const { return impl_->has_host_import; }

bool VulkanContext::device_local_weights() const {
    return impl_->split_memory;
}

bool VulkanContext::device_local(Buffer b) const {
    return static_cast<const Impl::HostBuffer*>(b.impl)->local;
}

bool VulkanContext::staging_failed(Buffer b) const {
    return static_cast<const Impl::HostBuffer*>(b.impl)->staging_failed;
}

std::size_t VulkanContext::bound_range_for_test(Buffer b) const {
    return bound_range(b);
}

std::size_t VulkanContext::bound_range(Buffer b) const {
    return static_cast<std::size_t>(
        static_cast<const Impl::HostBuffer*>(b.impl)->range);
}

std::uint64_t VulkanContext::max_alloc_bytes() const {
    return impl_->max_alloc;
}

bool VulkanContext::cpu_device() const {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(impl_->phys, &p);
    return p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

void VulkanContext::fail_staging_for_test(int n) {
    impl_->fail_staging = n;
}

void VulkanContext::set_stage_cap_for_test(std::size_t bytes) {
    impl_->stage_cap = bytes;
}

std::size_t VulkanContext::stage_cap() const {
    return static_cast<std::size_t>(impl_->stage_cap);
}

std::size_t VulkanContext::stage_peak_bytes() const {
    return static_cast<std::size_t>(impl_->stage_peak);
}

void VulkanContext::reset_stage_peak_for_test() {
    impl_->stage_peak = impl_->staged_bytes;
}

bool VulkanContext::timestamps() const {
    return impl_->qpool != VK_NULL_HANDLE;
}

void VulkanContext::destroy_buffer(Buffer b) {
    auto* hb = static_cast<Impl::HostBuffer*>(b.impl);
    if (hb != nullptr) {
        impl_->sets.clear();
        impl_->sets_stale = true;
        impl_->destroy_buffer(*hb);
        delete hb;
    }
}

void VulkanContext::write_buffer(Buffer b,
                                 std::span<const std::byte> data) {
    auto* hb = static_cast<Impl::HostBuffer*>(b.impl);
    std::memcpy(hb->map, data.data(), data.size());
}

void VulkanContext::read_buffer(Buffer b,
                                std::span<std::byte> out) {
    auto* hb = static_cast<Impl::HostBuffer*>(b.impl);
    std::memcpy(out.data(), hb->map, out.size());
}

void* VulkanContext::mapped(Buffer b) {
    return static_cast<Impl::HostBuffer*>(b.impl)->map;
}

bool VulkanContext::batch_open() const { return impl_->batch_is_open; }

std::array<std::uint32_t, 3> VulkanContext::max_groups() const {
    return impl_->max_groups;
}

std::array<std::uint32_t, 2> VulkanContext::matvec_grid(
    Kernel k, std::uint32_t rows) const {
    const std::uint32_t groups = matvec_groups(k, rows);
    if (groups <= impl_->max_groups[0]) {
        return {groups, 1};
    }
    const std::uint32_t per = impl_->row_groups_z;
    return {per, (groups + per - 1) / per};
}

std::uint32_t VulkanContext::row_groups_z() const {
    return impl_->row_groups_z;
}

void VulkanContext::set_row_groups_z_for_test(std::uint32_t n) {
    g_row_groups_z_for_test.store(n);
}

void VulkanContext::set_max_groups_for_test(
    std::array<std::uint32_t, 3> lim) {
    for (int a = 0; a < 3; ++a) {
        impl_->max_groups[a] = lim[a] == 0
                                   ? impl_->dev_groups[a]
                                   : std::min(lim[a], impl_->dev_groups[a]);
    }
}

std::uint64_t VulkanContext::max_storage_range() const {
    return impl_->max_storage_range;
}

void VulkanContext::set_max_storage_range_for_test(std::uint64_t bytes) {
    impl_->max_storage_range =
        bytes == 0 ? impl_->dev_storage_range
                   : std::min(bytes, impl_->dev_storage_range);
}

void VulkanContext::begin_batch() {
    Impl& im = *impl_;
    VkCommandBufferAllocateInfo cba{};
    cba.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = im.pool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(im.device, &cba,
                                   &im.batch_cmd),
          "allocate command buffer");
    ++im.live_cmds;
    VkCommandBufferBeginInfo cbb{};
    cbb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult began;
    if (im.fail_begins > 0) {
        // fail_begins_for_test: fail as vkBeginCommandBuffer would.
        --im.fail_begins;
        began = VK_ERROR_OUT_OF_HOST_MEMORY;
    } else {
        began = vkBeginCommandBuffer(im.batch_cmd, &cbb);
    }
    if (began != VK_SUCCESS) {
        // Never recorded or submitted, so free it now: no batch opens to
        // free it later (i#1142).
        im.free_batch_cmd();
        check(began, "begin cmd");
    }
    im.batch_t0 = std::chrono::steady_clock::now();
    im.ts_tag.clear();
    // Under gpu_profile() every batch is timed whole (i#1394), so the
    // sampled counters' scales are 1, as under profiling().
    im.batch_gp = gpu_profile() != nullptr;
    im.batch_phase = metrics::run_phase_name(metrics::run_phase());
    const bool all = VulkanContext::profiling() || im.batch_gp;
    im.batch_timed =
        im.qpool != VK_NULL_HANDLE && (all || im.sample_batch());
    im.batch_staged =
        im.batch_timed &&
        (all || im.sample_batch(VulkanContext::kStageEvery));
    if (im.batch_timed) {
        // Only stage marks and the per-kernel profile use more than
        // the two ends.
        vkCmdResetQueryPool(
            im.batch_cmd, im.qpool, 0,
            im.per_kernel || im.batch_staged ? Impl::kMaxTs : 2);
        vkCmdWriteTimestamp(im.batch_cmd,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            im.qpool, 0);
    }
    // Open only once the command buffer exists and recording began: a
    // throw above leaves no batch (and no BatchScope) behind.
    im.batch_is_open = true;
}

void VulkanContext::dispatch(Kernel k,
                             std::span<const Buffer> buffers,
                             std::span<const std::uint32_t> push,
                             std::uint32_t groups_x,
                             std::uint32_t groups_y,
                             std::uint32_t groups_z) {
    dispatch(k, buffers, push, BindSlice{}, groups_x, groups_y, groups_z);
}

void VulkanContext::dispatch(Kernel k,
                             std::span<const Buffer> buffers,
                             std::span<const std::uint32_t> push,
                             const BindSlice& slice,
                             std::uint32_t groups_x,
                             std::uint32_t groups_y,
                             std::uint32_t groups_z) {
    Impl& im = *impl_;
    const Impl::Pipe& p = im.pipes[static_cast<int>(k)];
    const KernelDesc& kd = kernel_desc(k);
    if (buffers.size() != kd.n_buffers ||
        buffers.size() > Impl::kMaxBufs ||
        push.size() * 4 != kd.push_bytes) {
        throw std::runtime_error("vulkan: dispatch shape");
    }
    if (p.pipeline == VK_NULL_HANDLE) {
        // Not built here (an f16 kernel without shaderFloat16).
        throw std::runtime_error(std::string("vulkan: kernel ") + kd.name +
                                 " is not built on this device");
    }
    // A grid past the device's maxComputeWorkGroupCount is undefined
    // behaviour, and record_grid's V3D pieces cannot pass it either
    // (base + count must stay within it): refuse it (i#1685). A caller
    // whose grid can grow that far splits it (conv2d), caps it with a
    // grid-stride shader, or runs it as z slices (matvec_grid, i#1770).
    const std::uint32_t grid[3] = {groups_x, groups_y, groups_z};
    for (int a = 0; a < 3; ++a) {
        if (grid[a] > im.max_groups[a]) {
            throw std::runtime_error(
                std::string("vulkan: kernel ") + kd.name + " needs " +
                std::to_string(grid[a]) + " workgroups on " + "xyz"[a] +
                ", past the device's limit of " +
                std::to_string(im.max_groups[a]) + " (see i#1685, i#1770)");
        }
    }
    if (!im.pending_stage.empty()) {
        im.record_staged();
    }

    Impl::SetKey key{static_cast<int>(k), {}, ~0u, 0, 0};
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        key.bufs[i] = static_cast<Impl::HostBuffer*>(buffers[i].impl)->buf;
    }
    if (slice.index != ~0u) {
        // A row slice of a weight past the limit (i#1845): within its
        // buffer and the limit, at an offset a descriptor may take.
        const Impl::HostBuffer* hb =
            slice.index < buffers.size()
                ? static_cast<const Impl::HostBuffer*>(
                      buffers[slice.index].impl)
                : nullptr;
        if (hb == nullptr || slice.range == 0 ||
            slice.offset > hb->range ||
            slice.range > hb->range - slice.offset ||
            slice.range > im.max_storage_range ||
            (im.storage_align != 0 &&
             (hb->desc_off + slice.offset) % im.storage_align != 0)) {
            throw std::runtime_error(std::string("vulkan: kernel ") +
                                     kd.name + ": bad buffer slice");
        }
        key.slice_index = slice.index;
        key.slice_off = slice.offset;
        key.slice_range = slice.range;
    }
    VkDescriptorSet ds;
    if (auto it = im.sets.find(key); it != im.sets.end()) {
        ds = it->second;
    } else {
        ds = im.alloc_set(p.dsl);
        VkDescriptorBufferInfo infos[Impl::kMaxBufs];
        VkWriteDescriptorSet writes[Impl::kMaxBufs];
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            infos[i] = {key.bufs[i],
                        static_cast<Impl::HostBuffer*>(buffers[i].impl)
                            ->desc_off,
                        VK_WHOLE_SIZE};
            if (i == key.slice_index) {
                infos[i].offset += key.slice_off;
                infos[i].range = key.slice_range;
            }
            writes[i] = {};
            writes[i].sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = static_cast<std::uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType =
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(
            im.device, static_cast<std::uint32_t>(buffers.size()),
            writes, 0, nullptr);
        im.sets.emplace(key, ds);
    }

    vkCmdBindPipeline(im.batch_cmd,
                      VK_PIPELINE_BIND_POINT_COMPUTE,
                      p.pipeline);
    vkCmdBindDescriptorSets(
        im.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
        0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(im.batch_cmd, p.layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       kd.push_bytes, push.data());
    record_grid(im.batch_cmd, p.split, groups_x, groups_y, groups_z);
    // One per dispatch() call: a split grid's pieces count as one.
    ++im.prof.dispatches;
    ++im.batch_dispatches;
    if (tracing()) {
        im.traced[static_cast<int>(k)] = true;
    }
    // Slot 0 is the batch start; keep the last slot for its end.
    if ((im.per_kernel || im.batch_gp) && im.batch_timed &&
        im.ts_tag.size() + 2 < Impl::kMaxTs) {
        // A driver that serializes dispatches itself (serial_dispatch:
        // MoltenVK) writes a timestamp without waiting for them unless a
        // barrier comes first (as in mark_stage); the barrier costs it
        // no overlap, since its dispatches never overlap. Elsewhere a
        // barrier already ends each dispatch (below), so the timestamp
        // after it closes this dispatch's own run, and gpu_profile()
        // adds no barrier (i#1394).
        if (im.serial_dispatch) {
            im.barrier();
        }
        im.ts_tag.push_back(static_cast<int>(k));
        vkCmdWriteTimestamp(
            im.batch_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            im.qpool,
            static_cast<std::uint32_t>(im.ts_tag.size()));
    }

    // Serialize consecutive dispatches (writes feed reads), unless
    // the driver already does (serial_dispatch).
    if (!im.serial_dispatch) {
        im.barrier();
    }
}

void VulkanContext::mark_stage(std::uint32_t stage) {
    Impl& im = *impl_;
    if (!im.batch_staged || stage >= GpuMetrics::kStageSlots ||
        im.ts_tag.size() + 2 >= Impl::kMaxTs) {
        return;
    }
    // Without a barrier, MoltenVK's timestamp does not wait for the
    // dispatches before it: a stage of 4 large kernels read 0.09 ms
    // instead of about 140 ms. Other drivers already have one.
    if (im.serial_dispatch) {
        im.barrier();
    }
    im.ts_tag.push_back(-1 - static_cast<int>(stage));
    vkCmdWriteTimestamp(im.batch_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        im.qpool, static_cast<std::uint32_t>(im.ts_tag.size()));
}

void VulkanContext::end_batch() {
    Impl& im = *impl_;
    // Closed from here on, even if submit or wait throws below. If the
    // submit succeeds and the wait fails (device lost), work may still
    // be in flight and the command buffer is not freed; that process
    // does not recover or unload cleanly anyway.
    im.batch_is_open = false;
    using clock = std::chrono::steady_clock;
    const bool prof = im.batch_timed;
    const auto last_ts =
        static_cast<std::uint32_t>(im.ts_tag.size() + 1);
    if (prof) {
        vkCmdWriteTimestamp(im.batch_cmd,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            im.qpool, last_ts);
    }
    // A throw from here to the wait may leave the batch's staged
    // copies unrun: copy them again in the next batch (i#1137).
    // The command buffer goes too (i#1140): at once if it was never
    // submitted, else once the queue is idle, so the GPU is not still
    // reading it.
    struct OnThrow {
        Impl& im;
        bool armed = true;
        bool submitted = false;
        ~OnThrow() {
            if (!armed) {
                return;
            }
            im.requeue_staged();
            if (im.batch_cmd != VK_NULL_HANDLE) {
                if (submitted) {
                    vkQueueWaitIdle(im.queue);
                }
                im.free_batch_cmd();
            }
        }
    } on_throw{im};
    check(vkEndCommandBuffer(im.batch_cmd), "end cmd");
    const clock::time_point t1 = clock::now();
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &im.batch_cmd;
    if (im.fail_submits > 0) {
        // fail_submits_for_test: fail as vkQueueSubmit would.
        --im.fail_submits;
        throw std::runtime_error("vulkan: submit (VkResult -4)");
    }
    if (im.spin_wait) {
        check(vkResetFences(im.device, 1, &im.batch_fence), "reset fence");
        check(vkQueueSubmit(im.queue, 1, &si, im.batch_fence), "submit");
        on_throw.submitted = true;
        // Poll the fence, yielding between polls: a decode token's
        // batch takes a few ms, and waking from a blocking wait costs
        // MoltenVK about 0.4 ms a batch (i#697). Past the spin budget
        // (a long batch: prefill, an image step) block instead.
        const auto t_spin = clock::now();
        VkResult st = vkGetFenceStatus(im.device, im.batch_fence);
        while (st == VK_NOT_READY &&
               clock::now() - t_spin < Impl::kSpinBudget) {
            std::this_thread::yield();
            st = vkGetFenceStatus(im.device, im.batch_fence);
        }
        if (st == VK_NOT_READY) {
            check(vkWaitForFences(im.device, 1, &im.batch_fence, VK_TRUE,
                                  UINT64_MAX),
                  "wait fence");
        } else {
            check(st, "fence status");
        }
    } else {
        check(vkQueueSubmit(im.queue, 1, &si, VK_NULL_HANDLE),
              "submit");
        on_throw.submitted = true;
        check(vkQueueWaitIdle(im.queue), "wait idle");
    }
    on_throw.armed = false;
    ++im.prof.batches;
    // The batch's staging copies are done: free their buffers.
    im.finish_staged();
    const clock::time_point t2 = clock::now();
    GpuMetrics& gm = gpu_metrics(GpuApi::kVulkan);
    const auto ns = [](clock::duration d) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(d)
                .count());
    };
    gm.submits.fetch_add(1, std::memory_order_relaxed);
    gm.dispatches.fetch_add(im.batch_dispatches, std::memory_order_relaxed);
    gm.record_ns.fetch_add(ns(t1 - im.batch_t0), std::memory_order_relaxed);
    gm.wait_ns.fetch_add(ns(t2 - t1), std::memory_order_relaxed);
    im.batch_dispatches = 0;
    if (prof) {
        using ms = std::chrono::duration<double, std::milli>;
        im.prof.host_ms += ms(t1 - im.batch_t0).count();
        im.prof.wait_ms += ms(t2 - t1).count();
        // Two slots when not per kernel: avoid the larger read.
        const std::uint32_t n_ts = last_ts + 1;
        std::uint64_t ts_small[2];
        std::vector<std::uint64_t> ts_big;
        std::uint64_t* ts = ts_small;
        if (n_ts > 2) {
            ts_big.resize(n_ts);
            ts = ts_big.data();
        }
        if (vkGetQueryPoolResults(
                im.device, im.qpool, 0, n_ts, n_ts * sizeof(ts[0]), ts,
                sizeof(ts[0]), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            // Timestamps wrap at timestampValidBits.
            const std::uint64_t mask =
                im.ts_valid_bits >= 64 || im.ts_valid_bits == 0
                    ? ~std::uint64_t{0}
                    : (std::uint64_t{1} << im.ts_valid_bits) - 1;
            const auto ticks = [&](std::uint64_t a, std::uint64_t b) {
                return static_cast<double>((b - a) & mask) *
                       im.ts_period_ns;
            };
            const auto to_ms = [&](std::uint64_t a, std::uint64_t b) {
                return ticks(a, b) / 1e6;
            };
            // A sampled batch stands for the kTimeEvery it represents;
            // under profiling() or gpu_profile() every batch is timed.
            const bool every = VulkanContext::profiling() || im.batch_gp;
            const double scale = every ? 1.0 : Impl::kTimeEvery;
            gm.device_ns.fetch_add(
                static_cast<std::uint64_t>(ticks(ts[0], ts[last_ts]) *
                                           scale),
                std::memory_order_relaxed);
            gm.device_samples.fetch_add(1, std::memory_order_relaxed);
            im.prof.gpu_ms += to_ms(ts[0], ts[last_ts]);
            // A kernel slot times the span since the slot before it; a
            // stage mark, the span since the previous mark. A staged
            // batch stands for the kStageEvery timed ones.
            const double stage_scale =
                every ? 1.0 : scale * VulkanContext::kStageEvery;
            std::uint32_t mark = 0;
            for (std::size_t i = 0; i < im.ts_tag.size(); ++i) {
                const int tag = im.ts_tag[i];
                if (tag >= 0) {
                    im.prof.kernel_ms[tag] += to_ms(ts[i], ts[i + 1]);
                    ++im.prof.kernel_n[tag];
                    continue;
                }
                const auto slot = static_cast<std::uint32_t>(i + 1);
                gm.stage_ns[-1 - tag].fetch_add(
                    static_cast<std::uint64_t>(ticks(ts[mark], ts[slot]) *
                                               stage_scale),
                    std::memory_order_relaxed);
                mark = slot;
            }
            if (im.batch_staged) {
                gm.unmarked_ns.fetch_add(
                    static_cast<std::uint64_t>(
                        ticks(ts[mark], ts[last_ts]) * stage_scale),
                    std::memory_order_relaxed);
                gm.stage_samples.fetch_add(1, std::memory_order_relaxed);
            }
            GpuProfile* gp = gpu_profile();
            if (gp != nullptr && im.batch_gp) {
                im.report_gpu_profile(*gp, ts, last_ts, mask,
                                      ns(t2.time_since_epoch()));
            }
        }
    }
    im.free_batch_cmd();
    // Bound the cache when keys keep changing (e.g. a paging
    // budget cycling per-expert buffers).
    if (im.sets_stale || im.sets_live > 65536) {
        im.reset_sets();
    }
}

void VulkanContext::abandon_batch() {
    Impl& im = *impl_;
    im.batch_is_open = false;
    im.batch_dispatches = 0;
    if (im.batch_cmd != VK_NULL_HANDLE) {
        // Never submitted (or its submit failed): free it as is.
        im.free_batch_cmd();
    }
    // Their copies never ran: copy them in the next batch instead.
    im.requeue_staged();
}

bool VulkanContext::moltenvk() const { return impl_->moltenvk; }

bool VulkanContext::pipeline_cache_loaded() const {
    return impl_->pcache_loaded;
}

bool VulkanContext::pipeline_cache_saved() const {
    return impl_->pcache_saved;
}

bool VulkanContext::serial_dispatch() const {
    return impl_->serial_dispatch;
}

bool VulkanContext::has_f16() const { return impl_->has_f16; }

bool VulkanContext::small_variant(Kernel k) const {
    return impl_->pipes[static_cast<int>(k)].small;
}

const std::string& VulkanContext::device_name() const {
    return impl_->device_name;
}

std::uint32_t VulkanContext::vendor_id() const { return impl_->vendor_id; }

bool VulkanContext::matmul_prefetch() const {
    return impl_->matmul_prefetch;
}

std::uint64_t VulkanContext::memory_available() const {
    const Impl& im = *impl_;
    // Weights live in the device's own heap on a split_memory device.
    const std::uint32_t heap = im.split_memory ? im.local_heap
                                               : im.host_heap();
    if (im.has_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        props.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(im.phys, &props);
        return memory_available_from(true, budget.heapBudget[heap],
                                     budget.heapUsage[heap]);
    }
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(im.phys, &props);
    return memory_available_from(false, props.memoryHeaps[heap].size,
                                 im.split_memory ? im.local_allocated
                                                 : im.allocated);
}

std::uint64_t VulkanContext::memory_used() const {
    const Impl& im = *impl_;
    if (!im.has_budget) return im.allocated;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    props.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(im.phys, &props);
    return budget.heapUsage[im.host_heap()];
}

void VulkanContext::note_token() { ++impl_->prof.tokens; }

std::string VulkanContext::take_traced_kernels() {
    std::string out;
    for (int k = 0; k < static_cast<int>(Kernel::kCount_); ++k) {
        if (impl_->traced[k]) {
            if (!out.empty()) {
                out += ',';
            }
            out += kernel_name(static_cast<Kernel>(k));
            impl_->traced[k] = false;
        }
    }
    return out;
}

const VulkanContext::Profile& VulkanContext::profile() const {
    return impl_->prof;
}

void VulkanContext::copy_buffer(Buffer src, std::size_t src_off,
                                Buffer dst, std::size_t dst_off,
                                std::size_t bytes) {
    Impl& im = *impl_;
    if (!im.pending_stage.empty()) {
        im.record_staged();
    }
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(im.batch_cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                         &mb, 0, nullptr, 0, nullptr);
    VkBufferCopy region{
        src_off + static_cast<Impl::HostBuffer*>(src.impl)->desc_off,
        dst_off + static_cast<Impl::HostBuffer*>(dst.impl)->desc_off,
        bytes};
    vkCmdCopyBuffer(im.batch_cmd,
                    static_cast<Impl::HostBuffer*>(src.impl)->buf,
                    static_cast<Impl::HostBuffer*>(dst.impl)->buf,
                    1, &region);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(im.batch_cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &mb, 0, nullptr, 0, nullptr);
}

VulkanContext::Buffer VulkanContext::create_device_buffer(
    std::size_t bytes, MemKind kind) {
    Impl& im = *impl_;
    if (!im.split_memory || bytes == 0) {
        return {};
    }
    bool staging_failed = false;
    Impl::HostBuffer b = im.make_local(bytes, kind, staging_failed,
                                       /*stage=*/false);
    if (b.buf == VK_NULL_HANDLE) {
        return {};
    }
    return {new Impl::HostBuffer(b)};
}

void VulkanContext::fill_zero(Buffer b, std::size_t bytes) {
    Impl& im = *impl_;
    if (!im.pending_stage.empty()) {
        im.record_staged();
    }
    auto* hb = static_cast<Impl::HostBuffer*>(b.impl);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(im.batch_cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    vkCmdFillBuffer(im.batch_cmd, hb->buf, hb->desc_off, bytes, 0u);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(im.batch_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                         0, nullptr, 0, nullptr);
}

void VulkanContext::matvec_f32(Buffer w, std::uint32_t rows,
                               std::uint32_t cols, Buffer x,
                               Buffer out) {
    begin_batch();
    const Buffer bufs[] = {w, x, out};
    const std::uint32_t push[] = {
        rows, cols, 0, 0, 0, 0, std::bit_cast<std::uint32_t>(1.0f)};
    const std::array<std::uint32_t, 2> g =
        matvec_grid(Kernel::kMatvecF32, rows);
    dispatch(Kernel::kMatvecF32, bufs, push, g[0], 1, g[1]);
    end_batch();
}

void VulkanContext::matvec_f32(std::span<const float> w,
                               std::uint32_t rows,
                               std::uint32_t cols,
                               std::span<const float> x,
                               std::span<float> out) {
    if (w.size() != static_cast<std::size_t>(rows) * cols ||
        x.size() != cols || out.size() != rows) {
        throw std::runtime_error("vulkan: matvec size mismatch");
    }
    Buffer wb = create_buffer(w.size_bytes());
    Buffer xb = create_buffer(x.size_bytes());
    Buffer ob = create_buffer(out.size_bytes());
    write_buffer(wb, std::as_bytes(w));
    write_buffer(xb, std::as_bytes(x));
    matvec_f32(wb, rows, cols, xb, ob);
    read_buffer(ob, std::as_writable_bytes(out));
    destroy_buffer(wb);
    destroy_buffer(xb);
    destroy_buffer(ob);
}

}  // namespace locus::backend::vk

#else  // !LOCUS_HAS_VULKAN_KERNELS

namespace locus::backend::vk {

struct VulkanContext::Impl {};

bool VulkanContext::available() { return false; }

bool VulkanContext::probe(int) { return false; }

std::uint32_t VulkanContext::validation_errors() { return 0; }

VulkanContext::VulkanContext(int) {
    throw std::runtime_error(
        "locus built without Vulkan kernels");
}

std::vector<VulkanContext::DeviceInfo> VulkanContext::devices() {
    return {};
}

VulkanContext::~VulkanContext() = default;

const char* kernel_name(Kernel) { return "kernel"; }

namespace {

[[noreturn]] void no_kernels() {
    throw std::runtime_error(
        "locus built without Vulkan kernels");
}

}  // namespace

VulkanContext::Buffer VulkanContext::create_buffer(std::size_t, MemKind) {
    no_kernels();
}
void VulkanContext::fail_allocations_for_test(int) { no_kernels(); }
void VulkanContext::fail_submits_for_test(int) { no_kernels(); }
void VulkanContext::fail_begins_for_test(int) { no_kernels(); }
int VulkanContext::command_buffers_for_test() const { no_kernels(); }
VulkanContext::Buffer VulkanContext::import_host(const void*, std::size_t,
                                                 std::size_t) {
    no_kernels();
}
bool VulkanContext::host_import() const { no_kernels(); }
std::array<std::uint32_t, 3> VulkanContext::max_groups() const {
    no_kernels();
}
void VulkanContext::set_max_groups_for_test(std::array<std::uint32_t, 3>) {
    no_kernels();
}
std::uint64_t VulkanContext::max_storage_range() const { no_kernels(); }
void VulkanContext::set_max_storage_range_for_test(std::uint64_t) {
    no_kernels();
}
std::array<std::uint32_t, 2> VulkanContext::matvec_grid(Kernel,
                                                        std::uint32_t) const {
    no_kernels();
}
std::uint32_t VulkanContext::row_groups_z() const { no_kernels(); }
void VulkanContext::set_row_groups_z_for_test(std::uint32_t) {}
bool VulkanContext::device_local_weights() const { no_kernels(); }
bool VulkanContext::device_local(Buffer) const { no_kernels(); }
bool VulkanContext::staging_failed(Buffer) const { no_kernels(); }
std::size_t VulkanContext::bound_range_for_test(Buffer) const {
    no_kernels();
}
std::size_t VulkanContext::bound_range(Buffer) const { no_kernels(); }
std::uint64_t VulkanContext::max_alloc_bytes() const { no_kernels(); }
bool VulkanContext::cpu_device() const { no_kernels(); }
void VulkanContext::fail_staging_for_test(int) { no_kernels(); }
void VulkanContext::set_stage_cap_for_test(std::size_t) { no_kernels(); }
std::size_t VulkanContext::stage_cap() const { no_kernels(); }
std::size_t VulkanContext::stage_peak_bytes() const { no_kernels(); }
void VulkanContext::reset_stage_peak_for_test() { no_kernels(); }
bool VulkanContext::moltenvk() const { no_kernels(); }
bool VulkanContext::pipeline_cache_loaded() const { no_kernels(); }
bool VulkanContext::pipeline_cache_saved() const { no_kernels(); }
bool VulkanContext::timestamps() const { no_kernels(); }
void VulkanContext::destroy_buffer(Buffer) { no_kernels(); }
void VulkanContext::write_buffer(Buffer,
                                 std::span<const std::byte>) {
    no_kernels();
}
void VulkanContext::read_buffer(Buffer, std::span<std::byte>) {
    no_kernels();
}
void* VulkanContext::mapped(Buffer) { no_kernels(); }
void VulkanContext::begin_batch() { no_kernels(); }
bool VulkanContext::batch_open() const { no_kernels(); }
void VulkanContext::abandon_batch() { no_kernels(); }
void VulkanContext::dispatch(Kernel, std::span<const Buffer>,
                             std::span<const std::uint32_t>,
                             std::uint32_t, std::uint32_t,
                             std::uint32_t) {
    no_kernels();
}
void VulkanContext::dispatch(Kernel, std::span<const Buffer>,
                             std::span<const std::uint32_t>,
                             const BindSlice&, std::uint32_t, std::uint32_t,
                             std::uint32_t) {
    no_kernels();
}
void VulkanContext::mark_stage(std::uint32_t) { no_kernels(); }
void VulkanContext::end_batch() { no_kernels(); }
void VulkanContext::note_token() { no_kernels(); }
std::string VulkanContext::take_traced_kernels() { no_kernels(); }
std::uint64_t VulkanContext::memory_available() const { no_kernels(); }
std::uint64_t VulkanContext::memory_used() const { no_kernels(); }
bool VulkanContext::serial_dispatch() const { no_kernels(); }
bool VulkanContext::has_f16() const { no_kernels(); }
bool VulkanContext::small_variant(Kernel) const { no_kernels(); }
const std::string& VulkanContext::device_name() const { no_kernels(); }
std::uint32_t VulkanContext::vendor_id() const { no_kernels(); }
bool VulkanContext::matmul_prefetch() const { no_kernels(); }
const VulkanContext::Profile& VulkanContext::profile() const {
    no_kernels();
}
void VulkanContext::copy_buffer(Buffer, std::size_t, Buffer,
                                std::size_t, std::size_t) {
    no_kernels();
}
VulkanContext::Buffer VulkanContext::create_device_buffer(std::size_t,
                                                          MemKind) {
    no_kernels();
}
void VulkanContext::fill_zero(Buffer, std::size_t) { no_kernels(); }
void VulkanContext::matvec_f32(Buffer, std::uint32_t,
                               std::uint32_t, Buffer, Buffer) {
    no_kernels();
}
void VulkanContext::matvec_f32(std::span<const float>,
                               std::uint32_t, std::uint32_t,
                               std::span<const float>,
                               std::span<float>) {
    no_kernels();
}

}  // namespace locus::backend::vk

#endif
