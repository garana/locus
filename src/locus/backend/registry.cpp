#include "locus/backend/registry.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/kv_pool.hpp"
#include "locus/backend/variants.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/features.hpp"

namespace locus::backend {

namespace {

const std::vector<Backend>& list() {
    static const std::vector<Backend> v = [] {
        const sys::Features f = sys::detect();
        std::vector<Backend> b;
        b.reserve(7);  // fits every arch's entries; also avoids a
                       // GCC-13 -Wstringop-overflow false positive
                       // on the vector-growth path.
// GCC 13 -Wextra flags designated initializers that omit trailing
// members (which are value-initialized to their defaults); clang does
// not. The Ops entries below deliberately set only the fields a
// backend provides, so silence that GCC-only false positive here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__aarch64__)
        b.push_back({"neon",
                     "ARM NEON vectorized matvec (F32/BF16/Q8_0/"
                     "Q4_K/Q6_K/IQ1_S) and 8-bit activation dots "
                     "(Q4_K/Q6_K/Q8_0/Q4_0/IQ4_NL)",
                     f.neon, true,
                     {.matvec = &matvec_neon,
                      .matvec_q8k = &matvec_neon_q8k,
                      .dequant_row = &dequant_row,
                      .matvec_batch = &matvec_batch_neon,
                      .matvec_q8k_batch = &matvec_batch_neon_q8k,
                      .q8k_batch_size = &q8k_batch_size_neon,
                      .q8k_batch_quantize = &q8k_batch_quantize_neon,
                      .matvec_q8k_batch_pre = &matvec_q8k_batch_pre_neon,
                      .prefers_q8k = true,
                      // The NEON FMA attention build (i#1327).
                      .attn_fma = true,
                      .cpu = true}});
#if defined(LOCUS_HAS_NEON_DOTPROD_VARIANT)
        // The same kernels built with sdot, on a CPU that has it
        // (bit-identical results, faster 8-bit dots).
        if (f.dotprod) {
            Ops& o = b.back().ops;
            o.matvec = &neon_dotprod::matvec_neon;
            o.matvec_q8k = &neon_dotprod::matvec_neon_q8k;
            o.matvec_batch = &neon_dotprod::matvec_batch_neon;
            o.matvec_q8k_batch = &neon_dotprod::matvec_batch_neon_q8k;
            o.q8k_batch_size = &neon_dotprod::q8k_batch_size_neon;
            o.q8k_batch_quantize = &neon_dotprod::q8k_batch_quantize_neon;
            o.matvec_q8k_batch_pre = &neon_dotprod::matvec_q8k_batch_pre_neon;
        }
#endif
#if defined(LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT)
        // Q8_0 batches by sdot lane on four interleaved rows (i#1076):
        // the block-32 order every CPU kernel now has, so a token gets
        // the same bits alone or in a batch (except a Q4_0 prefill with
        // the asm gemm on; LOCUS_CPU_ASM=0 turns it off). Both read the
        // model's load-time copy where it made one (i#1243), so only one
        // copy of the weights is hot; else a batch interleaves the rows per
        // token tile and one token takes the one-row kernel above. Q4_0
        // takes the same shape from its copy only (without one, the
        // kernels above). On i8mm CPUs too: smmla measured slower than
        // these on the M2 Pro and the M4 Max (i#1317).
        if (f.dotprod) {
            Ops& o = b.back().ops;
            o.matvec_q8k = &neon_dotprod_fast::matvec_neon_q8k;
            o.matvec_q8k_batch = &neon_dotprod_fast::matvec_batch_neon_q8k;
            o.packs_block32 = true;
            o.q8k_batch_size = &neon_dotprod_fast::q8k_batch_size_neon;
            o.q8k_batch_quantize = &neon_dotprod_fast::q8k_batch_quantize_neon;
            o.matvec_q8k_batch_pre =
                &neon_dotprod_fast::matvec_q8k_batch_pre_neon;
            o.matvec_q8k_batch_pre_tm =
                &neon_dotprod_fast::matvec_q8k_batch_pre_tm_neon;
        }
#endif
#endif
#if defined(__x86_64__)
        Backend sse4{"sse4",
                     "x86-64 SSE4.1 vectorized matvec (F32/BF16/Q8_0/"
                     "Q4_K/Q6_K), 8-bit activation dots (K-quants), "
                     "Q4_K/Q6_K/F32/BF16 register-blocked batch; built "
                     "with AVX when the CPU has it",
                     f.sse4, true,
                     {.matvec = &matvec_sse4,
                      .matvec_q8k = &matvec_sse4_q8k,
                      .dequant_row = &dequant_row,
                      .matvec_batch = &matvec_batch_sse4,
                      .matvec_q8k_batch = &matvec_batch_sse4_q8k,
                      .q8k_batch_size = &q8k_batch_size_sse4,
                      .q8k_batch_quantize = &q8k_batch_quantize_sse4,
                      .matvec_q8k_batch_pre = &matvec_q8k_batch_pre_sse4,
                      .prefers_q8k = true,
                      .cpu = true}};
#if defined(LOCUS_HAS_SSE4_AVX_VARIANT)
        // The same kernels built with AVX, on a CPU that has it
        // (bit-identical results; VEX encoding and 256-bit float sums).
        if (f.avx) {
            Ops& o = sse4.ops;
            o.matvec = &sse4_avx::matvec_sse4;
            o.matvec_q8k = &sse4_avx::matvec_sse4_q8k;
            o.matvec_batch = &sse4_avx::matvec_batch_sse4;
            o.matvec_q8k_batch = &sse4_avx::matvec_batch_sse4_q8k;
            o.q8k_batch_size = &sse4_avx::q8k_batch_size_sse4;
            o.q8k_batch_quantize = &sse4_avx::q8k_batch_quantize_sse4;
            o.matvec_q8k_batch_pre = &sse4_avx::matvec_q8k_batch_pre_sse4;
        }
#endif
        // avx2 runs the sse4 entry's kernels (its AVX build: every AVX2
        // CPU has AVX) for all it has no AVX2 kernel of its own, never
        // the scalar ones (i#1276); listed first, so it is the default
        // on an AVX2 CPU. Its matvec and matvec_batch are set as a
        // pair (F32 / BF16 in AVX2, the rest sse4's), so a batch gives
        // the one-token bits.
        Backend avx2 = sse4;
        avx2.name = "avx2";
        avx2.description =
            "x86-64 AVX2 8-bit activation dots and batch (Q8_0/Q4_0/"
            "IQ4_NL/Q5_0, Q2_K..Q6_K, IQ1..IQ4_XS, TQ1_0/TQ2_0), "
            "F32/BF16/F16 matvec and batch; the sse4 entry's kernels for "
            "the rest";
        // Its file is built for AVX2 + FMA + F16C; every AVX2 CPU has
        // the other two, but a check costs nothing (i#1277).
        avx2.available = f.avx2 && f.fma && f.f16c;
        avx2.ops.matvec = &matvec_avx2;
        avx2.ops.matvec_batch = &matvec_batch_avx2;
        avx2.ops.matvec_q8k = &matvec_avx2_q8k;
        avx2.ops.matvec_q8k_batch = &matvec_batch_avx2_q8k;
        avx2.ops.q8k_batch_size = &q8k_batch_size_avx2;
        avx2.ops.q8k_batch_quantize = &q8k_batch_quantize_avx2;
        avx2.ops.matvec_q8k_batch_pre = &matvec_q8k_batch_pre_avx2;
        avx2.ops.attn_fma = true;
        b.push_back(avx2);
        b.push_back(sse4);
#endif
        // The scalar backend ships the R11 batched reference; neon,
        // sse4 and avx2 ship register-blocked f32 kernels (Q4_K/Q6_K +
        // per-token fallback) and batched quantized-activation dots
        // (matvec_q8k_batch).
        b.push_back({"scalar", "portable reference (all types)",
                     true, true,
                     {.matvec = &matvec,
                      .matvec_q8k = &matvec_q8k,
                      .dequant_row = &dequant_row,
                      .matvec_batch = &matvec_batch_scalar,
                      .prefers_q8k = true,
                      .cpu = true}});
        const bool vk = f.vulkan && vulkan_backend_usable();
        b.push_back({"vulkan",
                     "GPU forward pass via Vulkan: paged/MLA "
                     "attention and MoE experts on GPU "
                     "(F32/F16/BF16/Q8_0/Q4_0/Q5_0/Q2_K/Q4_K/Q5_K/"
                     "Q6_K/IQ2_XXS/IQ3_XXS/IQ4_XS)",
                     vk, vk,
                     {.matvec = &matvec_vulkan,
                      .matvec_q8k = &matvec_q8k,  // scalar (pi: Vulkan)
                      .dequant_row = &dequant_row,
                      .alloc_kv = &vulkan_alloc_kv,
                      .free_kv = &vulkan_free_kv,
                      .kv_pull = &vulkan_kv_pull,
                      .kv_push = &vulkan_kv_push,
                      .kv_to_host = &vulkan_kv_to_host,
                      .mt_safe = false}});
        const bool cu = cuda_backend_usable();
        b.push_back({"cuda",
                     "NVIDIA CUDA matvec (F32/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/"
                     "Q6_K, IQ1_S/IQ1_M/IQ2_*/IQ3_XXS/IQ3_S/IQ4_NL/"
                     "IQ4_XS, TQ1_0/TQ2_0 on GPU, pooled weights; "
                     "other scalar)",
                     cu, cu,
                     {.matvec = &matvec_cuda,
                      .matvec_q8k = &matvec_cuda_q8k,
                      .dequant_row = &dequant_row,
                      .matvec_batch = &matvec_batch_cuda,
                      .self_parallel = true,
                      .kv_mirror_alloc = &cuda_kv_mirror_alloc,
                      .kv_mirror_store = &cuda_kv_mirror_store,
                      .kv_mirror_free = &cuda_kv_mirror_free,
                      .kv_mirror_commit = &cuda_kv_mirror_commit,
                      .kv_attend = &cuda_kv_attend,
                      .prefetch = &cuda_prefetch,
                      .evict = &cuda_evict,
                      .pool_budget = &cuda_pool_budget,
                      .pool_expect = &cuda_pool_expect}});
        // Metal (#10): plain llama models run their whole token on the
        // GPU (TransformerModel::metal_forward, i#866) over a KV pool
        // in a shared Metal buffer; everything else runs this build's
        // best CPU kernels (the first available CPU entry, not merely
        // the first listed, i#1226). Listed after the GPU backends, so
        // it is never the default.
        const bool mt = metal::Context::usable();
        const auto cpu_best = std::find_if(
            b.begin(), b.end(),
            [](const Backend& e) { return e.available && e.ops.cpu; });
        Ops mo = cpu_best->ops;  // scalar is always available
        // No load-time block-32 copy on Metal (i#1243): its forward
        // reads the mapped weights, so a copy would double their RAM.
        mo.packs_block32 = false;
        mo.alloc_kv = &metal::alloc_kv;
        mo.free_kv = &metal::free_kv;
        b.push_back({"metal",
                     "Apple GPU via Metal: plain llama models (F32, F16, "
                     "Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K) on the GPU, the "
                     "rest on the CPU",
                     mt, mt, mo});
#pragma GCC diagnostic pop
        return b;
    }();
    return v;
}

}  // namespace

std::span<const Backend> backends() { return list(); }

const Backend* find_backend(std::string_view name) {
    for (const Backend& b : list()) {
        if (b.name == name) {
            return &b;
        }
    }
    return nullptr;
}

const Backend& best_backend() {
    for (const Backend& b : list()) {
        if (b.available && b.selectable) {
            return b;
        }
    }
    return *find_backend("scalar");  // always present
}

const Backend& resolve_backend(std::string_view choice) {
    std::string name(choice);
    if (name.empty()) {
        if (auto env = sys::env_str("LOCUS_BACKEND")) {
            name = std::move(*env);
        }
    }
    if (name.empty()) {
        return best_backend();
    }
    const Backend* b = find_backend(name);
    if (b == nullptr) {
        throw std::invalid_argument("unknown backend: " + name);
    }
    if (!b->available) {
        throw std::invalid_argument(
            "backend not available on this machine: " + name);
    }
    if (!b->selectable) {
        throw std::invalid_argument(
            "backend not selectable for inference yet: " + name);
    }
    return *b;
}

bool backend_defaulted(std::string_view choice) {
    const auto env = sys::env_str("LOCUS_BACKEND");
    return choice.empty() && (!env || env->empty());
}

bool vulkan_beats_cpu(std::string_view type, std::string_view name) {
    return type == "discrete" ||
           (type == "integrated" && name.find("Apple") != name.npos);
}

bool vulkan_device_beats_cpu() {
    const std::vector<VulkanDeviceInfo> devs = vulkan_devices();
    const auto d = static_cast<std::size_t>(vulkan_thread_device());
    return d < devs.size() && vulkan_beats_cpu(devs[d].type, devs[d].name);
}

std::string gpu_idle_warning(bool defaulted, const Backend& picked,
                             std::span<const Backend> list,
                             bool vulkan_beats) {
    auto is_gpu = [](std::string_view name) {
        return name == "vulkan" || name == "cuda";
    };
    // Metal is a GPU pick too (the Apple default, i#867); it is not
    // suggested, since the default leaves only models its forward
    // declines on the CPU.
    if (!defaulted || is_gpu(picked.name) || picked.name == "metal") {
        return {};
    }
    for (const Backend& b : list) {
        // CUDA is not suggested either: the default takes it whenever
        // cuda_forward takes the model (i#1253), and leaves on the CPU
        // the models its per-op path runs slower than the CPU.
        if ((b.name == "vulkan" && !vulkan_beats) || b.name == "cuda") {
            continue;
        }
        if (is_gpu(b.name) && b.available && b.selectable) {
            const std::string gpu(b.name);
            return "warning: the text model runs on the CPU (" +
                   std::string(picked.name) +
                   ") by default; a GPU is usable: pass --backend " +
                   gpu + " (or set LOCUS_BACKEND=" + gpu + ")";
        }
    }
    return {};
}

namespace {

// The image models' CUDA matmuls run Q8_0 on f32 activations (their
// outliers; the 8-bit rule is the LLMs', i#1254). The scope opens inside
// the call, on the thread that runs it: a caller may hand the call to a
// pool worker (dense.cpp's parallel()).
void image_matvec_cuda(const Mat& w, std::span<const float> x,
                       std::span<float> out) {
    const CudaF32Activations f32_act;
    matvec_cuda(w, x, out);
}

void image_matvec_batch_cuda(const Mat& w, std::span<const float> x,
                             std::span<float> out, std::uint32_t n) {
    const CudaF32Activations f32_act;
    matvec_batch_cuda(w, x, out, n);
}

}  // namespace

const Ops& cuda_image_ops() {
    // Not the cuda backend entry's Ops: the image models test for this
    // object to run their convs and token-major linears on CUDA too
    // (i#1610), as for vulkan_image_ops. No Q8_K, KV or pool hooks: the
    // image models use none.
    static const Ops ops{.matvec = &image_matvec_cuda,
                         .dequant_row = &dequant_row,
                         .matvec_batch = &image_matvec_batch_cuda,
                         .self_parallel = true,
                         .alloc_kv = nullptr,
                         .free_kv = nullptr,
                         .prefetch = nullptr,
                         .evict = nullptr,
                         .pool_budget = nullptr,
                         .pool_expect = nullptr,
                         .seq = SeqKind::kCuda};
    return ops;
}

}  // namespace locus::backend
