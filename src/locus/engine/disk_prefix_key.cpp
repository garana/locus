#include "locus/engine/disk_prefix_key.hpp"

#include "locus/engine/helper_prefix_store.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/variants.hpp"
#include "locus/engine/compute_digest.hpp"
#include "locus/sys/env.hpp"

namespace locus::engine {

namespace {

constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr std::uint64_t kFnvPrime = 0x100000001b3ull;

/** FNV-1a over raw bytes. */
std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        h = (h ^ b[i]) * kFnvPrime;
    }
    return h;
}

template <typename T>
std::uint64_t fnv(std::uint64_t h, const T& v) {
    return fnv(h, &v, sizeof v);
}

}  // namespace

DiskKey disk_key_for(const gguf::GgufFile& g, const std::string& path,
                     const model::TransformerModel& m, kv::KvType kv_type,
                     std::size_t& block_bytes) {
    namespace fs = std::filesystem;
    DiskKey k;
    const auto mtime = static_cast<std::int64_t>(
        fs::last_write_time(path).time_since_epoch().count());
    k.model_size = fs::file_size(path);
    std::uint64_t h = fnv(fnv(kFnvOffset, mtime), k.model_size);
    // Every shard of a split model: its header, tables and size.
    g.for_each_file([&](const gguf::GgufFile& f) {
        const auto head = f.header_bytes();
        h = fnv(fnv(h, head.data(), head.size()), f.file_bytes());
    });
    k.model_hash = h;
    // The backend, and a digest of the sources that computed the KV:
    // another build's kernels or forward may sum in another order
    // (i#1180), and an entry without one (an older binary's) misses.
    const std::string_view be = m.active_backend().name;
    k.backend = std::string(be) + ":" + kComputeDigest;

    const auto& hp = m.hparams();
    std::uint64_t o = kFnvOffset;
    // Numeric modes that change K and V bits: activations quantized to
    // Q8_K before the K/V matvecs, and on Vulkan f16 prefill staging
    // and the batch-invariant kernels. The device too: two GPUs on one
    // backend do not round alike.
    o = fnv(o, m.q8k_activations());
    // Not the MoE hybrid: the engine refuses a store while it is on
    // (i#664), and asking here would settle it before the KV pool.
    // Debug and offload switches read from the environment that pick
    // other kernels or another expert split: their raw values.
    for (const char* var :
         {"LOCUS_BATCH_DEQUANT", "LOCUS_MOE_HYBRID", "LOCUS_MOE_HYBRID_SLOTS",
          "LOCUS_VK_CPU_ROUTE", "LOCUS_GPU_POOL_MB", "LOCUS_MOE_STATS",
          "LOCUS_CUDA_FORWARD", "LOCUS_CUDA_GEMM", "LOCUS_CUDA_Q8_INT8",
          "LOCUS_CPU_FAST", "LOCUS_CPU_ASM",
          // Metal: the forward itself, and the switches that pick its
          // kernels.
          "LOCUS_METAL_FORWARD", "LOCUS_METAL_ATTN_TILED",
          "LOCUS_METAL_ATTN_MMA", "LOCUS_METAL_ATTN_SPLIT",
          "LOCUS_METAL_ATTN_PASSES", "LOCUS_METAL_ATTN_ROWS",
          "LOCUS_METAL_MULTI",
          "LOCUS_METAL_NORM_FOLD", "LOCUS_METAL_NORM_ROPE",
          "LOCUS_METAL_ROPE_EPILOGUE", "LOCUS_METAL_MOE_MM",
          "LOCUS_METAL_MOE_ROUTE", "LOCUS_METAL_Q6K",
          "LOCUS_METAL_PREFILL_COLS", "LOCUS_METAL_PREFILL_MV_ROWS",
          "LOCUS_METAL_MM8", "LOCUS_METAL_MM_TILE",
          "LOCUS_METAL_MM_HALF_K", "LOCUS_METAL_ATTN_FA"}) {
        const auto v = sys::env_str(var);
        const std::string s = v ? "=" + *v : "";
        o = fnv(fnv(o, var, std::strlen(var)), s.data(), s.size());
    }
    // The backend's own name: k.backend carries the digest after it.
    if (be == "vulkan") {
        o = fnv(o, backend::vulkan_prefill_f16());
        o = fnv(o, backend::vulkan_batch_invariant());
        const std::string dev = backend::vulkan_device_name();
        o = fnv(o, dev.data(), dev.size());
    } else if (be == "metal") {
        // Batch-invariant decode: a lone sequence's K / V from
        // metal_forward_multi, not metal_forward (i#1184).
        o = fnv(o, m.metal_batch_invariant());
        // The GPU forward or the per-op path (with f32 or f16 K / V
        // alike), and the device: its kernels pick their layout by GPU
        // family (the Q6_K matvec, the decode norm fold).
        o = fnv(o, m.metal_forward_supported());
        if (backend::metal::Context::usable()) {
            const std::string& dev =
                backend::metal::Context::get().device_name();
            o = fnv(o, dev.data(), dev.size());
        }
    } else if (be == "cuda") {
        const std::string dev = backend::cuda_device_name();
        o = fnv(o, dev.data(), dev.size());
        // Two choices CUDA makes from the free VRAM at load, each with
        // its own sum order (i#1410): the whole-model forward or the
        // per-op path, and the prefill GEMM or the tile kernels. The
        // first settles the second (the pool's expect), so it is asked
        // first.
        o = fnv(o, m.cuda_forward_on());
        k.gemm_changes = backend::cuda_gemm_changes();
        o = fnv(o, backend::cuda_prefill_gemm_on() &&
                       !backend::cuda_gemm_tight());
    }
    o = fnv(o, hp.n_ctx);
    o = fnv(o, hp.rope_freq_base);
    o = fnv(o, hp.rope_freq_base_swa);
    o = fnv(o, hp.kq_scale);
    o = fnv(o, hp.yarn.freq_scale);
    o = fnv(o, hp.yarn.mscale);
    o = fnv(o, hp.yarn.n_ctx_orig);
    o = fnv(o, hp.yarn.beta_fast);
    o = fnv(o, hp.yarn.beta_slow);
    k.overrides = o;

    // One block is enough to read the geometry the engine will use.
    const kv::PagedKvCache probe = m.make_cache(1, kv_type);
    const kv::PagedKvCache::Geometry& geo = probe.geometry();
    k.kv_type = geo.kv_type;
    k.block_tokens = geo.block_tokens;
    k.kv_dim = geo.kv_dim;
    k.n_layers = geo.n_layers;
    k.layer_base = geo.layer_base;
    block_bytes = probe.block_bytes();
    return k;
}

std::shared_ptr<DiskPrefixStore> open_disk_prefix(
    const std::string& dir, std::uint64_t cap_bytes,
    const gguf::GgufFile& g, const std::string& path,
    const model::TransformerModel& m, kv::KvType kv_type) {
    std::size_t bb = 0;
    DiskKey k = disk_key_for(g, path, m, kv_type, bb);
    return std::make_shared<DiskPrefixStore>(dir, std::move(k), bb,
                                             cap_bytes);
}

std::shared_ptr<DiskPrefixStore> open_helper_prefix(
    const std::vector<std::string>& argv, std::uint64_t cap_bytes,
    const gguf::GgufFile& g, const std::string& path,
    const model::TransformerModel& m, kv::KvType kv_type) {
    std::size_t bb = 0;
    DiskKey k = disk_key_for(g, path, m, kv_type, bb);
    return std::make_shared<HelperPrefixStore>(argv, std::move(k), bb,
                                               cap_bytes);
}

}  // namespace locus::engine
