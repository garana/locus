// i#1702: each Vulkan forward (decode, multi, batch) decides to run or
// to hand its work back through one decline predicate. These checks
// read the predicates directly (vulkan_*_decline) on stories260K and
// small synthetic models: the reasons must stay word for word the
// strings the fallback counters and trace lines name, and the models
// each path accepts must stay accepted.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"
#include "gguf_builder.hpp"

using locus::kv::KvType;
using locus::kv::PagedKvCache;
using locus::model::TransformerModel;

namespace {

constexpr const char* kUnsup = "batch size, cache or model unsupported";

/** One F32 tensor of a synthetic GGUF. */
struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
};

/**
 * A synthetic GGUF image: an arch, its u32 / f32 / bool keys (named
 * without the arch prefix), an optional sliding-window pattern, and
 * F32 tensors that all hold 0.01 (no forward runs here).
 */
struct Image {
    std::string arch;
    std::vector<std::pair<std::string, std::uint32_t>> u32s;
    std::vector<std::pair<std::string, float>> f32s;
    std::vector<std::pair<std::string, bool>> bools;
    std::vector<bool> swa_pattern;
    std::vector<Tensor> tensors;

    /**
     * @param name The tensor name.
     * @param dims Its ggml dims.
     */
    void add(std::string name, std::vector<std::uint64_t> dims) {
        tensors.push_back({std::move(name), std::move(dims)});
    }

    /** @returns The GGUF bytes. */
    std::vector<std::byte> build() const {
        const std::string p = arch + ".";
        GgufBuilder g;
        g.header(tensors.size(), 1 + u32s.size() + f32s.size() +
                                     bools.size() +
                                     (swa_pattern.empty() ? 0 : 1));
        g.kv_string("general.architecture", arch);
        for (const auto& [k, v] : u32s) g.kv_u32(p + k, v);
        for (const auto& [k, v] : f32s) g.kv_f32(p + k, v);
        for (const auto& [k, v] : bools) g.kv_bool(p + k, v);
        if (!swa_pattern.empty()) {
            // An array (GGUF type 9) of bools (type 7).
            g.str(p + "attention.sliding_window_pattern")
                .u32(9)
                .u32(7)
                .u64(swa_pattern.size());
            for (const bool b : swa_pattern) g.u8(b ? 1 : 0);
        }
        std::vector<std::size_t> counts;
        std::uint64_t offset = 0;
        for (const auto& t : tensors) {
            std::size_t n = 1;
            for (const auto d : t.dims) n *= d;
            counts.push_back(n);
            g.tensor(t.name, t.dims, 0 /* F32 */, offset);
            offset = (offset + n * 4 + 31) & ~31ull;
        }
        g.pad();
        for (const std::size_t n : counts) {
            for (std::size_t i = 0; i < n; ++i) g.f32(0.01f);
            while (g.bytes().size() % 32 != 0) g.zeros(1);
        }
        const auto span = g.bytes();
        return {span.begin(), span.end()};
    }
};

// The llama-style models: embd 64, 4 q / 4 kv heads of 16 (kv_dim 64:
// a Q8 row is two 34 B blocks, a multiple of 4 B), ff 128, 2 layers.
constexpr std::uint32_t kE = 64, kH = 4, kHd = 16, kF = 128, kV = 32;
constexpr std::uint32_t kL = 2, kNe = 4;

/**
 * @param arch "llama" or "qwen2" (q / k / v biases).
 * @param moe Routed experts (4, top 2) in place of the dense FFN.
 * @returns A llama-style image.
 */
Image llama_like(const std::string& arch, bool moe) {
    Image im;
    im.arch = arch;
    im.u32s = {{"embedding_length", kE},     {"block_count", kL},
               {"attention.head_count", kH}, {"attention.head_count_kv", kH},
               {"feed_forward_length", kF},  {"context_length", 64}};
    if (moe) {
        im.u32s.push_back({"expert_count", kNe});
        im.u32s.push_back({"expert_used_count", 2});
    }
    im.f32s = {{"attention.layer_norm_rms_epsilon", 1e-5f}};
    im.add("token_embd.weight", {kE, kV});
    im.add("output.weight", {kE, kV});
    im.add("output_norm.weight", {kE});
    for (std::uint32_t l = 0; l < kL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        im.add(b + "attn_norm.weight", {kE});
        im.add(b + "attn_q.weight", {kE, kH * kHd});
        im.add(b + "attn_k.weight", {kE, kH * kHd});
        im.add(b + "attn_v.weight", {kE, kH * kHd});
        im.add(b + "attn_output.weight", {kH * kHd, kE});
        if (arch == "qwen2") {
            im.add(b + "attn_q.bias", {kH * kHd});
            im.add(b + "attn_k.bias", {kH * kHd});
            im.add(b + "attn_v.bias", {kH * kHd});
        }
        im.add(b + "ffn_norm.weight", {kE});
        if (moe) {
            im.add(b + "ffn_gate_inp.weight", {kE, kNe});
            im.add(b + "ffn_gate_exps.weight", {kE, kF, kNe});
            im.add(b + "ffn_up_exps.weight", {kE, kF, kNe});
            im.add(b + "ffn_down_exps.weight", {kF, kE, kNe});
        } else {
            im.add(b + "ffn_gate.weight", {kE, kF});
            im.add(b + "ffn_up.weight", {kE, kF});
            im.add(b + "ffn_down.weight", {kF, kE});
        }
    }
    return im;
}

/** @returns A kolibri1 image (test_kolibri1's shape with kv_dim 32):
 *  layer 0 has a window of 3, qk norms, a GPU-routed MoE. */
Image kolibri1() {
    constexpr std::uint32_t E = 32, H = 4, Kv = 2, Hd = 16, Ne = 6;
    constexpr std::uint32_t Ffe = 12, Fsh = 10;
    Image im;
    im.arch = "kolibri1";
    im.u32s = {{"embedding_length", E},
               {"block_count", 2},
               {"attention.head_count", H},
               {"attention.head_count_kv", Kv},
               {"context_length", 64},
               {"expert_count", Ne},
               {"expert_used_count", 2},
               {"attention.key_length", Hd},
               {"attention.value_length", Hd},
               {"expert_feed_forward_length", Ffe},
               {"expert_shared_count", 1},
               {"expert_shared_feed_forward_length", Fsh},
               {"expert_gating_func", 2},
               {"attention.sliding_window", 3}};
    im.f32s = {{"attention.layer_norm_rms_epsilon", 1e-5f},
               {"rope.freq_base", 10000.0f}};
    im.bools = {{"expert_weights_norm", true}};
    im.swa_pattern = {true, false};
    im.add("token_embd.weight", {E, kV});
    im.add("output.weight", {E, kV});
    im.add("output_norm.weight", {E});
    for (std::uint32_t l = 0; l < 2; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        im.add(b + "attn_norm.weight", {E});
        im.add(b + "attn_q.weight", {E, H * Hd});
        im.add(b + "attn_k.weight", {E, Kv * Hd});
        im.add(b + "attn_v.weight", {E, Kv * Hd});
        im.add(b + "attn_output.weight", {H * Hd, E});
        im.add(b + "attn_q_norm.weight", {Hd});
        im.add(b + "attn_k_norm.weight", {Hd});
        im.add(b + "post_attention_norm.weight", {E});
        im.add(b + "ffn_norm.weight", {E});
        im.add(b + "post_ffw_norm.weight", {E});
        im.add(b + "ffn_gate_inp.weight", {E, Ne});
        im.add(b + "exp_probs_b.bias", {Ne});
        im.add(b + "ffn_gate_exps.weight", {E, Ffe, Ne});
        im.add(b + "ffn_up_exps.weight", {E, Ffe, Ne});
        im.add(b + "ffn_down_exps.weight", {Ffe, E, Ne});
        im.add(b + "ffn_gate_shexp.weight", {E, Fsh});
        im.add(b + "ffn_up_shexp.weight", {E, Fsh});
        im.add(b + "ffn_down_shexp.weight", {Fsh, E});
    }
    return im;
}

/** @returns A dense deepseek2 (MLA) image: latent rank 24 plus a rope
 *  part of 8 (kv_dim 32), 2 heads, one layer. */
Image deepseek2() {
    constexpr std::uint32_t E = 32, H = 2, Rank = 24, Rope = 8;
    constexpr std::uint32_t Qk = 16, Vd = 16, F = 64;
    Image im;
    im.arch = "deepseek2";
    im.u32s = {{"embedding_length", E},
               {"block_count", 1},
               {"attention.head_count", H},
               {"attention.head_count_kv", H},
               {"feed_forward_length", F},
               {"context_length", 64},
               {"attention.kv_lora_rank", Rank},
               {"rope.dimension_count", Rope},
               {"attention.key_length", Qk},
               {"attention.value_length", Vd}};
    im.f32s = {{"attention.layer_norm_rms_epsilon", 1e-5f}};
    im.add("token_embd.weight", {E, kV});
    im.add("output.weight", {E, kV});
    im.add("output_norm.weight", {E});
    im.add("blk.0.attn_norm.weight", {E});
    im.add("blk.0.attn_q.weight", {E, H * Qk});
    im.add("blk.0.attn_kv_a_mqa.weight", {E, Rank + Rope});
    im.add("blk.0.attn_kv_a_norm.weight", {Rank});
    im.add("blk.0.attn_kv_b.weight", {Rank, H * (Qk - Rope + Vd)});
    im.add("blk.0.attn_output.weight", {H * Vd, E});
    im.add("blk.0.ffn_norm.weight", {E});
    im.add("blk.0.ffn_gate.weight", {E, F});
    im.add("blk.0.ffn_up.weight", {E, F});
    im.add("blk.0.ffn_down.weight", {F, E});
    return im;
}

/** The three predicates' reasons for one model and cache. */
struct Reasons {
    std::string decode, multi, batch;
};

/** @returns s, or "" for nullptr (the path runs). */
std::string str(const char* s) { return s == nullptr ? "" : s; }

/**
 * @param m The model, on the Vulkan backend.
 * @param kv The cache type.
 * @returns The reasons of decode (one token), multi (2 sequences, every
 *     layer) and batch (an 8-token chunk) on a fresh cache of m.
 */
Reasons reasons(const TransformerModel& m, KvType kv) {
    const PagedKvCache cache = m.make_cache(4, kv);
    const std::uint32_t L = m.hparams().n_layers;
    return {str(locus::backend::vulkan_decode_decline(m, cache)),
            str(locus::backend::vulkan_multi_decline(m, cache, 2, 0, L)),
            str(locus::backend::vulkan_batch_decline(m, cache, 8))};
}

/**
 * Loads img, moves it to the Vulkan backend and calls fn on it.
 * @param img The GGUF bytes (kept alive for the call).
 * @param fn Called with the model.
 */
template <class Fn>
void with_model(const std::vector<std::byte>& img, Fn&& fn) {
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));
    REQUIRE(locus::backend::vulkan_forward_supported(model));
    fn(model);
}

/** Restores the experts' fit verdict when a section ends. */
struct MisfitOff {
    MisfitOff() = default;
    MisfitOff(const MisfitOff&) = delete;
    MisfitOff& operator=(const MisfitOff&) = delete;
    ~MisfitOff() { locus::backend::vulkan_moe_misfit_for_test(false); }
};

/** Restores the device's workgroup limits when a section ends. */
struct GroupsOff {
    GroupsOff() = default;
    GroupsOff(const GroupsOff&) = delete;
    GroupsOff& operator=(const GroupsOff&) = delete;
    ~GroupsOff() { locus::backend::vulkan_set_max_groups_for_test(0, 0, 0); }
};

}  // namespace

TEST_CASE("each Vulkan forward's decline predicate keeps its reasons",
          "[vulkan][decline]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    SECTION("stories260K (llama): F32, F16 and Q8 caches") {
        auto g = locus::gguf::GgufFile::open(
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf");
        auto m = TransformerModel::load(g);
        // A cache made on the CPU backend: its pool is not on the GPU.
        const PagedKvCache host = m.make_cache(4, KvType::kF32);
        m.use_backend(*locus::backend::find_backend("vulkan"));
        REQUIRE(locus::backend::vulkan_forward_supported(m));
        const std::uint32_t L = m.hparams().n_layers;
        CHECK(str(locus::backend::vulkan_decode_decline(m, host)) ==
              "KV pool not GPU-mapped");
        CHECK(str(locus::backend::vulkan_multi_decline(m, host, 2, 0, L)) ==
              "KV pool not GPU-mapped");
        CHECK(str(locus::backend::vulkan_batch_decline(m, host, 8)) ==
              "KV pool not GPU-mapped");

        const Reasons f32 = reasons(m, KvType::kF32);
        CHECK(f32.decode.empty());
        CHECK(f32.multi.empty());
        CHECK(f32.batch.empty());
        const Reasons f16 = reasons(m, KvType::kF16);
        CHECK(f16.decode.empty());
        CHECK(f16.multi == kUnsup);  // multi reads an F32 cache only
        CHECK(f16.batch.empty());
        // kv_dim 32: one 34 B Q8 block a row.
        const Reasons q8 = reasons(m, KvType::kQ8);
        CHECK(q8.decode.empty());
        CHECK(q8.multi == kUnsup);
        CHECK(q8.batch == "quantized KV row not a multiple of 4 B");

        // Multi's batch size and an empty range; batch's empty chunk.
        const PagedKvCache c = m.make_cache(4, KvType::kF32);
        CHECK(str(locus::backend::vulkan_multi_decline(m, c, 0, 0, L)) ==
              kUnsup);
        CHECK(str(locus::backend::vulkan_multi_decline(m, c, 9, 0, L)) ==
              kUnsup);
        CHECK(str(locus::backend::vulkan_multi_decline(m, c, 2, 0, 0)) ==
              "no layer to run");
        CHECK(str(locus::backend::vulkan_batch_decline(m, c, 0)) ==
              "no token or model unsupported");
    }
    SECTION("a llama model with a 68 B Q8 row") {
        with_model(llama_like("llama", false).build(),
                   [](const TransformerModel& m) {
            const Reasons f32 = reasons(m, KvType::kF32);
            CHECK(f32.decode.empty());
            CHECK(f32.multi.empty());
            CHECK(f32.batch.empty());
            const Reasons f16 = reasons(m, KvType::kF16);
            CHECK(f16.decode.empty());
            CHECK(f16.multi == kUnsup);
            CHECK(f16.batch.empty());
            const Reasons q8 = reasons(m, KvType::kQ8);
            CHECK(q8.decode.empty());
            CHECK(q8.multi == kUnsup);
            CHECK(q8.batch.empty());
            // A chunk past the y workgroup limit, on a Q8 cache only.
            GroupsOff off;
            locus::backend::vulkan_set_max_groups_for_test(0, 4, 0);
            const PagedKvCache q = m.make_cache(4, KvType::kQ8);
            CHECK(str(locus::backend::vulkan_batch_decline(m, q, 8)) ==
                  "chunk past the y group limit");
            CHECK(str(locus::backend::vulkan_batch_decline(m, q, 4)).empty());
            const PagedKvCache f = m.make_cache(4, KvType::kF32);
            CHECK(str(locus::backend::vulkan_batch_decline(m, f, 8)).empty());
        });
    }
    SECTION("qwen2 (q / k / v biases, neox rope)") {
        with_model(llama_like("qwen2", false).build(),
                   [](const TransformerModel& m) {
            const Reasons f32 = reasons(m, KvType::kF32);
            CHECK(f32.decode.empty());
            CHECK(f32.multi.empty());
            CHECK(f32.batch.empty());
            const Reasons q8 = reasons(m, KvType::kQ8);
            CHECK(q8.decode == "Q8 or Q4 KV cache with neox rope or qk norm");
            CHECK(q8.multi == kUnsup);
            CHECK(q8.batch.empty());
        });
    }
    SECTION("kolibri1 (a sliding window, a custom GPU layer, MoE)") {
        with_model(kolibri1().build(), [](const TransformerModel& m) {
            const Reasons f32 = reasons(m, KvType::kF32);
            CHECK(f32.decode.empty());
            CHECK(f32.multi == kUnsup);  // custom layer: one token only
            CHECK(f32.batch.empty());
            const Reasons q8 = reasons(m, KvType::kQ8);
            CHECK(q8.decode == "sliding window with a Q8 or Q4 KV cache");
            CHECK(q8.multi == kUnsup);
            CHECK(q8.batch == "quantized KV cache with a sliding window");
            // Experts that do not fit the device route on the host.
            MisfitOff off;
            locus::backend::vulkan_moe_misfit_for_test(true);
            const Reasons host = reasons(m, KvType::kF32);
            CHECK(host.decode.empty());
            CHECK(host.multi == kUnsup);
            CHECK(host.batch == "MoE experts routed on the host");
        });
    }
    SECTION("a llama MoE, on the GPU and routed on the host") {
        with_model(llama_like("llama", true).build(),
                   [](const TransformerModel& m) {
            const Reasons gpu = reasons(m, KvType::kF32);
            CHECK(gpu.decode.empty());
            CHECK(gpu.multi.empty());
            CHECK(gpu.batch.empty());
            MisfitOff off;
            locus::backend::vulkan_moe_misfit_for_test(true);
            const Reasons host = reasons(m, KvType::kF32);
            CHECK(host.decode.empty());
            CHECK(host.multi == "MoE experts not GPU-routed");
            CHECK(host.batch == "MoE experts routed on the host");
        });
    }
    SECTION("deepseek2 (MLA)") {
        with_model(deepseek2().build(), [](const TransformerModel& m) {
            const Reasons f32 = reasons(m, KvType::kF32);
            CHECK(f32.decode.empty());
            CHECK(f32.multi == kUnsup);  // multi has no MLA
            CHECK(f32.batch.empty());
            const Reasons f16 = reasons(m, KvType::kF16);
            CHECK(f16.decode.empty());
            CHECK(f16.batch.empty());
            const Reasons q8 = reasons(m, KvType::kQ8);
            CHECK(q8.decode == "MLA with a Q8 or Q4 KV cache");
            CHECK(q8.multi == kUnsup);
            CHECK(q8.batch == "quantized KV cache with MLA");
        });
    }
}
