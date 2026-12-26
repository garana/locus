#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/engine/disk_prefix_key.hpp"
#include "locus/engine/engine.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/metrics/expert_metrics.hpp"
#include "locus/metrics/moe_stats.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"
#include "locus/pipeline/expert_client.hpp"
#include "locus/pipeline/expert_server.hpp"
#include "locus/pipeline/message.hpp"
#include "gguf_builder.hpp"

using locus::model::TransformerModel;

namespace {

/** Deterministic small pseudo-random weights in [-0.1, 0.1]. */
std::vector<float> weights(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    std::uint32_t s = seed * 2654435761u + 12345u;
    for (auto& f : v) {
        s = s * 1664525u + 1013904223u;
        f = (static_cast<float>(s >> 8) /
                 static_cast<float>(1u << 24) -
             0.5f) *
            0.2f;
    }
    return v;
}

/** Assembles a tiny 1-layer llama GGUF image in memory. */
class ModelBuilder {
  public:
    static constexpr std::uint32_t kEmbd = 8;
    static constexpr std::uint32_t kFf = 16;
    static constexpr std::uint32_t kVocab = 16;

    void tensor(const std::string& name,
                std::vector<std::uint64_t> dims,
                std::vector<float> data) {
        std::size_t n = 1;
        for (auto d : dims) {
            n *= d;
        }
        REQUIRE(n == data.size());
        tensors_.push_back(
            {name, std::move(dims), std::move(data)});
    }

    /** Standard non-FFN tensors shared by every test model. */
    void common() {
        tensor("token_embd.weight", {kEmbd, kVocab},
               weights(kEmbd * kVocab, 1));
        tensor("blk.0.attn_norm.weight", {kEmbd},
               std::vector<float>(kEmbd, 1.0f));
        tensor("blk.0.ffn_norm.weight", {kEmbd},
               std::vector<float>(kEmbd, 1.0f));
        tensor("output_norm.weight", {kEmbd},
               std::vector<float>(kEmbd, 1.0f));
        for (const char* w : {"attn_q", "attn_k", "attn_v",
                              "attn_output"}) {
            tensor("blk.0." + std::string(w) + ".weight",
                   {kEmbd, kEmbd}, weights(kEmbd * kEmbd, 2));
        }
    }

    /**
     * @returns The complete GGUF image, its hparams keyed under
     *     `arch` (llama by default; dbrx reads the same keys).
     */
    std::vector<std::byte> build(std::uint32_t n_expert,
                                 std::uint32_t n_used,
                                 const std::string& arch = "llama") {
        GgufBuilder b;
        const std::uint32_t n_kv =
            n_expert > 0 ? 10u : 8u;
        b.header(tensors_.size(), n_kv)
            .kv_string("general.architecture", arch)
            .kv_u32(arch + ".embedding_length", kEmbd)
            .kv_u32(arch + ".block_count", 1)
            .kv_u32(arch + ".attention.head_count", 2)
            .kv_u32(arch + ".attention.head_count_kv", 2)
            .kv_u32(arch + ".feed_forward_length", kFf)
            .kv_u32(arch + ".context_length", 32)
            .kv_f32(arch + ".attention.layer_norm_rms_epsilon",
                    1e-5f);
        if (n_expert > 0) {
            b.kv_u32(arch + ".expert_count", n_expert)
                .kv_u32(arch + ".expert_used_count", n_used);
        }
        std::uint64_t offset = 0;
        for (const auto& t : tensors_) {
            b.tensor(t.name, t.dims, 0 /* F32 */, offset);
            offset = (offset + t.data.size() * 4 + 31) & ~31ull;
        }
        b.pad();
        for (const auto& t : tensors_) {
            bytes_append(b,
                         reinterpret_cast<const std::byte*>(
                             t.data.data()),
                         t.data.size() * 4);
            while (b.bytes().size() % 32 != 0) {
                b.zeros(1);
            }
        }
        auto span = b.bytes();
        return {span.begin(), span.end()};
    }

    /**
     * Assembles a qwen2moe image (gated shared expert + q/k/v bias).
     * The caller adds token_embd/norms via common(), the attention
     * biases, the routed experts, the shared expert, and the shared-
     * expert gate; routed/shared FFN widths come from tensor shapes.
     */
    std::vector<std::byte> build_qwen2moe(std::uint32_t n_expert,
                                          std::uint32_t n_used) {
        GgufBuilder b;
        b.header(tensors_.size(), 10)
            .kv_string("general.architecture", "qwen2moe")
            .kv_u32("qwen2moe.embedding_length", kEmbd)
            .kv_u32("qwen2moe.block_count", 1)
            .kv_u32("qwen2moe.attention.head_count", 2)
            .kv_u32("qwen2moe.attention.head_count_kv", 2)
            .kv_u32("qwen2moe.feed_forward_length", kFf)
            .kv_u32("qwen2moe.context_length", 32)
            .kv_f32("qwen2moe.attention.layer_norm_rms_epsilon",
                    1e-5f)
            .kv_u32("qwen2moe.expert_count", n_expert)
            .kv_u32("qwen2moe.expert_used_count", n_used);
        std::uint64_t offset = 0;
        for (const auto& t : tensors_) {
            b.tensor(t.name, t.dims, 0 /* F32 */, offset);
            offset = (offset + t.data.size() * 4 + 31) & ~31ull;
        }
        b.pad();
        for (const auto& t : tensors_) {
            bytes_append(b,
                         reinterpret_cast<const std::byte*>(
                             t.data.data()),
                         t.data.size() * 4);
            while (b.bytes().size() % 32 != 0) {
                b.zeros(1);
            }
        }
        auto span = b.bytes();
        return {span.begin(), span.end()};
    }

  private:
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::vector<float> data;
    };

    static void bytes_append(GgufBuilder& b, const std::byte* p,
                             std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            b.u8(static_cast<std::uint8_t>(p[i]));
        }
    }

    std::vector<T> tensors_;
};

/** Greedy logits after feeding `tokens` through the model. */
std::vector<float> run(const std::vector<std::byte>& image,
                       const std::vector<locus::tok::TokenId>&
                           tokens,
                       const char* backend = nullptr) {
    auto g = locus::gguf::GgufFile::parse(image);
    auto model = TransformerModel::load(g);
    if (backend != nullptr) {
        model.use_backend(
            *locus::backend::find_backend(backend));
    }
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    for (auto t : tokens) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, logits);
    }
    cache.release(seq);
    return logits;
}

constexpr std::uint32_t kE = ModelBuilder::kEmbd;
constexpr std::uint32_t kF = ModelBuilder::kFf;

/**
 * A tiny qwen2moe image with a gated shared expert. `gate_scale`
 * multiplies the shared-expert gate weights (so the sigmoid gate
 * differs between builds); `zero_shared` zeroes the shared down
 * projection so the shared expert output is exactly 0.
 */
std::vector<std::byte> qwen_image(float gate_scale, bool zero_shared) {
    constexpr std::uint32_t kNe = 4;    // experts
    constexpr std::uint32_t kFsh = 32;  // shared ff (distinct from kF)
    ModelBuilder mb;
    mb.common();  // token_embd, norms, attn_{q,k,v,output}.weight
    // Qwen carries q/k/v projection bias (kv_dim == kEmbd here).
    mb.tensor("blk.0.attn_q.bias", {kE}, weights(kE, 40));
    mb.tensor("blk.0.attn_k.bias", {kE}, weights(kE, 41));
    mb.tensor("blk.0.attn_v.bias", {kE}, weights(kE, 42));
    // Router + routed experts (width kF).
    mb.tensor("blk.0.ffn_gate_inp.weight", {kE, kNe},
              weights(kE * kNe, 43));
    mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, kNe},
              weights(kE * kF * kNe, 44));
    mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, kNe},
              weights(kE * kF * kNe, 45));
    mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, kNe},
              weights(kF * kE * kNe, 46));
    // Shared expert at a DISTINCT width (kFsh != kF).
    mb.tensor("blk.0.ffn_gate_shexp.weight", {kE, kFsh},
              weights(kE * kFsh, 47));
    mb.tensor("blk.0.ffn_up_shexp.weight", {kE, kFsh},
              weights(kE * kFsh, 48));
    auto down = weights(kFsh * kE, 49);
    if (zero_shared) {
        std::fill(down.begin(), down.end(), 0.0f);
    }
    mb.tensor("blk.0.ffn_down_shexp.weight", {kFsh, kE}, down);
    // Shared-expert gate [n_embd -> 1].
    auto gate = weights(kE, 50);
    for (auto& g : gate) {
        g *= gate_scale;
    }
    mb.tensor("blk.0.ffn_gate_inp_shexp.weight", {kE, 1}, gate);
    return mb.build_qwen2moe(kNe, 2);
}

}  // namespace

// i#652: the hybrid is on by default where the weights do not fit the
// pool; LOCUS_MOE_HYBRID forces either way; a backend without a pool
// never runs it.
TEST_CASE("moe_hybrid_wanted: on by default when the weights do not fit",
          "[moe]") {
    using locus::model::moe_hybrid_wanted;
    constexpr std::uint64_t kGiB = 1ull << 30;
    // Unset (null or empty): by fit.
    REQUIRE(moe_hybrid_wanted(nullptr, true, 9 * kGiB, 2 * kGiB));
    REQUIRE_FALSE(moe_hybrid_wanted(nullptr, true, 1 * kGiB, 2 * kGiB));
    REQUIRE_FALSE(moe_hybrid_wanted(nullptr, true, 2 * kGiB, 2 * kGiB));
    REQUIRE(moe_hybrid_wanted("", true, 9 * kGiB, 2 * kGiB));
    // Forced.
    REQUIRE(moe_hybrid_wanted("1", true, 1 * kGiB, 2 * kGiB));
    REQUIRE_FALSE(moe_hybrid_wanted("0", true, 9 * kGiB, 2 * kGiB));
    // No pool (the CPU, Vulkan today): off, even when forced.
    REQUIRE_FALSE(moe_hybrid_wanted(nullptr, false, 9 * kGiB, 0));
    REQUIRE_FALSE(moe_hybrid_wanted("1", false, 9 * kGiB, 0));
}

TEST_CASE("stage_weight_bytes counts the tensors a stage loads",
          "[moe]") {
    using locus::model::stage_weight_bytes;
    // f32 tensors of distinct sizes, so each sum names its tensors.
    const auto image = [](bool tied) {
        std::vector<std::pair<std::string, std::uint64_t>> ts = {
            {"token_embd.weight", 64},  // 256 bytes
            {"blk.0.attn_q.weight", 8},  // 32
            {"blk.1.attn_q.weight", 16},  // 64
            {"blk.2.attn_q.weight", 512},  // 2048, a next-token block
            {"output_norm.weight", 32},  // 128
        };
        if (!tied) {
            ts.push_back({"output.weight", 1024});  // 4096
        }
        GgufBuilder b;
        b.header(ts.size(), 1).kv_string("general.architecture", "llama");
        std::uint64_t offset = 0;
        for (const auto& [name, n] : ts) {
            const std::uint64_t dims[] = {n};
            b.tensor(name, dims, 0, offset);
            offset += n * 4;
        }
        b.pad();
        b.zeros(offset);
        auto span = b.bytes();
        return std::vector<std::byte>(span.begin(), span.end());
    };
    const auto img = image(false);
    const auto g = locus::gguf::GgufFile::parse(img);
    // Two layers: [0, 1) and [1, 2); blk.2 is past n_layers.
    REQUIRE(stage_weight_bytes(g, 0, 2, 2) == 256 + 32 + 64 + 2048 + 128 +
                                                   4096);
    REQUIRE(stage_weight_bytes(g, 0, 1, 2) == 256 + 32);
    REQUIRE(stage_weight_bytes(g, 1, 2, 2) == 64 + 2048 + 128 + 4096);
    // A tied head is the embedding: the last stage holds it too.
    const auto tied_img = image(true);
    const auto t = locus::gguf::GgufFile::parse(tied_img);
    REQUIRE(stage_weight_bytes(t, 1, 2, 2) == 256 + 64 + 2048 + 128);

    // A split model: the second shard's tensors count too.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() /
                         ("locus-stage-split-" +
                          std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{dir};
    const auto shard = [&](const char* name, std::uint32_t no,
                           std::vector<std::pair<std::string,
                                                 std::uint64_t>> ts) {
        GgufBuilder b;
        b.header(ts.size(), no == 0 ? 3 : 1);
        if (no == 0) {
            b.kv_string("general.architecture", "llama")
                .kv_u32("split.no", 0)
                .kv_u32("split.count", 2);
        } else {
            b.kv_u32("split.no", no);
        }
        std::uint64_t offset = 0;
        for (const auto& [tn, n] : ts) {
            const std::uint64_t dims[] = {n};
            b.tensor(tn, dims, 0, offset);
            offset += n * 4;
        }
        b.pad();
        b.zeros(offset);
        std::ofstream f(dir / name, std::ios::binary);
        const auto bytes = b.bytes();
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    };
    shard("m-00001-of-00002.gguf", 0,
          {{"token_embd.weight", 64}, {"blk.0.attn_q.weight", 8}});
    shard("m-00002-of-00002.gguf", 1,
          {{"blk.1.attn_q.weight", 16}, {"output_norm.weight", 32}});
    const auto s =
        locus::gguf::GgufFile::open((dir / "m-00001-of-00002.gguf").string());
    REQUIRE(stage_weight_bytes(s, 0, 2, 2) == 256 + 32 + 64 + 128);
    REQUIRE(stage_weight_bytes(s, 1, 2, 2) == 256 + 64 + 128);  // tied
}

TEST_CASE("identical experts reproduce the dense model exactly",
          "[moe]") {
    const auto wg = weights(kE * kF, 10);
    const auto wu = weights(kE * kF, 11);
    const auto wd = weights(kF * kE, 12);

    ModelBuilder dense;
    dense.common();
    dense.tensor("blk.0.ffn_gate.weight", {kE, kF}, wg);
    dense.tensor("blk.0.ffn_up.weight", {kE, kF}, wu);
    dense.tensor("blk.0.ffn_down.weight", {kF, kE}, wd);
    auto dense_img = dense.build(0, 0);

    // 4 experts, all with the dense weights: whatever the router
    // picks, the normalized mixture must equal the dense FFN.
    auto rep = [](const std::vector<float>& w, int n) {
        std::vector<float> out;
        for (int i = 0; i < n; ++i) {
            out.insert(out.end(), w.begin(), w.end());
        }
        return out;
    };
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
               weights(kE * 4, 13));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               rep(wg, 4));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               rep(wu, 4));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               rep(wd, 4));
    auto moe_img = moe.build(4, 2);

    const std::vector<locus::tok::TokenId> toks = {3, 7, 1};
    auto a = run(dense_img, toks);
    auto b = run(moe_img, toks);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(b[i] == Catch::Approx(a[i]).margin(1e-5));
    }
}

TEST_CASE("router forced to one expert matches that expert's "
          "dense model",
          "[moe]") {
    const auto wg = weights(kE * kF, 20);
    const auto wu = weights(kE * kF, 21);
    const auto wd = weights(kF * kE, 22);

    ModelBuilder dense;
    dense.common();
    dense.tensor("blk.0.ffn_gate.weight", {kE, kF}, wg);
    dense.tensor("blk.0.ffn_up.weight", {kE, kF}, wu);
    dense.tensor("blk.0.ffn_down.weight", {kF, kE}, wd);
    auto dense_img = dense.build(0, 0);

    // Expert 0 gets the dense weights, the others garbage. An
    // all-zero router makes the softmax uniform; the top-1
    // tie-break deterministically picks the lowest index (0) and
    // renormalization makes its weight exactly 1 -- independent
    // of the activations' sign, unlike a "huge logit row" trick.
    std::vector<float> gate_inp(kE * 4, 0.0f);
    auto splice = [&](const std::vector<float>& good,
                      std::size_t n, std::uint32_t seed) {
        std::vector<float> all;
        for (int e = 0; e < 4; ++e) {
            if (e == 0) {
                all.insert(all.end(), good.begin(), good.end());
            } else {
                auto ww = weights(
                    n, seed + static_cast<std::uint32_t>(e));
                all.insert(all.end(), ww.begin(), ww.end());
            }
        }
        return all;
    };
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, gate_inp);
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               splice(wg, kE * kF, 30));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               splice(wu, kE * kF, 40));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               splice(wd, kF * kE, 50));
    auto moe_img = moe.build(4, 1);

    const std::vector<locus::tok::TokenId> toks = {5, 2};
    auto a = run(dense_img, toks);
    auto b = run(moe_img, toks);
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(b[i] == Catch::Approx(a[i]).margin(1e-4));
    }
}

TEST_CASE("moe on the vulkan backend matches dense",
          "[moe][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    const auto wg = weights(kE * kF, 10);
    const auto wu = weights(kE * kF, 11);
    const auto wd = weights(kF * kE, 12);

    ModelBuilder dense;
    dense.common();
    dense.tensor("blk.0.ffn_gate.weight", {kE, kF}, wg);
    dense.tensor("blk.0.ffn_up.weight", {kE, kF}, wu);
    dense.tensor("blk.0.ffn_down.weight", {kF, kE}, wd);
    auto dense_img = dense.build(0, 0);

    auto rep = [](const std::vector<float>& w, int n) {
        std::vector<float> out;
        for (int i = 0; i < n; ++i) {
            out.insert(out.end(), w.begin(), w.end());
        }
        return out;
    };
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
               weights(kE * 4, 13));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               rep(wg, 4));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               rep(wu, 4));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               rep(wd, 4));
    auto moe_img = moe.build(4, 2);

    const std::vector<locus::tok::TokenId> toks = {3, 7, 1};
    auto a = run(dense_img, toks);  // CPU dense reference
    auto b = run(moe_img, toks, "vulkan");
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(b[i] == Catch::Approx(a[i]).margin(1e-3));
    }
}

TEST_CASE("the engine keys the disk prefix store on the vulkan expert "
          "route",
          "[moe][vulkan][disk_prefix]") {
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 13));
    mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 14));
    mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 15));
    mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
              weights(kF * kE * 4, 16));
    const auto img = mb.build(4, 2);
    const auto base = std::filesystem::temp_directory_path() /
                      ("locus-moe-dpk-" + std::to_string(::getpid()));
    std::filesystem::remove_all(base);
    std::filesystem::create_directories(base);
    const std::string path = (base / "moe.gguf").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(img.data()),
                static_cast<std::streamsize>(img.size()));
    }
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{base};

    auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    REQUIRE_FALSE(model.experts_on_gpu());  // the CPU routes on the host
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    model.use_backend(*locus::backend::find_backend("vulkan"));
    // Open on Vulkan (refused for every GPU before i#654); the engine
    // settles the route and puts it in the key.
    auto store = locus::engine::open_disk_prefix(
        (base / "kv").string(), 1 << 20, g, path, model,
        locus::kv::KvType::kF32);
    REQUIRE_FALSE(store->key().experts_on_gpu);
    locus::engine::Engine::Config cfg;
    cfg.disk_prefix = store;
    locus::engine::Engine engine(model, static_cast<locus::tok::TokenId>(-1),
                                 cfg);
    REQUIRE(store->key().experts_on_gpu == model.experts_on_gpu());
    // Experts this small fit any device, unless a switch sends them to
    // the host.
    if (std::getenv("LOCUS_VK_CPU_ROUTE") == nullptr &&
        std::getenv("LOCUS_GPU_POOL_MB") == nullptr &&
        !locus::metrics::MoeStats::enabled()) {
        REQUIRE(store->key().experts_on_gpu);
    }
    const auto id = engine.submit({3, 7, 1}, 2);
    engine.run_to_completion();
    REQUIRE(engine.get(id)->generated.size() == 2);
    REQUIRE_FALSE(store->key().experts_on_host_cpu);

    // i#1179: experts that do not fit route on the host and run their
    // picks on the CPU (i#1174); the key says so, apart from GPU picks.
    locus::backend::vulkan_moe_misfit_for_test(true);
    struct Off {
        ~Off() { locus::backend::vulkan_moe_misfit_for_test(false); }
    } off;
    auto store2 = locus::engine::open_disk_prefix(
        (base / "kv2").string(), 1 << 20, g, path, model,
        locus::kv::KvType::kF32);
    locus::engine::Engine::Config cfg2;
    cfg2.disk_prefix = store2;
    locus::engine::Engine engine2(
        model, static_cast<locus::tok::TokenId>(-1), cfg2);
    REQUIRE_FALSE(store2->key().experts_on_gpu);
    REQUIRE(store2->key().experts_on_host_cpu ==
            model.experts_on_host_cpu());
    const char* host_experts = std::getenv("LOCUS_VK_HOST_EXPERTS");
    if (std::getenv("LOCUS_VK_CPU_ROUTE") == nullptr &&
        std::getenv("LOCUS_GPU_POOL_MB") == nullptr &&
        !locus::metrics::MoeStats::enabled() &&
        (host_experts == nullptr || std::string_view(host_experts) != "0")) {
        REQUIRE(store2->key().experts_on_host_cpu);
    }
    const auto id2 = engine2.submit({3, 7, 1}, 2);
    engine2.run_to_completion();
    REQUIRE(engine2.get(id2)->generated.size() == 2);

    // i#1185: with experts on another host, the Vulkan forwards decline
    // the model (only moe_ffn sends the picks), and the disk tier is
    // refused on every backend: the picks are the expert hosts' bits,
    // from backends this host does not know.
    struct NoneRemote : locus::model::RemoteExperts {
        bool remote(std::uint32_t, std::uint32_t) const override {
            return false;
        }
        void start(std::uint32_t, std::uint32_t,
                   std::span<const float>) override {}
        void finish(std::span<float>) override {}
    } none;
    model.set_remote_experts(&none);
    struct Unset {
        TransformerModel& m;
        ~Unset() { m.set_remote_experts(nullptr); }
    } unset{model};
    REQUIRE(model.has_remote_experts());
    REQUIRE_FALSE(locus::backend::vulkan_forward_supported(model));
    auto store3 = locus::engine::open_disk_prefix(
        (base / "kv3").string(), 1 << 20, g, path, model,
        locus::kv::KvType::kF32);
    locus::engine::Engine::Config cfg3;
    cfg3.disk_prefix = store3;
    CHECK_THROWS_AS(locus::engine::Engine(
                        model, static_cast<locus::tok::TokenId>(-1), cfg3),
                    std::invalid_argument);
    model.use_backend(locus::backend::best_backend());
    auto store4 = locus::engine::open_disk_prefix(
        (base / "kv4").string(), 1 << 20, g, path, model,
        locus::kv::KvType::kF32);
    locus::engine::Engine::Config cfg4;
    cfg4.disk_prefix = store4;
    CHECK_THROWS_AS(locus::engine::Engine(
                        model, static_cast<locus::tok::TokenId>(-1), cfg4),
                    std::invalid_argument);
    // Without remote experts the CPU takes the tier.
    model.set_remote_experts(nullptr);
    locus::engine::Engine engine4(
        model, static_cast<locus::tok::TokenId>(-1), cfg4);
    const auto id4 = engine4.submit({3, 7, 1}, 2);
    engine4.run_to_completion();
    REQUIRE(engine4.get(id4)->generated.size() == 2);
}

TEST_CASE("the disk prefix tier takes a cuda MoE model with the hybrid "
          "off, and refuses it on",
          "[moe][cuda][disk_prefix]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    locus::backend::cuda_pool_reset();
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 13));
    mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 14));
    mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 15));
    mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
              weights(kF * kE * 4, 16));
    const auto img = mb.build(4, 2);
    const auto base = std::filesystem::temp_directory_path() /
                      ("locus-moe-cuda-dpk-" +
                       std::to_string(std::random_device{}()));
    std::filesystem::remove_all(base);
    std::filesystem::create_directories(base);
    const std::string path = (base / "moe.gguf").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(img.data()),
                static_cast<std::streamsize>(img.size()));
    }
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            unsetenv("LOCUS_MOE_HYBRID");
        }
    } cleanup{base};
    auto g = locus::gguf::GgufFile::open(path);
    const auto eos = static_cast<locus::tok::TokenId>(-1);
    // One model per decision: the hybrid is settled once per model.
    const auto cuda_model = [&] {
        auto m = TransformerModel::load(g);
        m.use_backend(*locus::backend::find_backend("cuda"));
        return m;
    };
    const auto open = [&](const TransformerModel& m) {
        return locus::engine::open_disk_prefix(
            (base / "kv").string(), 1 << 20, g, path, m,
            locus::kv::KvType::kF32);
    };

    // On: the hot set follows the history, so the engine refuses the
    // store (open_disk_prefix no longer refuses CUDA MoE itself).
    setenv("LOCUS_MOE_HYBRID", "1", 1);
    {
        const auto m = cuda_model();
        locus::engine::Engine::Config cfg;
        cfg.disk_prefix = open(m);
        REQUIRE_THROWS_AS(locus::engine::Engine(m, eos, cfg),
                          std::invalid_argument);
        REQUIRE(m.moe_hybrid_on());
    }

    // Off: every expert runs on the GPU. A prefix written by one engine
    // is read back by a fresh one (a restart), with the same tokens as a
    // run without the tier.
    setenv("LOCUS_MOE_HYBRID", "0", 1);
    const auto m = cuda_model();
    const std::vector<locus::tok::TokenId> p = {
        3, 7, 1, 9, 2, 5, 11, 4, 8, 6, 13, 10, 12, 3, 14, 7, 2, 9, 1, 5};
    const std::vector<locus::tok::TokenId> q = {
        6, 2, 8, 4, 10, 12, 1, 3, 5, 7, 9, 11, 13, 15, 2, 4, 6};
    std::vector<locus::tok::TokenId> want;
    {
        locus::engine::Engine::Config cfg;
        cfg.n_blocks = 8;
        locus::engine::Engine plain(m, eos, cfg);
        const auto id = plain.submit(p, 4);
        plain.run_to_completion();
        want = plain.get(id)->generated;
    }
    const auto with_store = [&](std::shared_ptr<
                                locus::engine::DiskPrefixStore> s) {
        locus::engine::Engine::Config cfg;
        cfg.n_blocks = 8;  // past the 2 blocks a 32-token context sizes
        cfg.prefix_cache_slots = 1;  // q's entry evicts p's
        cfg.disk_prefix = std::move(s);
        return cfg;
    };
    {
        auto store = open(m);
        locus::engine::Engine e(m, eos, with_store(store));
        REQUIRE_FALSE(m.moe_hybrid_on());
        e.submit(p, 4);
        e.run_to_completion();
        e.submit(q, 2);
        e.run_to_completion();
        e.disk_prefix_drain();
        REQUIRE(store->find(p) >= 1);
    }
    auto store = open(m);
    locus::engine::Engine e(m, eos, with_store(store));
    const auto id = e.submit(p, 4);
    e.run_to_completion();
    REQUIRE(e.disk_prefix_hits() == 1);
    REQUIRE(want.size() == 4);
    REQUIRE(e.get(id)->generated == want);
}

TEST_CASE("readahead hints leave outputs bit-identical",
          "[moe]") {
    // R8: readahead (default on) is pure madvise hinting;
    // logits must not change at all vs LOCUS_NO_READAHEAD=1.
    // The in-memory image is not file-backed, so this also
    // covers the best-effort path where madvise fails.
    const auto wg = weights(kE * kF, 70);
    const auto wu = weights(kE * kF, 71);
    const auto wd = weights(kF * kE, 72);

    ModelBuilder dense;
    dense.common();
    dense.tensor("blk.0.ffn_gate.weight", {kE, kF}, wg);
    dense.tensor("blk.0.ffn_up.weight", {kE, kF}, wu);
    dense.tensor("blk.0.ffn_down.weight", {kF, kE}, wd);
    auto dense_img = dense.build(0, 0);

    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
               weights(kE * 4, 73));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 74));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 75));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 76));
    auto moe_img = moe.build(4, 2);

    const std::vector<locus::tok::TokenId> toks = {3, 7, 1};
    auto dense_on = run(dense_img, toks);  // default: hints on
    auto moe_on = run(moe_img, toks);

    setenv("LOCUS_NO_READAHEAD", "1", 1);
    auto dense_off = run(dense_img, toks);
    auto moe_off = run(moe_img, toks);
    unsetenv("LOCUS_NO_READAHEAD");

    REQUIRE(dense_on == dense_off);
    REQUIRE(moe_on == moe_off);
}

TEST_CASE("weight window drops file-backed experts losslessly",
          "[moe]") {
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
               weights(kE * 4, 80));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 81));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 82));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 83));
    auto img = moe.build(4, 2);
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 5};
    auto ref = run(img, toks);

    const auto path = std::filesystem::temp_directory_path() /
                      "locus_weight_window_test.gguf";
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(img.data()),
                static_cast<std::streamsize>(img.size()));
    }
    setenv("LOCUS_WEIGHT_WINDOW", "1", 1);
    // File-backed: DONTNEED drops clean pages, later forwards
    // re-read them from the file -- logits must not change.
    {
        auto g = locus::gguf::GgufFile::open(path.string());
        REQUIRE(g.file_backed());
        auto model = TransformerModel::load(g);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        for (auto t : toks) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(t, cache, seq, ws, logits);
        }
        cache.release(seq);
        REQUIRE(logits == ref);
    }
    // In-memory image: the file_backed gate must keep DONTNEED
    // away from anonymous pages (it would DISCARD them).
    auto mem = run(img, toks);
    unsetenv("LOCUS_WEIGHT_WINDOW");
    REQUIRE(mem == ref);
    std::filesystem::remove(path);
}

TEST_CASE("batched forward matches N sequential forwards",
          "[batch]") {
    // R10: forward_batch(N) must be byte-identical to N
    // forward() calls -- logits AND the KV cache -- on the dense
    // llama path.
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate.weight", {kE, kF},
              weights(kE * kF, 40));
    mb.tensor("blk.0.ffn_up.weight", {kE, kF},
              weights(kE * kF, 41));
    mb.tensor("blk.0.ffn_down.weight", {kF, kE},
              weights(kF * kE, 42));
    auto img = mb.build(0, 0);  // dense llama
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    REQUIRE(model.supports_batch());

    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 5};
    const auto& hp = model.hparams();
    const std::size_t kvd =
        static_cast<std::size_t>(hp.n_kv_heads) * hp.head_dim;

    auto seq_run = [&](bool batched) {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(hp.n_vocab);
        if (batched) {
            REQUIRE(cache.ensure_capacity(seq, toks.size()));
            model.forward_batch(toks, cache, seq, ws, logits);
        } else {
            for (auto t : toks) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(t, cache, seq, ws, logits);
            }
        }
        // Snapshot the KV cache for every layer and position.
        std::vector<float> kv;
        for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
            for (std::uint32_t p = 0; p < seq.n_tokens; ++p) {
                const float* k = cache.k(seq, l, p);
                const float* v = cache.v(seq, l, p);
                kv.insert(kv.end(), k, k + kvd);
                kv.insert(kv.end(), v, v + kvd);
            }
        }
        cache.release(seq);
        return std::pair{logits, kv};
    };

    auto [log_seq, kv_seq] = seq_run(false);
    auto [log_bat, kv_bat] = seq_run(true);
    REQUIRE(log_bat == log_seq);  // bit-identical logits
    REQUIRE(kv_bat == kv_seq);    // bit-identical KV cache
}

TEST_CASE("batched decode matches per-sequence decode",
          "[batch]") {
    // R10 step 4b: forward_batch_decode over N independent
    // sequences must be byte-identical to N separate forward()
    // decode calls -- logits and each sequence's KV.
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate.weight", {kE, kF},
              weights(kE * kF, 90));
    mb.tensor("blk.0.ffn_up.weight", {kE, kF},
              weights(kE * kF, 91));
    mb.tensor("blk.0.ffn_down.weight", {kF, kE},
              weights(kF * kE, 92));
    auto img = mb.build(0, 0);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    REQUIRE(model.supports_batch());
    const auto& hp = model.hparams();
    const std::uint32_t V = hp.n_vocab;
    const std::size_t kvd =
        static_cast<std::size_t>(hp.n_kv_heads) * hp.head_dim;

    // N sequences with distinct prefill contexts + a decode token.
    const std::vector<std::vector<locus::tok::TokenId>> ctx = {
        {3, 7}, {1, 5, 9}, {2}, {4, 8, 6, 0}};
    const std::vector<locus::tok::TokenId> next = {5, 2, 7, 1};
    const std::uint32_t N = 4;

    auto prefill = [&](locus::kv::PagedKvCache& cache,
                       std::vector<locus::kv::PagedKvCache::Seq>&
                           seqs,
                       TransformerModel::Workspace& ws) {
        std::vector<float> logits(V);
        for (std::uint32_t i = 0; i < N; ++i) {
            for (auto t : ctx[i]) {
                REQUIRE(cache.ensure_capacity(seqs[i], 1));
                model.forward(t, cache, seqs[i], ws, logits);
            }
        }
    };

    // Sequential decode.
    auto cacheA = model.make_cache(8);
    auto wsA = model.make_workspace();
    std::vector<locus::kv::PagedKvCache::Seq> seqsA(N);
    prefill(cacheA, seqsA, wsA);
    std::vector<std::vector<float>> logA(N,
                                         std::vector<float>(V));
    for (std::uint32_t i = 0; i < N; ++i) {
        REQUIRE(cacheA.ensure_capacity(seqsA[i], 1));
        model.forward(next[i], cacheA, seqsA[i], wsA, logA[i]);
    }

    // Batched decode.
    auto cacheB = model.make_cache(8);
    auto wsB = model.make_workspace();
    std::vector<locus::kv::PagedKvCache::Seq> seqsB(N);
    prefill(cacheB, seqsB, wsB);
    std::vector<locus::kv::PagedKvCache::Seq*> ptrs;
    for (std::uint32_t i = 0; i < N; ++i) {
        REQUIRE(cacheB.ensure_capacity(seqsB[i], 1));
        ptrs.push_back(&seqsB[i]);
    }
    std::vector<float> logB(static_cast<std::size_t>(N) * V);
    model.forward_batch_decode(next, cacheB, ptrs, wsB, logB);

    for (std::uint32_t i = 0; i < N; ++i) {
        REQUIRE(seqsB[i].n_tokens == seqsA[i].n_tokens);
        std::vector<float> got(
            logB.begin() + static_cast<std::ptrdiff_t>(i) * V,
            logB.begin() + static_cast<std::ptrdiff_t>(i + 1) * V);
        REQUIRE(got == logA[i]);  // byte-identical logits
        // Byte-identical KV for this sequence.
        for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
            for (std::uint32_t p = 0; p < seqsA[i].n_tokens; ++p) {
                const float* ka = cacheA.k(seqsA[i], l, p);
                const float* kb = cacheB.k(seqsB[i], l, p);
                for (std::size_t j = 0; j < kvd; ++j) {
                    REQUIRE(ka[j] == kb[j]);
                }
            }
        }
    }
    for (std::uint32_t i = 0; i < N; ++i) {
        cacheA.release(seqsA[i]);
        cacheB.release(seqsB[i]);
    }
}

TEST_CASE("batched forward matches sequential (llama MoE)",
          "[batch]") {
    // R10: MoE FFN runs per token inside forward_batch, so it
    // stays byte-identical to the sequential path.
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
              weights(kE * 4, 50));
    mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 51));
    mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
              weights(kE * kF * 4, 52));
    mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
              weights(kF * kE * 4, 53));
    auto img = mb.build(4, 2);  // 4 experts, 2 routed
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    REQUIRE(model.supports_batch());

    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 5};
    const auto& hp = model.hparams();
    const std::size_t kvd =
        static_cast<std::size_t>(hp.n_kv_heads) * hp.head_dim;

    auto seq_run = [&](bool batched) {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(hp.n_vocab);
        if (batched) {
            REQUIRE(cache.ensure_capacity(seq, toks.size()));
            model.forward_batch(toks, cache, seq, ws, logits);
        } else {
            for (auto t : toks) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(t, cache, seq, ws, logits);
            }
        }
        std::vector<float> kv;
        for (std::uint32_t l = 0; l < hp.n_layers; ++l) {
            for (std::uint32_t p = 0; p < seq.n_tokens; ++p) {
                const float* k = cache.k(seq, l, p);
                const float* v = cache.v(seq, l, p);
                kv.insert(kv.end(), k, k + kvd);
                kv.insert(kv.end(), v, v + kvd);
            }
        }
        cache.release(seq);
        return std::pair{logits, kv};
    };

    auto [log_seq, kv_seq] = seq_run(false);
    auto [log_bat, kv_bat] = seq_run(true);
    REQUIRE(log_bat == log_seq);
    REQUIRE(kv_bat == kv_seq);
}

TEST_CASE("cuda MoE hybrid prefill and decode match the all-GPU run",
          "[moe][cuda]") {
    using locus::metrics::ExpertCalls;
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    locus::backend::cuda_pool_reset();
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 80));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 81));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 82));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 83));
    auto img = moe.build(4, 2);
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 3, 7, 1, 9, 2};

    // Prefill the first half in one forward_batch, then decode.
    auto run_both = [&] {
        auto g = locus::gguf::GgufFile::parse(img);
        auto model = TransformerModel::load(g);
        model.use_backend(*locus::backend::find_backend("cuda"));
        REQUIRE(model.supports_batch());
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        const std::vector<locus::tok::TokenId> head(toks.begin(),
                                                    toks.begin() + 4);
        REQUIRE(cache.ensure_capacity(seq, head.size()));
        model.forward_batch(head, cache, seq, ws, logits);
        std::vector<float> out = logits;
        for (std::size_t i = head.size(); i < toks.size(); ++i) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(toks[i], cache, seq, ws, logits);
        }
        out.insert(out.end(), logits.begin(), logits.end());
        cache.release(seq);
        return out;
    };
    const auto ref = run(img, toks, "cuda");
    const auto ref_both = run_both();
    setenv("LOCUS_MOE_HYBRID", "1", 1);
    setenv("LOCUS_MOE_STEP", "1", 1);
    // 0: every pick on the CPU; 2: half the experts hot; 4: all.
    for (const char* slots : {"0", "2", "4"}) {
        CAPTURE(slots);
        setenv("LOCUS_MOE_HYBRID_SLOTS", slots, 1);
        const auto got_both = run_both();
        for (std::size_t i = 0; i < ref_both.size(); ++i) {
            REQUIRE(got_both[i] == Catch::Approx(ref_both[i]).margin(1e-4));
        }
        ExpertCalls::reset();
        const auto got = run(img, toks, "cuda");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            REQUIRE(got[i] == Catch::Approx(ref[i]).margin(1e-4));
        }
        bool on_cpu = false, on_gpu = false;
        for (const auto& c : ExpertCalls::snapshot()) {
            (c.device == "cpu" ? on_cpu : on_gpu) = true;
        }
        // Each expert's first pick runs on the CPU (its upload starts
        // then); with room for all four, later picks are hot.
        REQUIRE(on_cpu);
        REQUIRE(on_gpu == (std::string_view(slots) != "0"));
    }
    unsetenv("LOCUS_MOE_HYBRID_SLOTS");
    unsetenv("LOCUS_MOE_STEP");
    unsetenv("LOCUS_MOE_HYBRID");
    ExpertCalls::reset();
}

TEST_CASE("moe_hybrid_on is what the forward runs after a backend switch",
          "[moe][cuda]") {
    using locus::metrics::ExpertCalls;
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    locus::backend::cuda_pool_reset();
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 80));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 81));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 82));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 83));
    auto img = moe.build(4, 2);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    // Unset on any exit, so a failed check does not leak it.
    struct Hybrid {
        Hybrid() { setenv("LOCUS_MOE_HYBRID", "1", 1); }
        ~Hybrid() { unsetenv("LOCUS_MOE_HYBRID"); }
    } const hybrid;
    // Asked first on the CPU (no weight pool), as disk_key_for may be:
    // off, and it stays off once the model moves to CUDA.
    model.use_backend(*locus::backend::find_backend("scalar"));
    REQUIRE_FALSE(model.moe_hybrid_on());
    model.use_backend(*locus::backend::find_backend("cuda"));
    ExpertCalls::reset();
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    for (const locus::tok::TokenId t : {3, 7, 1}) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, logits);
    }
    cache.release(seq);
    bool on_cpu = false;
    for (const auto& c : ExpertCalls::snapshot()) {
        on_cpu = on_cpu || c.device == "cpu";
    }
    REQUIRE_FALSE(on_cpu);
    REQUIRE_FALSE(model.moe_hybrid_on());
    ExpertCalls::reset();
}

TEST_CASE("distinct experts diverge from the dense model",
          "[moe]") {
    const auto wg = weights(kE * kF, 60);
    const auto wu = weights(kE * kF, 61);
    const auto wd = weights(kF * kE, 62);

    ModelBuilder dense;
    dense.common();
    dense.tensor("blk.0.ffn_gate.weight", {kE, kF}, wg);
    dense.tensor("blk.0.ffn_up.weight", {kE, kF}, wu);
    dense.tensor("blk.0.ffn_down.weight", {kF, kE}, wd);
    auto dense_img = dense.build(0, 0);

    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
               weights(kE * 4, 63));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 64));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 65));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 66));
    auto moe_img = moe.build(4, 2);

    const std::vector<locus::tok::TokenId> toks = {9};
    auto a = run(dense_img, toks);
    auto b = run(moe_img, toks);
    bool differs = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::isfinite(b[i]));
        differs = differs || std::abs(a[i] - b[i]) > 1e-6;
    }
    REQUIRE(differs);
}

namespace {

/**
 * Quantizes an f32 row-major matrix (rows x cols, cols a multiple
 * of 32) to Q8_0 blocks: [f16 scale][32 int8 quants] per 32 cols.
 */
std::vector<std::byte> quantize_q8_0(const std::vector<float>& w,
                                     std::uint32_t rows,
                                     std::uint32_t cols) {
    const std::uint32_t blocks = cols / 32;
    std::vector<std::byte> out(static_cast<std::size_t>(rows) *
                               blocks * 34);
    std::size_t o = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const float* v = w.data() +
                             static_cast<std::size_t>(r) * cols +
                             b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::abs(v[i]));
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            std::uint16_t h = locus::backend::f32_to_f16(d);
            std::memcpy(out.data() + o, &h, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lround(v[i] * id));
                q = std::max(-127, std::min(127, q));
                out[o + 2 + static_cast<std::size_t>(i)] =
                    static_cast<std::byte>(
                        static_cast<std::int8_t>(q));
            }
            o += 34;
        }
    }
    return out;
}

}  // namespace

TEST_CASE("dequant-amortized batch matvec matches per-token "
          "(f32 byte-identical, q8_0 token-exact)", "[batch]") {
    using locus::backend::Mat;
    // rows > kMinRowsPerSlice (64) so the threaded row-split path
    // is actually exercised below.
    constexpr std::uint32_t rows = 200, cols = 64, n = 5;
    const auto& op = locus::backend::find_backend("scalar")->ops;

    std::vector<float> w = weights(
        static_cast<std::size_t>(rows) * cols, 71);
    std::vector<float> xb = weights(
        static_cast<std::size_t>(n) * cols, 72);

    // F32: dequant_row is a plain copy and the row dot is the same
    // scalar accumulation matvec() uses, so the amortized kernel is
    // byte-identical to n sequential matvec() calls.
    {
        Mat m{locus::gguf::TensorType::kF32,
              reinterpret_cast<const std::byte*>(w.data()), rows,
              cols};
        std::vector<float> ref(static_cast<std::size_t>(n) * rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            op.matvec(m, {xb.data() + t * cols, cols},
                      {ref.data() + t * rows, rows});
        }
        std::vector<float> got(static_cast<std::size_t>(n) * rows);
        locus::model::matvec_batch_deq(op, m, xb, got, n);
        REQUIRE(got == ref);
    }

    // Q8_0: fused matvec interleaves dequant with accumulation; the
    // amortized kernel dequants the whole row first. Same math,
    // reordered sums -> token-exact within a tight tolerance, not
    // bitwise equal.
    {
        auto q = quantize_q8_0(w, rows, cols);
        Mat m{locus::gguf::TensorType::kQ8_0, q.data(), rows, cols};
        std::vector<float> ref(static_cast<std::size_t>(n) * rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            op.matvec(m, {xb.data() + t * cols, cols},
                      {ref.data() + t * rows, rows});
        }
        std::vector<float> got(static_cast<std::size_t>(n) * rows);
        locus::model::matvec_batch_deq(op, m, xb, got, n);
        for (std::size_t i = 0; i < ref.size(); ++i) {
            REQUIRE(got[i] == Catch::Approx(ref[i]).margin(1e-5));
        }
    }

    // Fused matvec_batch is the default (byte-identical) path: its
    // threaded row-split must stay bitwise equal to n sequential
    // matvec() calls at every thread count (like matvec_mt).
    {
        Mat m{locus::gguf::TensorType::kF32,
              reinterpret_cast<const std::byte*>(w.data()), rows,
              cols};
        std::vector<float> ref(static_cast<std::size_t>(n) * rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            op.matvec(m, {xb.data() + t * cols, cols},
                      {ref.data() + t * rows, rows});
        }
        for (const char* nt : {"1", "2", "4"}) {
            setenv("LOCUS_THREADS", nt, 1);
            std::vector<float> got(
                static_cast<std::size_t>(n) * rows);
            locus::model::matvec_batch(op, m, xb, got, n);
            REQUIRE(got == ref);
        }
        unsetenv("LOCUS_THREADS");
    }
}

TEST_CASE("batched matmuls keep their bits however many row slices",
          "[batch][threads]") {
    // for_row_slices cuts 8 slices a thread at the full fan-out and one
    // a thread under LOCUS_THREADS (i#1425). A row's dot does not depend
    // on its slice, so every count gives the same bits. 1024 rows: up to
    // 16 slices of 64. Every CPU backend, F32 and Q8_0 (the quantized-
    // activation batch kernels), 37 tokens.
    using locus::backend::Mat;
    constexpr std::uint32_t rows = 1024, cols = 256, n = 37;
    const std::vector<float> w = weights(std::size_t{rows} * cols, 81);
    const std::vector<float> xb = weights(std::size_t{n} * cols, 82);
    const std::vector<std::byte> q = quantize_q8_0(w, rows, cols);
    for (const auto& b : locus::backend::backends()) {
        if (!b.available || b.name == "vulkan" || b.name == "cuda" ||
            b.name == "metal") {
            continue;
        }
        for (const bool q8 : {false, true}) {
            DYNAMIC_SECTION(b.name << (q8 ? " q8_0" : " f32")) {
                const Mat m =
                    q8 ? Mat{locus::gguf::TensorType::kQ8_0, q.data(),
                             rows, cols}
                       : Mat{locus::gguf::TensorType::kF32,
                             reinterpret_cast<const std::byte*>(w.data()),
                             rows, cols};
                const auto run = [&](const char* threads) {
                    if (threads != nullptr) {
                        setenv("LOCUS_THREADS", threads, 1);
                    } else {
                        unsetenv("LOCUS_THREADS");
                    }
                    std::vector<float> out(std::size_t{n} * rows);
                    locus::model::matvec_batch(b.ops, m, xb, out, n);
                    unsetenv("LOCUS_THREADS");
                    return out;
                };
                const std::vector<float> one = run("1");
                REQUIRE(run("2") == one);
                REQUIRE(run(nullptr) == one);
            }
        }
    }
}

TEST_CASE("qwen2moe gated shared expert scales only the shared "
          "expert",
          "[moe]") {
    const std::vector<locus::tok::TokenId> toks = {2, 5, 1};

    // With an active shared expert, changing the gate changes the
    // output (the sigmoid gate is wired into the forward).
    auto a = run(qwen_image(+8.0f, /*zero_shared=*/false), toks);
    auto b = run(qwen_image(-8.0f, /*zero_shared=*/false), toks);
    REQUIRE(a.size() == b.size());
    bool differ = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        differ = differ || std::fabs(a[i] - b[i]) > 1e-4f;
    }
    REQUIRE(differ);

    // With the shared expert output forced to zero, the gate has no
    // effect at all -- so it touches ONLY the shared expert, nothing
    // in the routed/attention path.
    auto c = run(qwen_image(+8.0f, /*zero_shared=*/true), toks);
    auto d = run(qwen_image(-8.0f, /*zero_shared=*/true), toks);
    REQUIRE(c.size() == d.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        REQUIRE(c[i] == Catch::Approx(d[i]).margin(1e-6));
    }
}

TEST_CASE("Layer::has_qkv_bias and has_qk_norm flag their extras",
          "[model]") {
    using Layer = locus::model::TransformerModel::Layer;
    const float w[4] = {1, 1, 1, 1};
    REQUIRE_FALSE(Layer{}.has_qkv_bias());  // llama / deepseek2
    REQUIRE_FALSE(Layer{}.has_qk_norm());
    // Any one bias flags the layer.
    for (auto f : {&Layer::wq_bias, &Layer::wk_bias, &Layer::wv_bias}) {
        Layer lay;
        lay.*f = w;
        REQUIRE(lay.has_qkv_bias());
    }
    // The q/k norm is a pair: one norm alone is not one.
    Layer bias;
    bias.wv_bias = w;
    REQUIRE(bias.has_qkv_bias());
    REQUIRE_FALSE(bias.has_qk_norm());
    Layer qk;
    qk.attn_q_norm = w;
    REQUIRE_FALSE(qk.has_qk_norm());
    qk.attn_k_norm = w;
    REQUIRE(qk.has_qk_norm());
    REQUIRE_FALSE(qk.has_qkv_bias());
}

TEST_CASE("the full GPU forward declines dbrx's fused qkv and LayerNorm",
          "[model]") {
    // i#138: the gate is positive, so an attention shape the GPU
    // forward does not implement is declined, not admitted because
    // it lacks a known extra. Device-independent (weight types and
    // shapes only).
    constexpr std::uint32_t kNe = 4;
    auto experts = [](ModelBuilder& mb) {
        mb.tensor("blk.0.ffn_gate_inp.weight", {kE, kNe},
                  weights(kE * kNe, 60));
        mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, kNe},
                  weights(kE * kF * kNe, 61));
        mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, kNe},
                  weights(kE * kF * kNe, 62));
        mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, kNe},
                  weights(kF * kE * kNe, 63));
    };
    {
        // The same MoE as a llama: separate q / k / v, RMSNorm.
        ModelBuilder mb;
        mb.common();
        experts(mb);
        auto img = mb.build(kNe, 2);  // parse() keeps a view of it
        auto g = locus::gguf::GgufFile::parse(img);
        auto model = TransformerModel::load(g);
        REQUIRE(locus::backend::vulkan_forward_supported(model));
        // The R16 default follows the backend; off restores the f32
        // ops.
        REQUIRE(model.q8k_activations() ==
                model.active_backend().ops.prefers_q8k);
        model.use_q8k_activations(false);
        REQUIRE(model.ops().matvec_q8k == nullptr);
    }
    // dbrx: one fused [q|k|v] in wq (kv_dim == kE: 2 kv heads of 4),
    // wk / wv empty, LayerNorm, NEOX rope.
    ModelBuilder mb;
    mb.tensor("token_embd.weight", {kE, ModelBuilder::kVocab},
              weights(kE * ModelBuilder::kVocab, 1));
    mb.tensor("blk.0.attn_norm.weight", {kE},
              std::vector<float>(kE, 1.0f));
    mb.tensor("output_norm.weight", {kE}, std::vector<float>(kE, 1.0f));
    mb.tensor("blk.0.attn_qkv.weight", {kE, 3 * kE},
              weights(kE * 3 * kE, 64));
    mb.tensor("blk.0.attn_output.weight", {kE, kE}, weights(kE * kE, 65));
    mb.tensor("blk.0.attn_output_norm.weight", {kE},
              std::vector<float>(kE, 1.0f));
    experts(mb);
    auto img = mb.build(kNe, 2, "dbrx");  // parse() keeps a view of it
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    const auto& hp = model.hparams();
    REQUIRE(hp.norm_type == locus::model::NormType::kLayerNorm);
    REQUIRE(hp.rope_neox);
    REQUIRE(model.layers()[0].wk.rows == 0);
    // dbrx trips both conditions at once; the two cases below cover
    // each alone through its predicate.
    REQUIRE_FALSE(model.layers()[0].has_separate_qkv(hp));
    REQUIRE_FALSE(locus::backend::vulkan_hparams_supported(hp));
    REQUIRE_FALSE(locus::backend::vulkan_forward_supported(model));
}

TEST_CASE("dbrx CPU decode runs and is finite (synthetic; inline)",
          "[moe]") {
    // The only CPU run of dbrx_attention without the 32GB model: the
    // fused [q|k|v] split, NEOX rope and gqa_attend over 6 positions.
    // The shapes stay under gqa_attend's min_work and matvec_mt's 64
    // rows per slice, so LOCUS_THREADS 1 and 8 both run inline here:
    // this pins the call-site wiring, not threading. The threaded
    // paths are pinned by the [threads] gqa_attend (min_work 0) and
    // matvec_mt cases.
    constexpr std::uint32_t kNe = 4;
    auto experts = [](ModelBuilder& mb) {
        mb.tensor("blk.0.ffn_gate_inp.weight", {kE, kNe},
                  weights(kE * kNe, 60));
        mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, kNe},
                  weights(kE * kF * kNe, 61));
        mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, kNe},
                  weights(kE * kF * kNe, 62));
        mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, kNe},
                  weights(kF * kE * kNe, 63));
    };
    ModelBuilder mb;
    mb.tensor("token_embd.weight", {kE, ModelBuilder::kVocab},
              weights(kE * ModelBuilder::kVocab, 1));
    mb.tensor("blk.0.attn_norm.weight", {kE},
              std::vector<float>(kE, 1.0f));
    mb.tensor("output_norm.weight", {kE}, std::vector<float>(kE, 1.0f));
    mb.tensor("blk.0.attn_qkv.weight", {kE, 3 * kE},
              weights(kE * 3 * kE, 64));
    mb.tensor("blk.0.attn_output.weight", {kE, kE}, weights(kE * kE, 65));
    mb.tensor("blk.0.attn_output_norm.weight", {kE},
              std::vector<float>(kE, 1.0f));
    experts(mb);
    auto img = mb.build(kNe, 2, "dbrx");  // parse() keeps a view of it
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("scalar"));
    auto run = [&](const char* threads) {
        setenv("LOCUS_THREADS", threads, 1);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        for (const int t : {1, 5, 2, 7, 3, 4}) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(t, cache, seq, ws, logits);
        }
        cache.release(seq);
        return logits;
    };
    const auto a = run("1");
    for (const float v : a) {
        REQUIRE(std::isfinite(v));
    }
    REQUIRE(run("8") == a);
    unsetenv("LOCUS_THREADS");
}

TEST_CASE("Layer::has_separate_qkv wants the GQA q / k / v shapes",
          "[model]") {
    using Layer = TransformerModel::Layer;
    locus::model::Hparams hp;
    hp.n_heads = 4;
    hp.n_kv_heads = 2;
    hp.head_dim = 8;
    auto mat = [](std::uint32_t rows) {
        locus::backend::Mat m{};
        m.rows = rows;
        m.cols = 32;
        return m;
    };
    Layer gqa;
    gqa.wq = mat(32);
    gqa.wk = mat(16);
    gqa.wv = mat(16);
    REQUIRE(gqa.has_separate_qkv(hp));
    Layer fused;  // dbrx: [q|k|v] in wq, wk / wv empty
    fused.wq = mat(32 + 2 * 16);
    REQUIRE_FALSE(fused.has_separate_qkv(hp));
    Layer narrow = gqa;  // any one projection off its shape
    narrow.wv = mat(8);
    REQUIRE_FALSE(narrow.has_separate_qkv(hp));
    REQUIRE_FALSE(Layer{}.has_separate_qkv(hp));  // MLA: no wq / wk
}

TEST_CASE("vulkan_hparams_supported declines each hparam alone",
          "[model]") {
    // i#142: the same model-level decisions vulkan_forward makes,
    // one at a time (no device needed).
    locus::model::Hparams hp;
    hp.head_dim = 128;
    REQUIRE(locus::backend::vulkan_hparams_supported(hp));
    auto with = [&](auto change) {
        locus::model::Hparams h = hp;
        change(h);
        return locus::backend::vulkan_hparams_supported(h);
    };
    REQUIRE_FALSE(with([](auto& h) {
        h.norm_type = locus::model::NormType::kLayerNorm;
    }));
    REQUIRE_FALSE(with([](auto& h) { h.idx_top_k = 2048; }));  // glm
    REQUIRE_FALSE(with([](auto& h) { h.custom_layer = true; }));  // muse
    REQUIRE_FALSE(with([](auto& h) { h.head_dim = 1024; }));
    // MLA: the latent rank must fit too; only MLA checks it.
    REQUIRE(with([](auto& h) { h.kv_lora_rank = 1024; }));
    REQUIRE_FALSE(with([](auto& h) {
        h.arch = locus::model::Arch::kDeepseek2;
        h.kv_lora_rank = 1024;
    }));
    REQUIRE(with([](auto& h) {
        h.arch = locus::model::Arch::kDeepseek2;
        h.kv_lora_rank = 512;
    }));
}

TEST_CASE("batched prefill keeps the Q8_0-activation dot of decode",
          "[batch]") {
    // ec2's #197 note: with R16 on, matvec_mt sends Q8_0 weights to
    // the Q8_0-activation dot; matvec_batch must too, or prefill (f32)
    // and decode (Q8_0) disagree. A llama with Q8_0 attention and FFN
    // weights (widths 32, whole blocks), batched vs per-token.
    constexpr std::uint32_t E = 32, F = 32, V = 16;
    std::uint32_t seed = 90;
    auto q8 = [&](std::uint32_t rows, std::uint32_t cols) {
        std::vector<std::byte> b;
        const auto v = weights(std::size_t{rows} * cols, seed++);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t blk = 0; blk < cols / 32; ++blk) {
                const std::uint16_t d = locus::backend::f32_to_f16(0.004f);
                const auto* dp = reinterpret_cast<const std::byte*>(&d);
                b.insert(b.end(), dp, dp + 2);
                for (int j = 0; j < 32; ++j) {
                    const float x = v[std::size_t{r} * cols + blk * 32 + j];
                    b.push_back(static_cast<std::byte>(
                        static_cast<std::int8_t>(std::lround(x * 1000.0f))));
                }
            }
        }
        return b;
    };
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t type;
        std::vector<std::byte> bytes;
    };
    auto f32 = [](std::vector<float> v) {
        std::vector<std::byte> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    std::vector<T> ts = {
        {"token_embd.weight", {E, V}, 0, f32(weights(E * V, 1))},
        {"output_norm.weight", {E}, 0, f32(std::vector<float>(E, 1.0f))},
        {"blk.0.attn_norm.weight", {E}, 0, f32(std::vector<float>(E, 1.0f))},
        {"blk.0.ffn_norm.weight", {E}, 0, f32(std::vector<float>(E, 1.0f))},
    };
    for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        ts.push_back({std::string("blk.0.") + n + ".weight", {E, E}, 8,
                      q8(E, E)});
    }
    ts.push_back({"blk.0.ffn_gate.weight", {E, F}, 8, q8(F, E)});
    ts.push_back({"blk.0.ffn_up.weight", {E, F}, 8, q8(F, E)});
    ts.push_back({"blk.0.ffn_down.weight", {F, E}, 8, q8(E, F)});
    GgufBuilder b;
    b.header(ts.size(), 8)
        .kv_string("general.architecture", "llama")
        .kv_u32("llama.embedding_length", E)
        .kv_u32("llama.block_count", 1)
        .kv_u32("llama.attention.head_count", 2)
        .kv_u32("llama.attention.head_count_kv", 2)
        .kv_u32("llama.feed_forward_length", F)
        .kv_u32("llama.context_length", 32)
        .kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    std::uint64_t offset = 0;
    for (const auto& t : ts) {
        b.tensor(t.name, t.dims, t.type, offset);
        offset = (offset + t.bytes.size() + 31) & ~31ull;
    }
    b.pad();
    for (const auto& t : ts) {
        for (auto by : t.bytes) {
            b.u8(static_cast<std::uint8_t>(by));
        }
        while (b.bytes().size() % 32 != 0) {
            b.zeros(1);
        }
    }
    auto span = b.bytes();
    const std::vector<std::byte> img(span.begin(), span.end());
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("scalar"));
    REQUIRE(model.supports_batch());
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 5};
    auto last = [&](bool batched) {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        if (batched) {
            REQUIRE(cache.ensure_capacity(seq, toks.size()));
            model.forward_batch(toks, cache, seq, ws, logits);
        } else {
            for (auto t : toks) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(t, cache, seq, ws, logits);
            }
        }
        cache.release(seq);
        return logits;
    };
    for (const bool q8k : {false, true}) {
        INFO("q8k " << q8k);
        model.use_q8k_activations(q8k);
        REQUIRE(last(true) == last(false));  // prefill == decode
    }
    // And the flag reaches these weights at all.
    model.use_q8k_activations(false);
    const auto f = last(false);
    model.use_q8k_activations(true);
    REQUIRE(last(false) != f);
}

TEST_CASE("the R16 default follows the backend and the switch",
          "[moe]") {
    constexpr std::uint32_t kNe = 4;
    ModelBuilder mb;
    mb.common();
    mb.tensor("blk.0.ffn_gate_inp.weight", {kE, kNe},
              weights(kE * kNe, 60));
    mb.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, kNe},
              weights(kE * kF * kNe, 61));
    mb.tensor("blk.0.ffn_up_exps.weight", {kE, kF, kNe},
              weights(kE * kF * kNe, 62));
    mb.tensor("blk.0.ffn_down_exps.weight", {kF, kE, kNe},
              weights(kF * kE * kNe, 63));
    // GgufFile::parse keeps a span: the image must outlive the model.
    const auto img = mb.build(kNe, 2);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    const auto& scalar = *locus::backend::find_backend("scalar");
    REQUIRE(scalar.ops.prefers_q8k);
    locus::backend::Backend f32_backend = scalar;  // an avx2 / vulkan
    f32_backend.ops.prefers_q8k = false;
    unsetenv("LOCUS_F32_ACTIVATIONS");
    model.use_backend(scalar);
    REQUIRE(model.q8k_activations());
    REQUIRE(model.ops().matvec_q8k != nullptr);
    model.use_backend(f32_backend);
    REQUIRE_FALSE(model.q8k_activations());
    REQUIRE(model.ops().matvec_q8k == nullptr);
    // LOCUS_F32_ACTIVATIONS: any value but "0" or empty selects f32.
    model.use_backend(scalar);
    for (const char* v : {"1", "yes"}) {
        setenv("LOCUS_F32_ACTIVATIONS", v, 1);
        REQUIRE_FALSE(model.q8k_activations());
    }
    for (const char* v : {"0", ""}) {
        setenv("LOCUS_F32_ACTIVATIONS", v, 1);
        REQUIRE(model.q8k_activations());
    }
    unsetenv("LOCUS_F32_ACTIVATIONS");
    // An explicit choice wins over backend and environment.
    model.use_q8k_activations(true);
    model.use_backend(f32_backend);
    REQUIRE(model.q8k_activations());
    setenv("LOCUS_F32_ACTIVATIONS", "1", 1);
    REQUIRE(model.q8k_activations());
    unsetenv("LOCUS_F32_ACTIVATIONS");
    model.use_q8k_activations(false);
    model.use_backend(scalar);
    REQUIRE_FALSE(model.q8k_activations());
}

TEST_CASE("an expert server answers each call with expert_out's bits",
          "[moe][pipeline]") {
    auto g = locus::gguf::GgufFile::parse(qwen_image(+8.0f, false));
    auto model = TransformerModel::load(g);
    const std::uint32_t n_embd = model.hparams().n_embd;
    REQUIRE(model.hparams().n_expert == 4);
    // The references first: the server thread uses the shared pool.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> xb(4, std::vector<float>(n_embd));
    std::vector<std::vector<float>> want(4, std::vector<float>(n_embd));
    auto ws = model.make_workspace();
    for (std::uint32_t e = 0; e < 4; ++e) {
        for (auto& v : xb[e]) {
            v = dist(rng);
        }
        model.expert_out(0, e, xb[e], want[e], ws);
    }
    std::vector<float> d(n_embd);
    REQUIRE_THROWS_AS(model.expert_out(1, 0, xb[0], d, ws),
                      std::out_of_range);
    REQUIRE_THROWS_AS(model.expert_out(0, 4, xb[0], d, ws),
                      std::out_of_range);

    int sv[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::uint64_t served = 0;
    std::thread server([&] {
        served = locus::pipeline::serve_expert_calls(model, sv[1], 1, 4);
        ::close(sv[1]);
    });
    using locus::pipeline::Message;
    using locus::pipeline::MsgType;
    using locus::pipeline::ReadResult;
    for (std::uint32_t e = 1; e < 4; ++e) {
        REQUIRE(locus::pipeline::write_message(
            sv[0], locus::pipeline::make_expert_call(90 + e, 0, e, xb[e])));
        Message out;
        REQUIRE(locus::pipeline::read_message(sv[0], out) ==
                ReadResult::kOk);
        REQUIRE(out.type == MsgType::kExpertOut);
        REQUIRE(out.request_id == 90 + e);
        REQUIRE(out.position == 0);
        REQUIRE(out.token == static_cast<locus::tok::TokenId>(e));
        REQUIRE(out.data.size() == n_embd);
        REQUIRE(std::memcmp(out.data.data(), want[e].data(),
                            n_embd * sizeof(float)) == 0);
    }
    // Expert 0 is outside the served range [1, 4): the server closes.
    REQUIRE(locus::pipeline::write_message(
        sv[0], locus::pipeline::make_expert_call(1, 0, 0, xb[0])));
    Message out;
    REQUIRE(locus::pipeline::read_message(sv[0], out) == ReadResult::kEof);
    server.join();
    ::close(sv[0]);
    REQUIRE(served == 3);
}

// i#850: a call frame holds n_embd floats; a longer one is refused from
// its length prefix, before the server reads (or allocates) its payload.
TEST_CASE("an expert server closes on a call longer than n_embd floats",
          "[moe][pipeline]") {
    auto g = locus::gguf::GgufFile::parse(qwen_image(+8.0f, false));
    auto model = TransformerModel::load(g);
    const std::uint32_t n_embd = model.hparams().n_embd;
    int sv[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::uint64_t served = 1;
    std::thread server([&] {
        served = locus::pipeline::serve_expert_calls(model, sv[1], 0, 4);
        ::close(sv[1]);
    });
    REQUIRE(locus::pipeline::write_message(
        sv[0], locus::pipeline::make_expert_call(
                   1, 0, 1, std::vector<float>(n_embd + 1, 0.5f))));
    locus::pipeline::Message out;
    CHECK(locus::pipeline::read_message(sv[0], out) !=
          locus::pipeline::ReadResult::kOk);
    server.join();
    ::close(sv[0]);
    REQUIRE(served == 0);
}

TEST_CASE("an expert server's batched call gives its single calls' bits",
          "[moe][pipeline]") {
    namespace pl = locus::pipeline;
    auto g = locus::gguf::GgufFile::parse(qwen_image(+8.0f, false));
    auto model = TransformerModel::load(g);
    const std::uint32_t E = model.hparams().n_embd;
    // Repeated experts, out of order: the host groups them and must put
    // each output back in its call's row.
    const std::vector<std::uint32_t> ids = {3, 1, 3, 0, 2, 1, 3};
    std::vector<float> xs(ids.size() * E);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : xs) {
        v = dist(rng);
    }
    int sv[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::uint64_t served = 0;
    std::thread server([&] {
        served = pl::serve_expert_calls(model, sv[1], 0, 4);
        ::close(sv[1]);
    });
    // The connect-time probe: an empty batch gets an empty reply.
    REQUIRE(pl::probe_batch_calls(sv[0]));
    REQUIRE(pl::write_message(sv[0],
                              pl::make_expert_call_batch(9, 0, ids, xs)));
    pl::Message out;
    REQUIRE(pl::read_message(sv[0], out) == pl::ReadResult::kOk);
    ::close(sv[0]);
    server.join();
    CHECK(served == ids.size());
    REQUIRE(out.type == pl::MsgType::kExpertOutBatch);
    CHECK(out.request_id == 9);
    CHECK(out.position == 0);
    REQUIRE(out.token == static_cast<int>(ids.size()));
    REQUIRE(out.data.size() == xs.size());
    auto ws = model.make_workspace();
    std::vector<float> d(E);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        INFO("pair " << i << " expert " << ids[i]);
        model.expert_out(0, ids[i], {xs.data() + i * E, E}, d, ws);
        CHECK(std::memcmp(d.data(), out.data.data() + i * E,
                          E * sizeof(float)) == 0);
    }
}

TEST_CASE("expert_out_batch tracks expert_out on Qwen1.5-MoE",
          "[moe][pipeline][qwen]") {
    // The real quant types (Q4_K gate and up, Q8_0 down, 1408 wide), in
    // both activation modes: a batched call's reply tracks single calls.
    // Not bit for bit (DESIGN 16): on AVX one token takes llama.cpp's
    // Q4_K / Q6_K rows and a batch the sse4 order (i#1244). An expert
    // host still gives the owner its own bits, since a call has the same
    // shape on both ("a forward with remote experts is one process's
    // bits").
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/Qwen1.5-MoE-A2.7B.Q4_K_M.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("Qwen-MoE model not present (9.5GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const std::uint32_t E = model.hparams().n_embd;
    constexpr std::uint32_t m = 5;
    std::vector<float> xs(std::size_t{m} * E);
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : xs) {
        v = dist(rng);
    }
    auto ws = model.make_workspace();
    std::vector<float> ds(xs.size()), d(E);
    for (const bool q8 : {true, false}) {
        model.use_q8k_activations(q8);
        for (const std::uint32_t layer : {0u, 13u}) {
            for (const std::uint32_t e : {0u, 41u}) {
                model.expert_out_batch(layer, e, xs, m, ds);
                for (std::uint32_t q = 0; q < m; ++q) {
                    INFO("q8 " << q8 << " layer " << layer << " expert " << e
                               << " row " << q);
                    model.expert_out(layer, e, {xs.data() + q * E, E}, d, ws);
                    for (std::uint32_t j = 0; j < E; ++j) {
                        CHECK(ds[std::size_t{q} * E + j] ==
                              Catch::Approx(d[j]).epsilon(1e-3).margin(1e-4));
                    }
                }
            }
        }
    }
}

TEST_CASE("an expert server closes on a bad batched call",
          "[moe][pipeline]") {
    namespace pl = locus::pipeline;
    auto g = locus::gguf::GgufFile::parse(qwen_image(+8.0f, false));
    auto model = TransformerModel::load(g);
    const std::uint32_t E = model.hparams().n_embd;
    // Serves experts [0, 2) only; each call must close with no reply.
    const auto closes = [&](const pl::Message& m) {
        int sv[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        std::uint64_t served = 1;
        std::thread server([&] {
            served = pl::serve_expert_calls(model, sv[1], 0, 2);
            ::close(sv[1]);
        });
        // The write may fail once the host has closed (an oversized
        // frame is refused from its length prefix).
        (void)pl::write_message(sv[0], m);
        pl::Message out;
        CHECK(pl::read_message(sv[0], out) != pl::ReadResult::kOk);
        server.join();
        ::close(sv[0]);
        CHECK(served == 0);
    };
    const std::vector<std::uint32_t> in_range = {0, 1};
    const std::vector<std::uint32_t> out_of_range = {0, 2};
    SECTION("an expert outside the host's range") {
        closes(pl::make_expert_call_batch(
            1, 0, out_of_range, std::vector<float>(2 * E, 0.5f)));
    }
    SECTION("hidden states that are not n x n_embd floats") {
        closes(pl::make_expert_call_batch(
            1, 0, in_range, std::vector<float>(2 * E - 1, 0.5f)));
    }
    SECTION("more than kMaxExpertBatch pairs") {
        const std::vector<std::uint32_t> many(pl::kMaxExpertBatch + 1, 0);
        closes(pl::make_expert_call_batch(
            1, 0, many, std::vector<float>(many.size() * E, 0.5f)));
    }
    SECTION("a layer without experts") {
        closes(pl::make_expert_call_batch(
            1, 99, in_range, std::vector<float>(2 * E, 0.5f)));
    }
}

TEST_CASE("pipeline messages carry a batched call's ids as u32",
          "[pipeline]") {
    namespace pl = locus::pipeline;
    // Ids below 2^23 are subnormal as floats; they must come back as
    // they went, whatever the float mode.
    const std::vector<std::uint32_t> ids = {0, 1, 5, 0x7fffffu, 0xffffffffu};
    const std::vector<float> xs(ids.size() * 2, 1.5f);
    std::string buf;
    pl::encode(pl::make_expert_call_batch(4, 3, ids, xs), buf);
    pl::Message m;
    std::string err;
    REQUIRE(pl::decode(buf, m, err) == pl::Decode::kComplete);
    CHECK(m.type == pl::MsgType::kExpertCallBatch);
    CHECK(m.request_id == 4);
    CHECK(m.position == 3);
    CHECK(m.token == static_cast<int>(ids.size()));
    CHECK(m.ids == ids);
    CHECK(m.data == xs);
    // A frame whose length does not hold token ids is refused.
    std::string bad;
    pl::Message wrong = pl::make_expert_call_batch(4, 3, ids, xs);
    wrong.ids.pop_back();  // encode writes ids.size() as the count
    pl::encode(wrong, bad);
    bad[4 + 16] = static_cast<char>(ids.size());  // the count says 5
    CHECK(pl::decode(bad, m, err) == pl::Decode::kError);
}

TEST_CASE("a forward with remote experts is one process's bits",
          "[moe][pipeline]") {
    // Experts 2 and 3 run on a loopback expert server over a second
    // load of the same image; the owner combines all picks in pick
    // order, so its logits equal a plain forward's bit for bit. This
    // pins moe_ffn == the weighted sum of its picks' expert_out, with
    // and without a shared expert.
    ModelBuilder plain;
    plain.common();
    plain.tensor("blk.0.ffn_gate_inp.weight", {kE, 4},
                 weights(kE * 4, 13));
    plain.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
                 weights(kE * kF * 4, 14));
    plain.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
                 weights(kE * kF * 4, 15));
    plain.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
                 weights(kF * kE * 4, 16));
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 5, 2};
    // batched: the prompt goes through forward_batch (a batched prefill),
    // whose MoE sends its remote picks too (i#1185). Returns the calls.
    // be: run on that backend (Vulkan: the GPU forward declines the model
    // and the per-op path sends the picks, i#1185; its own float order,
    // so compared within rounding).
    // max_batch: most pairs a batched call holds (1 splits a layer's
    // picks into one chunk each, which must not stall the host, i#1186);
    // host_batched false: the host gets single calls, as an older one.
    const auto check = [&](const std::vector<std::byte>& img,
                           std::size_t window, bool batched,
                           const char* be = nullptr,
                           std::uint32_t max_batch = 0,
                           bool host_batched = true) {
        INFO("window " << window << " batched " << batched << " backend "
                       << (be != nullptr ? be : "default") << " max_batch "
                       << max_batch << " host_batched " << host_batched);
        const auto want = run(img, toks);

        auto g_srv = locus::gguf::GgufFile::parse(img);
        auto server_model = TransformerModel::load(g_srv);
        auto g = locus::gguf::GgufFile::parse(img);
        auto model = TransformerModel::load(g);
        int sv[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        std::thread server([&] {
            locus::pipeline::serve_expert_calls(server_model, sv[1], 2, 4);
            ::close(sv[1]);
        });
        locus::pipeline::ExpertClient client(
            {{2, 4, sv[0], host_batched}}, model.hparams().n_embd, window,
            max_batch);
        if (window != 0) {
            REQUIRE(client.window() == window);
        }
        if (be != nullptr) {
            // These images are heap buffers, which no unmap hook clears
            // from the Vulkan weight pool (keyed by host pointer): a
            // later image at an earlier one's address would hit its
            // stale GPU weights (seen on the Pi: window 1's shared image
            // 5% off). A fresh pool for each Vulkan run.
            locus::backend::vulkan_reset_state();
            model.use_backend(*locus::backend::find_backend(be));
        }
        model.set_remote_experts(&client);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> got(model.hparams().n_vocab);
        if (batched) {
            REQUIRE(model.supports_batch_prefill());
            REQUIRE(cache.ensure_capacity(
                seq, static_cast<std::uint32_t>(toks.size())));
            model.forward_batch(toks, cache, seq, ws, got);
        } else {
            for (auto t : toks) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(t, cache, seq, ws, got);
            }
        }
        cache.release(seq);
        model.set_remote_experts(nullptr);
        ::close(sv[0]);  // the server sees EOF and returns
        server.join();
        INFO("remote calls " << client.calls() << " batches "
                             << client.batches());
        REQUIRE(client.calls() > 0);  // the remote path ran
        // A batched forward on the CPU sends batched calls to a host
        // that takes them; one token at a time sends single calls, and
        // so does Vulkan, whose forward_batch goes per token when its GPU
        // batch declines the model.
        if (batched && host_batched && be == nullptr) {
            CHECK(client.batches() > 0);
            CHECK(client.batches() <= client.calls());
            if (max_batch == 1) {
                CHECK(client.batches() == client.calls());
            }
        } else {
            CHECK(client.batches() == 0);
        }
        REQUIRE(got.size() == want.size());
        if (be == nullptr) {
            REQUIRE(std::memcmp(got.data(), want.data(),
                                got.size() * sizeof(float)) == 0);
        } else {
            for (std::size_t i = 0; i < got.size(); ++i) {
                REQUIRE(got[i] ==
                        Catch::Approx(want[i]).epsilon(1e-3).margin(1e-3));
            }
        }
        return client.calls();
    };
    // Window 1 makes start() read a host's reply before its next call
    // (two picks on the same host); 0 is the default size. A batched
    // prefill makes the same remote calls as one token at a time.
    for (const std::size_t window : {std::size_t{0}, std::size_t{1}}) {
        const auto img = plain.build(4, 2);
        const auto shared = qwen_image(+8.0f, /*zero_shared=*/false);
        CHECK(check(img, window, true) == check(img, window, false));
        CHECK(check(shared, window, true) == check(shared, window, false));
        // Chunks of one and two pairs, and a host on single calls.
        for (const std::uint32_t mb : {1u, 2u}) {
            CHECK(check(shared, window, true, nullptr, mb) ==
                  check(shared, window, false));
        }
        CHECK(check(shared, window, true, nullptr, 0, false) ==
              check(shared, window, false));
        if (locus::backend::vulkan_backend_usable()) {
            // The same picks reach the expert host on Vulkan.
            CHECK(check(img, window, false, "vulkan") ==
                  check(img, window, false));
            CHECK(check(shared, window, true, "vulkan") ==
                  check(shared, window, false));
        }
    }
}

// i#1219: through the engine on a CPU backend, with the thread pool on,
// the batched prefill's expert runs land under phase="prefill" (one run
// an expert a call, its tokens counted) and each decode's under
// "decode" (a run a token); every run is timed, and the tokens the
// runs served add up to the calls.
TEST_CASE("expert runs land under their forward call's phase",
          "[moe][metrics]") {
    using locus::metrics::ExpertCalls;
    using locus::metrics::RunPhase;
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 80));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 81));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 82));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 83));
    auto img = moe.build(4, 2);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    // The best available CPU variant (backends() lists every one built,
    // runnable here or not).
    model.use_backend(locus::backend::best_backend());
    REQUIRE(model.supports_batch_prefill());
    ExpertCalls::reset();
    locus::engine::Engine engine(model, static_cast<locus::tok::TokenId>(-1),
                                 locus::engine::Engine::Config{});
    const auto id = engine.submit({3, 7, 1, 3, 7, 1, 9, 2}, 3);
    engine.run_to_completion();
    REQUIRE(engine.get(id)->generated.size() == 3);

    // 8 prompt tokens and 2 decodes, 2 picks each.
    std::uint64_t calls = 0;
    for (const auto& c : ExpertCalls::snapshot()) calls += c.calls;
    REQUIRE(calls == 20);
    const locus::metrics::ExpertCalls::RunTokens* pre = nullptr;
    const locus::metrics::ExpertCalls::RunTokens* dec = nullptr;
    const auto rt = ExpertCalls::run_tokens();
    for (const auto& t : rt) {
        REQUIRE(t.device == "cpu");
        if (t.phase == RunPhase::kPrefill) pre = &t;
        if (t.phase == RunPhase::kDecode) dec = &t;
        REQUIRE(t.phase != RunPhase::kVerify);
    }
    REQUIRE(pre != nullptr);
    REQUIRE(dec != nullptr);
    // The prompt's 16 picks in at most 4 runs (one an expert).
    REQUIRE(pre->tokens.sum == 16);
    REQUIRE(pre->tokens.count <= 4);
    REQUIRE(dec->tokens.sum == 4);
    REQUIRE(dec->tokens.count == 4);
    std::uint64_t runs = 0, ns = 0;
    for (const auto& r : ExpertCalls::run_snapshot()) {
        runs += r.runs;
        ns += r.ns;
    }
    REQUIRE(runs == pre->tokens.count + dec->tokens.count);
    REQUIRE(ns > 0);
    // An in-memory image: no disk bytes.
    REQUIRE(ExpertCalls::disk_snapshot().empty());
    ExpertCalls::reset();
}

// i#1219: Vulkan with experts that do not fit the device routes on the
// host and runs each pick on the host CPU (i#1174): each of those calls
// is a timed run of one token under the CPU api.
TEST_CASE("vulkan host-routed experts are timed as CPU runs",
          "[moe][metrics][vulkan]") {
    using locus::metrics::ExpertCalls;
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    ModelBuilder moe;
    moe.common();
    moe.tensor("blk.0.ffn_gate_inp.weight", {kE, 4}, weights(kE * 4, 80));
    moe.tensor("blk.0.ffn_gate_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 81));
    moe.tensor("blk.0.ffn_up_exps.weight", {kE, kF, 4},
               weights(kE * kF * 4, 82));
    moe.tensor("blk.0.ffn_down_exps.weight", {kF, kE, 4},
               weights(kF * kE * 4, 83));
    auto img = moe.build(4, 2);
    locus::backend::vulkan_moe_misfit_for_test(true);
    struct Off {
        ~Off() { locus::backend::vulkan_moe_misfit_for_test(false); }
    } off;
    ExpertCalls::reset();
    run(img, {3, 7, 1}, "vulkan");
    std::uint64_t cpu_calls = 0, runs = 0, ns = 0;
    for (const auto& c : ExpertCalls::snapshot()) {
        if (c.device == "cpu") cpu_calls += c.calls;
    }
    for (const auto& r : ExpertCalls::run_snapshot()) {
        REQUIRE(r.device == "cpu");
        runs += r.runs;
        ns += r.ns;
    }
    REQUIRE(cpu_calls == 6);  // 3 tokens, 2 picks each, all on the host
    REQUIRE(runs == cpu_calls);
    REQUIRE(ns > 0);
    for (const auto& t : ExpertCalls::run_tokens()) {
        REQUIRE(t.tokens.count == t.tokens.sum);  // a token a run
    }
    ExpertCalls::reset();
}
