#include <cmath>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"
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

// Mini MLA model: embd 8, 2 heads, qk 4 (nope 2 + rope 2),
// v_head 2, q_lora 4, kv_lora 4; DSA indexer 2 heads x 4 dims,
// top_k 4. The SAME tensor data is emitted under "glm-dsa"
// (indexer active) and "deepseek2" (indexer tensors unused), so
// below top_k the two must be bit-identical.
constexpr std::uint32_t kE = 8;
constexpr std::uint32_t kV = 16;
constexpr std::uint32_t kFf = 16;
constexpr std::uint32_t kTopK = 4;

/**
 * @param q8_wq_b Store attn_q_b as Q8_0 (q_lora_rank 32 so its rows
 *     are whole blocks): a quantized weight on MLA's matvec_mt path.
 * @param rank kv_lora_rank: 4, or one that makes the cache row (rank +
 *     2 rope dims, + 4 indexer dims for glm-dsa) a multiple of 32, as
 *     a quantized KV cache needs.
 */
std::vector<std::byte> build_image(const std::string& arch,
                                   bool q8_wq_b = false,
                                   std::uint32_t rank = 4) {
    struct T {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::vector<float> data;
        std::vector<std::byte> raw = {};  // non-F32 bytes (type below)
        std::uint32_t type = 0;           // ggml type id (0 = F32)
    };
    std::vector<T> ts;
    auto add = [&](std::string name,
                   std::vector<std::uint64_t> dims,
                   std::uint32_t seed) {
        std::size_t n = 1;
        for (auto d : dims) {
            n *= d;
        }
        ts.push_back({std::move(name), std::move(dims),
                      weights(n, seed)});
    };
    add("token_embd.weight", {kE, kV}, 1);
    ts.push_back({"output_norm.weight",
                  {kE},
                  std::vector<float>(kE, 1.0f)});
    ts.push_back({"blk.0.attn_norm.weight",
                  {kE},
                  std::vector<float>(kE, 1.0f)});
    ts.push_back({"blk.0.ffn_norm.weight",
                  {kE},
                  std::vector<float>(kE, 1.0f)});
    const std::uint32_t q_rank = q8_wq_b ? 32 : 4;
    add("blk.0.attn_q_a.weight", {kE, q_rank}, 2);
    ts.push_back({"blk.0.attn_q_a_norm.weight",
                  {q_rank},
                  std::vector<float>(q_rank, 1.0f)});
    if (q8_wq_b) {
        // 8 rows of one Q8_0 block: f16 d, then 32 int8 quants.
        T t{"blk.0.attn_q_b.weight", {32, 8}, {}};
        t.type = 8;
        const auto q = weights(8 * 32, 3);
        for (int r = 0; r < 8; ++r) {
            const std::uint16_t d = locus::backend::f32_to_f16(0.01f);
            const auto* dp = reinterpret_cast<const std::byte*>(&d);
            t.raw.insert(t.raw.end(), dp, dp + 2);
            for (int j = 0; j < 32; ++j) {
                t.raw.push_back(static_cast<std::byte>(static_cast<std::int8_t>(
                    std::lround(q[r * 32 + j] * 1000.0f))));
            }
        }
        ts.push_back(std::move(t));
    } else {
        add("blk.0.attn_q_b.weight", {4, 8}, 3);
    }
    add("blk.0.attn_kv_a_mqa.weight", {kE, rank + 2}, 4);
    ts.push_back({"blk.0.attn_kv_a_norm.weight",
                  {rank},
                  std::vector<float>(rank, 1.0f)});
    add("blk.0.attn_kv_b.weight", {rank, 8}, 5);
    add("blk.0.attn_output.weight", {4, kE}, 6);
    add("blk.0.ffn_gate.weight", {kE, kFf}, 7);
    add("blk.0.ffn_up.weight", {kE, kFf}, 8);
    add("blk.0.ffn_down.weight", {kFf, kE}, 9);
    add("blk.0.indexer.proj.weight", {kE, 2}, 10);
    add("blk.0.indexer.attn_k.weight", {kE, 4}, 11);
    add("blk.0.indexer.attn_q_b.weight", {4, 8}, 12);
    ts.push_back({"blk.0.indexer.k_norm.weight",
                  {4},
                  std::vector<float>(4, 1.0f)});
    ts.push_back({"blk.0.indexer.k_norm.bias",
                  {4},
                  std::vector<float>(4, 0.0f)});

    const bool glm = arch == "glm-dsa";
    const std::string p = arch + ".";
    GgufBuilder b;
    b.header(ts.size(), glm ? 15 : 12)
        .kv_string("general.architecture", arch)
        .kv_u32(p + "embedding_length", kE)
        .kv_u32(p + "block_count", 1)
        .kv_u32(p + "attention.head_count", 2)
        .kv_u32(p + "feed_forward_length", kFf)
        .kv_u32(p + "context_length", 32)
        .kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f)
        .kv_u32(p + "attention.q_lora_rank", q_rank)
        .kv_u32(p + "attention.kv_lora_rank", rank)
        .kv_u32(p + "rope.dimension_count", 2)
        .kv_u32(p + "attention.key_length", 4)
        .kv_u32(p + "attention.value_length", 2);
    if (glm) {
        b.kv_u32(p + "attention.indexer.head_count", 2)
            .kv_u32(p + "attention.indexer.key_length", 4)
            .kv_u32(p + "attention.indexer.top_k", kTopK);
    }
    std::uint64_t offset = 0;
    for (const auto& t : ts) {
        b.tensor(t.name, t.dims, t.type, offset);
        const std::size_t bytes =
            t.raw.empty() ? t.data.size() * 4 : t.raw.size();
        offset = (offset + bytes + 31) & ~31ull;
    }
    b.pad();
    for (const auto& t : ts) {
        const auto* p8 = t.raw.empty()
                             ? reinterpret_cast<const std::byte*>(
                                   t.data.data())
                             : t.raw.data();
        const std::size_t n =
            t.raw.empty() ? t.data.size() * 4 : t.raw.size();
        for (std::size_t i = 0; i < n; ++i) {
            b.u8(static_cast<std::uint8_t>(p8[i]));
        }
        while (b.bytes().size() % 32 != 0) {
            b.zeros(1);
        }
    }
    auto span = b.bytes();
    return {span.begin(), span.end()};
}

/** Per-position logits for `tokens` fed through the model. */
std::vector<std::vector<float>> run(
    const std::vector<std::byte>& image,
    const std::vector<locus::tok::TokenId>& tokens,
    locus::kv::KvType kv_type = locus::kv::KvType::kF32) {
    auto g = locus::gguf::GgufFile::parse(image);
    auto model = TransformerModel::load(g);
    auto cache = model.make_cache(0, kv_type);
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<std::vector<float>> out;
    std::vector<float> logits(model.hparams().n_vocab);
    for (auto t : tokens) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(t, cache, seq, ws, logits);
        out.push_back(logits);
    }
    cache.release(seq);
    return out;
}

}  // namespace

TEST_CASE("batched forward matches sequential (deepseek2 MLA)",
          "[batch]") {
    // R10: forward_batch must be byte-identical to N forward()
    // calls on the MLA path (attention reused per token, dense
    // FFN batched).
    auto img = build_image("deepseek2");
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    REQUIRE(model.supports_batch());
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 9};
    const auto& hp = model.hparams();
    // MLA caches one latent row (kv_lora + rope) per token; the V
    // half is unused, so compare only the K (latent) rows.
    const std::size_t kvd = hp.kv_lora_rank + hp.qk_rope_dim;

    auto snapshot = [&](bool batched) {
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
                kv.insert(kv.end(), k, k + kvd);
            }
        }
        cache.release(seq);
        return std::pair{logits, kv};
    };

    auto [log_seq, kv_seq] = snapshot(false);
    auto [log_bat, kv_bat] = snapshot(true);
    REQUIRE(log_bat == log_seq);
    REQUIRE(kv_bat == kv_seq);
}

TEST_CASE("dsa index score applies relu and head weights",
          "[dsa]") {
    // 2 heads x 2 dims. Head 0 dot = 1*1 + 0*2 = 1 (kept),
    // head 1 dot = -1*1 + 0*2 = -1 (relu drops it).
    const std::vector<float> q = {1.0f, 0.0f, -1.0f, 0.0f};
    const std::vector<float> w = {0.5f, 100.0f};
    const std::vector<float> k = {1.0f, 2.0f};
    REQUIRE(locus::model::dsa_index_score(q, w, k) ==
            Catch::Approx(0.5f));
    // Negative head weight passes through unchanged.
    const std::vector<float> w2 = {-2.0f, 3.0f};
    REQUIRE(locus::model::dsa_index_score(q, w2, k) ==
            Catch::Approx(-2.0f));
}

TEST_CASE("glm-dsa equals dense MLA below indexer top_k",
          "[dsa]") {
    auto glm = build_image("glm-dsa");
    auto ds = build_image("deepseek2");
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 9};
    REQUIRE(toks.size() <= kTopK);
    auto a = run(glm, toks);
    auto b = run(ds, toks);
    for (std::size_t i = 0; i < toks.size(); ++i) {
        REQUIRE(a[i] == b[i]);  // bit-identical
    }
}

TEST_CASE("glm-dsa selects top_k positions beyond the cap",
          "[dsa]") {
    auto glm = build_image("glm-dsa");
    auto ds = build_image("deepseek2");
    const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 9,
                                                   2, 11};
    auto a = run(glm, toks);
    auto b = run(ds, toks);
    // Below the cap: identical (selection inactive).
    for (std::size_t i = 0; i < kTopK; ++i) {
        REQUIRE(a[i] == b[i]);
    }
    // Beyond: the indexer drops positions, dense does not.
    bool diverged = false;
    for (std::size_t i = kTopK; i < toks.size(); ++i) {
        for (std::size_t j = 0; j < a[i].size(); ++j) {
            REQUIRE(std::isfinite(a[i][j]));
            diverged =
                diverged || std::abs(a[i][j] - b[i][j]) > 1e-7f;
        }
    }
    REQUIRE(diverged);
}

TEST_CASE("the full GPU forward support check matches its declines "
          "(glm-dsa)",
          "[dsa]") {
    // i#142: vulkan_forward declines DSA indexer models on every
    // token, so the inspectable check must say so too; the same
    // weights as deepseek2 MLA are admitted.
    auto glm_img = build_image("glm-dsa");
    auto glm_g = locus::gguf::GgufFile::parse(glm_img);
    auto glm = TransformerModel::load(glm_g);
    REQUIRE(glm.hparams().idx_top_k > 0);
    REQUIRE_FALSE(locus::backend::vulkan_forward_supported(glm));
    auto ds_img = build_image("deepseek2");
    auto ds_g = locus::gguf::GgufFile::parse(ds_img);
    auto ds = TransformerModel::load(ds_g);
    REQUIRE(locus::backend::vulkan_forward_supported(ds));
}

TEST_CASE("deepseek2's MLA honors use_q8k_activations", "[dsa]") {
    // #189: mla_attention runs wq_b through matvec_mt; it once took the
    // raw backend ops, so a quantized wq_b integer-dotted a quantized
    // activation even with R16 off. Now flag off is the f32 path.
    auto img = build_image("deepseek2", /*q8_wq_b=*/true);
    auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    // The R16 default follows the backend (Ops::prefers_q8k).
    REQUIRE(model.q8k_activations() ==
            model.active_backend().ops.prefers_q8k);
    const auto* scalar = locus::backend::find_backend("scalar");
    locus::backend::Backend no_q8k = *scalar;
    no_q8k.ops.matvec_q8k = nullptr;
    auto last = [&](const locus::backend::Backend& b, bool q8k) {
        model.use_backend(b);
        model.use_q8k_activations(q8k);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        for (locus::tok::TokenId t : {3, 7, 1, 9}) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(t, cache, seq, ws, logits);
        }
        cache.release(seq);
        return logits;
    };
    const auto off = last(*scalar, false);
    REQUIRE(off == last(no_q8k, true));  // flag off == no Q8 path at all
    REQUIRE(off != last(*scalar, true));  // and the flag does route wq_b
}

namespace {

/** Cosine similarity of two equal-length vectors. */
double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

}  // namespace

// i#63: the MLA attention (deepseek2) and the DSA one (glm-dsa, its
// indexer key in the same cache row) read a quantized KV cache through
// its codec, as the dense path does: F16, Q8 and Q4 track the F32
// forward, past the indexer's top_k so its selection runs on decoded
// keys. Before, the MLA path read the byte pool as floats and crashed.
TEST_CASE("mla and dsa attention read a quantized KV cache", "[dsa][kv]") {
    using locus::kv::KvType;
    // Cache rows of 32: rank + 2 rope (+ 4 indexer dims for glm-dsa).
    for (const auto& [arch, rank] :
         {std::pair<std::string, std::uint32_t>{"deepseek2", 30},
          std::pair<std::string, std::uint32_t>{"glm-dsa", 26}}) {
        INFO(arch);
        const auto img = build_image(arch, false, rank);
        const std::vector<locus::tok::TokenId> toks = {3, 7, 1, 9, 2, 11,
                                                       5, 0};
        const auto f32 = run(img, toks, KvType::kF32);
        const auto f16 = run(img, toks, KvType::kF16);
        const auto q8 = run(img, toks, KvType::kQ8);
        const auto q4 = run(img, toks, KvType::kQ4);
        for (std::size_t i = 0; i < toks.size(); ++i) {
            INFO("position " << i);
            CHECK(cosine(f32[i], f16[i]) > 0.99999);
            CHECK(cosine(f32[i], q8[i]) > 0.9999);
            CHECK(cosine(f32[i], q4[i]) > 0.99);
            CHECK(cosine(f32[i], f16[i]) >= cosine(f32[i], q8[i]) - 1e-9);
        }
        // The quantized cache is read, not bypassed: Q4's rounding
        // shows in the logits.
        bool moved = false;
        for (std::size_t i = 0; i < toks.size(); ++i) {
            for (std::size_t j = 0; j < f32[i].size(); ++j) {
                moved = moved || f32[i][j] != q4[i][j];
            }
        }
        CHECK(moved);
    }
}
