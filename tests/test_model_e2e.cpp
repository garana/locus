#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan_forward.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace {

/** Real-model fixture path; see scripts/tests/fetch-test-model.sh. */
std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/stories260K.gguf";
}

std::string llama32_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/llama-3.2-1b-q8_0.gguf";
}

std::string qwen_moe_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/Qwen1.5-MoE-A2.7B.Q4_K_M.gguf";
}

std::string kolibri1_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/kolibri-1-apex-i-nano.gguf";
}

std::string muse_spark_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/Muse-Spark-Open-816B-A42B-UD-IQ1_S-00001-of-"
           "00005.gguf";
}

std::string deepseek41_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-"
           "00005.gguf";
}

std::string qwen3_coder_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/qwen3-coder-30b-a3b-instruct-q4_k_m.gguf";
}

std::string dbrx_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/dbrx-instruct-16x12b-iq2_xxs.gguf";
}

}  // namespace

TEST_CASE("loads a real Llama-family GGUF model", "[e2e]") {
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }

    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "llama");
    REQUIRE_FALSE(g.tensors().empty());

    // Every tensor must be fully addressable inside the mapping.
    for (const auto& t : g.tensors()) {
        REQUIRE(g.tensor_data(t).size() == t.nbytes);
    }

    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    REQUIRE(tok.vocab_size() > 0);

    auto ids = tok.encode("Once upon a time", true);
    REQUIRE(ids.size() > 1);
    REQUIRE(ids.front() == tok.bos_id());

    auto text = tok.decode(ids);
    REQUIRE(text.find("Once upon a time") != std::string::npos);
}

// i#1243: the load-time Q8_0 copy exists only while the backend reads
// it: made by use_backend for one with packs_block32, freed when the model
// moves to one without (a GPU, the scalar reference), never at load.
TEST_CASE("the Q8_0 copy follows the backend", "[e2e][backend][repack]") {
    const std::string path = llama32_path();
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q8_0.gguf not present");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    REQUIRE(model.packed_bytes() == 0);
    const auto& best = locus::backend::best_backend();
    model.use_backend(best);
    if (!best.ops.packs_block32) {
        REQUIRE(model.packed_bytes() == 0);
        SKIP(std::string(best.name) + " reads no copy");
    }
    if (model.packed_bytes() == 0) {
        SKIP("weights and copy pass 3/4 of this host's RAM");
    }
    model.use_backend(*locus::backend::find_backend("scalar"));
    REQUIRE(model.packed_bytes() == 0);
    if (const auto* mt = locus::backend::find_backend("metal");
        mt != nullptr) {
        REQUIRE_FALSE(mt->ops.packs_block32);
    }
}

// i#1226: a backend built in but not runnable here (an x86 build's
// avx2 on a CPU without AVX2) is refused by name, not run into SIGILL,
// and the model keeps the backend it had.
TEST_CASE("use_backend refuses a backend this machine cannot run",
          "[e2e][backend]") {
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    const locus::backend::Backend& best = locus::backend::best_backend();
    model.use_backend(best);
    const locus::backend::Backend* off = nullptr;
    for (const auto& b : locus::backend::backends()) {
        if (!b.available) {
            off = &b;
            break;
        }
    }
    if (off == nullptr) {
        SKIP("every backend built here is available on this machine");
    }
    CAPTURE(off->name);
    REQUIRE_THROWS_AS(model.use_backend(*off), std::invalid_argument);
    CHECK(&model.active_backend() == &best);
}

// i#1253: with no --backend, a host with a usable CUDA device runs a
// model on CUDA when cuda_forward takes it (an f32 KV cache, weights
// within the pool), else the CPU's best backend; without a device the
// default is unchanged.
TEST_CASE("the default backend is CUDA when the model fits the GPU",
          "[e2e][backend][cuda]") {
    if (std::getenv("LOCUS_BACKEND") != nullptr) {
        SKIP("LOCUS_BACKEND is set");
    }
    using locus::kv::KvType;
    const std::string models = std::string(LOCUS_SOURCE_DIR) + "/tests/models/";
    const std::string small = models + "qwen2.5-0.5b-instruct-q8_0.gguf";
    if (!std::filesystem::exists(small)) {
        SKIP(small + " absent");
    }
    auto g = locus::gguf::GgufFile::open(small);
    auto model = locus::model::TransformerModel::load(g);
    std::string why;
    const auto& got = model.use_backend_for("", KvType::kF32, &why);
    CAPTURE(why);
    const auto* cu = locus::backend::find_backend("cuda");
    const bool cuda = cu != nullptr && cu->available && cu->selectable;
    const auto* mt = locus::backend::find_backend("metal");
    if (mt != nullptr && mt->available && mt->selectable) {
        SKIP("a Metal host: its own default");
    }
    if (!cuda) {
        // No device: the default is the CPU's best, as before.
        CHECK(&got == &locus::backend::best_backend());
        return;
    }
    // Fits (0.5 GB of weights): CUDA.
    CHECK(std::string_view(got.name) == "cuda");
    CHECK(why.find("fits the CUDA device") != std::string::npos);
    // A KV cache that is not f32 (q8 here): cuda_forward declines it,
    // so the CPU.
    const auto& q8 = model.use_backend_for("", KvType::kQ8, &why);
    CHECK(&q8 == &locus::backend::best_backend());
    CHECK(why.find("KV cache that is not f32") != std::string::npos);
    // i#1286: weights that fit, beside a KV mirror that pushes them
    // past the budget (a cache whose mirror alone is over it): the CPU,
    // saying why; a 16-block cache fits.
    if (cu->ops.pool_budget != nullptr) {
        const std::size_t budget = cu->ops.pool_budget();
        const std::size_t per_block = model.kv_pool_bytes(2) -
                                      model.kv_pool_bytes(1);
        if (per_block > 0) {
            const auto over =
                static_cast<std::uint32_t>(budget / per_block + 2);
            const auto& b =
                model.use_backend_for("", KvType::kF32, &why, over);
            CAPTURE(why, over);
            CHECK(&b == &locus::backend::best_backend());
            CHECK(why.find("do not fit the CUDA device together") !=
                  std::string::npos);
            const auto& s =
                model.use_backend_for("", KvType::kF32, &why, 16);
            CAPTURE(why);
            CHECK(std::string_view(s.name) == "cuda");
        }
    }
    // Weights over the pool's budget (Orpheus 3B, 1.9 GB, on a 2 GB
    // card): the CPU.
    const std::string big = models + "orpheus-3b-0.1-ft-Q4_K_M.gguf";
    if (std::filesystem::exists(big) && cu->ops.pool_budget != nullptr) {
        auto gb = locus::gguf::GgufFile::open(big);
        auto mb = locus::model::TransformerModel::load(gb);
        if (std::filesystem::file_size(big) > cu->ops.pool_budget()) {
            const auto& b = mb.use_backend_for("", KvType::kF32, &why);
            CAPTURE(why);
            CHECK(&b == &locus::backend::best_backend());
            CHECK(why.find("does not take this model") != std::string::npos);
        }
    }
}

namespace {

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

}  // namespace

namespace {

/** Greedy generation returning the full decoded text. */
std::string generate_text(locus::model::TransformerModel& model,
                          const locus::tok::SpmTokenizer& tok,
                          const std::string& prompt, int n_gen) {
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    auto ids = tok.encode(prompt, true);
    for (auto id : ids) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
    }
    for (int i = 0; i < n_gen; ++i) {
        auto next = locus::model::argmax(logits);
        if (next == tok.eos_id()) {
            break;
        }
        ids.push_back(next);
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    cache.release(seq);
    return tok.decode(ids);
}

/**
 * Teacher-forces `ids` through a cache of `kv_type` and returns the
 * next-token logits after each position (one row per input token).
 */
std::vector<std::vector<float>> teacher_forced_logits(
    locus::model::TransformerModel& model,
    const std::vector<locus::tok::TokenId>& ids,
    locus::kv::KvType kv_type) {
    auto cache = model.make_cache(0, kv_type);
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    std::vector<std::vector<float>> out;
    for (auto id : ids) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
        out.push_back(logits);
    }
    cache.release(seq);
    return out;
}

/** Cosine similarity of two equal-length vectors. */
double cosine(const std::vector<float>& a,
              const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

}  // namespace

TEST_CASE("quantized KV cache tracks the F32 forward", "[e2e][kv]") {
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    // Quantized KV runs on the CPU attention path; force a CPU
    // backend so forward() does not route to the GPU.
    model.use_backend(*locus::backend::find_backend("scalar"));

    if (model.make_cache().geometry().kv_dim % 32 != 0) {
        SKIP("model kv_dim is not a multiple of the quant block");
    }

    const auto ids = tok.encode("Once upon a time there was a", true);
    const auto f32 = teacher_forced_logits(model, ids,
                                           locus::kv::KvType::kF32);
    const auto q8 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ8);
    const auto q4 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ4);
    const auto f16 = teacher_forced_logits(model, ids,
                                           locus::kv::KvType::kF16);

    REQUIRE(q8.size() == f32.size());
    REQUIRE(f16.size() == f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) {
        // F16 KV keeps 11 significant bits: closest of the three.
        REQUIRE(cosine(f32[i], f16[i]) > 0.9999);
        REQUIRE(cosine(f32[i], f16[i]) >= cosine(f32[i], q8[i]) - 1e-6);
        // Q8 KV closely approximates the exact forward; Q4 is coarser
        // (this fixture is a tiny 64-wide toy model, so 4-bit blocks
        // are noticeably lossier) but still strongly correlated, and
        // never better than Q8.
        REQUIRE(cosine(f32[i], q8[i]) > 0.999);
        REQUIRE(cosine(f32[i], q4[i]) > 0.90);
        REQUIRE(cosine(f32[i], q8[i]) >= cosine(f32[i], q4[i]) - 1e-6);
    }
}

// #43 validation slice: quant-KV is a CPU path, but CUDA offloads the
// wk/wv/wq matvecs -- so this reruns the KV-precision comparison with
// the CUDA backend live (GPU matvec in the loop) to prove quant-KV is
// correct on real GPU hardware, and pins the resident-cache footprint
// shrink (the point of quantizing KV). Runtime-gated on a CUDA device.
TEST_CASE("quantized KV cache tracks F32 under the CUDA backend",
          "[e2e][kv][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);
    model.use_backend(*locus::backend::find_backend("cuda"));

    const auto geom = model.make_cache().geometry();
    if (geom.kv_dim % 32 != 0) {
        SKIP("model kv_dim is not a multiple of the quant block");
    }

    const auto ids = tok.encode("Once upon a time there was a", true);
    const auto f32 = teacher_forced_logits(model, ids,
                                           locus::kv::KvType::kF32);
    const auto q8 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ8);
    const auto q4 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ4);
    REQUIRE(q8.size() == f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) {
        REQUIRE(cosine(f32[i], q8[i]) > 0.999);
        REQUIRE(cosine(f32[i], q4[i]) > 0.90);
        REQUIRE(cosine(f32[i], q8[i]) >= cosine(f32[i], q4[i]) - 1e-6);
    }

    // Footprint: quantized KV rows are much smaller than F32. F32 is
    // 4 B/elem; Q8 ~34 B/32-block (f16 scale + 32 int8), Q4 ~18 B/
    // 32-block (f16 scale + 32 nibbles) -> ~3.76x / ~7.1x on the KV
    // bytes (the f16 scale is the only overhead vs 4x / 8x).
    const std::size_t f32_row =
        static_cast<std::size_t>(geom.kv_dim) * sizeof(float);
    const std::size_t q8_row =
        locus::kv::kv_row_bytes(geom.kv_dim, locus::kv::KvType::kQ8);
    const std::size_t q4_row =
        locus::kv::kv_row_bytes(geom.kv_dim, locus::kv::KvType::kQ4);
    const double q8_ratio =
        static_cast<double>(f32_row) / static_cast<double>(q8_row);
    const double q4_ratio =
        static_cast<double>(f32_row) / static_cast<double>(q4_row);
    WARN("KV footprint (kv_dim="
         << geom.kv_dim << "): F32 " << f32_row << " B/row, Q8 "
         << q8_row << " B (" << q8_ratio << "x), Q4 " << q4_row
         << " B (" << q4_ratio << "x)");
    REQUIRE(q8_ratio > 3.5);
    REQUIRE(q4_ratio > 6.5);
}

// #45 validation: quantized KV read/write in the Vulkan attention
// shaders (attn_paged_q + kv_store_q) off the GPU-mapped byte pool.
// Uses llama-1b (real kv_dim=512, a multiple of 32; ~0.8GB, in-RAM
// safe on the 4GB Pi) because the stories260K toy is too narrow to
// exercise the GPU path. Runtime-gated on a usable Vulkan device.
TEST_CASE("quantized KV cache tracks F32 under the Vulkan backend",
          "[e2e][kv][vulkan]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
        "/tests/models/llama-3.2-1b-q4_k_m.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b model not present");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    model.use_backend(*locus::backend::find_backend("vulkan"));

    const auto geom = model.make_cache().geometry();
    if (geom.kv_dim % 32 != 0) {
        SKIP("model kv_dim is not a multiple of the quant block");
    }
    const auto ids =
        tok->encode("Once upon a time there was a", true);
    const auto f32 = teacher_forced_logits(model, ids,
                                           locus::kv::KvType::kF32);
    const auto q8 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ8);
    const auto q4 = teacher_forced_logits(model, ids,
                                          locus::kv::KvType::kQ4);
    REQUIRE(q8.size() == f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) {
        REQUIRE(cosine(f32[i], q8[i]) > 0.999);
        REQUIRE(cosine(f32[i], q4[i]) > 0.90);
        REQUIRE(cosine(f32[i], q8[i]) >=
                cosine(f32[i], q4[i]) - 1e-6);
    }
}

// #37: qwen2moe (Qwen1.5-MoE-A2.7B) end-to-end. Greedy decode must
// reproduce the llama.cpp golden (llama-simple, same Q4_K_M GGUF)
// token-exact -- validates the whole arch: GQA + q/k/v bias + NEOX
// rope + norm_topk=false routing + the gated shared expert. BPE
// (gpt2) tokenizer, so use tokenizer_from_gguf, not SpmTokenizer.
TEST_CASE("qwen2moe greedy decode matches the llama.cpp golden",
          "[e2e][qwen]") {
    const std::string path = qwen_moe_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Qwen-MoE model not present (9.5GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "qwen2moe");
    auto model = locus::model::TransformerModel::load(g);
    // Pinned to the f32-activation dot: this golden is llama-simple's
    // raw greedy, which the f32 path reproduces for all 32 tokens; with
    // Q8 activations (the R16 default) the argmax tips at ~token 15
    // (DESIGN.md R16), so the exact string checks the f32 path.
    model.use_q8k_activations(false);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    const std::string golden =
        "Once upon a time, there was a little girl who loved to "
        "play with her dolls. She would spend hours dressing them "
        "up, brushing their hair, and playing with them. One";
    // The CPU path, and the Vulkan full GPU forward when a device is
    // there (q/k/v biases and the gated shared expert on the GPU).
    std::vector<const char*> backends = {"neon"};
    if (locus::backend::find_backend("neon") == nullptr) {
        backends = {"scalar"};
    }
    if (locus::backend::vulkan_backend_usable()) {
        backends.push_back("vulkan");
    }
    // Metal's GPU forward too, where a device is there (i#866).
    if (const auto* m = locus::backend::find_backend("metal");
        m != nullptr && m->available) {
        backends.push_back("metal");
    }
    for (const char* be : backends) {
        model.use_backend(*locus::backend::find_backend(be));
        // The GPU batch path declines this model (biases, gated shared
        // expert, and Q5_0 experts lacking batched kernels), so vulkan
        // runs the full GPU forward token by token, routing on the host.
        if (std::string(be) == "vulkan") {
            REQUIRE(locus::backend::vulkan_forward_supported(model));
        }
        // Metal's native forward, not the per-op matvecs (i#866).
        if (std::string(be) == "metal") {
            REQUIRE(model.metal_forward_supported());
        }
        {
            INFO(be);
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            std::vector<float> logits(model.hparams().n_vocab);
            auto ids = tok->encode("Once upon a time", true);
            for (auto id : ids) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(id, cache, seq, ws, logits);
            }
            for (int i = 0; i < 32; ++i) {
                const auto next = locus::model::argmax(logits);
                if (next == tok->eos_id()) {
                    break;
                }
                ids.push_back(next);
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(next, cache, seq, ws, logits);
            }
            cache.release(seq);
            REQUIRE(tok->decode(ids) == golden);
        }
    }
}

// qwen2 dense (Qwen2.5 0.5B Instruct, Qwen's own Q8_0 GGUF at 9217f5d,
// 676 MB). Golden ids: the GGUF's weights dequantized and run in float64
// (scripts/text/make-qwen2-q8-ref.py, the decoder as llama.cpp's graph; f32
// activations pinned here). llama.cpp's own greedy output agrees for
// the first 19 tokens, then takes " about" where exact arithmetic takes
// " and": the two are a near-tie (-0.7212 against -0.7268), and
// llama.cpp's 8-bit activations tip it.
TEST_CASE("qwen2 greedy decode matches exact arithmetic",
          "[e2e][qwen]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/qwen2.5-0.5b-instruct-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen2.5-0.5b-instruct-q8_0.gguf absent; see "
             "scripts/tests/fetch-test-model.sh");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "qwen2");
    auto model = locus::model::TransformerModel::load(g);
    model.use_q8k_activations(false);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    const std::vector<locus::tok::TokenId> want = {
        11,   1052,  572,   264,   3908,  883,  6941,  3757,
        879,  12163, 304,   264,   2613,  14126, 13,   3757,
        572,  1602,  22208, 323,   10245, 311,  13186, 279,
        1879, 2163,  1435,  13,    3776,  1899, 11,   3757};
    const std::string llama_prefix =
        "Once upon a time, there was a young man named John who lived in "
        "a small village. John was very curious";
    std::vector<const char*> backends = {"neon"};
    if (locus::backend::find_backend("neon") == nullptr) {
        backends = {"scalar"};
    }
    if (locus::backend::vulkan_backend_usable()) {
        backends.push_back("vulkan");
    }
    // Metal's GPU forward too, where a device is there (i#866).
    if (const auto* m = locus::backend::find_backend("metal");
        m != nullptr && m->available) {
        backends.push_back("metal");
    }
    for (const char* be : backends) {
        INFO(be);
        model.use_backend(*locus::backend::find_backend(be));
        // Metal's native forward, not the per-op matvecs (i#866).
        if (std::string(be) == "metal") {
            REQUIRE(model.metal_forward_supported());
        }
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        auto ids = tok->encode("Once upon a time", true);
        REQUIRE(ids == std::vector<locus::tok::TokenId>{12522, 5193, 264,
                                                         882});
        for (auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
        }
        std::vector<locus::tok::TokenId> got;
        for (int i = 0; i < 32; ++i) {
            const auto next = locus::model::argmax(logits);
            got.push_back(next);
            ids.push_back(next);
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(next, cache, seq, ws, logits);
        }
        cache.release(seq);
        CHECK(got == want);
        CHECK(tok->decode(ids).starts_with(llama_prefix));
    }
}

// qwen3moe (Qwen3-Coder-30B-A3B-Instruct, unsloth Q4_K_M GGUF, 18.6GB:
// huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF). Golden
// prompt token counts and greedy continuations are llama.cpp's (via
// ollama on the same GGUF: raw prompt, temperature 0, no repeat
// penalty). The prompts exercise the qwen2 pretokenizer (a punctuation
// char prefixing a word, tabs, single digits) and the arch (per-head
// q/k norm, head_dim 128 != n_embd / n_heads, routed-only MoE).
TEST_CASE("qwen3moe greedy decode matches the llama.cpp golden",
          "[e2e][qwen]") {
    const std::string path = qwen3_coder_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Qwen3-Coder model not present (18.6GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "qwen3moe");
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    // The CPU path, and the Vulkan full GPU forward when a device is
    // there (per-head q/k norm + NEOX rope on the GPU).
    std::vector<const char*> backends = {"neon"};
    if (locus::backend::find_backend("neon") == nullptr) {
        backends = {"scalar"};
    }
    if (locus::backend::vulkan_backend_usable()) {
        backends.push_back("vulkan");
    }
    // Metal's GPU forward too, where a device is there (i#866).
    if (const auto* m = locus::backend::find_backend("metal");
        m != nullptr && m->available) {
        backends.push_back("metal");
    }

    // llama.cpp's prompt token counts (qwen2 pretokenizer; the gpt2
    // fallback gave 6, 6, 10 and 31).
    const std::pair<const char*, std::size_t> counts[] = {
        {"x.append(item)", 4},
        {"foo_bar(baz)", 5},
        {"\tif (n<2) return n;", 9},
        {"  for (int i = 0; i < 10; ++i) {\n\tprintf(\"%d\\n\", i);\n}",
         27},
    };
    for (const auto& [text, n] : counts) {
        INFO(text);
        REQUIRE(tok->encode(text, true).size() == n);
    }

    struct Golden {
        const char* prompt;
        std::size_t prompt_tokens;
        const char* continuation;  // llama.cpp, 24 tokens
        // A near-tie llama.cpp's token wins (DESIGN 16): at decode step
        // tie_step the test checks |logit[tie_token] - logit[tie_other]|
        // is under tie_bound, then feeds tie_token instead of the
        // argmax. -1: no tie.
        int tie_step = -1;
        locus::tok::TokenId tie_token = 0, tie_other = 0;
        float tie_bound = 0.0f;
    };
    const Golden goldens[] = {
        // Step 2, after "\n    ": " if" (421) against ' """\n' (3190),
        // 0.09 to 0.13 apart on neon and metal, and the CPU softmax's
        // exp (#1251) flips it on neon (-0.09; logits move about 0.1,
        // as much as neon against metal on one commit).
        {"def fibonacci(n):", 4,
         "\n    if n <= 1:\n        return n\n    else:\n        "
         "return fibonacci(n-1) + fibonacci",
         2, 421, 3190, 0.25f},
        {"x.append(item)\n\tif (n<2) return n;", 13,
         "\n\tfor (int i=2; i<n; i++) {\n\t\tif (x[i-1] > x"},
    };
    // The next token at decode step i: the argmax, or at gd's near-tie
    // llama.cpp's token once its margin is checked.
    const auto pick = [](const Golden& gd, int i,
                         const std::vector<float>& logits) {
        if (i != gd.tie_step) {
            return locus::model::argmax(logits);
        }
        const float gap = logits[gd.tie_token] - logits[gd.tie_other];
        CAPTURE(gap);
        CHECK(std::abs(gap) < gd.tie_bound);
        return gd.tie_token;
    };
    for (const char* be : backends) {
        model.use_backend(*locus::backend::find_backend(be));
        // Metal's native forward, not the per-op matvecs (i#866).
        if (std::string(be) == "metal") {
            REQUIRE(model.metal_forward_supported());
        }
        for (const Golden& gd : goldens) {
            INFO(be << ": " << gd.prompt);
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            std::vector<float> logits(model.hparams().n_vocab);
            auto ids = tok->encode(gd.prompt, true);
            REQUIRE(ids.size() == gd.prompt_tokens);
            for (auto id : ids) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(id, cache, seq, ws, logits);
            }
            std::vector<locus::tok::TokenId> gen;
            for (int i = 0; i < 24; ++i) {
                const auto next = pick(gd, i, logits);
                gen.push_back(next);
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(next, cache, seq, ws, logits);
            }
            cache.release(seq);
            REQUIRE(tok->decode(gen) == gd.continuation);
        }
        // Batched prefill (per-head q/k norm and NEOX rope over a
        // chunk's rows) ingesting the longer prompt, then decode. On
        // vulkan the GPU batch path itself must take the chunk (Q4_K /
        // Q6_K matmuls and expert id-matmuls), not the per-token
        // fallback forward_batch would quietly use.
        if (model.supports_batch_prefill()) {
            const Golden& gd = goldens[1];
            INFO(be << " batched prefill: " << gd.prompt);
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            std::vector<float> logits(model.hparams().n_vocab);
            const auto ids = tok->encode(gd.prompt, true);
            REQUIRE(cache.ensure_capacity(
                seq, static_cast<std::uint32_t>(ids.size())));
            if (std::string(be) == "vulkan") {
                REQUIRE(locus::backend::vulkan_forward_batch(
                    model, ids, cache, seq, logits, false));
            } else {
                model.forward_batch(ids, cache, seq, ws, logits);
            }
            std::vector<locus::tok::TokenId> gen;
            for (int i = 0; i < 24; ++i) {
                const auto next = pick(gd, i, logits);
                gen.push_back(next);
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(next, cache, seq, ws, logits);
            }
            cache.release(seq);
            REQUIRE(tok->decode(gen) == gd.continuation);
        }
    }
}

// R16 opt-in Q8_K-activation mode (use_q8k_activations): the QK_K
// matmuls integer-dot a Q8_K-quantized activation instead of the f32
// dot. Exact output is NOT byte-stable vs the f32 golden -- Q8_K's
// final accumulation order is implementation-specific -- so this is a
// prefix smoke test on the unambiguous opening, confirming the mode
// runs end-to-end and stays coherent. Deeper reconciliation to the
// llama.cpp reference is a per-model, tolerance-based exercise.
TEST_CASE("qwen2moe runs under opt-in Q8_K-activation mode",
          "[e2e][qwen][q8k]") {
    const std::string path = qwen_moe_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Qwen-MoE model not present (9.5GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_q8k_activations(true);  // the mode under test
    auto tok = locus::tok::tokenizer_from_gguf(g);
    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    auto ids = tok->encode("Once upon a time", true);
    for (auto id : ids) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
    }
    for (int i = 0; i < 20; ++i) {
        const auto next = locus::model::argmax(logits);
        if (next == tok->eos_id()) {
            break;
        }
        ids.push_back(next);
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    cache.release(seq);
    // The opening sentence is argmax-unambiguous, so it holds across
    // f32/Q8_K/llama.cpp regardless of accumulation order.
    REQUIRE(tok->decode(ids).starts_with(
        "Once upon a time, there was a little girl who loved to "
        "play with her dolls."));
}

// Same qwen2moe golden with the CUDA backend live: attention is CPU
// but the projection / expert matvecs offload to the GPU, so this
// proves the new arch is token-exact with GPU matvec in the loop
// (Q4_K on device). Runtime-gated on a CUDA device.
TEST_CASE("qwen2moe golden holds under the CUDA backend",
          "[e2e][qwen][cuda]") {
    if (!locus::backend::cuda_backend_usable()) {
        SKIP("no CUDA device or non-CUDA build");
    }
    const std::string path = qwen_moe_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Qwen-MoE model not present (9.5GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    model.use_backend(*locus::backend::find_backend("cuda"));

    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    auto ids = tok->encode("Once upon a time", true);
    for (auto id : ids) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
    }
    for (int i = 0; i < 32; ++i) {
        const auto next = locus::model::argmax(logits);
        if (next == tok->eos_id()) {
            break;
        }
        ids.push_back(next);
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    cache.release(seq);
    const std::string golden =
        "Once upon a time, there was a little girl who loved to "
        "play with her dolls. She would spend hours dressing them "
        "up, brushing their hair, and playing with them. One";
    REQUIRE(tok->decode(ids) == golden);
}

// #50: DBRX end-to-end. Validates the arch (fused QKV + clip_qkv,
// LayerNorm, NEOX rope, fine-grained MoE 16x/4 no-shared) against the
// llama.cpp golden. 20 tokens: locus does an f32-activation dot while
// llama.cpp quantizes activations to Q8_K, so on this 2-bit (IQ2_XXS)
// model the argmax tips ~token 27; 20 is comfortably exact and pins
// the arch. BPE (gpt2 fallback) tokenizer.
TEST_CASE("dbrx greedy decode matches the llama.cpp golden",
          "[e2e][dbrx]") {
    const std::string path = dbrx_path();
    if (!std::filesystem::exists(path)) {
        SKIP("DBRX model not present (32GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "dbrx");
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::tokenizer_from_gguf(g);

    auto cache = model.make_cache();
    auto ws = model.make_workspace();
    locus::kv::PagedKvCache::Seq seq;
    std::vector<float> logits(model.hparams().n_vocab);
    auto ids = tok->encode("Once upon a time", true);
    for (auto id : ids) {
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(id, cache, seq, ws, logits);
    }
    for (int i = 0; i < 20; ++i) {
        const auto next = locus::model::argmax(logits);
        if (next == tok->eos_id()) {
            break;
        }
        ids.push_back(next);
        REQUIRE(cache.ensure_capacity(seq, 1));
        model.forward(next, cache, seq, ws, logits);
    }
    cache.release(seq);
    const std::string golden =
        "Once upon a time, there was a magical land called the "
        "Internet. The Internet was a magical land because it was a";
    REQUIRE(tok->decode(ids) == golden);
}

TEST_CASE("greedy decode matches the llama.cpp golden output",
          "[e2e]") {
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    // Produced by: llama-completion -m stories260K.gguf
    //   -p "Once upon a time" -n 40 --temp 0
    std::ifstream golden_file(std::string(LOCUS_SOURCE_DIR) +
                              "/tests/golden/stories260K_once.txt");
    REQUIRE(golden_file.good());
    std::stringstream ss;
    ss << golden_file.rdbuf();
    const std::string golden = trim(ss.str());

    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    REQUIRE(trim(generate_text(model, tok, "Once upon a time",
                               40)) == golden);
}

TEST_CASE("llama-3.2 (BPE + scaled rope) runs consistently",
          "[e2e][backend]") {
    if (!std::filesystem::exists(llama32_path())) {
        SKIP("model not present (llama-3.2-1b-q8_0.gguf)");
    }
    auto g = locus::gguf::GgufFile::open(llama32_path());
    auto model = locus::model::TransformerModel::load(g);
    auto tok_ptr = locus::tok::tokenizer_from_gguf(g);
    REQUIRE(!model.rope_factors().empty());  // llama3 scaling

    // All selectable backends must agree with each other; the
    // text must answer the prompt (no llama.cpp golden here: it
    // auto-applies the chat template to this model).
    std::string reference;
    for (const auto& b : locus::backend::backends()) {
        if (!b.available || !b.selectable) {
            continue;
        }
        INFO("backend " << b.name);
        model.use_backend(b);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        auto ids =
            tok_ptr->encode("The capital of France is", true);
        for (auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
        }
        for (int i = 0; i < 8; ++i) {
            auto next = locus::model::argmax(logits);
            ids.push_back(next);
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(next, cache, seq, ws, logits);
        }
        cache.release(seq);
        const std::string text = tok_ptr->decode(ids);
        REQUIRE(text.find("Paris") != std::string::npos);
        if (reference.empty()) {
            reference = text;
        } else {
            REQUIRE(text == reference);
        }
    }
}

TEST_CASE("every selectable backend reproduces the golden output",
          "[e2e][backend]") {
    const std::string path = model_path();
    if (!std::filesystem::exists(path)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    std::ifstream golden_file(std::string(LOCUS_SOURCE_DIR) +
                              "/tests/golden/stories260K_once.txt");
    REQUIRE(golden_file.good());
    std::stringstream ss;
    ss << golden_file.rdbuf();
    const std::string golden = trim(ss.str());

    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::SpmTokenizer::from_gguf(g);

    for (const auto& b : locus::backend::backends()) {
        if (!b.available || !b.selectable) {
            continue;
        }
        DYNAMIC_SECTION("backend " << b.name) {
            model.use_backend(b);
            REQUIRE(trim(generate_text(model, tok,
                                       "Once upon a time", 40)) ==
                    golden);
        }
    }
}

// muse-spark (Muse Spark Open 816B-A42B, unsloth UD-IQ1_S, 176GB in 5
// shards: huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF),
// streamed from disk on the CPU. Goldens are llama.cpp's
// (llama-completion, same GGUF, greedy, CPU). Prompt 1 is token-exact.
// Prompt 2 passes through near-ties a 1-bit model makes fragile: with
// the arch's default quantized activations (Q8_K for its Q6_K and IQ1_S
// matvecs, Q8_0 for its Q8_0 ones, #189) greedy decode follows the
// golden token for token on arm64 NEON, but on x86 SSE4 the f32 side
// (FMA contraction, sum order, libm) still tips "-" over llama.cpp's
// "*" after " else return n". So it is checked teacher-forced on
// every lane: along llama.cpp's continuation each reference token must
// sit within 0.25 of locus's top logit.
TEST_CASE("muse-spark decode matches the llama.cpp golden",
          "[e2e][muse]") {
    const std::string path = muse_spark_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Muse Spark Open not present (176GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "muse-spark");
    auto model = locus::model::TransformerModel::load(g);
    if (locus::backend::find_backend("neon") != nullptr) {
        model.use_backend(*locus::backend::find_backend("neon"));
    }
    auto tok = locus::tok::tokenizer_from_gguf(g);
    std::vector<float> logits(model.hparams().n_vocab);

    {
        auto cache = model.make_cache(8);
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        auto ids = tok->encode("def fibonacci(n):", true);
        REQUIRE(ids.size() == 5);  // llama.cpp's prompt count, BOS in
        for (auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
        }
        std::vector<locus::tok::TokenId> gen;
        for (int i = 0; i < 16; ++i) {
            const auto next = locus::model::argmax(logits);
            gen.push_back(next);
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(next, cache, seq, ws, logits);
        }
        cache.release(seq);
        REQUIRE(tok->decode(gen) ==
                " # n is the number of terms\n    if n <= 0:\n       ");
    }
    {
        const std::string prompt = "x.append(item)\n\tif (n<2) return n;";
        // The stretch #181 passed teacher-forced on x86 too.
        const std::string cont = " else return n*fac(n-1";
        const auto np = tok->encode(prompt, true).size();
        REQUIRE(np == 14);  // llama.cpp's prompt count
        const auto ids = tok->encode(prompt + cont, true);
        auto cache = model.make_cache(8);
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(ids[i], cache, seq, ws, logits);
            if (i + 1 >= np) {
                const float top =
                    *std::max_element(logits.begin(), logits.end());
                INFO("position " << i + 1);
                REQUIRE(logits[static_cast<std::size_t>(ids[i + 1])] >=
                        top - 0.25f);
            }
        }
        cache.release(seq);
    }
}

// deepseek41 (DeepSeek-V4.1-Flash-1017, unsloth UD-IQ1_S, 233GB in 5
// shards: huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF; the
// Engram table alone is the 110GB shard 5), streamed on the CPU.
// Goldens are the draft reference's (ggml-org/llama.cpp#30817 built
// from danielhanchen/llama.cpp@deepseek41, llama-completion, greedy,
// CPU), on chat-mode prompts. Prompt 2 (529 tokens) runs past the
// 128-token window, fills every compressed cache and, on the ratio-1
// layers, crosses the indexer's top-512 selection.
TEST_CASE("deepseek41 decode matches the reference golden",
          "[e2e][ds41]") {
    const std::string path = deepseek41_path();
    if (!std::filesystem::exists(path)) {
        SKIP("DeepSeek-V4.1-Flash not present (233GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "deepseek41");
    auto model = locus::model::TransformerModel::load(g);
    if (locus::backend::find_backend("neon") != nullptr) {
        model.use_backend(*locus::backend::find_backend("neon"));
    }
    auto tok = locus::tok::tokenizer_from_gguf(g);
    std::ifstream notes(std::string(LOCUS_SOURCE_DIR) +
                        "/tests/golden/design_notes_prompt.txt");
    std::stringstream notes_text;
    notes_text << notes.rdbuf();
    // DeepSeek's chat markers: U+FF5C (fullwidth bar) and U+2581.
    const std::string bar = "\xef\xbd\x9c", sp = "\xe2\x96\x81";
    const std::string user = "<" + bar + "begin" + sp + "of" + sp +
                             "sentence" + bar + "><" + bar + "User" + bar +
                             ">";
    const std::string assistant = "<" + bar + "Assistant" + bar + "></think>";
    struct Golden {
        std::string prompt;
        std::size_t prompt_tokens;
        const char* continuation;  // the reference's 16 tokens
    };
    const Golden goldens[] = {
        {user +
             "Write a Python function that returns the n-th Fibonacci "
             "number." +
             assistant,
         16,
         "Here are a few different ways to write a Python function "
         "that returns the n-th"},
        {user + "Summarize this design document in one sentence.\n\n" +
             notes_text.str() + assistant,
         529, "The design document outlines an MVP for \"locus,\" a pure "
              "C/C++"},
    };
    std::vector<float> logits(model.hparams().n_vocab);
    for (const Golden& gd : goldens) {
        INFO(gd.prompt_tokens << "-token prompt");
        auto cache = model.make_cache(48);  // 768 positions
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        const auto ids = tok->encode(gd.prompt, true);
        REQUIRE(ids.size() == gd.prompt_tokens);
        // Teacher-forced on every lane: along the reference's
        // continuation each reference token must sit within 0.25 of the
        // top logit. Greedy decode tips prompt 1's third token (" several"
        // over " a") on x86 and, since #237's NEON BF16 dot, on arm64 too,
        // as with muse prompt 2. That one near-tie (prompt 1, position 18)
        // gets 0.75: with -ffp-contract=off (#458) " a" sits 0.53 below
        // the top on arm64 (#467). Every other position of both prompts
        // has the reference token on top.
        const auto all = tok->encode(gd.prompt + gd.continuation, true);
        REQUIRE(std::equal(ids.begin(), ids.end(), all.begin()));
        for (std::size_t i = 0; i + 1 < all.size(); ++i) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(all[i], cache, seq, ws, logits);
            if (i + 1 >= ids.size()) {
                const float top =
                    *std::max_element(logits.begin(), logits.end());
                INFO("position " << i + 1);
                const bool near_tie =
                    gd.prompt_tokens == 16 && i + 1 == 18;
                REQUIRE(logits[static_cast<std::size_t>(all[i + 1])] >=
                        top - (near_tie ? 0.75f : 0.25f));
            }
        }
        cache.release(seq);
    }
}

TEST_CASE("kolibri1 decode matches the llama.cpp golden",
          "[e2e][kolibri1]") {
    // mudler/Kolibri-1-APEX-GGUF at 0fd62efa, Kolibri-1-APEX-I-Nano.gguf
    // (24.4 GB; sha256 e38f2b1ba9fe4f7d46e136cf6bebdc4d365c82e4d50c17571
    // a2609c2e17c321a). The goldens are llama.cpp 0.9.0 (cd959bae9) on
    // the CPU, greedy: llama-completion -ngl 0 -dev none --temp 0.
    const std::string path = kolibri1_path();
    if (!std::filesystem::exists(path)) {
        SKIP("Kolibri-1 APEX I-Nano not present (24GB, gitignored)");
    }
    auto g = locus::gguf::GgufFile::open(path);
    REQUIRE(g.get_string("general.architecture") == "kolibri1");
    auto model = locus::model::TransformerModel::load(g);
    auto tok = locus::tok::tokenizer_from_gguf(g);
    struct Golden {
        std::string prompt;
        std::size_t prompt_tokens;  // llama.cpp's (the model adds no BOS)
        std::string cont;           // the reference's 24 tokens
        std::size_t exact;          // greedy tokens pinned exactly
    };
    // The German one has near-ties on this coarse quant (IQ2 experts):
    // after "Sie ist" locus's top beats the reference's token by 0.23
    // on Vulkan, after "Energiequelle fur" by 0.13 (neon) and 0.18
    // (Vulkan); so 6 tokens are exact, the rest teacher-forced.
    const Golden goldens[] = {
        {"The water cycle describes how water moves between the oceans, "
         "the air and the land. First,",
         19,
         " water evaporates from the oceans and the land. Then, water "
         "vapor rises into the air. Then, water vapor condenses",
         24},
        {"Die Sonne ist ein Stern im Zentrum unseres Sonnensystems. Sie "
         "besteht haupts\xc3\xa4" "chlich aus",
         15,
         " Wasserstoff und Helium. Sie ist die Energiequelle f\xc3\xbc"
         "r das Leben auf der Erde. Sie ist die Energiequelle f\xc3\xbc"
         "r das Leben auf der",
         6},
    };
    std::vector<const char*> backends = {"neon"};
    if (locus::backend::find_backend("neon") == nullptr) {
        backends = {"scalar"};
    }
    if (locus::backend::vulkan_backend_usable()) {
        backends.push_back("vulkan");
    }
    std::vector<float> logits(model.hparams().n_vocab);
    for (const char* be : backends) {
        model.use_backend(*locus::backend::find_backend(be));
        for (const Golden& gd : goldens) {
            INFO(be << ", " << gd.prompt_tokens << "-token prompt");
            const auto prompt = tok->encode(gd.prompt, true);
            REQUIRE(prompt.size() == gd.prompt_tokens);
            const auto ids = tok->encode(gd.prompt + gd.cont, true);
            REQUIRE(ids.size() == gd.prompt_tokens + 24);
            // The reference's tokens follow the prompt's unchanged.
            REQUIRE(std::equal(prompt.begin(), prompt.end(), ids.begin()));
            // Greedy from the prompt: the first `exact` tokens.
            {
                auto cache = model.make_cache(8);
                auto ws = model.make_workspace();
                locus::kv::PagedKvCache::Seq seq;
                for (auto id : prompt) {
                    REQUIRE(cache.ensure_capacity(seq, 1));
                    model.forward(id, cache, seq, ws, logits);
                }
                std::vector<locus::tok::TokenId> gen;
                for (std::size_t i = 0; i < gd.exact; ++i) {
                    const auto next = locus::model::argmax(logits);
                    gen.push_back(next);
                    REQUIRE(cache.ensure_capacity(seq, 1));
                    model.forward(next, cache, seq, ws, logits);
                }
                cache.release(seq);
                const std::vector<locus::tok::TokenId> want(
                    ids.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
                    ids.begin() +
                        static_cast<std::ptrdiff_t>(prompt.size() + gd.exact));
                REQUIRE(tok->decode(gen) == tok->decode(want));
            }
            // Teacher-forced along the whole reference: each of its
            // tokens within 0.25 of locus's top logit.
            if (gd.exact < 24) {
                auto cache = model.make_cache(8);
                auto ws = model.make_workspace();
                locus::kv::PagedKvCache::Seq seq;
                for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                    REQUIRE(cache.ensure_capacity(seq, 1));
                    model.forward(ids[i], cache, seq, ws, logits);
                    if (i + 1 >= prompt.size()) {
                        const float top = *std::max_element(logits.begin(),
                                                            logits.end());
                        INFO("position " << i + 1);
                        REQUIRE(logits[static_cast<std::size_t>(
                                    ids[i + 1])] >= top - 0.25f);
                    }
                }
                cache.release(seq);
            }
        }
    }
}
