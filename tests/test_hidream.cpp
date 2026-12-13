// HiDream-O1-Image (i#1469). i#1481: the converted language model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/hidream.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "qwen_tiny.hpp"

using locus::model::TransformerModel;
using Seq = locus::kv::PagedKvCache::Seq;

namespace {

const std::string kGolden = std::string(LOCUS_SOURCE_DIR) + "/tests/golden/";

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    REQUIRE(f.good());
    const auto n = static_cast<std::size_t>(f.tellg()) / 4;
    std::vector<float> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(n * 4));
    return v;
}

}  // namespace

// i#1481: HiDream-O1-Image's Qwen3-VL language model cut to 2 layers
// (scripts/image/convert-hidream-o1.py --blocks 2, BF16, to
// tests/models/hidream-o1-2block-bf16.gguf) against transformers'
// Qwen3VLTextModel on the same weights (the checkpoint's F32 rounded to
// BF16, as the GGUF holds them) in float32
// (scripts/image/make-hidream-text-golden.py; keep TOKENS and STRIDE in
// sync): the last token's logits at every 37th vocabulary id, and its
// argmax. Text positions, so the qwen3vl arch's plain RoPE (i#1476).
TEST_CASE("hidream-o1 language model matches transformers on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    constexpr std::uint32_t kStride = 37;
    const std::vector<locus::tok::TokenId> toks = {9707, 11,  1879,  0,
                                                   576,  11729, 304, 279,
                                                   11794, 13};
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    REQUIRE(model.hparams().n_layers == 2);
    REQUIRE(model.hparams().rope_sections[0] == 24);
    const std::uint32_t V = model.hparams().n_vocab;
    const auto ref = read_f32(kGolden + "hidream_o1_text_2block.f32");
    const std::size_t picks = (V + kStride - 1) / kStride;
    REQUIRE(ref.size() == picks + 1);

    const auto n = static_cast<std::uint32_t>(toks.size());
    auto cache = model.make_cache(16);
    auto ws = model.make_workspace();
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, n));
    std::vector<float> logits(std::size_t{n} * V);
    model.forward_batch(toks, cache, seq, ws, logits, true);
    const float* last = logits.data() + std::size_t{n - 1} * V;

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < picks; ++i) {
        const double d = double{last[i * kStride]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    err = std::sqrt(err / static_cast<double>(picks));
    norm = std::sqrt(norm / static_cast<double>(picks));
    WARN("logits error rms " << err << ", reference rms " << norm);
    // The same BF16 weights on both sides, float32 sums in another order
    // (~2e-6 seen on the M4 Max).
    CHECK(err <= 1e-4 * norm);
    const auto argmax = static_cast<std::uint32_t>(
        std::max_element(last, last + V) - last);
    CHECK(argmax == static_cast<std::uint32_t>(ref[picks]));
    cache.release(seq);
}

// i#1484: forward_batch's bidirectional chunk on the tiny qwen3vl, after
// a causal prefix. A one-token chunk sees the same rows either way
// (equal bits); in a four-token chunk the first token sees the later
// ones only when bidirectional (different hidden states).
TEST_CASE("forward_batch bidirectional chunk sees its later tokens",
          "[hidream][model]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3vl");
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto m = TransformerModel::load(g);
    const std::uint32_t E = m.hparams().n_embd;
    const std::vector<locus::tok::TokenId> prefix = {3, 17, 42};
    auto run = [&](const std::vector<locus::tok::TokenId>& chunk,
                   bool both) {
        const auto n = static_cast<std::uint32_t>(chunk.size());
        auto cache = m.make_cache();
        auto ws = m.make_workspace();
        Seq seq;
        REQUIRE(cache.ensure_capacity(seq, 3 + n));
        m.forward_batch(prefix, cache, seq, ws, {});
        std::vector<float> h(std::size_t{n} * E);
        m.forward_batch(chunk, cache, seq, ws, h, false, {}, {}, true, both);
        cache.release(seq);
        return h;
    };
    CHECK(run({9}, false) == run({9}, true));
    const std::vector<locus::tok::TokenId> four = {9, 30, 1, 5};
    const auto causal = run(four, false), both = run(four, true);
    CHECK(!std::equal(causal.begin(), causal.begin() + E, both.begin()));
}

// i#1484: one denoiser evaluation (prefill once, then the timestep token
// and the patches against the cached prompt, both ways) on the 2-layer
// GGUF against Qwen3VLModel._forward_generation's standard path in
// float32 on the same BF16-rounded weights
// (scripts/image/make-hidream-step-golden.py; keep TOKENS, the grid,
// the seed, the scale and t in sync). A second predict() from the same
// prefix gives the same bits (its rows were dropped).
TEST_CASE("hidream-o1 denoiser step matches the reference on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    constexpr std::uint32_t kGh = 2, kGw = 3;
    constexpr float kT = 0.3f, kScale = 32.0f;
    const std::vector<locus::tok::TokenId> prompt = {
        9707, 11, 1879, 0, 576, 11729, 304, 279, 11794, 13, 151669, 151673};
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    REQUIRE(hd.patch_dim() == 3072);
    REQUIRE(hd.timestep_token() == prompt.back());
    const std::size_t nz = std::size_t{kGh} * kGw * hd.patch_dim();
    std::uint32_t state = 1234;
    auto z = qwen_tiny::lcg(state, nz);
    for (float& v : z) v *= kScale;
    const auto ref = read_f32(kGolden + "hidream_o1_step_2block.f32");
    REQUIRE(ref.size() == nz);

    auto cache = model.make_cache(64);
    auto ws = model.make_workspace();
    Seq seq;
    hd.prefill(model, prompt, cache, seq, ws);
    REQUIRE(seq.n_tokens == prompt.size() - 1);
    const auto n_prompt = static_cast<std::uint32_t>(prompt.size());
    std::vector<float> x0(nz), again(nz);
    hd.predict(model, cache, seq, ws, n_prompt, kGh, kGw, z, kT, x0);
    REQUIRE(seq.n_tokens == prompt.size() - 1);
    hd.predict(model, cache, seq, ws, n_prompt, kGh, kGw, z, kT, again);
    CHECK(again == x0);

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < nz; ++i) {
        const double d = double{x0[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    err = std::sqrt(err / static_cast<double>(nz));
    norm = std::sqrt(norm / static_cast<double>(nz));
    WARN("x0 error rms " << err << ", reference rms " << norm);
    CHECK(err <= 1e-4 * norm);
    cache.release(seq);
}
