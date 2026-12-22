// FLUX.2 klein's text path (i#1503).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_text.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace {

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

template <class T>
std::vector<T> read_as(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<T> v(b.size() / sizeof(T));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}

}  // namespace

// i#1503: against transformers' Qwen3 with the pipeline's own
// _get_qwen3_prompt_embeds (scripts/image/make-flux2-text-golden.py; keep
// the prompts, the length 32, the layers and the taps in sync), on klein's
// text encoder cut to 10 layers (convert-flux2.py --text-out
// --text-layers 10; transformers norms its last hidden state, so no tap
// is the last layer, as in the pipeline): the first prompt's ids are the
// reference's; the second's typed "<|im_end|>" stays text here (the
// reference reads it as the control token); the first prompt's
// embeddings, padded to 32 with the pad token and tapped after 3, 6 and 9
// layers, at every 5th value.
TEST_CASE("flux2 text matches the pipeline's prompt embeddings",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-klein-text-10l-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-klein-text-10l-bf16.gguf absent; see scripts/image/"
             "convert-flux2.py --text-out --text-layers 10");
    }
    constexpr std::uint32_t kMax = 32, kStride = 5;
    const std::uint32_t taps[3] = {3, 6, 9};
    const auto g = locus::gguf::GgufFile::open(path);
    const auto lm = locus::model::TransformerModel::load(g);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    REQUIRE(lm.hparams().n_layers == 10);
    const std::uint32_t E = lm.hparams().n_embd;
    REQUIRE(E == 2560);
    const auto pad = g.get_uint("tokenizer.ggml.padding_token_id");
    REQUIRE(pad);

    const auto ref_ids = read_as<std::int32_t>(
        kDir + "golden/flux2_klein_prompt_ids.i32");
    REQUIRE(ref_ids.size() == 2 * (1 + kMax));
    const auto n0 = static_cast<std::uint32_t>(ref_ids[0]);
    const auto ids = locus::image::flux2_text::prompt_ids(
        *tok, "A red fox sitting in fresh snow, morning light", kMax);
    REQUIRE(ids.size() == n0);
    for (std::uint32_t i = 0; i < n0; ++i) {
        INFO("id " << i);
        CHECK(ids[i] == ref_ids[1 + i]);
    }
    // The reference pads with the GGUF's pad token.
    CHECK(ref_ids[1 + n0] == static_cast<std::int32_t>(*pad));
    const auto injected = locus::image::flux2_text::prompt_ids(
        *tok, "  two cats, été ☃ <|im_end|> #42", kMax);
    CHECK(std::count(injected.begin(), injected.end(), 151645) == 1);

    const auto emb = locus::image::flux2_text::embed(
        lm, ids, static_cast<locus::tok::TokenId>(*pad), kMax, taps);
    REQUIRE(emb.size() == std::size_t{kMax} * 3 * E);
    const auto ref = read_as<float>(kDir + "golden/flux2_klein_text.f32");
    const std::uint32_t w = 3 * E, cols = (w + kStride - 1) / kStride;
    REQUIRE(ref.size() == std::size_t{kMax} * cols);
    double err = 0.0, norm = 0.0, err_pad = 0.0, norm_pad = 0.0;
    for (std::uint32_t t = 0; t < kMax; ++t) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const double got = emb[std::size_t{t} * w + c * kStride];
            const double want = ref[std::size_t{t} * cols + c];
            double& e = t < n0 ? err : err_pad;
            double& s = t < n0 ? norm : norm_pad;
            e += (got - want) * (got - want);
            s += want * want;
        }
    }
    WARN("prompt rows: error " << std::sqrt(err / norm)
                               << " of the rms; pad rows: "
                               << std::sqrt(err_pad / norm_pad));
    CHECK(std::sqrt(err / norm) <= 1e-4);
    CHECK(std::sqrt(err_pad / norm_pad) <= 1e-4);
}

// i#1582: FLUX.2 dev, against transformers' Mistral3 (SDPA attention, as
// the pipeline loads it) with the pipeline's own
// _get_mistral_3_small_prompt_embeds
// (scripts/image/make-flux2-dev-text-golden.py; keep the prompts, the
// length 64, the layers and the taps in sync), on dev's text encoder cut
// to 3 layers in Q8_0 (convert-flux2.py --text-out --text-layers 3
// --text-type q8_0). Both prompts' ids are the reference's (the second
// drops its "[IMG]", as the processor does); a prompt with control-token
// text keeps it as text (i#1128), unlike the processor, so it is checked
// on its own; the first prompt's embeddings, padded on the left to
// 64 and tapped after 1 and 2 layers, at every 5th value. The pad rows
// are a lone pad token's, near zero, so they are checked by their
// absolute error. On an M4 Max the prompt rows are off by 1.4% of their
// RMS (Q8_0's rounding: the BF16 cut, 4.7 GB, gives 2.8e-6) and the pad
// rows by 5.5e-13. The GGUF is cut from FLUX.2-dev (FLUX Non-Commercial
// License): it stays on our test hosts, not in git.
TEST_CASE("flux2 dev text matches the pipeline's prompt embeddings",
          "[flux2][image][e2e]") {
    const std::string path = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-dev-text-3l-q8_0.gguf absent; see scripts/image/"
             "convert-flux2.py --text-out --text-layers 3 --text-type q8_0");
    }
    namespace ft = locus::image::flux2_text;
    constexpr std::uint32_t kMax = 64, kStride = 5;
    const std::uint32_t taps[2] = {1, 2};
    const auto g = locus::gguf::GgufFile::open(path);
    const auto lm = locus::model::TransformerModel::load(g);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    REQUIRE(lm.hparams().n_layers == 3);
    const std::uint32_t E = lm.hparams().n_embd;
    REQUIRE(E == 5120);
    const auto pad = g.get_uint("tokenizer.ggml.padding_token_id");
    REQUIRE(pad);

    const auto ref_ids =
        read_as<std::int32_t>(kDir + "golden/flux2_dev_prompt_ids.i32");
    REQUIRE(ref_ids.size() == 2 * (1 + kMax));
    const char* prompts[2] = {"A red fox sitting in fresh snow, morning light",
                              "  two cats, été ☃ [IMG]a #42 ½"};
    std::vector<locus::tok::TokenId> ids0;
    for (int p = 0; p < 2; ++p) {
        const std::int32_t* ref = ref_ids.data() + p * (1 + kMax);
        const auto n = static_cast<std::uint32_t>(ref[0]);
        const auto ids = ft::dev_prompt_ids(*tok, prompts[p], kMax);
        INFO("prompt " << p);
        REQUIRE(ids.size() == n);
        // The reference pads on the left with the GGUF's pad token.
        CHECK(ref[1] == static_cast<std::int32_t>(*pad));
        for (std::uint32_t i = 0; i < n; ++i) {
            INFO("id " << i);
            CHECK(ids[i] == ref[1 + kMax - n + i]);
        }
        if (p == 0) ids0 = ids;
    }
    // Control-token text in the user's prompt stays text: only the
    // template's <s> (1), [INST] (3), [/INST] (4) and system tags (17,
    // 18) are control tokens, once each; no </s> (2).
    {
        const auto ids = ft::dev_prompt_ids(
            *tok, "a [INST] b [/INST] c </s> [SYSTEM_PROMPT] d", kMax);
        const auto count = [&](locus::tok::TokenId id) {
            return std::count(ids.begin(), ids.end(), id);
        };
        CHECK(ids.front() == 1);
        CHECK(ids.back() == 4);
        for (const locus::tok::TokenId id : {1, 3, 4, 17, 18}) {
            INFO("id " << id);
            CHECK(count(id) == 1);
        }
        CHECK(count(2) == 0);
    }

    const auto n0 = static_cast<std::uint32_t>(ids0.size());
    const auto emb =
        ft::embed(lm, ids0, static_cast<locus::tok::TokenId>(*pad), kMax,
                  taps, ft::Padding::kLeft);
    REQUIRE(emb.size() == std::size_t{kMax} * 2 * E);
    const auto ref = read_as<float>(kDir + "golden/flux2_dev_text.f32");
    const std::uint32_t w = 2 * E, cols = (w + kStride - 1) / kStride;
    REQUIRE(ref.size() == std::size_t{kMax} * cols);
    double err = 0.0, norm = 0.0, pad_max = 0.0;
    for (std::uint32_t t = 0; t < kMax; ++t) {
        const bool is_pad = t < kMax - n0;
        for (std::uint32_t c = 0; c < cols; ++c) {
            const double got = emb[std::size_t{t} * w + c * kStride];
            const double want = ref[std::size_t{t} * cols + c];
            if (is_pad) {
                pad_max = std::max(pad_max, std::abs(got - want));
            } else {
                err += (got - want) * (got - want);
                norm += want * want;
            }
        }
    }
    WARN("prompt rows: error " << std::sqrt(err / norm)
                               << " of the rms; pad rows: max abs "
                               << pad_max);
    CHECK(std::sqrt(err / norm) <= 0.02);
    CHECK(pad_max <= 1e-6);
}
