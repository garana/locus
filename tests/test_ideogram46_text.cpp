// Ideogram 4.6 dev's text conditioning (i#1543).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/ideogram46_text.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace it = locus::image::ideogram46_text;

namespace {

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    std::vector<char> b((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

}  // namespace

// i#1543: the text encoder cut to 4 layers (convert-ideogram46.py
// --text-out --text-layers 4, BF16) against the reference pipeline's
// _tokenize, _get_qwen3_vl_embeddings and _encode_text in float32 on
// the same weights (scripts/image/make-ideogram46-text-golden.py; keep
// PROMPTS and TAPS in sync): the token ids exactly, then the tapped
// features of layers 0 and 3 interleaved [token][unit][tap], with and
// without the assistant turn.
TEST_CASE("ideogram46 text taps match the reference",
          "[ideogram46][image][e2e]") {
    const std::string path = kDir + "models/ideogram46-text-4l-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("ideogram46-text-4l-bf16.gguf absent; see scripts/image/"
             "convert-ideogram46.py --text-layers 4");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    const auto lm = locus::model::TransformerModel::load(g);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const std::uint32_t E = lm.hparams().n_embd;
    REQUIRE(E == 4096);
    const std::uint32_t taps[] = {1, 4};  // layers 0 and 3
    struct Prompt {
        std::string text;
        bool gen;
    };
    const Prompt prompts[] = {
        {"A red fox reading a map, poster with the word ATLAS", true},
        {"Make the fox blue", false}};
    const auto gold = read_f32(kDir + "golden/ideogram46_text.f32");
    std::size_t at = 0;
    for (const Prompt& p : prompts) {
        CAPTURE(p.text, p.gen);
        REQUIRE(at < gold.size());
        const auto n = static_cast<std::size_t>(gold[at++]);
        const auto ids = it::prompt_ids(*tok, p.text, p.gen);
        REQUIRE(ids.size() == n);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(ids[i] == static_cast<locus::tok::TokenId>(gold[at + i]));
        }
        at += n;
        const auto feats = it::embed(lm, ids, taps);
        const std::size_t nf = n * E * 2;
        REQUIRE(feats.size() == nf);
        REQUIRE(at + nf <= gold.size());
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < nf; ++i) {
            const double d = double{feats[i]} - gold[at + i];
            err += d * d;
            norm += double{gold[at + i]} * gold[at + i];
        }
        const double rel = std::sqrt(err / norm);
        WARN("taps error " << rel << " relative rms");
        CHECK(rel <= 1e-4);
        at += nf;
    }
    CHECK(at == gold.size());
    // A tap past the model's layers is refused.
    const std::uint32_t too_deep[] = {1, 5};
    REQUIRE_THROWS_AS(
        it::embed(lm, it::prompt_ids(*tok, "x", true), too_deep),
        std::invalid_argument);
}
