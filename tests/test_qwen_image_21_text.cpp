// Qwen-Image 2.1's text path (i#1523).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/qwen3_vision.hpp"
#include "locus/image/qwen_image_21_text.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace qt = locus::image::qwen_image_21_text;

namespace {

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

std::vector<char> read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    return {std::istreambuf_iterator<char>(f),
            std::istreambuf_iterator<char>()};
}

}  // namespace

// i#1523: the prompt's ids, the system part's length and the states of
// the text encoder cut to 2 layers on the real weights, against the
// pipeline's processor and Qwen3VLTextModel with the norm hooked away
// (scripts/image/make-qwen-image-21-text-golden.py; keep the prompt in
// sync).
TEST_CASE("qwen image 21 text matches the reference on 2 layers",
          "[qwen-image-21][image][e2e]") {
    const std::string path = kDir + "models/qwen-image-21-text-2l-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-text-2l-bf16.gguf absent; see "
             "scripts/image/convert-qwen-image-21.py --text-out "
             "--text-layers 2");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    const auto lm = locus::model::TransformerModel::load(g);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto p =
        qt::prompt_ids(*tok, "A red fox in fresh snow, morning light");

    const auto ib = read_all(kDir + "golden/qwen_image_21_text_ids.i32");
    std::vector<std::int32_t> gold(ib.size() / 4);
    std::memcpy(gold.data(), ib.data(), gold.size() * 4);
    REQUIRE(gold.size() >= 2);
    CHECK(p.drop == static_cast<std::size_t>(gold[0]));
    REQUIRE(p.ids.size() == static_cast<std::size_t>(gold[1]));
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        INFO("id " << i);
        CHECK(p.ids[i] == gold[2 + i]);
    }

    const auto states = qt::embed(lm, p);
    const auto sb = read_all(kDir + "golden/qwen_image_21_text_2l.f32");
    std::vector<float> ref(sb.size() / 4);
    std::memcpy(ref.data(), sb.data(), ref.size() * 4);
    REQUIRE(states.size() == ref.size());
    REQUIRE(states.size() ==
            (p.ids.size() - p.drop) * lm.hparams().n_embd);
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = double{states[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    const double rel = std::sqrt(err / norm);
    WARN("states error " << rel << " relative rms");
    CHECK(rel <= 1e-4);
    // An empty prompt is " ", as the pipeline's.
    CHECK(qt::prompt_ids(*tok, "").ids == qt::prompt_ids(*tok, " ").ids);
}

// i#1528: the image-conditioned prompt (the ti2i template, one image)
// and its states, with the vision tower cut to 9 blocks (one deepstack
// layer) in the same GGUF, against the pipeline's processor and
// Qwen3VLForConditionalGeneration with the norm hooked away
// (scripts/image/make-qwen-image-21-edit-text-golden.py; keep the prompt
// and the image in sync).
TEST_CASE("qwen image 21 edit text matches the reference on 2 layers",
          "[qwen-image-21][image][e2e]") {
    const std::string path = kDir + "models/qwen-image-21-text-2l-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen-image-21-text-2l-bf16.gguf absent");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    if (!locus::image::Qwen3Vision::present(g)) {
        SKIP("the text GGUF has no vision tower; reconvert it with "
             "--vision-blocks 9");
    }
    const auto lm = locus::model::TransformerModel::load(g);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto vision = locus::image::Qwen3Vision::load(g);
    REQUIRE(vision.deepstack_layers().size() == 1);

    constexpr std::uint32_t kSide = 256;
    std::vector<std::uint8_t> rgb(std::size_t{kSide} * kSide * 3);
    for (std::uint32_t y = 0; y < kSide; ++y) {
        for (std::uint32_t x = 0; x < kSide; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                rgb[(std::size_t{y} * kSide + x) * 3 + c] =
                    static_cast<std::uint8_t>((y * 7 + x * 13 + c * 61) %
                                              256);
            }
        }
    }
    const std::uint32_t gp = kSide / vision.patch_size();
    const auto enc =
        vision.encode(vision.patches(rgb, kSide, kSide), gp, gp,
                      lm.ops());
    const std::uint32_t gm = gp / vision.merge_size();
    const qt::Grid grid{gm, gm};
    const auto p = qt::prompt_ids_edit(*tok, "Make the sky purple",
                                       std::span(&grid, 1));

    const auto ib = read_all(kDir + "golden/qwen_image_21_edit_text_ids.i32");
    std::vector<std::int32_t> gold(ib.size() / 4);
    std::memcpy(gold.data(), ib.data(), gold.size() * 4);
    REQUIRE(gold.size() >= 2);
    CHECK(p.drop == static_cast<std::size_t>(gold[0]));
    REQUIRE(p.ids.size() == static_cast<std::size_t>(gold[1]));
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        INFO("id " << i);
        CHECK(p.ids[i] == gold[2 + i]);
    }
    REQUIRE(p.image_rows.size() == std::size_t{gm} * gm);

    const auto states = qt::embed_edit(lm, p, enc.embeds, enc.deepstack[0]);
    const auto sb = read_all(kDir + "golden/qwen_image_21_edit_text_2l.f32");
    std::vector<float> ref(sb.size() / 4);
    std::memcpy(ref.data(), sb.data(), ref.size() * 4);
    REQUIRE(states.size() == ref.size());
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = double{states[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    const double rel = std::sqrt(err / norm);
    WARN("edit states error " << rel << " relative rms");
    CHECK(rel <= 1e-4);
}
