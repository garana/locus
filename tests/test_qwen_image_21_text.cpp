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
