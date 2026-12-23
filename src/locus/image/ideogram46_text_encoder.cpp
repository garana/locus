#include "locus/image/ideogram46_text_encoder.hpp"

#include <stdexcept>
#include <string>

#include "locus/image/ideogram46_text.hpp"

namespace locus::image {

LocalIdeogram46Encoder::LocalIdeogram46Encoder(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != "qwen3vl") {
        throw gguf::Error("ideogram46: the text GGUF is not a qwen3vl");
    }
    tok_ = tok::tokenizer_from_gguf(g);
    lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(g));
}

std::uint32_t LocalIdeogram46Encoder::n_embd() const {
    return lm_->hparams().n_embd;
}

std::uint32_t LocalIdeogram46Encoder::n_layers() const {
    return lm_->hparams().n_layers;
}

std::vector<float> LocalIdeogram46Encoder::encode(
    const std::string& prompt, bool generation_prompt,
    std::span<const std::uint32_t> taps) const {
    return encode(prompt, generation_prompt, taps, kIdeogram46MaxTokens);
}

std::vector<float> LocalIdeogram46Encoder::encode(
    const std::string& prompt, bool generation_prompt,
    std::span<const std::uint32_t> taps, std::uint32_t max_rows) const {
    const auto ids =
        ideogram46_text::prompt_ids(*tok_, prompt, generation_prompt);
    if (ids.size() > kIdeogram46MaxTokens) {
        throw std::invalid_argument("ideogram46: the prompt is over 2048 "
                                    "tokens");
    }
    if (ids.size() > max_rows) {
        throw std::invalid_argument(
            "ideogram46: a prompt of " + std::to_string(ids.size()) +
            " rows, past the limit of " + std::to_string(max_rows));
    }
    return ideogram46_text::embed(*lm_, ids, taps);
}

}  // namespace locus::image
