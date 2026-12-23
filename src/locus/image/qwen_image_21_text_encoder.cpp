#include "locus/image/qwen_image_21_text_encoder.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

#include "locus/image/qwen_image_21_text.hpp"

namespace locus::image {

LocalQwenImage21Encoder::LocalQwenImage21Encoder(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != "qwen3vl") {
        throw gguf::Error("qwen image 21: the text GGUF is not a qwen3vl");
    }
    tok_ = tok::tokenizer_from_gguf(g);
    lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(g));
}

std::uint32_t LocalQwenImage21Encoder::n_embd() const {
    return lm_->hparams().n_embd;
}

std::uint32_t LocalQwenImage21Encoder::n_layers() const {
    return lm_->hparams().n_layers;
}

std::vector<float> LocalQwenImage21Encoder::encode(
    std::string_view prompt) const {
    namespace qt = qwen_image_21_text;
    return qt::embed(*lm_, qt::prompt_ids(*tok_, prompt));
}

std::vector<float> LocalQwenImage21Encoder::encode(
    std::string_view prompt, std::uint32_t max_rows) const {
    namespace qt = qwen_image_21_text;
    const auto ids = qt::prompt_ids(*tok_, prompt);
    // One row per id after the system part (embed's rows).
    const std::size_t rows =
        ids.ids.size() > ids.drop ? ids.ids.size() - ids.drop : 0;
    if (rows > max_rows) {
        throw std::invalid_argument(
            "qwen image 21: a prompt of " + std::to_string(rows) +
            " rows, past the limit of " + std::to_string(max_rows));
    }
    return qt::embed(*lm_, ids);
}

}  // namespace locus::image
