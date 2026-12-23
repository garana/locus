#include "locus/image/qwen_image_21_text_encoder.hpp"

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

}  // namespace locus::image
