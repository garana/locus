#include "locus/image/flux2_text_encoder.hpp"

#include <stdexcept>
#include <string>

#include "locus/image/flux2_text.hpp"

namespace locus::image {

LocalTextEncoder::LocalTextEncoder(const gguf::GgufFile& g) {
    const auto arch = g.get_string("general.architecture");
    if (arch != "qwen3" && arch != "llama") {
        throw gguf::Error("flux2: the text encoder GGUF must be qwen3 "
                          "(klein) or llama (dev), not " +
                          std::string(arch.value_or("none")));
    }
    // dev's text encoder is Mistral's language model (llama), klein's
    // Qwen3.
    dev_ = arch == "llama";
    tok_ = tok::tokenizer_from_gguf(g);
    lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(g));
    const auto pad = g.get_uint("tokenizer.ggml.padding_token_id");
    if (!pad) {
        throw gguf::Error("flux2: the text encoder GGUF has no pad token");
    }
    pad_ = static_cast<tok::TokenId>(*pad);
}

std::uint32_t LocalTextEncoder::n_embd() const {
    return lm_->hparams().n_embd;
}

std::uint32_t LocalTextEncoder::n_layers() const {
    return lm_->hparams().n_layers;
}

std::vector<float> LocalTextEncoder::encode(
    std::string_view prompt, std::uint32_t max_length,
    std::span<const std::uint32_t> taps) const {
    const auto ids = dev_ ? flux2_text::dev_prompt_ids(*tok_, prompt,
                                                       max_length)
                          : flux2_text::prompt_ids(*tok_, prompt, max_length);
    return flux2_text::embed(*lm_, ids, pad_, max_length, taps,
                             dev_ ? flux2_text::Padding::kLeft
                                  : flux2_text::Padding::kRight);
}

}  // namespace locus::image
