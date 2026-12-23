#include "locus/image/t5_text_encoder.hpp"

#include <stdexcept>
#include <string>

#include "locus/image/pixart_pipeline.hpp"

namespace locus::image {

std::vector<tok::TokenId> t5_prompt_ids(const tok::UgmTokenizer& tok,
                                        std::string_view prompt,
                                        T5Prompt rule,
                                        std::uint32_t max_length) {
    if (rule == T5Prompt::kPixArt) {
        return PixArtPipeline::prompt_ids(tok, prompt, max_length);
    }
    if (rule != T5Prompt::kFlux1 || max_length == 0) {
        throw std::invalid_argument("t5: an unknown prompt rule, or "
                                    "FLUX.1's with max_length 0");
    }
    // FluxPipeline's: T5Tokenizer with truncation, then padding to
    // max_sequence_length.
    auto ids = tok.encode(std::string(prompt), true);
    if (ids.size() > max_length) {
        ids.resize(max_length - 1);
        ids.push_back(tok.eos_id());
    }
    ids.resize(max_length, tok.pad_id());
    return ids;
}

LocalT5Encoder::LocalT5Encoder(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != "t5encoder") {
        throw gguf::Error("t5: the GGUF is not a t5encoder");
    }
    tok_ = std::make_unique<tok::UgmTokenizer>(
        tok::UgmTokenizer::from_gguf(g));
    t5_ = std::make_unique<T5Encoder>(T5Encoder::load(g));
    layers_ = static_cast<std::uint32_t>(
        g.get_uint("t5encoder.block_count").value_or(0));
}

std::vector<std::vector<float>> LocalT5Encoder::encode(
    std::span<const std::string> prompts, T5Prompt rule,
    std::uint32_t max_length, const backend::Ops& op) const {
    std::vector<std::vector<float>> out;
    out.reserve(prompts.size());
    for (const std::string& p : prompts) {
        out.push_back(
            t5_->encode(t5_prompt_ids(*tok_, p, rule, max_length), op));
    }
    return out;
}

}  // namespace locus::image
