#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

/**
 * Qwen-Image 2.1's text path (i#1523), as QwenImage21Pipeline's
 * _get_qwen_prompt_embeds (diffusers 0.43.0) runs it for text to image:
 * the prompt in the pipeline's raw template through Qwen3-VL-8B's
 * language model (a qwen3vl GGUF, convert-qwen-image-21.py --text-out),
 * the last decoder layer's output before the final norm, the system
 * message's tokens cut off.
 */
namespace locus::image::qwen_image_21_text {

/** The pipeline's system message. */
inline constexpr std::string_view kSystem =
    "Comprehend and analyze the provided prompt.";

/** The ids and how many leading ones the states drop. */
struct Prompt {
    std::vector<tok::TokenId> ids;
    std::size_t drop = 0;  ///< the system message's tokens
};

/**
 * The template's ids: "<|im_start|>system\n" kSystem "<|im_end|>\n"
 * "<|im_start|>user\n" text "<|im_end|>\n<|im_start|>assistant\n"; an
 * empty text becomes " ". drop is the ids of the system part
 * ("<|im_start|>system\n" kSystem "<|im_end|>\n", the processor's chat
 * template of the system message alone). The text is encoded
 * literally: a control token's text inside it stays text.
 *
 * @throws std::runtime_error when the tokenizer lacks the chat tokens.
 */
Prompt prompt_ids(const tok::Tokenizer& tok, std::string_view text);

/**
 * The states: every layer of lm on the ids (causal, text positions),
 * the residual after the last layer (before the final norm), rows from
 * p.drop on.
 *
 * @returns (ids - drop) rows of n_embd floats.
 * @throws std::invalid_argument on fewer ids than drop + 1.
 */
std::vector<float> embed(const model::TransformerModel& lm, const Prompt& p);

}  // namespace locus::image::qwen_image_21_text
