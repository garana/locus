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

/** A merged vision grid: rows x columns of image pads. */
struct Grid {
    std::uint32_t h = 0, w = 0;
};

/** An image-conditioned prompt (i#1528). */
struct EditPrompt : Prompt {
    /** One (t, h, w) position per id. */
    std::vector<model::MropePos> pos;
    /** The image pads' indices in ids, image by image, row-major. */
    std::vector<std::uint32_t> image_rows;
};

/**
 * The pipeline's ti2i template: as prompt_ids, with "<imageK>"
 * "<|vision_start|>", one <|image_pad|> per merged vision token and
 * "<|vision_end|>" for each image before the text (images after the
 * first preceded by a space). Positions as Qwen3-VL's rope index: text
 * counts up; image K's pad (r, c) at (s, s + r, s + c), s the next free
 * position; the text after it starts at s + max(h, w).
 *
 * @throws std::invalid_argument on an empty grid.
 */
EditPrompt prompt_ids_edit(const tok::Tokenizer& tok, std::string_view text,
                           std::span<const Grid> grids);

/**
 * embed for an image-conditioned prompt: the pads take the vision
 * tower's tokens (embeds, image_rows' order) and, after layer l, the
 * deepstack block l (as many blocks as the model has layers).
 *
 * @param deepstack k blocks laid out as embeds (k may be 0).
 * @returns (ids - drop) rows of n_embd floats.
 * @throws std::invalid_argument on mismatched sizes.
 */
std::vector<float> embed_edit(const model::TransformerModel& lm,
                              const EditPrompt& p,
                              std::span<const float> embeds,
                              std::span<const float> deepstack);

}  // namespace locus::image::qwen_image_21_text
