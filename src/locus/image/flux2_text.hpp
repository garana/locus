#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * FLUX.2's text conditioning: klein's (i#1503), as
 * Flux2KleinPipeline._get_qwen3_prompt_embeds (diffusers 0.37.0) makes
 * it with Qwen3-4B, and dev's (i#1582), as
 * Flux2Pipeline._get_mistral_3_small_prompt_embeds makes it with
 * Mistral Small 3.1's language model.
 */
namespace flux2_text {

/** The pipeline's max_sequence_length: every prompt is padded to it. */
inline constexpr std::uint32_t kMaxLength = 512;
/** hidden_states_layers: the residual after 9, 18 and 27 layers. */
inline constexpr std::uint32_t kTaps[3] = {9, 18, 27};
/** dev's hidden_states_layers: after 10, 20 and 30 of 40 layers. */
inline constexpr std::uint32_t kDevTaps[3] = {10, 20, 30};
/** dev's SYSTEM_MESSAGE (diffusers' flux2/system_messages.py). */
inline constexpr std::string_view kDevSystemMessage =
    "You are an AI that reasons about image descriptions. You give "
    "structured responses focusing on object relationships, object\n"
    "attribution and actions without speculation.";

/** Which side the pipeline pads a prompt on. */
enum class Padding {
    /** klein: pads after the prompt, each attending to the prompt. */
    kRight,
    /** dev (Mistral's tokenizer pads on the left): pads before the
     *  prompt. A pad row attends to no key, so transformers' SDPA
     *  attention gives it a zero attention output; it equals a lone pad
     *  token's run. The prompt rows match an unpadded run (RoPE is
     *  relative). */
    kLeft,
};

/**
 * The prompt's ids: Qwen3's chat template on one user message with the
 * generation prompt and enable_thinking false,
 * "<|im_start|>user\n" text "<|im_end|>\n<|im_start|>assistant\n"
 * "<think>\n\n</think>\n\n", the user's text encoded literally (a
 * control token's text inside it stays text), cut to max_length
 * (truncation, as the tokenizer call).
 */
std::vector<tok::TokenId> prompt_ids(const tok::Tokenizer& tok,
                                     std::string_view text,
                                     std::uint32_t max_length = kMaxLength);

/**
 * dev's prompt ids, as its processor's chat template gives them for a
 * system and a user message: "<s>[SYSTEM_PROMPT]" kDevSystemMessage
 * "[/SYSTEM_PROMPT][INST]" text "[/INST]", with "[IMG]" removed from
 * text first (format_input). The user's text is encoded literally: a
 * control token's text inside it ("[INST]", "</s>") stays text and
 * cannot open a role (i#1128), where the HF tokenizer would read it as
 * that token. Cut to max_length.
 */
std::vector<tok::TokenId> dev_prompt_ids(
    const tok::Tokenizer& tok, std::string_view text,
    std::uint32_t max_length = kMaxLength);

/**
 * The prompt embeddings: ids padded with pad to max_length, on the side
 * padding names, through the language model with the padding masked,
 * the residual stream after each of taps layer counts stacked per
 * token.
 *
 * @param ids prompt_ids() or dev_prompt_ids(): 2 to max_length ids.
 * @param taps Increasing layer counts (kTaps for klein, kDevTaps for
 *     dev).
 * @returns max_length rows of taps.size() * n_embd floats, token-major:
 *     per token the taps in order.
 * @throws std::invalid_argument on a bad length or tap.
 */
std::vector<float> embed(const model::TransformerModel& lm,
                         std::span<const tok::TokenId> ids, tok::TokenId pad,
                         std::uint32_t max_length = kMaxLength,
                         std::span<const std::uint32_t> taps = kTaps,
                         Padding padding = Padding::kRight);

}  // namespace flux2_text

}  // namespace locus::image
