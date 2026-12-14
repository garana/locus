#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * FLUX.2 klein's text conditioning (i#1503), as
 * Flux2KleinPipeline._get_qwen3_prompt_embeds (diffusers 0.37.0) makes
 * it with Qwen3-4B.
 */
namespace flux2_text {

/** The pipeline's max_sequence_length: every prompt is padded to it. */
inline constexpr std::uint32_t kMaxLength = 512;
/** hidden_states_layers: the residual after 9, 18 and 27 layers. */
inline constexpr std::uint32_t kTaps[3] = {9, 18, 27};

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
 * The prompt embeddings: ids padded on the right with pad to
 * max_length, through the language model with the padding masked
 * (each pad token attends to the prompt only, at its own position), the
 * residual stream after each of taps layer counts stacked per token.
 *
 * @param ids prompt_ids(): 2 to max_length ids.
 * @param taps Increasing layer counts (kTaps for klein).
 * @returns max_length rows of taps.size() * n_embd floats, token-major:
 *     per token the taps in order.
 * @throws std::invalid_argument on a bad length or tap.
 */
std::vector<float> embed(const model::TransformerModel& lm,
                         std::span<const tok::TokenId> ids, tok::TokenId pad,
                         std::uint32_t max_length = kMaxLength,
                         std::span<const std::uint32_t> taps = kTaps);

}  // namespace flux2_text

}  // namespace locus::image
