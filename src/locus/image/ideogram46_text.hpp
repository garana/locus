#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

/**
 * Ideogram 4.6 dev's text conditioning (i#1543), as the reference
 * pipeline builds it (ideogram-oss/ideogram4.6, pipeline_ideogram4_6.py:
 * _tokenize, _get_qwen3_vl_embeddings, _encode_text): the prompt in a
 * Qwen chat turn through Qwen3-VL-8B's language model (causal, every
 * M-RoPE axis at the token's index, so plain RoPE), the residual stream
 * after 13 of its layers stacked per token.
 */
namespace locus::image::ideogram46_text {

/** QWEN3_VL_ACTIVATION_LAYERS (0, 3, ..., 33, 35) as layer counts: the
 *  output of layer i is the residual after i + 1 layers, before the
 *  final norm. */
inline constexpr std::uint32_t kTaps[] = {1,  4,  7,  10, 13, 16, 19,
                                          22, 25, 28, 31, 34, 36};

/**
 * _tokenize: "<|im_start|>user\n{prompt}<|im_end|>\n", then
 * "<|im_start|>assistant\n" when the request has no reference image
 * (add_generation_prompt), tokenized without added special tokens; the
 * prompt's own text is encoded literally, so it cannot open a role.
 *
 * @throws std::invalid_argument on an empty prompt.
 */
std::vector<tok::TokenId> prompt_ids(const tok::Tokenizer& tok,
                                     const std::string& prompt,
                                     bool generation_prompt);

/**
 * The text features: for each token, the residual after each of taps'
 * layer counts, interleaved as the reference's stack, permute and
 * reshape leave them: feature e * taps.size() + k is unit e of tap k.
 *
 * @param lm The "qwen3vl" text encoder (convert-ideogram46.py
 *     --text-out); CPU backends.
 * @param taps Non-decreasing layer counts (kTaps for the model; for a
 *     cut-down test model, repeats fill the 13 slots the DiT reads).
 * @returns ids.size() rows of taps.size() * n_embd floats.
 * @throws std::invalid_argument on no ids or no taps, a decreasing tap,
 *     or a tap past the model's layers.
 */
std::vector<float> embed(const model::TransformerModel& lm,
                         std::span<const tok::TokenId> ids,
                         std::span<const std::uint32_t> taps = kTaps);

}  // namespace locus::image::ideogram46_text
