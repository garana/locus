#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/** general.name of Qwen-Image 2.1's text encoder GGUF
 *  (convert-qwen-image-21.py --text-out). */
inline constexpr std::string_view kQwenImage21TextName =
    "Qwen-Image-2.1 text encoder";

/**
 * Qwen-Image 2.1's (and Turbo's) text encoder for text to image: prompt
 * text in, the states the transformer's prefix takes out.
 * LocalQwenImage21Encoder runs it here; pipeline::RemoteQwenImage21Encoder
 * asks a locus-text-encoder on another host (i#1626).
 */
class QwenImage21TextEncoder {
  public:
    virtual ~QwenImage21TextEncoder() = default;

    /** @returns The states' width (4096). */
    virtual std::uint32_t n_embd() const = 0;

    /**
     * qwen_image_21_text::prompt_ids then embed: one row per id after
     * the system part.
     *
     * @returns rows of n_embd() floats, token-major.
     * @throws std::invalid_argument on a bad prompt,
     *     std::runtime_error when a remote encoder fails.
     */
    virtual std::vector<float> encode(std::string_view prompt) const = 0;
};

/** The text encoder in this process, from its qwen3vl GGUF (which must
 *  outlive it). */
class LocalQwenImage21Encoder final : public QwenImage21TextEncoder {
  public:
    /** @throws gguf::Error on another arch. */
    explicit LocalQwenImage21Encoder(const gguf::GgufFile& g);

    std::uint32_t n_embd() const override;
    std::vector<float> encode(std::string_view prompt) const override;

    /**
     * As encode, refusing a prompt of more than max_rows rows after it
     * is tokenized and before any layer runs.
     *
     * @throws std::invalid_argument naming the row count and the limit.
     */
    std::vector<float> encode(std::string_view prompt,
                              std::uint32_t max_rows) const;

    /** @returns The tokenizer, for edits' image-conditioned prompts. */
    const tok::Tokenizer& tokenizer() const { return *tok_; }
    /** @returns The language model, for edits. */
    const model::TransformerModel& lm() const { return *lm_; }
    /** @returns The layer count. */
    std::uint32_t n_layers() const;

  private:
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
};

}  // namespace locus::image
