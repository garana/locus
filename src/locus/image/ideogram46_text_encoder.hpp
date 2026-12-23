#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/** general.name of Ideogram 4.6's text encoder GGUF
 *  (convert-ideogram46.py --text-out). */
inline constexpr std::string_view kIdeogram46TextName =
    "Ideogram-4.6-dev text encoder";

/** The most prompt tokens Ideogram 4.6 takes (the reference's cap). */
inline constexpr std::uint32_t kIdeogram46MaxTokens = 2048;

/**
 * Ideogram 4.6's text encoder: prompt text in, one row of taps x n_embd
 * floats per prompt id out. LocalIdeogram46Encoder runs it here;
 * pipeline::RemoteIdeogram46Encoder asks a locus-text-encoder on
 * another host (i#1626).
 */
class Ideogram46TextEncoder {
  public:
    virtual ~Ideogram46TextEncoder() = default;

    /** @returns The hidden width (4096). */
    virtual std::uint32_t n_embd() const = 0;
    /** @returns The layer count (36), the largest tap. */
    virtual std::uint32_t n_layers() const = 0;

    /**
     * ideogram46_text::prompt_ids then embed.
     *
     * @param generation_prompt True without reference images (the chat
     *     turn then ends with the assistant's).
     * @param taps Non-decreasing layer counts, at most n_layers().
     * @returns ids rows of taps.size() x n_embd() floats, token-major.
     * @throws std::invalid_argument on an empty prompt, one past
     *     kIdeogram46MaxTokens tokens, or bad taps; std::runtime_error
     *     when a remote encoder fails.
     */
    virtual std::vector<float> encode(
        const std::string& prompt, bool generation_prompt,
        std::span<const std::uint32_t> taps) const = 0;
};

/** The text encoder in this process, from its qwen3vl GGUF (which must
 *  outlive it). */
class LocalIdeogram46Encoder final : public Ideogram46TextEncoder {
  public:
    /** @throws gguf::Error on another arch. */
    explicit LocalIdeogram46Encoder(const gguf::GgufFile& g);

    std::uint32_t n_embd() const override;
    std::uint32_t n_layers() const override;
    std::vector<float> encode(
        const std::string& prompt, bool generation_prompt,
        std::span<const std::uint32_t> taps) const override;

    /** As encode, refusing more than max_rows ids once tokenized,
     *  before a layer runs. */
    std::vector<float> encode(const std::string& prompt,
                              bool generation_prompt,
                              std::span<const std::uint32_t> taps,
                              std::uint32_t max_rows) const;

  private:
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
};

}  // namespace locus::image
