#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/**
 * FLUX.2's text encoder as the pipeline uses it: prompt text in, the
 * tapped rows out. LocalTextEncoder runs it in this process;
 * pipeline::RemoteTextEncoder asks a locus-text-encoder on another host
 * (i#1621), so the image server need not open the text GGUF.
 */
class Flux2TextEncoder {
  public:
    virtual ~Flux2TextEncoder() = default;

    /** @returns Whether this is dev's encoder (llama: Mistral's language
     *  model) rather than klein's (qwen3). */
    virtual bool is_dev() const = 0;
    /** @returns The residual width per tap. */
    virtual std::uint32_t n_embd() const = 0;
    /** @returns The layer count, the largest tap. */
    virtual std::uint32_t n_layers() const = 0;

    /**
     * The prompt's rows, as the pipeline conditions on them: dev's or
     * klein's chat template (the user text encoded literally, i#1128),
     * padded to max_length on the side the model pads, tapped after
     * each of taps' layer counts.
     *
     * @param taps Non-decreasing layer counts, each 1 to n_layers().
     * @returns max_length rows of taps.size() x n_embd() floats,
     *     token-major.
     * @throws std::invalid_argument on bad arguments,
     *     std::runtime_error when a remote encoder fails.
     */
    virtual std::vector<float> encode(std::string_view prompt,
                                      std::uint32_t max_length,
                                      std::span<const std::uint32_t> taps)
        const = 0;
};

/** The text encoder in this process, from its GGUF. */
class LocalTextEncoder final : public Flux2TextEncoder {
  public:
    /**
     * Loads the tokenizer, the pad id and the language model of a
     * qwen3 (klein) or llama (dev) GGUF; `g` must outlive this.
     *
     * @throws gguf::Error on another arch or a missing pad id.
     */
    explicit LocalTextEncoder(const gguf::GgufFile& g);

    bool is_dev() const override { return dev_; }
    std::uint32_t n_embd() const override;
    std::uint32_t n_layers() const override;
    /** @returns The pad token id the rows are padded with. */
    tok::TokenId pad() const { return pad_; }

    std::vector<float> encode(std::string_view prompt,
                              std::uint32_t max_length,
                              std::span<const std::uint32_t> taps)
        const override;

  private:
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
    tok::TokenId pad_ = 0;
    bool dev_ = false;
};

}  // namespace locus::image
