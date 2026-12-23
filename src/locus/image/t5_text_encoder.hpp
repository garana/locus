#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/t5_encoder.hpp"
#include "locus/tok/ugm_tokenizer.hpp"

namespace locus::image {

/** Which pipeline's rule turns a prompt into T5 ids. The values are the
 *  wire's (pipeline::TextRule). */
enum class T5Prompt : std::uint32_t {
    /** PixArtPipeline::prompt_ids: preprocess, at most max_length ids
     *  (120), unpadded. */
    kPixArt = 1,
    /** FluxPipeline's: the raw prompt, cut or padded to max_length. */
    kFlux1 = 2,
};

/**
 * The T5-XXL prompt encoder as PixArt and FLUX.1 use it: prompt text
 * in, T5's rows out. LocalT5Encoder runs it in this process;
 * pipeline::RemoteT5Encoder asks a locus-text-encoder on another host
 * (i#1626).
 */
class T5TextEncoder {
  public:
    virtual ~T5TextEncoder() = default;

    /** @returns T5's output width (4096 for XXL). */
    virtual std::uint32_t width() const = 0;

    /**
     * Each prompt's rows: the rule's ids through T5.
     *
     * @param op The backend ops T5 runs on here; a remote encoder uses
     *     its own host's.
     * @returns For each prompt, its ids' count of rows of width()
     *     floats, token-major.
     * @throws std::invalid_argument on bad arguments,
     *     std::runtime_error when a remote encoder fails.
     */
    virtual std::vector<std::vector<float>> encode(
        std::span<const std::string> prompts, T5Prompt rule,
        std::uint32_t max_length, const backend::Ops& op) const = 0;
};

/**
 * The rule's ids for one prompt.
 *
 * @param max_length kPixArt: the most ids kept, 0 for no limit;
 *     kFlux1: the exact count (cut with </s> last, or padded).
 */
std::vector<tok::TokenId> t5_prompt_ids(const tok::UgmTokenizer& tok,
                                        std::string_view prompt,
                                        T5Prompt rule,
                                        std::uint32_t max_length);

/** T5 in this process, from a "t5encoder" GGUF that must outlive it. */
class LocalT5Encoder final : public T5TextEncoder {
  public:
    /** @throws gguf::Error on another arch or a bad tensor. */
    explicit LocalT5Encoder(const gguf::GgufFile& g);

    std::uint32_t width() const override { return t5_->width(); }
    /** @returns T5's block count. */
    std::uint32_t layers() const { return layers_; }
    /** @returns The T5 tokenizer, for the pipelines' id checks. */
    const tok::UgmTokenizer& tokenizer() const { return *tok_; }

    std::vector<std::vector<float>> encode(
        std::span<const std::string> prompts, T5Prompt rule,
        std::uint32_t max_length, const backend::Ops& op) const override;

  private:
    std::unique_ptr<tok::UgmTokenizer> tok_;
    std::unique_ptr<T5Encoder> t5_;
    std::uint32_t layers_ = 0;
};

}  // namespace locus::image
