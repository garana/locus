#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/qwen3_vision.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/** general.name of Qwen-Image 2.1's text encoder GGUF
 *  (convert-qwen-image-21.py --text-out). */
inline constexpr std::string_view kQwenImage21TextName =
    "Qwen-Image-2.1 text encoder";

/** Most reference images in one edit. */
inline constexpr std::uint32_t kQwenImage21MaxRefs = 10;
/** The local encoder's caps (i#1674), as the remote link's: the longest
 *  prompt in bytes (pipeline::kMaxPromptBytes), the most rows of a
 *  prompt (pipeline::kMaxTextLength) and of an edit with its image
 *  tokens (the remote link carries about 16k rows of 4096 floats). The
 *  KV cache takes about 288 KiB a row with Qwen3-VL-8B. */
inline constexpr std::uint32_t kQwenImage21MaxPromptBytes = 1u << 20;
inline constexpr std::uint32_t kQwenImage21MaxTextRows = 4096;
inline constexpr std::uint32_t kQwenImage21MaxEditRows = 16384;
/** An edit image's sides are multiples of this (the vision tower's 16
 *  pixel patches, merged 2 x 2). */
inline constexpr std::uint32_t kQwenImage21EditUnit = 32;

/**
 * Checks one resized edit image as the vision tower takes it: sides
 * multiples of kQwenImage21EditUnit, at least 65536 pixels.
 *
 * @throws std::invalid_argument otherwise.
 */
void check_edit_image(std::uint32_t h, std::uint32_t w);

/** An edit's text states and where its image tokens sit. */
struct QwenImage21EditRows {
    /** (ids - drop) rows of n_embd floats, token-major. */
    std::vector<float> rows;
    /** The image tokens' rows, image by image, increasing. */
    std::vector<std::uint32_t> pads;
};

/**
 * Qwen-Image 2.1's (and Turbo's) text encoder: prompt text (and, for
 * edits, the reference images) in, the states the transformer's prefix
 * takes out. LocalQwenImage21Encoder runs it here;
 * pipeline::RemoteQwenImage21Encoder asks a locus-text-encoder on
 * another host (i#1626).
 */
class QwenImage21TextEncoder {
  public:
    virtual ~QwenImage21TextEncoder() = default;

    /** @returns The states' width (4096). */
    virtual std::uint32_t n_embd() const = 0;

    /** @returns Whether encode_edit runs (the GGUF has the vision
     *  tower). */
    virtual bool has_vision() const = 0;

    /**
     * qwen_image_21_text::prompt_ids then embed: one row per id after
     * the system part.
     *
     * @returns rows of n_embd() floats, token-major.
     * @throws std::invalid_argument on a bad prompt,
     *     std::runtime_error when a remote encoder fails.
     */
    virtual std::vector<float> encode(std::string_view prompt) const = 0;

    /**
     * The edit template: the vision tower on each image, then
     * prompt_ids_edit and embed_edit.
     *
     * @param images 1 to kQwenImage21MaxRefs images, already resized
     *     (check_edit_image).
     * @param op The backend ops the tower runs on (a remote encoder
     *     ignores it).
     * @throws std::invalid_argument on a bad image or without the tower,
     *     std::runtime_error when a remote encoder fails.
     */
    virtual QwenImage21EditRows encode_edit(
        std::string_view prompt, std::span<const Rgb8> images,
        const backend::Ops& op) const = 0;
};

/** The text encoder in this process, from its qwen3vl GGUF (which must
 *  outlive it), with the vision tower when the GGUF has it. */
class LocalQwenImage21Encoder final : public QwenImage21TextEncoder {
  public:
    /** @throws gguf::Error on another arch, or a tower of another
     *  width or patch size. */
    explicit LocalQwenImage21Encoder(const gguf::GgufFile& g);

    std::uint32_t n_embd() const override;
    bool has_vision() const override { return vision_ != nullptr; }
    std::vector<float> encode(std::string_view prompt) const override;
    QwenImage21EditRows encode_edit(std::string_view prompt,
                                    std::span<const Rgb8> images,
                                    const backend::Ops& op) const override;

    /**
     * As encode, refusing a prompt of more than max_rows rows after it
     * is tokenized and before any layer runs.
     *
     * @throws std::invalid_argument naming the row count and the limit.
     */
    std::vector<float> encode(std::string_view prompt,
                              std::uint32_t max_rows) const;

    /** As encode_edit, refusing more than max_rows rows after the
     *  prompt is tokenized, before the tower or a layer runs. */
    QwenImage21EditRows encode_edit(std::string_view prompt,
                                    std::span<const Rgb8> images,
                                    const backend::Ops& op,
                                    std::uint32_t max_rows) const;

    /** @returns The layer count. */
    std::uint32_t n_layers() const;

  private:
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
    std::unique_ptr<Qwen3Vision> vision_;  ///< null without a tower
};

}  // namespace locus::image
