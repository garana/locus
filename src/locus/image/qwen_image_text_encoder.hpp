#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/qwen_vision.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::image {

/** A vision tower image's side unit: patch 14 x merge 2. */
inline constexpr std::uint32_t kQwenEditUnit = 28;
/** smart_resize's max_pixels: the largest vision tower image. */
inline constexpr std::uint64_t kQwenEditMaxPixels = 12845056;

/**
 * @throws std::invalid_argument unless h and w are multiples of
 *     kQwenEditUnit over 0 with at most kQwenEditMaxPixels pixels (in
 *     u64), the images qwen_edit_reference gives the vision tower.
 */
void check_qwen_edit_image(std::uint32_t h, std::uint32_t w);

/** An edit's conditioning rows: the prompt's, and the negative
 *  prompt's (empty when none was given). */
struct QwenEditRows {
    std::vector<float> pos, neg;
    std::uint32_t n_pos = 0, n_neg = 0;
};

/**
 * Qwen-Image's text encoder (Qwen2.5-VL), for text to image and, with
 * the vision tower, for Qwen-Image-Edit (plain and Plus): prompt text
 * in, rows of n_embd floats out. Local or remote (i#1626).
 */
class QwenImageTextEncoder {
  public:
    virtual ~QwenImageTextEncoder() = default;

    /** @returns The width of a row (3584). */
    virtual std::uint32_t n_embd() const = 0;
    /** @returns Whether encode_edit works (the vision tower is there). */
    virtual bool has_vision() const = 0;

    /**
     * The text-to-image rows: the template's states with its system part
     * dropped, at most max_rows kept (the pipeline's cut).
     *
     * @throws std::invalid_argument on a bad prompt.
     */
    virtual std::vector<float> encode(const std::string& prompt,
                                      std::uint32_t max_rows) const = 0;

    /**
     * An edit's rows: the vision tower once over image (the reference's
     * text_image, check_qwen_edit_image's sizes), then the edit template
     * for the prompt and, when given, the negative prompt.
     *
     * @param plus QwenImageEditPlusPipeline's template.
     * @param op The backend ops for the vision tower (local only).
     * @throws std::invalid_argument on a bad request or with no vision
     *     tower.
     */
    virtual QwenEditRows encode_edit(
        const std::string& prompt,
        const std::optional<std::string>& negative, const Rgb8& image,
        bool plus, const backend::Ops& op) const = 0;
};

/** Qwen-Image's text encoder from its GGUFs, in this process. */
class LocalQwenImageEncoder final : public QwenImageTextEncoder {
  public:
    /**
     * @param lm The qwen2vl language model.
     * @param vision The clip vision tower (mmproj), or nullptr.
     * @param tok The GGUF whose tokenizer to use (lm, but for tests).
     * @throws gguf::Error on a wrong arch or a tower of another width.
     */
    LocalQwenImageEncoder(const gguf::GgufFile& lm,
                          const gguf::GgufFile* vision,
                          const gguf::GgufFile& tok);

    std::uint32_t n_embd() const override { return lm_->hparams().n_embd; }
    /** @returns The language model's layers (for kTextInfo). */
    std::uint32_t n_layers() const { return lm_->hparams().n_layers; }
    bool has_vision() const override { return vision_ != nullptr; }
    std::vector<float> encode(const std::string& prompt,
                              std::uint32_t max_rows) const override;
    QwenEditRows encode_edit(const std::string& prompt,
                             const std::optional<std::string>& negative,
                             const Rgb8& image, bool plus,
                             const backend::Ops& op) const override;
    /**
     * encode_edit that refuses, after tokenizing and before the vision
     * tower or a layer runs, an edit of more than max_rows rows in all.
     */
    QwenEditRows encode_edit(const std::string& prompt,
                             const std::optional<std::string>& negative,
                             const Rgb8& image, bool plus,
                             const backend::Ops& op,
                             std::uint32_t max_rows) const;

  private:
    std::unique_ptr<tok::Tokenizer> tok_;
    std::unique_ptr<model::TransformerModel> lm_;
    std::unique_ptr<QwenVision> vision_;
};

}  // namespace locus::image
