#include "locus/image/qwen_image_text_encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "locus/image/qwen_edit_text.hpp"
#include "locus/image/qwen_image_pipeline.hpp"

namespace locus::image {

void check_qwen_edit_image(std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0 || h % kQwenEditUnit != 0 ||
        w % kQwenEditUnit != 0 ||
        std::uint64_t{h} * w > kQwenEditMaxPixels) {
        throw std::invalid_argument(
            "qwen edit: the vision tower's image needs sides that are "
            "multiples of 28, at most 12845056 pixels");
    }
}

LocalQwenImageEncoder::LocalQwenImageEncoder(const gguf::GgufFile& lm,
                                             const gguf::GgufFile* vision,
                                             const gguf::GgufFile& tok) {
    if (lm.get_string("general.architecture") != "qwen2vl") {
        throw gguf::Error("qwen image: the text encoder is not a qwen2vl");
    }
    tok_ = tok::tokenizer_from_gguf(tok);
    lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(lm));
    if (vision != nullptr) {
        vision_ = std::make_unique<QwenVision>(QwenVision::load(*vision));
        if (vision_->out_dim() != lm_->hparams().n_embd) {
            throw gguf::Error(
                "qwen edit: the vision tower and the language model's "
                "width do not match");
        }
    }
}

std::vector<float> LocalQwenImageEncoder::encode(
    const std::string& prompt, std::uint32_t max_rows) const {
    const auto ids = qwen_image_prompt(*tok_, prompt);
    return qwen_image_text_embeds(*lm_, ids, kImageDropTokens, max_rows);
}

QwenEditRows LocalQwenImageEncoder::encode_edit(
    const std::string& prompt, const std::optional<std::string>& negative,
    const Rgb8& image, bool plus, const backend::Ops& op) const {
    return encode_edit(prompt, negative, image, plus, op,
                       std::numeric_limits<std::uint32_t>::max());
}

QwenEditRows LocalQwenImageEncoder::encode_edit(
    const std::string& prompt, const std::optional<std::string>& negative,
    const Rgb8& image, bool plus, const backend::Ops& op,
    std::uint32_t max_rows) const {
    if (!vision_) {
        throw std::invalid_argument(
            "qwen edit: this text encoder has no vision tower");
    }
    const std::uint32_t ps = vision_->patch_size();
    const std::uint32_t unit = ps * vision_->merge_size();
    if (image.h == 0 || image.w == 0 || image.h % unit != 0 ||
        image.w % unit != 0) {
        throw std::invalid_argument(
            "qwen edit: the vision tower's image sides are not multiples "
            "of " +
            std::to_string(unit));
    }
    // Both prompts first, so an edit past max_rows is refused before
    // the vision tower or a layer runs.
    const std::uint32_t n_image = (image.h / unit) * (image.w / unit);
    const auto p = qwen_edit_prompt(*tok_, prompt, n_image, plus);
    std::optional<EditPrompt> q;
    if (negative) q = qwen_edit_prompt(*tok_, *negative, n_image, plus);
    if (p.ids.size() <= kEditDropTokens ||
        (q && q->ids.size() <= kEditDropTokens)) {
        throw std::invalid_argument("qwen edit: the prompt is too short");
    }
    QwenEditRows out;
    out.n_pos = static_cast<std::uint32_t>(p.ids.size() - kEditDropTokens);
    out.n_neg =
        q ? static_cast<std::uint32_t>(q->ids.size() - kEditDropTokens) : 0;
    if (std::uint64_t{out.n_pos} + out.n_neg > max_rows) {
        throw std::invalid_argument(
            "qwen edit: an edit of " +
            std::to_string(std::uint64_t{out.n_pos} + out.n_neg) +
            " rows, past the limit of " + std::to_string(max_rows));
    }
    // The vision tower once, for the prompt and the negative prompt
    // alike (i#671).
    const auto patches = vision_->patches(image.rgb, image.h, image.w);
    const auto ref = qwen_edit_image_rows(*lm_, *vision_, patches,
                                          image.h / ps, image.w / ps, op);
    out.pos = qwen_edit_text_embeds(*lm_, ref.rows, p.ids, p.image_at,
                                    ref.grid_h, ref.grid_w, kEditDropTokens);
    if (q) {
        out.neg =
            qwen_edit_text_embeds(*lm_, ref.rows, q->ids, q->image_at,
                                  ref.grid_h, ref.grid_w, kEditDropTokens);
    }
    return out;
}

}  // namespace locus::image
