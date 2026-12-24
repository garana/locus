#include "locus/image/qwen_image_21_text_encoder.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

#include "locus/image/qwen_image_21_text.hpp"

namespace locus::image {

namespace {

std::string too_long(std::size_t rows, std::uint32_t max_rows) {
    return "qwen image 21: a prompt of " + std::to_string(rows) +
           " rows, past the limit of " + std::to_string(max_rows);
}

/** Refuses a prompt over kQwenImage21MaxPromptBytes, before the
 *  tokenizer runs. */
void check_prompt_bytes(std::string_view prompt) {
    if (prompt.size() > kQwenImage21MaxPromptBytes) {
        throw std::invalid_argument("qwen image 21: a prompt over 1 MiB");
    }
}

/** One row per id after the system part (embed's rows). */
std::size_t rows_of(const qwen_image_21_text::Prompt& p) {
    return p.ids.size() > p.drop ? p.ids.size() - p.drop : 0;
}

}  // namespace

void check_edit_image(std::uint32_t h, std::uint32_t w) {
    if (h < kQwenImage21EditUnit || w < kQwenImage21EditUnit ||
        h % kQwenImage21EditUnit != 0 || w % kQwenImage21EditUnit != 0 ||
        std::uint64_t{h} * w < std::uint64_t{65536}) {
        throw std::invalid_argument(
            "qwen image 21: an edit image needs sides that are multiples "
            "of 32 and at least 65536 pixels");
    }
}

LocalQwenImage21Encoder::LocalQwenImage21Encoder(const gguf::GgufFile& g) {
    if (g.get_string("general.architecture") != "qwen3vl") {
        throw gguf::Error("qwen image 21: the text GGUF is not a qwen3vl");
    }
    tok_ = tok::tokenizer_from_gguf(g);
    lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(g));
    // Edits (i#1528) need the vision tower in the text GGUF.
    if (Qwen3Vision::present(g)) {
        vision_ = std::make_unique<Qwen3Vision>(Qwen3Vision::load(g));
        if (vision_->out_dim() != lm_->hparams().n_embd) {
            throw gguf::Error(
                "qwen image 21: the vision tower's width is not the text "
                "encoder's");
        }
        if (vision_->patch_size() * vision_->merge_size() !=
            kQwenImage21EditUnit) {
            throw gguf::Error(
                "qwen image 21: the vision tower's merged patch is not "
                "32 pixels");
        }
    }
}

std::uint32_t LocalQwenImage21Encoder::n_embd() const {
    return lm_->hparams().n_embd;
}

std::uint32_t LocalQwenImage21Encoder::n_layers() const {
    return lm_->hparams().n_layers;
}

std::vector<float> LocalQwenImage21Encoder::encode(
    std::string_view prompt) const {
    return encode(prompt, kQwenImage21MaxTextRows);
}

std::vector<float> LocalQwenImage21Encoder::encode(
    std::string_view prompt, std::uint32_t max_rows) const {
    namespace qt = qwen_image_21_text;
    check_prompt_bytes(prompt);
    const auto ids = qt::prompt_ids(*tok_, prompt);
    if (rows_of(ids) > max_rows) {
        throw std::invalid_argument(too_long(rows_of(ids), max_rows));
    }
    return qt::embed(*lm_, ids);
}

QwenImage21EditRows LocalQwenImage21Encoder::encode_edit(
    std::string_view prompt, std::span<const Rgb8> images,
    const backend::Ops& op) const {
    return encode_edit(prompt, images, op, kQwenImage21MaxEditRows);
}

QwenImage21EditRows LocalQwenImage21Encoder::encode_edit(
    std::string_view prompt, std::span<const Rgb8> images,
    const backend::Ops& op, std::uint32_t max_rows) const {
    if (vision_ == nullptr) {
        throw std::invalid_argument(
            "qwen image 21: edits need the vision tower in the text GGUF");
    }
    if (images.empty() || images.size() > kQwenImage21MaxRefs) {
        throw std::invalid_argument(
            "qwen image 21: an edit takes 1 to 10 images");
    }
    namespace qt = qwen_image_21_text;
    std::vector<qt::Grid> merged;
    for (const Rgb8& img : images) {
        check_edit_image(img.h, img.w);
        if (img.rgb.size() != std::size_t{img.h} * img.w * 3) {
            throw std::invalid_argument(
                "qwen image 21: an edit image's bytes are not h x w x 3");
        }
        merged.push_back(
            {img.h / kQwenImage21EditUnit, img.w / kQwenImage21EditUnit});
    }
    // The row count is known from the grids and the ids: refuse before
    // the tower runs.
    check_prompt_bytes(prompt);
    const auto prompt_ids = qt::prompt_ids_edit(*tok_, prompt, merged);
    if (rows_of(prompt_ids) > max_rows) {
        throw std::invalid_argument(too_long(rows_of(prompt_ids), max_rows));
    }
    // The tower's tokens image by image; each deepstack layer likewise.
    const std::uint32_t unit = vision_->patch_size();
    std::vector<Qwen3Vision::Encoded> enc;
    for (const Rgb8& img : images) {
        enc.push_back(vision_->encode(vision_->patches(img.rgb, img.h, img.w),
                                      img.h / unit, img.w / unit, op));
    }
    std::vector<float> embeds, deepstack;
    for (const auto& e : enc) {
        embeds.insert(embeds.end(), e.embeds.begin(), e.embeds.end());
    }
    for (std::size_t l = 0; l < enc.front().deepstack.size(); ++l) {
        for (const auto& e : enc) {
            deepstack.insert(deepstack.end(), e.deepstack[l].begin(),
                             e.deepstack[l].end());
        }
    }
    QwenImage21EditRows out;
    out.rows = qt::embed_edit(*lm_, prompt_ids, embeds, deepstack);
    for (const std::uint32_t row : prompt_ids.image_rows) {
        out.pads.push_back(static_cast<std::uint32_t>(row - prompt_ids.drop));
    }
    return out;
}

}  // namespace locus::image
