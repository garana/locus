#include "locus/image/ideogram46_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "locus/image/pixart_pipeline.hpp"

namespace locus::image {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

/** IMAGE_POSITION_OFFSET: image positions never meet text ones. */
constexpr std::int32_t kImageOffset = 65536;

}  // namespace

std::unique_ptr<Ideogram46Pipeline> Ideogram46Pipeline::from_parts(
    const gguf::GgufFile& text, const gguf::GgufFile& dit,
    const gguf::GgufFile& vae) {
    auto p = std::unique_ptr<Ideogram46Pipeline>(new Ideogram46Pipeline());
    p->tok_ = tok::tokenizer_from_gguf(text);
    p->lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(text));
    p->dit_ = std::make_unique<Ideogram46Dit>(Ideogram46Dit::load(dit));
    p->sampler_ = Ideogram46Sampler::load(dit);
    p->vae_ = std::make_unique<SdVaeDecoder>(SdVaeDecoder::load(vae));
    if (p->dit_->context_width() %
            static_cast<std::uint32_t>(p->lm_->hparams().n_embd) !=
        0) {
        throw gguf::Error(
            "ideogram46: the DiT's text width is not a whole number of the "
            "text encoder's hidden states");
    }
    if (!p->vae_->has_latent_bn() ||
        4 * p->vae_->latent_channels() != p->dit_->channels() ||
        p->vae_->upscale() != 8) {
        throw gguf::Error(
            "ideogram46: the VAE (8x, with its latent batch norm) does not "
            "fit the DiT's channels");
    }
    return p;
}

std::unique_ptr<Ideogram46Pipeline> Ideogram46Pipeline::load_dir(
    const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file() && e.path().extension() == ".gguf") {
            paths.push_back(e.path());
        }
    }
    if (ec) {
        throw gguf::Error("ideogram46: cannot list " + dir + ": " +
                          ec.message());
    }
    std::sort(paths.begin(), paths.end());
    std::vector<std::unique_ptr<gguf::GgufFile>> files;
    std::vector<std::string> used;
    const gguf::GgufFile *text = nullptr, *dit = nullptr, *vae = nullptr;
    for (const auto& path : paths) {
        auto g = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(path.string()));
        const auto arch = g->get_string("general.architecture");
        const gguf::GgufFile** slot = nullptr;
        if (arch == "qwen3vl") {
            slot = &text;
        } else if (arch == "ideogram46") {
            slot = &dit;
        } else if (arch == "autoencoder_kl") {
            slot = &vae;
        } else {
            continue;  // not a part of the pipeline
        }
        if (*slot != nullptr) {
            throw gguf::Error("ideogram46: two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        *slot = g.get();
        files.push_back(std::move(g));
        used.push_back(path.string());
    }
    if (text == nullptr || dit == nullptr || vae == nullptr) {
        throw gguf::Error(
            "ideogram46: " + dir +
            " needs a qwen3vl, an ideogram46 and an autoencoder_kl GGUF "
            "(scripts/image/convert-ideogram46.py)");
    }
    auto p = from_parts(*text, *dit, *vae);
    p->files_ = std::move(files);
    p->paths_ = std::move(used);
    return p;
}

void Ideogram46Pipeline::validate(const Request& req) {
    const std::uint32_t w = req.width, h = req.height;
    if (w % 16 != 0 || h % 16 != 0) {
        throw std::invalid_argument(
            "ideogram46: width and height must be multiples of 16");
    }
    const std::uint32_t lo = std::min(w, h), hi = std::max(w, h);
    if (lo < kMinSide || hi > kMaxSide ||
        std::uint64_t{w} * h > std::uint64_t{4096} * 4096 ||
        hi > kMaxAspect * lo) {
        throw std::invalid_argument(
            "ideogram46: each side from 256 to 8192 pixels, at most "
            "4096 x 4096 pixels and an aspect ratio up to 6");
    }
    if (!SdVaeDecoder::latent_fits(h / 8, w / 8)) {
        throw std::invalid_argument(
            "ideogram46: the image is past the VAE's decode limit "
            "(1024 x 1024 pixels of area, 2048 a side)");
    }
    if (req.steps > 100) {
        throw std::invalid_argument("ideogram46: at most 100 steps");
    }
}

std::vector<float> Ideogram46Pipeline::generate_from(
    std::span<const float> noise, const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    validate(req);
    const std::uint32_t gh = req.height / 16, gw = req.width / 16;
    const std::uint32_t n_img = gh * gw, ch = channels();
    if (noise.size() != std::size_t{n_img} * ch) {
        throw std::invalid_argument("ideogram46: noise size");
    }
    const auto E = static_cast<std::uint32_t>(lm_->hparams().n_embd);
    if (req.text_taps.empty() ||
        req.text_taps.size() * E != dit_->context_width()) {
        throw std::invalid_argument(
            "ideogram46: the text taps must give the DiT's text width");
    }

    auto t0 = std::chrono::steady_clock::now();
    // No reference image: the chat turn ends with the assistant's turn.
    const auto ids = ideogram46_text::prompt_ids(*tok_, req.prompt, true);
    if (ids.size() > kMaxTextTokens) {
        throw std::invalid_argument("ideogram46: the prompt is over 2048 "
                                    "tokens");
    }
    const auto n_txt = static_cast<std::uint32_t>(ids.size());
    const auto text = ideogram46_text::embed(*lm_, ids, req.text_taps);
    // _build_inputs: text (l, l, l), then the image grid (0, h, w),
    // every axis offset by IMAGE_POSITION_OFFSET.
    std::vector<std::int32_t> pos;
    pos.reserve(std::size_t{n_txt + n_img} * 3);
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(n_txt); ++l) {
        pos.insert(pos.end(), {l, l, l});
    }
    for (std::int32_t r = 0; r < static_cast<std::int32_t>(gh); ++r) {
        for (std::int32_t c = 0; c < static_cast<std::int32_t>(gw); ++c) {
            pos.insert(pos.end(), {kImageOffset, kImageOffset + r,
                                   kImageOffset + c});
        }
    }
    if (timing != nullptr) timing->encode = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    const auto times = sampler_.times(req.steps, req.height, req.width);
    std::vector<float> z(noise.begin(), noise.end());
    const bool done = Ideogram46Sampler::run(
        z, times, [&](const std::vector<float>& zz, float t) {
            if (alive && !alive()) return std::vector<float>{};
            return dit_->forward(text, n_txt, {}, 0, zz, n_img, pos, t, op);
        });
    if (!done) return {};
    if (timing != nullptr) timing->denoise = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    auto img = vae_->decode_packed(z, gh, gw, op,
                                   SdVaeDecoder::PatchOrder::kPatchMajor);
    if (timing != nullptr) timing->decode = ms_since(t0);
    return img;
}

std::vector<std::uint8_t> Ideogram46Pipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    validate(req);
    const std::uint32_t n_img = (req.height / 16) * (req.width / 16);
    // torch.randn(B, n_img, latent_dim): token-major already.
    const auto noise = PixArtPipeline::normal_latent(
        req.seed, std::size_t{n_img} * channels());
    const auto img = generate_from(noise, req, op, alive, timing);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

}  // namespace locus::image
