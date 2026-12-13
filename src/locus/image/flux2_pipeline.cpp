#include "locus/image/flux2_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/image/flux2_text.hpp"
#include "locus/image/flux_sampler.hpp"
#include "locus/image/pixart_pipeline.hpp"

namespace locus::image {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

}  // namespace

std::unique_ptr<Flux2Pipeline> Flux2Pipeline::from_parts(
    const gguf::GgufFile& text, const gguf::GgufFile& dit,
    const gguf::GgufFile& vae) {
    auto p = std::unique_ptr<Flux2Pipeline>(new Flux2Pipeline());
    p->tok_ = tok::tokenizer_from_gguf(text);
    p->lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(text));
    p->dit_ = std::make_unique<Flux2Dit>(Flux2Dit::load(dit));
    p->vae_ = std::make_unique<SdVaeDecoder>(SdVaeDecoder::load(vae));
    const auto pad = text.get_uint("tokenizer.ggml.padding_token_id");
    if (!pad) {
        throw gguf::Error("flux2: the text encoder GGUF has no pad token");
    }
    p->pad_ = static_cast<tok::TokenId>(*pad);
    if (p->dit_->text_width() !=
        std::size(flux2_text::kTaps) * p->lm_->hparams().n_embd) {
        throw gguf::Error(
            "flux2: the text encoder's width does not fit the DiT's text "
            "width (three taps of n_embd)");
    }
    if (!p->vae_->has_latent_bn() ||
        4 * p->vae_->latent_channels() != p->dit_->channels()) {
        throw gguf::Error(
            "flux2: the VAE (with its latent batch norm) does not fit the "
            "DiT's channels");
    }
    return p;
}

std::unique_ptr<Flux2Pipeline> Flux2Pipeline::load_dir(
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
        throw gguf::Error("flux2: cannot list " + dir + ": " + ec.message());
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
        if (arch == "qwen3") {
            slot = &text;
        } else if (arch == "flux2") {
            slot = &dit;
        } else if (arch == "autoencoder_kl") {
            slot = &vae;
        } else {
            continue;  // not a part of the pipeline
        }
        if (*slot != nullptr) {
            throw gguf::Error("flux2: two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        *slot = g.get();
        files.push_back(std::move(g));
        used.push_back(path.string());
    }
    if (text == nullptr || dit == nullptr || vae == nullptr) {
        throw gguf::Error(
            "flux2: " + dir +
            " needs a qwen3, a flux2 and an autoencoder_kl GGUF "
            "(scripts/image/convert-flux2.py)");
    }
    auto p = from_parts(*text, *dit, *vae);
    p->files_ = std::move(files);
    p->paths_ = std::move(used);
    return p;
}

std::vector<float> Flux2Pipeline::generate_from(
    std::span<const float> noise, const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    if (req.width == 0 || req.height == 0 || req.width % 16 != 0 ||
        req.height % 16 != 0 || req.steps == 0 || req.steps > 100) {
        throw std::invalid_argument(
            "flux2: width and height multiples of 16, 1 to 100 steps");
    }
    const std::uint32_t hp = req.height / 16, wp = req.width / 16;
    const std::uint32_t n_img = hp * wp, ch = channels();
    if (noise.size() != std::size_t{n_img} * ch) {
        throw std::invalid_argument("flux2: noise size");
    }
    if (req.text_taps.empty() ||
        req.text_taps.size() * lm_->hparams().n_embd !=
            dit_->text_width() ||
        req.max_sequence_length < 2) {
        throw std::invalid_argument(
            "flux2: the text taps must give the DiT's text width, and "
            "max_sequence_length be 2 or more");
    }
    auto t0 = std::chrono::steady_clock::now();
    const std::uint32_t n_txt = req.max_sequence_length;
    const auto ids = flux2_text::prompt_ids(*tok_, req.prompt, n_txt);
    const auto text =
        flux2_text::embed(*lm_, ids, pad_, n_txt, req.text_taps);
    std::vector<float> txt_ids(std::size_t{n_txt} * 4, 0.0f);
    for (std::uint32_t l = 0; l < n_txt; ++l) {
        txt_ids[std::size_t{l} * 4 + 3] = static_cast<float>(l);
    }
    std::vector<float> img_ids(std::size_t{n_img} * 4, 0.0f);
    for (std::uint32_t r = 0; r < hp; ++r) {
        for (std::uint32_t c = 0; c < wp; ++c) {
            const std::size_t k = (std::size_t{r} * wp + c) * 4;
            img_ids[k + 1] = static_cast<float>(r);
            img_ids[k + 2] = static_cast<float>(c);
        }
    }
    if (timing != nullptr) timing->encode = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    const auto sig = FluxSampler::dynamic_sigmas(
        req.steps, FluxSampler::empirical_mu(n_img, req.steps));
    std::vector<float> x(noise.begin(), noise.end());
    for (std::uint32_t i = 0; i < req.steps; ++i) {
        if (alive && !alive()) return {};
        const auto v = dit_->forward(x, img_ids, n_img, text, txt_ids, n_txt,
                                     FluxSampler::model_sigma(sig[i]), 0.0f,
                                     op);
        FluxSampler::step(x, v, sig[i], sig[i + 1]);
    }
    if (timing != nullptr) timing->denoise = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    auto img = vae_->decode_packed(x, hp, wp, op);
    if (timing != nullptr) timing->decode = ms_since(t0);
    return img;
}

std::vector<std::uint8_t> Flux2Pipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    if (req.width % 16 != 0 || req.height % 16 != 0 || req.width == 0 ||
        req.height == 0) {
        throw std::invalid_argument("flux2: width and height multiples of 16");
    }
    const std::uint32_t hp = req.height / 16, wp = req.width / 16;
    const std::uint32_t n_img = hp * wp, ch = channels();
    // prepare_latents' randn [ch][hp][wp], then _pack_latents: token
    // (r, c) holds every channel at (r, c).
    const auto chw = PixArtPipeline::normal_latent(req.seed,
                                                   std::size_t{n_img} * ch);
    std::vector<float> noise(chw.size());
    for (std::uint32_t c = 0; c < ch; ++c) {
        for (std::uint32_t t = 0; t < n_img; ++t) {
            noise[std::size_t{t} * ch + c] = chw[std::size_t{c} * n_img + t];
        }
    }
    const auto img = generate_from(noise, req, op, alive, timing);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

}  // namespace locus::image
