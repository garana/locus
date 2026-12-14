#include "locus/image/qwen_image_21_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/image/flux_sampler.hpp"
#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/qwen_image_21_text.hpp"

namespace locus::image {

std::unique_ptr<QwenImage21Pipeline> QwenImage21Pipeline::from_parts(
    const gguf::GgufFile& text, const gguf::GgufFile& dit,
    const gguf::GgufFile& vae) {
    std::unique_ptr<QwenImage21Pipeline> p(new QwenImage21Pipeline());
    p->tok_ = tok::tokenizer_from_gguf(text);
    p->lm_ = std::make_unique<model::TransformerModel>(
        model::TransformerModel::load(text));
    p->dit_ = std::make_unique<QwenImage21Dit>(QwenImage21Dit::load(dit));
    p->sampler_ = std::make_unique<QwenImageSampler>(
        QwenImageSampler::load(dit, "qwen_image_21.sampler."));
    p->vae_ = std::make_unique<QwenVae>(QwenVae::load(vae));
    if (p->lm_->hparams().n_embd != p->dit_->context_dim()) {
        throw gguf::Error(
            "qwen image 21: the text encoder's width is not the "
            "transformer's context_in_dim");
    }
    if (p->vae_->z_dim() != p->dit_->channels() || p->vae_->scale() != 16 ||
        p->vae_->out_channels() != 4) {
        throw gguf::Error(
            "qwen image 21: the VAE is not Qwen-Image 2.1's (64 latent "
            "channels, 16x, 4 image channels)");
    }
    return p;
}

std::unique_ptr<QwenImage21Pipeline> QwenImage21Pipeline::load_dir(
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
        throw gguf::Error("qwen image 21: cannot list " + dir + ": " +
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
        } else if (arch == "qwen_image_21") {
            slot = &dit;
        } else if (arch == "qwen_image_vae") {
            slot = &vae;
        } else {
            continue;  // not a part of the pipeline
        }
        if (*slot != nullptr) {
            throw gguf::Error("qwen image 21: two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        *slot = g.get();
        files.push_back(std::move(g));
        used.push_back(path.string());
    }
    if (text == nullptr || dit == nullptr || vae == nullptr) {
        throw gguf::Error("qwen image 21: " + dir +
                          " needs a qwen3vl, a qwen_image_21 and a "
                          "qwen_image_vae GGUF "
                          "(scripts/image/convert-qwen-image-21.py)");
    }
    auto p = from_parts(*text, *dit, *vae);
    p->owned_ = std::move(files);
    p->paths_ = std::move(used);
    return p;
}

void QwenImage21Pipeline::validate(const Request& r) {
    // The pipeline floors sides to multiples of 32 (2 x the VAE's 16):
    // the target's slots are 2 x 2 latent tokens.
    if (r.width < 64 || r.height < 64 || r.width > 2048 ||
        r.height > 2048 || r.width % 32 != 0 || r.height % 32 != 0) {
        throw std::invalid_argument(
            "qwen image 21: sides must be multiples of 32 from 64 to 2048");
    }
    if (r.steps < 2 || r.steps > 100) {
        throw std::invalid_argument("qwen image 21: steps from 2 to 100");
    }
}

std::vector<float> QwenImage21Pipeline::generate_from(
    std::span<const float> noise, const Request& r, const backend::Ops& op,
    const std::function<bool()>& alive) const {
    validate(r);
    const std::uint32_t gh = r.height / 16, gw = r.width / 16, n = gh * gw;
    const std::uint32_t ch = dit_->channels();
    if (noise.size() != std::size_t{n} * ch) {
        throw std::invalid_argument(
            "qwen image 21: need (h / 16) (w / 16) tokens of 64");
    }
    namespace qt = qwen_image_21_text;
    const auto prompt = qt::prompt_ids(*tok_, r.prompt);
    const auto text = qt::embed(*lm_, prompt);
    const auto n_text =
        static_cast<std::uint32_t>(text.size() / dit_->context_dim());
    const auto prefix = dit_->prefill(text, n_text, op);

    const auto sig = sampler_->sigmas(r.steps, n);
    std::vector<float> x(noise.begin(), noise.end()), v(x.size());
    for (std::uint32_t i = 0; i < r.steps; ++i) {
        if (alive && !alive()) return {};
        dit_->step(prefix, x, gh, gw, FluxSampler::model_sigma(sig[i]), op,
                   v);
        FluxSampler::step(x, v, sig[i], sig[i + 1]);
    }
    // _unpack_latents: tokens [h w][c] to [c][h][w]; then
    // latents * std + mean, and the VAE.
    std::vector<float> z(x.size());
    for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t c = 0; c < ch; ++c) {
            z[std::size_t{c} * n + t] = x[std::size_t{t} * ch + c];
        }
    }
    vae_->denormalize(z);
    return vae_->decode(z, gh, gw, op);
}

std::vector<std::uint8_t> QwenImage21Pipeline::generate(
    const Request& r, const backend::Ops& op,
    const std::function<bool()>& alive) const {
    validate(r);
    const std::uint32_t gh = r.height / 16, gw = r.width / 16, n = gh * gw;
    const std::uint32_t ch = dit_->channels();
    // randn((1, 1, 64, h, w)): channel-major, then packed to tokens.
    const auto raw = PixArtPipeline::normal_latent(r.seed,
                                                   std::size_t{n} * ch);
    std::vector<float> noise(raw.size());
    for (std::uint32_t c = 0; c < ch; ++c) {
        for (std::uint32_t t = 0; t < n; ++t) {
            noise[std::size_t{t} * ch + c] = raw[std::size_t{c} * n + t];
        }
    }
    const auto img = generate_from(noise, r, op, alive);
    if (img.empty()) return {};
    // VaeImageProcessor.postprocess: (x / 2 + 0.5) clipped, x 255 and
    // rounded half to even (numpy_to_pil's np.round); RGB only.
    const std::size_t plane = std::size_t{r.height} * r.width;
    std::vector<std::uint8_t> rgb(plane * 3);
    for (std::size_t px = 0; px < plane; ++px) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float y = std::clamp(img[c * plane + px] / 2.0f + 0.5f,
                                       0.0f, 1.0f);
            rgb[px * 3 + c] =
                static_cast<std::uint8_t>(std::nearbyint(y * 255.0f));
        }
    }
    return rgb;
}

}  // namespace locus::image
