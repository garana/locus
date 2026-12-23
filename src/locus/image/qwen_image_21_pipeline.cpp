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
    auto local = std::make_unique<LocalQwenImage21Encoder>(text);
    const std::uint32_t width = local->n_embd();
    auto p = from_parts(std::move(local), dit, vae);
    // Edits (i#1528) need the vision tower in the text GGUF.
    if (Qwen3Vision::present(text)) {
        p->vision_ = std::make_unique<Qwen3Vision>(Qwen3Vision::load(text));
        if (p->vision_->out_dim() != width) {
            throw gguf::Error(
                "qwen image 21: the vision tower's width is not the text "
                "encoder's");
        }
    }
    return p;
}

std::unique_ptr<QwenImage21Pipeline> QwenImage21Pipeline::from_parts(
    std::unique_ptr<QwenImage21TextEncoder> encoder,
    const gguf::GgufFile& dit, const gguf::GgufFile& vae) {
    if (!encoder) {
        throw gguf::Error("qwen image 21: no text encoder");
    }
    std::unique_ptr<QwenImage21Pipeline> p(new QwenImage21Pipeline());
    p->enc_ = std::move(encoder);
    p->dit_ = std::make_unique<QwenImage21Dit>(QwenImage21Dit::load(dit));
    p->sampler_ = std::make_unique<QwenImageSampler>(
        QwenImageSampler::load(dit, "qwen_image_21.sampler."));
    p->vae_ = std::make_unique<QwenVae>(QwenVae::load(vae));
    // The same check for a local and a remote encoder (i#1626).
    if (p->enc_->n_embd() != p->dit_->context_dim()) {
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
    const std::string& dir, std::unique_ptr<QwenImage21TextEncoder> encoder) {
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
            if (encoder) {
                continue;  // the remote encoder's; g closes here
            }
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
    if ((text == nullptr && !encoder) || dit == nullptr || vae == nullptr) {
        throw gguf::Error("qwen image 21: " + dir +
                          (encoder ? " needs a qwen_image_21 and a "
                                     "qwen_image_vae GGUF"
                                   : " needs a qwen3vl, a qwen_image_21 and "
                                     "a qwen_image_vae GGUF") +
                          " (scripts/image/convert-qwen-image-21.py)");
    }
    auto p = encoder ? from_parts(std::move(encoder), *dit, *vae)
                     : from_parts(*text, *dit, *vae);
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
    const auto text = enc_->encode(r.prompt);
    const auto n_text =
        static_cast<std::uint32_t>(text.size() / dit_->context_dim());
    return denoise(dit_->prefill(text, n_text, op), noise, r, op, alive);
}

std::vector<float> QwenImage21Pipeline::denoise(
    const QwenImage21Dit::Prefix& prefix, std::span<const float> noise,
    const Request& r, const backend::Ops& op,
    const std::function<bool()>& alive) const {
    const std::uint32_t gh = r.height / 16, gw = r.width / 16, n = gh * gw;
    const std::uint32_t ch = dit_->channels();
    // A stored schedule (Turbo's sample_sigmas) fixes the step count.
    const auto sig = sampler_->sigmas(r.steps, n);
    const auto steps = static_cast<std::uint32_t>(sig.size() - 1);
    std::vector<float> x(noise.begin(), noise.end()), v(x.size());
    for (std::uint32_t i = 0; i < steps; ++i) {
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

std::vector<float> QwenImage21Pipeline::start_noise(const Request& r) const {
    const std::uint32_t n = (r.height / 16) * (r.width / 16);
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
    return noise;
}

std::vector<std::uint8_t> QwenImage21Pipeline::generate(
    const Request& r, const backend::Ops& op,
    const std::function<bool()>& alive) const {
    validate(r);
    const auto img = generate_from(start_noise(r), r, op, alive);
    if (img.empty()) return {};
    return to_rgb(img, r.height, r.width);
}

std::pair<std::uint32_t, std::uint32_t> QwenImage21Pipeline::dimensions(
    double area, double ratio) {
    const double width = std::sqrt(area * ratio);
    const double height = width / ratio;
    return {static_cast<std::uint32_t>(std::nearbyint(width / 32)) * 32,
            static_cast<std::uint32_t>(std::nearbyint(height / 32)) * 32};
}

std::vector<float> QwenImage21Pipeline::edit_from(
    std::span<const float> noise, const Request& r, std::span<const Rgb8> refs,
    std::uint32_t resolution, const backend::Ops& op,
    const std::function<bool()>& alive) const {
    validate(r);
    if (vision_ == nullptr) {
        throw std::invalid_argument(
            "qwen image 21: edits need the vision tower in the text GGUF");
    }
    if (refs.empty() || refs.size() > 10 || resolution < 64 ||
        resolution > 2048) {
        throw std::invalid_argument(
            "qwen image 21: an edit takes 1 to 10 images and a resolution "
            "from 64 to 2048");
    }
    const std::uint32_t n = (r.height / 16) * (r.width / 16);
    const std::uint32_t ch = dit_->channels();
    if (noise.size() != std::size_t{n} * ch) {
        throw std::invalid_argument(
            "qwen image 21: need (h / 16) (w / 16) tokens of 64");
    }
    namespace qt = qwen_image_21_text;
    std::vector<qt::Grid> merged;
    std::vector<QwenImage21Dit::Grid> lat_grids;
    std::vector<float> latents, embeds;
    std::vector<Qwen3Vision::Encoded> enc;
    const double area = static_cast<double>(resolution) * resolution;
    for (const Rgb8& ref : refs) {
        if (ref.w == 0 || ref.h == 0) {
            throw std::invalid_argument("qwen image 21: an empty image");
        }
        const auto [iw, ih] = dimensions(
            area, static_cast<double>(ref.w) / static_cast<double>(ref.h));
        if (iw < 32 || ih < 32 ||
            std::uint64_t{iw} * ih < std::uint64_t{65536}) {
            throw std::invalid_argument(
                "qwen image 21: a reference image is too thin for the "
                "vision tower");
        }
        // The reference ran under Pillow 13 (the qwen21 lock, i#1553).
        const Rgb8 img = resize_lanczos(ref, iw, ih, Pillow::v13);
        // The VAE's RGBA input: x / 255 * 2 - 1, alpha 1 (opaque).
        const std::size_t plane = std::size_t{ih} * iw;
        std::vector<float> chw(4 * plane, 1.0f);
        for (std::size_t px = 0; px < plane; ++px) {
            for (std::size_t c = 0; c < 3; ++c) {
                chw[c * plane + px] =
                    static_cast<float>(img.rgb[px * 3 + c]) / 255.0f * 2.0f -
                    1.0f;
            }
        }
        auto z = vae_->encode(chw, ih, iw, op);
        vae_->normalize(z);
        const std::uint32_t lh = ih / 16, lw = iw / 16, ln = lh * lw;
        const std::size_t at = latents.size();
        latents.resize(at + std::size_t{ln} * ch);
        for (std::uint32_t t = 0; t < ln; ++t) {
            for (std::uint32_t c = 0; c < ch; ++c) {
                latents[at + std::size_t{t} * ch + c] =
                    z[std::size_t{c} * ln + t];
            }
        }
        lat_grids.push_back({lh, lw});
        const std::uint32_t unit = vision_->patch_size();
        enc.push_back(vision_->encode(vision_->patches(img.rgb, ih, iw),
                                      ih / unit, iw / unit, op));
        merged.push_back({ih / unit / vision_->merge_size(),
                          iw / unit / vision_->merge_size()});
    }
    // The tower's tokens image by image; each deepstack layer likewise.
    std::vector<float> deepstack;
    for (const auto& e : enc) {
        embeds.insert(embeds.end(), e.embeds.begin(), e.embeds.end());
    }
    for (std::size_t l = 0; l < enc.front().deepstack.size(); ++l) {
        for (const auto& e : enc) {
            deepstack.insert(deepstack.end(), e.deepstack[l].begin(),
                             e.deepstack[l].end());
        }
    }
    // vision_ is set only with a local encoder (from_parts(text, ...)).
    const auto& local = dynamic_cast<const LocalQwenImage21Encoder&>(*enc_);
    const auto prompt =
        qt::prompt_ids_edit(local.tokenizer(), r.prompt, merged);
    const auto text = qt::embed_edit(local.lm(), prompt, embeds, deepstack);
    const auto n_text =
        static_cast<std::uint32_t>(text.size() / dit_->context_dim());
    std::vector<std::uint32_t> pads;
    for (const std::uint32_t row : prompt.image_rows) {
        pads.push_back(static_cast<std::uint32_t>(row - prompt.drop));
    }
    const auto prefix =
        dit_->prefill_edit(text, n_text, pads, latents, lat_grids, op);
    return denoise(prefix, noise, r, op, alive);
}

std::vector<std::uint8_t> QwenImage21Pipeline::edit(
    const Request& r, std::span<const Rgb8> refs, std::uint32_t resolution,
    const backend::Ops& op, const std::function<bool()>& alive) const {
    validate(r);
    const auto img = edit_from(start_noise(r), r, refs, resolution, op, alive);
    if (img.empty()) return {};
    return to_rgb(img, r.height, r.width);
}

std::vector<std::uint8_t> QwenImage21Pipeline::to_rgb(
    std::span<const float> img, std::uint32_t h, std::uint32_t w) {
    // VaeImageProcessor.postprocess: (x / 2 + 0.5) clipped, x 255 and
    // rounded half to even (numpy_to_pil's np.round); RGB only.
    const std::size_t plane = std::size_t{h} * w;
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
