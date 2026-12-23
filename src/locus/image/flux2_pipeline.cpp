#include "locus/image/flux2_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    return from_parts(std::make_unique<LocalTextEncoder>(text), dit, vae);
}

std::unique_ptr<Flux2Pipeline> Flux2Pipeline::from_parts(
    std::unique_ptr<Flux2TextEncoder> encoder, const gguf::GgufFile& dit,
    const gguf::GgufFile& vae) {
    if (!encoder) {
        throw gguf::Error("flux2: no text encoder");
    }
    auto p = std::unique_ptr<Flux2Pipeline>(new Flux2Pipeline());
    p->enc_ = std::move(encoder);
    p->dit_ = std::make_unique<Flux2Dit>(Flux2Dit::load(dit));
    p->vae_ = std::make_unique<SdVaeDecoder>(SdVaeDecoder::load(vae));
    // The same checks for a local and a remote encoder (i#1621): a
    // remote one's metadata came at connect.
    p->dev_ = p->enc_->is_dev();
    if (p->dev_ != p->dit_->guidance_embeds()) {
        throw gguf::Error(
            "flux2: dev's text encoder (llama) goes with dev's DiT (a "
            "guidance embedding), klein's (qwen3) with klein's");
    }
    if (p->dit_->text_width() !=
        std::size(flux2_text::kTaps) * p->enc_->n_embd()) {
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
    const std::string& dir, std::unique_ptr<Flux2TextEncoder> encoder) {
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
        if (arch == "qwen3" || arch == "llama") {
            if (encoder) {
                continue;  // the remote encoder's; g closes here
            }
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
    if ((text == nullptr && !encoder) || dit == nullptr || vae == nullptr) {
        throw gguf::Error(
            "flux2: " + dir +
            (encoder ? " needs a flux2 and an autoencoder_kl GGUF"
                     : " needs a qwen3 or llama, a flux2 and an "
                       "autoencoder_kl GGUF") +
            " (scripts/image/convert-flux2.py)");
    }
    auto p = encoder ? from_parts(std::move(encoder), *dit, *vae)
                     : from_parts(*text, *dit, *vae);
    p->files_ = std::move(files);
    p->paths_ = std::move(used);
    return p;
}

Flux2Pipeline::Reference Flux2Pipeline::prepare_reference(const Rgb8& img) {
    if (img.w < 64 || img.h < 64 ||
        std::max(static_cast<double>(img.w) / img.h,
                 static_cast<double>(img.h) / img.w) > 8.0) {
        throw std::invalid_argument(
            "flux2: reference images need sides of 64 or more and an "
            "aspect ratio up to 8");
    }
    Rgb8 src = img;
    constexpr double kArea = 1024.0 * 1024.0;
    const double area = static_cast<double>(img.w) * img.h;
    if (area > kArea) {
        // _resize_to_target_area: int() truncates, as in Python. The
        // reference runs in the qwen2511 lock, which pins Pillow 13.
        const double s = std::sqrt(kArea / area);
        src = resize_lanczos(img, static_cast<std::uint32_t>(img.w * s),
                             static_cast<std::uint32_t>(img.h * s),
                             Pillow::v13);
    }
    Reference r;
    r.w = src.w / 16 * 16;
    r.h = src.h / 16 * 16;
    // _resize_and_crop: a center crop, left and top floored.
    const std::uint32_t left = (src.w - r.w) / 2, top = (src.h - r.h) / 2;
    const std::size_t plane = std::size_t{r.w} * r.h;
    r.chw.resize(3 * plane);
    for (std::uint32_t y = 0; y < r.h; ++y) {
        for (std::uint32_t x = 0; x < r.w; ++x) {
            const std::size_t s =
                (std::size_t{top + y} * src.w + left + x) * 3;
            for (std::size_t c = 0; c < 3; ++c) {
                // pil_to_numpy then normalize, in float32.
                const float v = static_cast<float>(src.rgb[s + c]) / 255.0f;
                r.chw[c * plane + std::size_t{y} * r.w + x] = 2.0f * v - 1.0f;
            }
        }
    }
    return r;
}

std::vector<float> Flux2Pipeline::generate_from(
    std::span<const float> noise, const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    return edit_from(noise, req, {}, op, alive, timing);
}

std::vector<float> Flux2Pipeline::edit_from(
    std::span<const float> noise, const Request& req,
    std::span<const Reference> refs, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    if (!refs.empty() && !may_edit()) {
        throw std::invalid_argument(
            "flux2: edits need the VAE's encoder (convert-flux2.py "
            "--vae-out writes it)");
    }
    for (const auto& r : refs) {
        if (r.w == 0 || r.h == 0 || r.w % 16 != 0 || r.h % 16 != 0 ||
            r.chw.size() != std::size_t{3} * r.w * r.h) {
            throw std::invalid_argument("flux2: reference size");
        }
    }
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
    const std::span<const std::uint32_t> taps =
        !req.text_taps.empty()
            ? std::span<const std::uint32_t>(req.text_taps)
            : (dev_ ? std::span<const std::uint32_t>(flux2_text::kDevTaps)
                    : std::span<const std::uint32_t>(flux2_text::kTaps));
    if (taps.size() * enc_->n_embd() != dit_->text_width() ||
        req.max_sequence_length < 2) {
        throw std::invalid_argument(
            "flux2: the text taps must give the DiT's text width, and "
            "max_sequence_length be 2 or more");
    }
    auto t0 = std::chrono::steady_clock::now();
    const std::uint32_t n_txt = req.max_sequence_length;
    const auto text = enc_->encode(req.prompt, n_txt, taps);
    std::vector<float> txt_ids(std::size_t{n_txt} * 4, 0.0f);
    for (std::uint32_t l = 0; l < n_txt; ++l) {
        txt_ids[std::size_t{l} * 4 + 3] = static_cast<float>(l);
    }
    // The noise tokens' ids (0, row, column, 0), then each reference's
    // (prepare_image_latents: _prepare_image_ids with scale 10) after its
    // packed latents.
    std::vector<float> img_ids;
    std::vector<float> x(noise.begin(), noise.end());
    const auto add_ids = [&](float t, std::uint32_t rows,
                             std::uint32_t cols) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t c = 0; c < cols; ++c) {
                img_ids.insert(img_ids.end(), {t, static_cast<float>(r),
                                               static_cast<float>(c), 0.0f});
            }
        }
    };
    add_ids(0.0f, hp, wp);
    std::uint32_t n_all = n_img;
    for (std::size_t k = 0; k < refs.size(); ++k) {
        if (alive && !alive()) return {};
        const auto& r = refs[k];
        const auto lat = vae_->encode_packed(r.chw, r.h, r.w, op);
        x.insert(x.end(), lat.begin(), lat.end());
        add_ids(10.0f + 10.0f * static_cast<float>(k), r.h / 16, r.w / 16);
        n_all += (r.h / 16) * (r.w / 16);
    }
    if (timing != nullptr) timing->encode = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    const auto sig = FluxSampler::dynamic_sigmas(
        req.steps, FluxSampler::empirical_mu(n_img, req.steps));
    // The noise tokens lead x; the references' stay fixed.
    const std::span<float> lat(x.data(), std::size_t{n_img} * ch);
    for (std::uint32_t i = 0; i < req.steps; ++i) {
        if (alive && !alive()) return {};
        auto v = dit_->forward(x, img_ids, n_all, text, txt_ids, n_txt,
                               FluxSampler::model_sigma(sig[i]),
                               req.guidance, op);
        v.resize(std::size_t{n_img} * ch);
        FluxSampler::step(lat, v, sig[i], sig[i + 1]);
    }
    x.resize(std::size_t{n_img} * ch);
    if (timing != nullptr) timing->denoise = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    auto img = vae_->decode_packed(x, hp, wp, op);
    if (timing != nullptr) timing->decode = ms_since(t0);
    return img;
}

std::vector<float> Flux2Pipeline::seeded_noise(const Request& req) const {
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
    return noise;
}

std::vector<std::uint8_t> Flux2Pipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    const auto img = generate_from(seeded_noise(req), req, op, alive, timing);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

std::vector<std::uint8_t> Flux2Pipeline::edit(
    const Request& req, std::span<const Reference> refs,
    const backend::Ops& op, const std::function<bool()>& alive,
    Timing* timing) const {
    const auto img =
        edit_from(seeded_noise(req), req, refs, op, alive, timing);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

}  // namespace locus::image
