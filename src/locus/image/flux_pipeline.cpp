#include "locus/image/flux_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

#include "locus/backend/variants.hpp"
#include "locus/image/pixart_pipeline.hpp"

namespace locus::image {

namespace {

/** @returns The span from g's first tensor byte to its last. */
std::span<const std::byte> tensor_bytes(const gguf::GgufFile& g) {
    const std::byte *lo = nullptr, *hi = nullptr;
    for (const gguf::TensorInfo& ti : g.tensors()) {
        const auto d = g.tensor_data(ti);
        if (lo == nullptr || d.data() < lo) lo = d.data();
        const std::byte* end = d.data() + d.size();
        if (hi == nullptr || end > hi) hi = end;
    }
    return lo == nullptr ? std::span<const std::byte>{}
                         : std::span<const std::byte>(
                               lo, static_cast<std::size_t>(hi - lo));
}

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/** The latent channels FLUX packs (16, into 64 per 2x2 token). */
constexpr std::uint32_t kLatentCh = 16;

}  // namespace

void FluxPipeline::validate(const Request& req) {
    // The VAE takes latents up to 128^2 positions, 256 a side: 1024^2
    // pixels, 2048 a side.
    if (req.width % 16 != 0 || req.height % 16 != 0 ||
        !SdVaeDecoder::latent_fits(req.height / 8, req.width / 8)) {
        throw std::invalid_argument(
            "width and height must be multiples of 16, at most 2048, with "
            "at most 1024 x 1024 pixels");
    }
    if (req.steps > 1000) throw std::invalid_argument("steps must be <= 1000");
    if (req.max_sequence_length == 0 || req.max_sequence_length > 512) {
        throw std::invalid_argument("max_sequence_length must be 1 to 512");
    }
    if (!std::isfinite(req.guidance) || req.guidance < 0.0f) {
        throw std::invalid_argument("guidance must be finite and >= 0");
    }
}

std::unique_ptr<FluxPipeline> FluxPipeline::load_dir(
    const std::string& dir, std::unique_ptr<T5TextEncoder> remote_t5) {
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file() && e.path().extension() == ".gguf") {
            paths.push_back(e.path());
        }
    }
    if (ec) {
        throw gguf::Error("flux: cannot list " + dir + ": " + ec.message());
    }
    std::sort(paths.begin(), paths.end());
    auto p = std::unique_ptr<FluxPipeline>(new FluxPipeline());
    const gguf::GgufFile *t5 = nullptr, *clip = nullptr, *dit = nullptr,
                         *vae = nullptr;
    for (const auto& path : paths) {
        auto g = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(path.string()));
        const auto arch = g->get_string("general.architecture");
        const gguf::GgufFile** slot = nullptr;
        if (arch == "t5encoder") {
            if (remote_t5) {
                continue;  // the remote encoder's; g closes here
            }
            slot = &t5;
        } else if (arch == "clip_text") {
            slot = &clip;
        } else if (arch == "flux") {
            slot = &dit;
        } else if (arch == "autoencoder_kl") {
            slot = &vae;
        } else {
            continue;  // not a part of the pipeline
        }
        if (*slot != nullptr) {
            throw gguf::Error("flux: two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        *slot = g.get();
        p->files_.push_back(std::move(g));
        p->paths_.push_back(path.string());
    }
    if ((t5 == nullptr && !remote_t5) || clip == nullptr || dit == nullptr ||
        vae == nullptr) {
        throw gguf::Error("flux: " + dir +
                          (remote_t5 ? " needs a clip_text, a flux and an "
                                       "autoencoder_kl GGUF"
                                     : " needs a t5encoder, a clip_text, a "
                                       "flux and an autoencoder_kl GGUF"));
    }
    p->clip_tok_ = std::make_unique<tok::ClipTokenizer>(
        tok::ClipTokenizer::from_gguf(*clip));
    p->dit_bytes_ = tensor_bytes(*dit);
    if (remote_t5) {
        p->t5_ = std::move(remote_t5);  // t5_bytes_ stays empty
    } else {
        p->t5_bytes_ = tensor_bytes(*t5);
        p->t5_ = std::make_unique<LocalT5Encoder>(*t5);
    }
    p->clip_ = std::make_unique<ClipTextEncoder>(ClipTextEncoder::load(*clip));
    p->dit_ = std::make_unique<FluxDit>(FluxDit::load(*dit));
    p->sampler_ = std::make_unique<FluxSampler>(FluxSampler::load(*dit));
    p->vae_ = std::make_unique<SdVaeDecoder>(SdVaeDecoder::load(*vae));
    if (p->t5_->width() != p->dit_->text_width() ||
        p->clip_->width() != p->dit_->pooled_width() ||
        p->vae_->latent_channels() != kLatentCh ||
        p->dit_->channels() != kLatentCh * 4 || p->vae_->upscale() != 8) {
        throw gguf::Error("flux: the T5, CLIP, transformer and VAE GGUFs "
                          "do not fit together");
    }
    return p;
}

std::vector<tok::TokenId> FluxPipeline::t5_ids(
    const std::string& prompt, std::uint32_t max_length) const {
    const auto* local = dynamic_cast<const LocalT5Encoder*>(t5_.get());
    if (local == nullptr) {
        throw std::logic_error("flux: t5_ids needs the local T5 tokenizer");
    }
    return t5_prompt_ids(local->tokenizer(), prompt, T5Prompt::kFlux1,
                         max_length);
}

std::pair<std::uint32_t, std::uint32_t> FluxPipeline::kontext_size(
    std::uint32_t width, std::uint32_t height, std::uint32_t max_area) {
    if (width == 0 || height == 0 || max_area == 0) {
        throw std::invalid_argument("flux: zero size or max_area");
    }
    // round() is Python's (half to even), as nearbyint by default.
    const double aspect = static_cast<double>(width) / height;
    const auto w = static_cast<std::uint32_t>(std::nearbyint(
        std::sqrt(static_cast<double>(max_area) * aspect)));
    const auto h = static_cast<std::uint32_t>(std::nearbyint(
        std::sqrt(static_cast<double>(max_area) / aspect)));
    return {w / 16 * 16, h / 16 * 16};
}

std::pair<std::uint32_t, std::uint32_t> FluxPipeline::reference_size(
    std::uint32_t width, std::uint32_t height, bool auto_resize) {
    // get_default_height_width floors both sides to 16 before the
    // aspect is taken.
    width = width / 16 * 16;
    height = height / 16 * 16;
    if (width == 0 || height == 0) {
        throw std::invalid_argument(
            "flux: the reference must be at least 16 x 16");
    }
    if (auto_resize) {
        // PREFERRED_KONTEXT_RESOLUTIONS, (width, height); min() over
        // (|aspect - w / h|, w, h) breaks ties by the smaller width.
        static constexpr std::pair<std::uint32_t, std::uint32_t> kRes[] = {
            {672, 1568},  {688, 1504},  {720, 1456}, {752, 1392},
            {800, 1328},  {832, 1248},  {880, 1184}, {944, 1104},
            {1024, 1024}, {1104, 944},  {1184, 880}, {1248, 832},
            {1328, 800},  {1392, 752},  {1456, 720}, {1504, 688},
            {1568, 672}};
        const double aspect = static_cast<double>(width) / height;
        double best = 0.0;
        bool first = true;
        for (const auto& [w, h] : kRes) {
            const double d = std::fabs(aspect - static_cast<double>(w) / h);
            if (first || d < best) {
                best = d;
                width = w;
                height = h;
                first = false;
            }
        }
    }
    return {width / 16 * 16, height / 16 * 16};
}

std::vector<float> FluxPipeline::generate_from(
    std::span<const float> latent, const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* enc_op) const {
    validate(req);
    const backend::Ops& eop = enc_op != nullptr ? *enc_op : op;
    const std::uint32_t h = req.height / 8, w = req.width / 8;
    if (latent.size() != std::size_t{kLatentCh} * h * w) {
        throw std::invalid_argument("flux: latent is not 16 x h/8 x w/8");
    }
    // The request's LoRAs, for this call only: detached on every exit
    // (the end, a cancel, an exception), so the next request starts
    // from the plain model.
    struct Detach {
        FluxDit* dit = nullptr;
        ~Detach() {
            if (dit != nullptr) dit->set_lora(nullptr);
        }
    } detach;
    if (req.lora != nullptr && !req.lora->empty()) {
        dit_->set_lora(req.lora);
        detach.dit = dit_.get();
    }
    const std::uint32_t steps = req.steps != 0 ? req.steps : default_steps();

    const auto t0 = Clock::now();
    const auto clip_ids = clip_tok_->encode(req.prompt, clip_->context());
    const auto pooled = clip_->encode(clip_ids, eop).pooled;
    if (alive && !alive()) return {};
    const auto t5_rows = t5_->encode({&req.prompt, 1}, T5Prompt::kFlux1,
                                     req.max_sequence_length, eop);
    const auto& text = t5_rows[0];
    // T5-XXL (9.5 GB) and the 12B DiT (23.8 GB in BF16) together pass
    // what a 36 GB Apple GPU can hold (its submits then fail), so on
    // Vulkan each leaves the GPU before the other runs. Their BF16
    // tensors are imported in place from the mappings, so taking them
    // back costs no copy.
    const bool vk = &op == &backend::vulkan_image_ops();
    if (&eop == &backend::vulkan_image_ops() && !t5_bytes_.empty()) {
        backend::vulkan_release_weights(t5_bytes_.data(), t5_bytes_.size());
    }
    const auto n_txt = static_cast<std::uint32_t>(text.size() / t5_->width());
    if (n_txt != req.max_sequence_length) {
        throw std::runtime_error("flux: T5 gave the wrong row count");
    }
    const std::vector<float> txt_ids(std::size_t{n_txt} * 3, 0.0f);

    // Kontext: the reference's packed latent follows the image tokens,
    // with first id 1, on every step; its predictions are dropped.
    std::vector<float> ref_tok, ref_ids;
    std::uint32_t n_ref = 0;
    if (req.reference) {
        const Rgb8& src = *req.reference;
        const auto [rw, rh] =
            reference_size(src.w, src.h, req.auto_resize);
        if (rw == 0 || rh == 0 || !SdVaeDecoder::latent_fits(rh / 8, rw / 8)) {
            throw std::invalid_argument("flux: reference image too large");
        }
        if (!vae_->has_encoder()) {
            throw std::invalid_argument("flux: the VAE GGUF has no encoder");
        }
        // The reference runs in the lora lock, which pins Pillow 13.
        const Rgb8 r = resize_lanczos(src, rw, rh, Pillow::v13);
        // VaeImageProcessor: bytes / 255, then 2 x - 1, channel-major.
        const std::size_t plane = std::size_t{rw} * rh;
        std::vector<float> img(plane * 3);
        for (std::size_t i = 0; i < plane; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                img[c * plane + i] =
                    static_cast<float>(r.rgb[i * 3 + c]) / 255.0f * 2.0f - 1.0f;
            }
        }
        const auto lat = vae_->encode(img, rh, rw, eop);
        ref_tok = FluxSampler::pack(lat, kLatentCh, rh / 8, rw / 8);
        ref_ids = FluxSampler::image_ids(rh / 16, rw / 16, 1.0f);
        n_ref = (rh / 16) * (rw / 16);
    }
    const auto t1 = Clock::now();

    auto x = FluxSampler::pack(latent, kLatentCh, h, w);
    const std::uint32_t n_img = (h / 2) * (w / 2);
    auto img_ids = FluxSampler::image_ids(h / 2, w / 2, 0.0f);
    img_ids.insert(img_ids.end(), ref_ids.begin(), ref_ids.end());
    // The shift follows the image tokens only, as in the pipeline.
    const auto sig = sampler_->sigmas(steps, n_img);
    std::vector<float> in(x.size() + ref_tok.size());
    std::copy(ref_tok.begin(), ref_tok.end(),
              in.begin() + static_cast<std::ptrdiff_t>(x.size()));
    {
        // The DiT leaves the GPU however the loop ends (done, the
        // client gone, or a throw), so the next request's T5 has room.
        struct ReleaseDit {
            bool on;
            std::span<const std::byte> b;
            ~ReleaseDit() {
                try {
                    if (on) backend::vulkan_release_weights(b.data(), b.size());
                } catch (const std::exception& e) {
                    // The DiT stays on the GPU, so the next request's
                    // T5 may not fit: say why.
                    std::fprintf(stderr, "flux: releasing the DiT: %s\n",
                                 e.what());
                } catch (...) {
                    std::fprintf(stderr, "flux: releasing the DiT failed\n");
                }
            }
        } release_dit{vk, dit_bytes_};
        for (std::uint32_t i = 0; i < steps; ++i) {
            if (alive && !alive()) return {};
            std::copy(x.begin(), x.end(), in.begin());
            auto v = dit_->forward(in, img_ids, n_img + n_ref, text, txt_ids,
                                   n_txt, pooled,
                                   FluxSampler::model_sigma(sig[i]),
                                   req.guidance, op);
            v.resize(x.size());
            FluxSampler::step(x, v, sig[i], sig[i + 1]);
        }
    }
    const auto t2 = Clock::now();
    const auto lat = FluxSampler::unpack(x, kLatentCh, h, w);
    auto img = vae_->decode(lat, h, w, eop);
    const auto t3 = Clock::now();
    if (timing != nullptr) *timing = {ms(t0, t1), ms(t1, t2), ms(t2, t3)};
    return img;
}

std::vector<std::uint8_t> FluxPipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* enc_op) const {
    validate(req);  // before the noise: a bad size costs nothing
    const std::size_t n =
        std::size_t{kLatentCh} * (req.height / 8) * (req.width / 8);
    const auto latent = PixArtPipeline::normal_latent(req.seed, n);
    const auto img = generate_from(latent, req, op, alive, timing, enc_op);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

}  // namespace locus::image
