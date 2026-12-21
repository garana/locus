#include "locus/image/ltxv_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/sd_vae.hpp"

namespace locus::image {

namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
}

constexpr std::uint32_t kSteps = 8;
constexpr float kDecodeTimestep = 0.05f, kDecodeNoise = 0.025f;

}  // namespace

std::vector<float> LtxvPipeline::schedule(std::uint32_t n) {
    // rf.py's linear_quadratic_schedule(n, threshold_noise=0.025), in
    // Python floats, each term in its order, then torch.tensor (float32).
    if (n == 0) throw std::invalid_argument("ltxv: schedule needs n >= 1");
    if (n == 1) return {1.0f};
    constexpr double kThreshold = 0.025;
    const std::uint32_t lin = n / 2, quad = n - lin;
    std::vector<double> sigma;
    for (std::uint32_t i = 0; i < lin; ++i) {
        sigma.push_back(i * kThreshold / lin);
    }
    const double diff = lin - kThreshold * n;
    const double qc = diff / (lin * static_cast<double>(quad) * quad);
    const double lc = kThreshold / lin - 2 * diff / (static_cast<double>(quad) *
                                                      quad);
    const double c = qc * (static_cast<double>(lin) * lin);
    for (std::uint32_t i = lin; i < n; ++i) {
        const double di = i;
        sigma.push_back(qc * (di * di) + lc * di + c);
    }
    std::vector<float> out(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(1.0 - sigma[i]);
    }
    return out;
}

std::vector<float> LtxvPipeline::coords(std::uint32_t f, std::uint32_t h,
                                        std::uint32_t w, float frame_rate) {
    // latent_to_pixel_coords without causal_fix (integer latent corner
    // times the VAE scale), to float32, the time times 1 / frame_rate.
    const std::size_t n = std::size_t{f} * h * w;
    const auto inv = static_cast<float>(1.0 / double{frame_rate});
    std::vector<float> out(3 * n);
    std::size_t t = 0;
    for (std::uint32_t d = 0; d < f; ++d) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x, ++t) {
                out[t] = static_cast<float>(d * 8) * inv;
                out[n + t] = static_cast<float>(y * 32);
                out[2 * n + t] = static_cast<float>(x * 32);
            }
        }
    }
    return out;
}

std::string LtxvPipeline::preprocess(std::string_view text) {
    while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
    return std::string(text);
}

std::vector<tok::TokenId> LtxvPipeline::prompt_ids(const tok::Tokenizer& tok,
                                                   std::string_view text,
                                                   std::size_t max_length) {
    auto ids = tok.encode(preprocess(text), true);
    if (max_length > 0 && ids.size() > max_length) {
        ids.resize(max_length - 1);
        ids.push_back(tok.eos_id());
    }
    return ids;
}

void LtxvPipeline::check(const Request& req) {
    const auto side = [](std::uint32_t v) {
        return v >= 32 && v <= kMaxSide && v % 32 == 0;
    };
    if (!side(req.width)) {
        throw std::invalid_argument(
            "width must be a multiple of 32 from 32 to 1280");
    }
    if (!side(req.height)) {
        throw std::invalid_argument(
            "height must be a multiple of 32 from 32 to 1280");
    }
    if (req.frames == 0 || req.frames > kMaxFrames || (req.frames - 1) % 8) {
        throw std::invalid_argument(
            "frames must be 8 k + 1, from 1 to 257");
    }
    if (!(req.frame_rate > 0.0f && req.frame_rate <= 1000.0f)) {
        throw std::invalid_argument("frame_rate must be in (0, 1000]");
    }
    if (req.image) {
        if (req.image->w == 0 || req.image->h == 0 ||
            req.image->rgb.size() != std::size_t{req.image->w} *
                                         req.image->h * 3) {
            throw std::invalid_argument("image is empty or malformed");
        }
        if (!(req.image_noise >= 0.0f && req.image_noise <= 1.0f)) {
            throw std::invalid_argument("image_noise must be in [0, 1]");
        }
    }
}

std::vector<float> LtxvPipeline::condition_image(const Rgb8& image,
                                                 std::uint32_t width,
                                                 std::uint32_t height) {
    if (image.w == 0 || image.h == 0 || width == 0 || height == 0 ||
        image.rgb.size() != std::size_t{image.w} * image.h * 3) {
        throw std::invalid_argument("ltxv: empty image or size");
    }
    // The center crop to the target aspect, with Python's int()
    // truncation on double products.
    const double target = static_cast<double>(width) / height;
    const double frame = static_cast<double>(image.w) / image.h;
    std::uint32_t cw = image.w, ch = image.h, x0 = 0, y0 = 0;
    if (frame > target) {
        cw = static_cast<std::uint32_t>(image.h * target);
        x0 = (image.w - cw) / 2;
    } else {
        ch = static_cast<std::uint32_t>(image.w / target);
        y0 = (image.h - ch) / 2;
    }
    if (cw == 0 || ch == 0) throw std::invalid_argument("ltxv: image too thin");
    Rgb8 crop{cw, ch, std::vector<std::uint8_t>(std::size_t{cw} * ch * 3)};
    for (std::uint32_t y = 0; y < ch; ++y) {
        std::copy_n(&image.rgb[(std::size_t{y0 + y} * image.w + x0) * 3],
                    std::size_t{cw} * 3, &crop.rgb[std::size_t{y} * cw * 3]);
    }
    // The reference runs in the lora lock, which pins Pillow 13.
    const Rgb8 r = resize_bicubic(crop, width, height, Pillow::v13);

    // torchvision's gaussian_blur: the normalized 1D kernel
    // exp(-x^2 / 2) at x = -1, 0, 1, its outer product, reflect padding.
    const float e = std::exp(-0.5f);
    const float sum = e + 1.0f + e;
    const float k1[3] = {e / sum, 1.0f / sum, e / sum};
    const auto reflect = [](std::int64_t i, std::int64_t n) {
        if (i < 0) return -i;
        if (i >= n) return 2 * n - 2 - i;
        return i;
    };
    const std::size_t plane = std::size_t{width} * height;
    std::vector<float> out(3 * plane);
    for (std::uint32_t c = 0; c < 3; ++c) {
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                float acc = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const auto yy = reflect(std::int64_t{y} + dy, height);
                    for (int dx = -1; dx <= 1; ++dx) {
                        const auto xx = reflect(std::int64_t{x} + dx, width);
                        const float v =
                            r.rgb[(static_cast<std::size_t>(yy) * width +
                                   static_cast<std::size_t>(xx)) *
                                      3 +
                                  c] /
                            255.0f;
                        acc += (k1[dy + 1] * k1[dx + 1]) * v;
                    }
                }
                out[c * plane + std::size_t{y} * width + x] =
                    acc * 255.0f / 127.5f - 1.0f;
            }
        }
    }
    return out;
}

std::vector<float> LtxvPipeline::encode_image(std::span<const float> image,
                                              const Request& req) const {
    check(req);
    if (!vae_->has_encoder()) {
        throw std::invalid_argument(
            "ltxv: the VAE GGUF has no encoder (reconvert it)");
    }
    return vae_->encode(image, 1, req.height, req.width);
}

std::unique_ptr<LtxvPipeline> LtxvPipeline::load_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file() && e.path().extension() == ".gguf") {
            paths.push_back(e.path());
        }
    }
    if (ec) {
        throw gguf::Error("ltxv: cannot list " + dir + ": " + ec.message());
    }
    std::sort(paths.begin(), paths.end());
    auto p = std::unique_ptr<LtxvPipeline>(new LtxvPipeline());
    const gguf::GgufFile *t5 = nullptr, *dit = nullptr, *vae = nullptr;
    for (const auto& path : paths) {
        auto g = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(path.string()));
        const auto arch = g->get_string("general.architecture");
        const gguf::GgufFile** slot = nullptr;
        if (arch == "t5encoder") {
            slot = &t5;
        } else if (arch == "ltxv") {
            slot = &dit;
        } else if (arch == "ltxv_vae") {
            slot = &vae;
        } else {
            continue;  // not a part of the pipeline
        }
        if (*slot != nullptr) {
            throw gguf::Error("ltxv: two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        *slot = g.get();
        p->files_.push_back(std::move(g));
        p->paths_.push_back(path.string());
    }
    if (t5 == nullptr || dit == nullptr || vae == nullptr) {
        throw gguf::Error("ltxv: " + dir +
                          " needs a t5encoder, an ltxv and an ltxv_vae GGUF");
    }
    p->tok_ = std::make_unique<tok::UgmTokenizer>(
        tok::UgmTokenizer::from_gguf(*t5));
    p->t5_ = std::make_unique<T5Encoder>(T5Encoder::load(*t5));
    p->dit_ = std::make_unique<LtxvDit>(LtxvDit::load(*dit));
    p->vae_ = std::make_unique<LtxvVae>(LtxvVae::load(*vae));
    if (p->t5_->width() != p->dit_->caption_channels() ||
        p->dit_->channels() != p->vae_->latent_channels() ||
        p->vae_->time_scale() != 8 || p->vae_->space_scale() != 32) {
        throw gguf::Error(
            "ltxv: the T5, DiT and VAE GGUFs do not fit together");
    }
    // The schedule must be the checkpoint's: the reference asserts each
    // step, rounded to 4 places, is one of allowed_inference_steps.
    p->steps_ = schedule(kSteps);
    if (dit->get_string("ltxv.sampler.sampler") != "LinearQuadratic") {
        throw gguf::Error("ltxv: the sampler is not LinearQuadratic");
    }
    const gguf::Value* al = dit->find("ltxv.sampler.allowed_timesteps");
    if (al == nullptr || al->type != gguf::ValueType::kArray) {
        throw gguf::Error("ltxv: missing sampler.allowed_timesteps");
    }
    for (const float t : p->steps_) {
        const double r = std::round(double{t} * 1e4) / 1e4;
        const bool ok = std::any_of(
            al->arr.begin(), al->arr.end(), [&](const gguf::Value& v) {
                return std::fabs(v.f - r) < 1e-6;
            });
        if (!ok) {
            throw gguf::Error("ltxv: step " + std::to_string(t) +
                              " is not an allowed timestep");
        }
    }
    return p;
}

std::vector<float> LtxvPipeline::denoise(
    std::span<const float> noise, std::span<const float> step_noise,
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, std::span<const float> first,
    std::span<const float> first_noise) const {
    check(req);
    const std::uint32_t f = (req.frames - 1) / 8 + 1, h = req.height / 32,
                        w = req.width / 32;
    const std::uint32_t n = f * h * w, hw = h * w;
    const std::uint32_t ch = dit_->channels();
    const std::size_t size = std::size_t{ch} * n;
    if (noise.size() != size) {
        throw std::invalid_argument("ltxv: noise is not 128 x f x h x w");
    }
    // Image to video: frame 0's hw tokens hold the encoded image.
    const std::size_t first_size = std::size_t{ch} * hw;
    if (!first.empty() && first.size() != first_size) {
        throw std::invalid_argument("ltxv: first is not 128 x h x w");
    }
    std::vector<float> first_drawn;
    if (!first.empty() && first_noise.empty()) {
        first_drawn.reserve(kSteps * first_size);
        for (std::uint32_t i = 0; i < kSteps; ++i) {
            const auto z =
                PixArtPipeline::normal_latent(req.seed + 10 + i, first_size);
            first_drawn.insert(first_drawn.end(), z.begin(), z.end());
        }
        first_noise = first_drawn;
    }
    if (!first.empty() && first_noise.size() != kSteps * first_size) {
        throw std::invalid_argument("ltxv: first_noise is not 8 x 128 x h x w");
    }
    const std::uint32_t t0 = first.empty() ? 0 : hw;  // first stepped token
    std::vector<float> drawn;
    if (req.stochastic && step_noise.empty()) {
        drawn.reserve(kSteps * size);
        for (std::uint32_t i = 0; i < kSteps; ++i) {
            const auto z =
                PixArtPipeline::normal_latent(req.seed + 2 + i, size);
            drawn.insert(drawn.end(), z.begin(), z.end());
        }
        step_noise = drawn;
    }
    if (req.stochastic && step_noise.size() != kSteps * size) {
        throw std::invalid_argument("ltxv: step_noise is not 8 x the noise");
    }
    const auto ids = prompt_ids(*tok_, req.prompt);
    const auto text = t5_->encode(ids, op);
    const auto pos = coords(f, h, w, req.frame_rate);
    std::vector<float> x(noise.begin(), noise.end());
    // Frame 0's tokens run at sigma min(t, 1 - 1) = 0, the rest at t.
    std::vector<float> sig(first.empty() ? 1 : n, 0.0f);
    for (std::uint32_t i = 0; i < kSteps; ++i) {
        if (alive && !alive()) return {};
        const float t = steps_[i];
        const float t_next = i + 1 < kSteps ? steps_[i + 1] : 0.0f;
        if (!first.empty()) {
            // add_noise_to_image_conditioning_latents:
            // init + noise_scale * z * t^2 on the hard-conditioned tokens.
            const float* z = &first_noise[i * first_size];
            for (std::uint32_t c = 0; c < ch; ++c) {
                for (std::uint32_t k = 0; k < hw; ++k) {
                    const std::size_t a = std::size_t{c} * hw + k;
                    x[std::size_t{c} * n + k] =
                        first[a] + req.image_noise * z[a] * (t * t);
                }
            }
        }
        std::fill(sig.begin() + t0, sig.end(), t);
        const auto v = dit_->forward(x, n, pos, sig, text,
                                     static_cast<std::uint32_t>(ids.size()),
                                     op);
        // rf.py's step in float32: dt = t - t_next, then either
        // x - dt v, or x0 = x - t v and add_noise(x0, z, t - dt); only on
        // the tokens past frame 0 when it is the condition.
        const float dt = t - t_next;
        const float next = t - dt, keep = 1.0f - next;
        const float* z = req.stochastic ? &step_noise[i * size] : nullptr;
        for (std::uint32_t c = 0; c < ch; ++c) {
            for (std::uint32_t k = t0; k < n; ++k) {
                const std::size_t j = std::size_t{c} * n + k;
                if (z == nullptr) {
                    x[j] = x[j] - dt * v[j];
                } else {
                    const float x0 = x[j] - t * v[j];
                    x[j] = keep * x0 + next * z[j];
                }
            }
        }
    }
    return x;
}

std::vector<float> LtxvPipeline::decode(std::span<const float> latent,
                                        std::span<const float> decode_noise,
                                        const Request& req) const {
    check(req);
    const std::uint32_t f = (req.frames - 1) / 8 + 1, h = req.height / 32,
                        w = req.width / 32;
    const std::size_t n = std::size_t{vae_->latent_channels()} * f * h * w;
    if (latent.size() != n || decode_noise.size() != n) {
        throw std::invalid_argument("ltxv: latent is not 128 x f x h x w");
    }
    std::vector<float> mixed(n);
    const float keep = 1.0f - kDecodeNoise;
    for (std::size_t i = 0; i < n; ++i) {
        mixed[i] = latent[i] * keep + decode_noise[i] * kDecodeNoise;
    }
    return vae_->decode(mixed, f, h, w, kDecodeTimestep);
}

std::vector<std::vector<std::uint8_t>> LtxvPipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing) const {
    check(req);
    const std::uint32_t f = (req.frames - 1) / 8 + 1, h = req.height / 32,
                        w = req.width / 32;
    const std::size_t n = std::size_t{dit_->channels()} * f * h * w;
    const auto t0 = Clock::now();
    std::vector<float> first;
    if (req.image) {
        first = encode_image(
            condition_image(*req.image, req.width, req.height), req);
    }
    const auto noise = PixArtPipeline::normal_latent(req.seed, n);
    const auto x = denoise(noise, {}, req, op, alive, first);
    if (x.empty()) return {};
    const auto t1 = Clock::now();
    if (alive && !alive()) return {};
    const auto dnoise = PixArtPipeline::normal_latent(req.seed + 1, n);
    const auto video = decode(x, dnoise, req);
    const auto t2 = Clock::now();
    if (timing != nullptr) *timing = {ms(t0, t1), ms(t1, t2)};
    return to_frames(video, req);
}

std::vector<std::vector<std::uint8_t>> LtxvPipeline::to_frames(
    std::span<const float> video, const Request& req) {
    const std::size_t plane = std::size_t{req.height} * req.width;
    if (video.size() != 3 * plane * req.frames) {
        throw std::invalid_argument("ltxv: video is not 3 x frames x h x w");
    }
    std::vector<std::vector<std::uint8_t>> frames;
    std::vector<float> one(3 * plane);
    for (std::uint32_t d = 0; d < req.frames; ++d) {
        for (std::size_t c = 0; c < 3; ++c) {
            std::copy_n(&video[(c * req.frames + d) * plane], plane,
                        &one[c * plane]);
        }
        frames.push_back(SdVaeDecoder::to_rgb8(one, req.height, req.width));
    }
    return frames;
}

}  // namespace locus::image
