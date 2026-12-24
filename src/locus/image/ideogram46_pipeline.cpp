#include "locus/image/ideogram46_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    return from_parts(std::make_unique<LocalIdeogram46Encoder>(text), dit,
                      vae);
}

std::unique_ptr<Ideogram46Pipeline> Ideogram46Pipeline::from_parts(
    std::unique_ptr<Ideogram46TextEncoder> encoder,
    const gguf::GgufFile& dit, const gguf::GgufFile& vae) {
    if (!encoder) throw gguf::Error("ideogram46: no text encoder");
    auto p = std::unique_ptr<Ideogram46Pipeline>(new Ideogram46Pipeline());
    p->enc_ = std::move(encoder);
    p->dit_ = std::make_unique<Ideogram46Dit>(Ideogram46Dit::load(dit));
    p->sampler_ = Ideogram46Sampler::load(dit);
    p->vae_ = std::make_unique<SdVaeDecoder>(SdVaeDecoder::load(vae));
    // The same check for a local and a remote encoder (i#1626).
    if (p->dit_->context_width() % p->enc_->n_embd() != 0) {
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
    const std::string& dir, std::unique_ptr<Ideogram46TextEncoder> encoder) {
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
            if (encoder) {
                continue;  // the remote encoder's; g closes here
            }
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
    if ((text == nullptr && !encoder) || dit == nullptr || vae == nullptr) {
        throw gguf::Error(
            "ideogram46: " + dir +
            (encoder ? " needs an ideogram46 and an autoencoder_kl GGUF"
                     : " needs a qwen3vl, an ideogram46 and an "
                       "autoencoder_kl GGUF") +
            " (scripts/image/convert-ideogram46.py)");
    }
    auto p = encoder ? from_parts(std::move(encoder), *dit, *vae)
                     : from_parts(*text, *dit, *vae);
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

std::pair<std::uint32_t, std::uint32_t>
Ideogram46Pipeline::snap_reference_size(std::uint32_t width,
                                        std::uint32_t height) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("ideogram46: an empty reference image");
    }
    // In Python floats, as the reference.
    const double scale = std::min(
        1.0, std::sqrt(static_cast<double>(kMaxReferencePixels) /
                       (static_cast<double>(width) * height)));
    const auto snap = [&](std::uint32_t side) {
        const auto s = static_cast<std::uint32_t>(side * scale);
        return std::max(kRefPixels, s / kRefPixels * kRefPixels);
    };
    return {snap(width), snap(height)};
}

Ideogram46Pipeline::Reference Ideogram46Pipeline::encode_reference(
    const Rgb8& image, const backend::Ops& op) const {
    const auto [w, h] = snap_reference_size(image.w, image.h);
    // _check_reference_sizes: the snapped size under the output's rules
    // (a multiple of 32 already).
    const std::uint32_t lo = std::min(w, h), hi = std::max(w, h);
    if (lo < kMinSide || hi > kMaxSide ||
        std::uint64_t{w} * h > std::uint64_t{4096} * 4096 ||
        hi > kMaxAspect * lo || !SdVaeDecoder::latent_fits(h / 8, w / 8)) {
        throw std::invalid_argument(
            "ideogram46: a reference image's snapped size is outside the "
            "sizes the model and the VAE support");
    }
    // The reference ran under Pillow 13 (the qwen21 lock, i#1553).
    const Rgb8 snapped = (w == image.w && h == image.h)
                             ? image
                             : resize_bicubic(image, w, h, Pillow::v13);
    // x / 127.5 - 1 in float32, [3][h][w].
    const std::size_t plane = std::size_t{w} * h;
    std::vector<float> x(3 * plane);
    for (std::size_t p = 0; p < plane; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            x[c * plane + p] =
                static_cast<float>(snapped.rgb[p * 3 + c]) / 127.5f - 1.0f;
        }
    }
    const auto z = vae_->encode_normalized(
        x, h, w, op, SdVaeDecoder::PatchOrder::kPatchMajor);
    const std::uint32_t C = vae_->latent_channels(), lh = h / 8, lw = w / 8;
    Reference r;
    r.gh = lh / 4;
    r.gw = lw / 4;
    const std::uint32_t tw = 16 * C;  // a token: 4 x 4 x C
    r.tokens.resize(std::size_t{r.gh} * r.gw * tw);
    for (std::uint32_t gy = 0; gy < r.gh; ++gy) {
        for (std::uint32_t gx = 0; gx < r.gw; ++gx) {
            float* t = r.tokens.data() + (std::size_t{gy} * r.gw + gx) * tw;
            for (std::uint32_t py = 0; py < 4; ++py) {
                for (std::uint32_t px = 0; px < 4; ++px) {
                    for (std::uint32_t c = 0; c < C; ++c) {
                        t[(py * 4 + px) * C + c] =
                            z[(std::size_t{c} * lh + gy * 4 + py) * lw +
                              gx * 4 + px];
                    }
                }
            }
        }
    }
    return r;
}

std::vector<float> Ideogram46Pipeline::generate_from(
    std::span<const float> noise, const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* vae_op) const {
    return edit_from(noise, req, {}, op, alive, timing, vae_op);
}

std::vector<float> Ideogram46Pipeline::edit_from(
    std::span<const float> noise, const Request& req,
    std::span<const Reference> refs, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* vae_op) const {
    validate(req);
    std::uint32_t n_ref = 0;
    for (const auto& r : refs) {
        if (r.gh == 0 || r.gw == 0 ||
            r.tokens.size() !=
                std::size_t{r.gh} * r.gw * dit_->ref_channels()) {
            throw std::invalid_argument("ideogram46: reference size");
        }
        n_ref += r.gh * r.gw;
    }
    if (n_ref > kMaxReferenceTokens) {
        throw std::invalid_argument(
            "ideogram46: the reference images need more than 20480 tokens");
    }
    const std::uint32_t gh = req.height / 16, gw = req.width / 16;
    const std::uint32_t n_img = gh * gw, ch = channels();
    if (noise.size() != std::size_t{n_img} * ch) {
        throw std::invalid_argument("ideogram46: noise size");
    }
    const std::uint32_t E = enc_->n_embd();
    if (req.text_taps.empty() ||
        req.text_taps.size() * E != dit_->context_width()) {
        throw std::invalid_argument(
            "ideogram46: the text taps must give the DiT's text width");
    }

    auto t0 = std::chrono::steady_clock::now();
    // Without a reference image the chat turn ends with the assistant's;
    // the encoder refuses a prompt past kMaxTextTokens.
    const auto text = enc_->encode(req.prompt, refs.empty(), req.text_taps);
    const auto n_txt = static_cast<std::uint32_t>(
        text.size() / (req.text_taps.size() * std::size_t{E}));
    // _build_inputs: text (l, l, l); the references
    // (_reference_position_ids: grid k's (0, h, w) + offset_k, offset_0 =
    // 1, offset_k+1 = offset_k + max(gh, gw) + 1, all shifted by n_txt -
    // 1 so the first lands on n_txt); then the image grid (0, h, w),
    // every axis offset by IMAGE_POSITION_OFFSET.
    std::vector<std::int32_t> pos;
    pos.reserve(std::size_t{n_txt + n_ref + n_img} * 3);
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(n_txt); ++l) {
        pos.insert(pos.end(), {l, l, l});
    }
    std::vector<float> ref_tokens;
    ref_tokens.reserve(std::size_t{n_ref} * dit_->ref_channels());
    std::int32_t next = 0;
    const auto shift = static_cast<std::int32_t>(n_txt) - 1;
    for (const auto& r : refs) {
        const std::int32_t off = next + 1 + shift;
        for (std::int32_t y = 0; y < static_cast<std::int32_t>(r.gh); ++y) {
            for (std::int32_t x = 0; x < static_cast<std::int32_t>(r.gw);
                 ++x) {
                pos.insert(pos.end(), {off, off + y, off + x});
            }
        }
        next = next + 1 + static_cast<std::int32_t>(std::max(r.gh, r.gw));
        ref_tokens.insert(ref_tokens.end(), r.tokens.begin(), r.tokens.end());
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
            return dit_->forward(text, n_txt, ref_tokens, n_ref, zz, n_img,
                                 pos, t, op);
        });
    if (!done) return {};
    if (timing != nullptr) timing->denoise = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    auto img = vae_->decode_packed(z, gh, gw, vae_op != nullptr ? *vae_op : op,
                                   SdVaeDecoder::PatchOrder::kPatchMajor);
    if (timing != nullptr) timing->decode = ms_since(t0);
    return img;
}

std::vector<float> Ideogram46Pipeline::seeded_noise(const Request& req) const {
    validate(req);
    const std::uint32_t n_img = (req.height / 16) * (req.width / 16);
    // torch.randn(B, n_img, latent_dim): token-major already.
    return PixArtPipeline::normal_latent(req.seed,
                                         std::size_t{n_img} * channels());
}

std::vector<std::uint8_t> Ideogram46Pipeline::generate(
    const Request& req, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* vae_op) const {
    const auto img =
        generate_from(seeded_noise(req), req, op, alive, timing, vae_op);
    if (img.empty()) return {};
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

std::vector<std::uint8_t> Ideogram46Pipeline::edit(
    const Request& req, std::span<const Rgb8> refs, const backend::Ops& op,
    const std::function<bool()>& alive, Timing* timing,
    const backend::Ops* vae_op) const {
    if (refs.empty()) return generate(req, op, alive, timing, vae_op);
    if (!may_edit()) {
        throw std::invalid_argument(
            "ideogram46: edits need the VAE's encoder (convert-ideogram46.py "
            "--vae-out writes it)");
    }
    const auto noise = seeded_noise(req);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Reference> enc;
    enc.reserve(refs.size());
    for (const auto& r : refs) {
        if (alive && !alive()) return {};
        enc.push_back(encode_reference(r, vae_op != nullptr ? *vae_op : op));
    }
    const double encode_ms = ms_since(t0);
    const auto img = edit_from(noise, req, enc, op, alive, timing, vae_op);
    if (img.empty()) return {};
    if (timing != nullptr) timing->encode += encode_ms;
    return SdVaeDecoder::to_rgb8(img, req.height, req.width);
}

}  // namespace locus::image
