// The image and video routes of OpenAiServer (i#1761): POST
// /v1/images/generations and /v1/images/edits with each model's
// handler, POST /v1/videos, GET /v1/videos/{id} and its /content.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/http/base64.hpp"
#include "locus/http/json_body.hpp"
#include "locus/image/flux2_pipeline.hpp"
#include "locus/image/flux_pipeline.hpp"
#include "locus/image/hidream_sampler.hpp"
#include "locus/image/ideogram46_pipeline.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/janus.hpp"
#include "locus/image/lora.hpp"
#include "locus/image/ltxv_pipeline.hpp"
#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/png.hpp"
#include "locus/image/qwen_edit_pipeline.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "locus/image/qwen_image_pipeline.hpp"
#include "locus/image/snapback.hpp"
#include "locus/image/vq16.hpp"
#include "locus/server/image_lora.hpp"
#include "locus/server/image_routes.hpp"
#include "locus/server/request_checks.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/server.hpp"
#include "locus/video/ffmpeg.hpp"
#include "locus/video/jobs.hpp"

namespace locus::server {

using nlohmann::json;

namespace {

/** set_error for an exception caught earlier (a body that is not JSON). */
void set_parse_error(http::ServerResponse& res, const std::exception_ptr& e) {
    try {
        std::rethrow_exception(e);
    } catch (const std::exception& ex) {
        set_error(res, ex);
    }
}

/**
 * Fills res with the 400 for an image request that names a model this
 * server has not loaded (i#1793): it never runs on another model.
 *
 * @param model The request's `model`.
 * @param what "image generation" or "image edits".
 */
void set_not_loaded(http::ServerResponse& res, const std::string& model,
                    const char* what) {
    set_error(res, std::invalid_argument("model \"" + model +
                                         "\" is not loaded for " + what));
}

/** @returns The body's `model` when it is a string, else "". */
std::string body_model(const json& body) {
    if (!body.is_object()) return "";
    const auto it = body.find("model");
    return it != body.end() && it->is_string() ? it->get<std::string>() : "";
}

/**
 * Takes the image lock without waiting. An image takes minutes, so when
 * another image or video holds it, a request gets a 503 instead of
 * holding a server thread in a queue.
 *
 * @param retry_after_s The Retry-After of that 503, in seconds.
 * @returns The lock; when it does not own mu, res holds the 503.
 */
std::unique_lock<std::mutex> try_image_lock(std::mutex& mu,
                                            http::ServerResponse& res,
                                            int retry_after_s) {
    std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        set_unavailable(res,
                        "an image or video is already being generated; "
                        "retry later",
                        retry_after_s);
    }
    return lk;
}

/** Fills res with an OpenAI images reply: one PNG, base64-encoded. */
void set_png_reply(http::ServerResponse& res,
                   std::span<const std::byte> png) {
    const auto created = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now()
                                 .time_since_epoch())
                             .count();
    res.set_content(
        json{{"created", created},
             {"data",
              json::array({json{{"b64_json", http::base64_encode(png)}}})}}
            .dump(-1, ' ', false, kLossy),
        "application/json");
}

/**
 * Decodes an edit's "image" list (each item as image_input_bytes takes
 * it) under one request budget of pixels (image::decode_images, i#1691).
 * The caller holds image_mu_, so one request decodes at a time.
 * @param decodes Bumped first, before any base64 work (for tests,
 *     i#1730).
 */
std::vector<image::Rgb8> decode_request_images(
    const json& list, std::size_t max_bytes,
    std::atomic<std::uint64_t>& decodes) {
    decodes.fetch_add(1, std::memory_order_relaxed);
    std::vector<std::vector<std::byte>> files;
    for (const auto& im : list) {
        files.push_back(image_input_bytes(im, max_bytes));
    }
    image::DecodeLimits lim;
    lim.max_bytes = max_bytes;
    return image::decode_images(files, lim);
}

/**
 * @param s "WxH": two decimal sides of 1 to 4 digits, no signs or spaces.
 * @returns {width, height}.
 * @throws std::invalid_argument otherwise.
 */
std::pair<std::uint32_t, std::uint32_t> parse_size_wxh(const std::string& s) {
    const auto x = s.find('x');
    const auto digits = [](std::string_view d) {
        return !d.empty() && d.size() <= 4 &&
               std::all_of(d.begin(), d.end(),
                           [](char c) { return c >= '0' && c <= '9'; });
    };
    if (x == std::string::npos || !digits(std::string_view(s).substr(0, x)) ||
        !digits(std::string_view(s).substr(x + 1))) {
        throw std::invalid_argument("size must be WIDTHxHEIGHT");
    }
    return {static_cast<std::uint32_t>(std::stoul(s.substr(0, x))),
            static_cast<std::uint32_t>(std::stoul(s.substr(x + 1)))};
}

/**
 * The size of an image body, when it sets one, checked against rule.
 *
 * @returns Whether the body set a size (w and h are left alone if not).
 * @throws std::invalid_argument for a size that is not "WxH" or is
 *     outside rule.
 */
bool read_size(const json& body, const SizeRule& rule, std::uint32_t& w,
               std::uint32_t& h) {
    if (!body.contains("size")) return false;
    std::tie(w, h) = parse_size_wxh(body_string(body, "size"));
    check_size(w, h, rule);
    return true;
}

/** FLUX.2 klein's sides, generations and edits. */
constexpr SizeRule kFlux2Size{.lo = 64, .hi = 2048, .multiple = 16};

/** @returns A Server-Timing value of a pipeline's three stages (ms). */
template <class Timing>
std::string stage_timing(const Timing& t) {
    return "encode;dur=" + std::to_string(t.encode) +
           ", denoise;dur=" + std::to_string(t.denoise) +
           ", decode;dur=" + std::to_string(t.decode);
}

/** @returns A Server-Timing entry of the time from a to b, in ms. */
std::string timing_ms(const char* name,
                      std::chrono::steady_clock::time_point a,
                      std::chrono::steady_clock::time_point b) {
    return std::string(name) + ";dur=" +
           std::to_string(
               std::chrono::duration<double, std::milli>(b - a).count());
}

// HiDream-O1's request fields, for generations and edits: size,
// steps and guidance_scale (each checked), seed.
void hidream_params(const json& body, image::HiDreamParams& p) {
    read_size(body, {.lo = 64, .hi = 2048, .multiple = 32}, p.width,
              p.height);
    read_steps(body, 1, 100, p.steps);
    read_guidance(body, p.guidance, 20);
    p.seed = read_seed(body);
}

// /v1/videos (i#384), as OpenAI's Videos API shapes it: POST starts
// an LTX-Video job, GET /v1/videos/{id} reports it, and GET
// /v1/videos/{id}/content returns the MP4, which ffmpeg encodes. 503
// without --video-model; 501 without a usable ffmpeg.
json video_json(const video::VideoJob& j) {
    return json{
        {"id", j.id},
        {"object", "video"},
        {"model", j.model},
        {"status", j.status},
        {"progress", j.progress},
        {"created_at", j.created_at},
        {"completed_at", j.completed_at ? json(j.completed_at) : json()},
        {"expires_at", j.expires_at ? json(j.expires_at) : json()},
        {"size", j.size},
        {"seconds", j.seconds},
        {"prompt", j.prompt},
        {"remixed_from_video_id", nullptr},
        {"error", j.error.empty()
                      ? json()
                      : json{{"code", "video_generation_failed"},
                             {"message", j.error}}}};
}

void not_implemented(http::ServerResponse& res,
                     const std::string& message) {
    res.status = 501;
    res.set_content(json{{"error", {{"message", message},
                                    {"type", "server_error"}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
}

void video_not_found(http::ServerResponse& res,
                     const std::string& id) {
    res.status = 404;
    res.set_content(make_error("no video " + id).dump(-1, ' ', false,
                                                      kLossy),
                    "application/json");
}

// The {id} of /v1/videos/{id}[/content] (route_of checked the shape).
std::string video_id(const std::string& path) {
    std::string id = path.substr(std::string("/v1/videos/").size());
    const std::size_t slash = id.find('/');
    if (slash != std::string::npos) id.resize(slash);
    return id;
}

}  // namespace

// Every image route's reply (i#1760): the PNG as b64_json, its seed,
// the model's headers and a Server-Timing value.
void OpenAiServer::reply_image(http::ServerResponse& res,
                               std::span<const std::uint8_t> rgb,
                               std::uint32_t w, std::uint32_t h,
                               std::uint64_t seed,
                               const ModelHeaders& headers,
                               const std::string& timing) {
    const auto png = image::encode_png(rgb, {.w = w, .h = h});
    res.set_header("X-Image-Seed", std::to_string(seed));
    set_model_headers(res, headers);
    res.set_header("Server-Timing", timing);
    set_png_reply(res, png);
}

// POST /v1/images/generations with the PixArt pipeline
// (--image-model): prompt -> T5 -> DiT and DPM-Solver++ with CFG ->
// VAE -> PNG, as b64_json. Extensions to the OpenAI shape:
// negative_prompt, steps (default 20), guidance_scale (default the
// GGUF's, 4.5) and seed. One image at a time, under image_mu_.
void OpenAiServer::handle_pixart(const json& body,
                                 http::ServerResponse& res,
                                 const http::RequestContext& ctx) {
    try {
        const auto str = [&](const char* k) {
            return body_string(body, k);
        };
        image::PixArtPipeline::Request p;
        p.prompt = require_prompt(body);
        p.negative_prompt = str("negative_prompt");
        require_one_image(body);
        const std::uint32_t side = pixart_->image_size();
        const std::string size =
            std::to_string(side) + "x" + std::to_string(side);
        if (body.contains("size") && str("size") != size) {
            throw std::invalid_argument("size must be " + size);
        }
        require_b64_json(body);
        read_steps(body, 1, 100, p.steps);
        p.guidance = pixart_->default_guidance();
        read_guidance(body, p.guidance);
        p.seed = read_seed(body);
        // The image models' linears run on the GPU when the
        // Vulkan device imports host memory (unified memory:
        // their mmapped weights cost it nothing), else on the
        // CPU backend, whatever --backend picked for the LLM.
        // A discrete GPU would copy 12 GB of weights into the
        // pool, evicting the LLM's. With these ops the DiT's
        // attention and the VAE's convolutions run on the GPU
        // too; T5's attention stays on the CPU. On Apple the
        // DiT takes Metal (pixart_engine), the rest these.
        const auto& op = *pixart_engine().ops;
        image::PixArtPipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = pixart_->generate(p, op, ctx.client_alive, &took,
                                    vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, side, side, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// POST /v1/images/generations with the FLUX.1 pipeline
// (--image-model with a flux GGUF): prompt -> CLIP-L pooled and T5
// states -> the flow-matching loop -> VAE -> PNG, as b64_json.
// Extensions to the OpenAI shape: steps (default 28, or 4 for
// schnell), guidance_scale (default 3.5; schnell ignores it),
// max_sequence_length (T5 tokens, default 512) and seed. size is
// "WxH", multiples of 16 up to 1024 (default 1024x1024). One image
// at a time, under image_mu_.
// With edit (POST /v1/images/edits, FLUX.1 Kontext): image, a
// base64 PNG or JPEG or a data: URL of one, is the reference; the
// output keeps the aspect of size (default: the image's) at the area
// of size, or 1024 x 1024 pixels without one (and at most that);
// auto_resize (default true) resizes the reference to Kontext's
// nearest training resolution.
void OpenAiServer::handle_flux(const json& body,
                               http::ServerResponse& res,
                               const http::RequestContext& ctx, bool edit) {
    try {
        const auto str = [&](const char* k) {
            return body_string(body, k);
        };
        auto integer = [&](const char* k, std::int64_t lo,
                           std::int64_t hi) {
            if (!body[k].is_number_integer() ||
                body[k].get<std::int64_t>() < lo ||
                body[k].get<std::int64_t>() > hi) {
                throw std::invalid_argument(
                    std::string(k) + " must be an integer from " +
                    std::to_string(lo) + " to " + std::to_string(hi));
            }
            return body[k].get<std::int64_t>();
        };
        image::FluxPipeline::Request p;
        p.prompt = require_prompt(body);
        require_one_image(body);
        if (edit) {
            if (!body.contains("image") || !body["image"].is_string()) {
                throw std::invalid_argument(
                    "image must be a base64 PNG or JPEG, or a data: "
                    "URL of one");
            }
            const std::string im = body["image"].get<std::string>();
            const auto bytes =
                im.rfind("data:", 0) == 0
                    ? data_url_bytes(body["image"], opt_.max_body_bytes)
                    : http::base64_decode(im, opt_.max_body_bytes);
            image::DecodeLimits lim;
            lim.max_bytes = opt_.max_body_bytes;
            p.reference = image::decode_image(bytes, lim);
            p.width = p.reference->w;
            p.height = p.reference->h;
            if (body.contains("auto_resize")) {
                if (!body["auto_resize"].is_boolean()) {
                    throw std::invalid_argument(
                        "auto_resize must be a boolean");
                }
                p.auto_resize = body["auto_resize"].get<bool>();
            }
        }
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(str("size"));
        }
        require_b64_json(body);
        read_steps(body, 1, 100, p.steps);
        if (body.contains("max_sequence_length")) {
            p.max_sequence_length = static_cast<std::uint32_t>(
                integer("max_sequence_length", 1, 512));
        }
        read_guidance(body, p.guidance);
        // LoRAs (--lora-dir): the set lives until generate returns.
        image::LoraSet lora_set;
        const auto picks = parse_lora_fields(body);
        if (!picks.empty()) {
            if (!loras_) {
                throw std::invalid_argument(
                    "lora: this server has no LoRAs (start it with "
                    "--lora-dir)");
            }
            lora_set = loras_->select(picks);
            p.lora = &lora_set;
        }
        p.seed = read_seed(body);
        // On Metal (flux_engine) or with Vulkan host-memory
        // import, the DiT runs each step on the GPU, activations
        // resident; CLIP, T5 and the VAE run per op on
        // vae_engine()'s ops. Else the CPU backend. A
        // Vulkan step holds the Vulkan lock for its whole
        // length, so text generation on the same GPU waits for
        // it; a Metal step gives the lock up between batches.
        const auto& op = *flux_engine().ops;
        if (edit) {
            // FluxKontextPipeline's size rule: the aspect at
            // max_area pixels, 1024 x 1024 by default; a given
            // size sets max_area (at most that), so a client can
            // ask for a smaller, faster image.
            constexpr std::uint32_t kArea = 1024 * 1024;
            const std::uint32_t area =
                body.contains("size")
                    ? std::min(p.width * p.height, kArea)
                    : kArea;
            std::tie(p.width, p.height) = image::FluxPipeline::
                kontext_size(p.width, p.height, area);
        }
        image::FluxPipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = flux_->generate(p, op, ctx.client_alive, &took,
                                  vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        if (!picks.empty()) {
            res.set_header("X-Image-Lora", lora_header(picks));
        }
        reply_image(res, rgb, p.width, p.height, p.seed,
                    image_headers_, stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// POST /v1/images/generations with Qwen-Image (i#1091): prompt -> the
// image, as b64_json. Extensions to the OpenAI shape, as diffusers'
// QwenImagePipeline takes them: negative_prompt (true CFG when
// true_cfg_scale is over 1; default none), true_cfg_scale (default
// 4), steps (2 to 100, default 50), max_sequence_length (1 to 1024,
// default 512) and seed. size "WxH" (default 1024x1024), each side
// from 16 to 2048, floored to a multiple of 16. One image at a time,
// under image_mu_.
void OpenAiServer::handle_qwen_image(const json& body,
                                     http::ServerResponse& res,
                                     const http::RequestContext& ctx) {
    try {
        image::QwenImagePipeline::Request p;
        p.prompt = require_prompt(body);
        // An optional: set, it runs true CFG (true_cfg_scale over 1),
        // so an absent field must leave it empty.
        p.negative_prompt = body_optional_string(body, "negative_prompt");
        require_one_image(body);
        require_b64_json(body);
        // Any side from 16 to 2048: the pipeline floors it to 16.
        read_size(body, {.lo = 16, .hi = 2048}, p.width, p.height);
        read_steps(body, 2, 100, p.steps);
        if (body.contains("max_sequence_length")) {
            const auto& v = body["max_sequence_length"];
            if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                v.get<std::int64_t>() > 1024) {
                throw std::invalid_argument(
                    "max_sequence_length must be an integer from 1 to "
                    "1024");
            }
            p.max_sequence_length =
                static_cast<std::uint32_t>(v.get<std::int64_t>());
        }
        if (body.contains("true_cfg_scale")) {
            const auto& g = body["true_cfg_scale"];
            if (!g.is_number() || !std::isfinite(g.get<double>()) ||
                g.get<double>() < 0.0 || g.get<double>() > 100.0) {
                throw std::invalid_argument(
                    "true_cfg_scale must be from 0 to 100");
            }
            p.true_cfg_scale = static_cast<float>(g.get<double>());
        }
        p.seed = read_seed(body);
        // The MMDiT on diffusion_engine()'s pick (i#1617), the VAE on
        // vae_engine()'s (i#1661); the language model always on the
        // CPU.
        const auto& op = *diffusion_engine().ops;
        image::QwenImagePipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        std::uint32_t w = 0, h = 0;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = qwen_image_->generate(p, op, ctx.client_alive, w, h,
                                        &took, vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, w, h, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// HiDream-O1-Image (i#1489): the chat model is the denoiser. size
// (multiples of 32, 64 to 2048 a side), steps, guidance_scale and
// seed; the defaults are the full model's (1024x1024, 50, 5).
void OpenAiServer::handle_hidream(const json& body,
                                  http::ServerResponse& res,
                                  const http::RequestContext& ctx) {
    try {
        const std::string prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        image::HiDreamParams p;
        hidream_params(body, p);
        const auto ids = hidream_->prompt_ids(tok_, prompt);
        const auto uncond = hidream_->prompt_ids(tok_, " ");

        using Clock = std::chrono::steady_clock;
        std::vector<std::uint8_t> rgb;
        Clock::time_point t0, t1;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            t0 = Clock::now();
            rgb = image::hidream_generate(*hidream_, model_, ids, uncond,
                                          p, {}, ctx.client_alive);
            t1 = Clock::now();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, p.width, p.height, p.seed,
                    hidream_headers_, timing_ms("denoise", t0, t1));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// Ideogram 4.6 dev text to image (i#1546): size any "WxH" the
// reference accepts (Ideogram46Pipeline::validate), steps the
// sampler preset's 12 unless given.
void OpenAiServer::handle_ideogram46(const json& body,
                                     http::ServerResponse& res,
                                     const http::RequestContext& ctx) {
    try {
        image::Ideogram46Pipeline::Request p;
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(body_string(body, "size"));
        }
        read_steps(body, 1, 100, p.steps);
        p.seed = read_seed(body);
        image::Ideogram46Pipeline::validate(p);
        // The DiT on ideogram_engine() (Metal where usable), the VAE
        // on vae_engine(), the text encoder on the CPU.
        const auto& op = *ideogram_engine().ops;
        image::Ideogram46Pipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = ideogram46_->generate(p, op, ctx.client_alive, &took,
                                        vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, p.width, p.height, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// FLUX.2 klein (i#1506): size (multiples of 16, 64 to 2048 a side, at
// most 2048 x 2048 pixels), steps (4, 1 to 50) and seed. The
// distilled model takes no guidance.
void OpenAiServer::handle_flux2(const json& body,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx) {
    try {
        image::Flux2Pipeline::Request p;
        p.steps = flux2_->default_steps();
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        read_size(body, kFlux2Size, p.width, p.height);
        read_steps(body, 1, 50, p.steps);
        p.seed = read_seed(body);
        read_guidance(body, p.guidance);  // dev's; klein ignores it
        // The DiT runs on the diffusion engine's ops (a whole step on
        // the GPU there, i#1517), the VAE on vae_engine()'s (i#1661);
        // the text encoder on the CPU. M4 Max, BF16, 1024 x 1024, 4
        // steps: Vulkan denoises in 27.7 s, Metal in 49.0 s.
        const auto& op = *diffusion_engine().ops;
        image::Flux2Pipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = flux2_->generate(p, op, ctx.client_alive, &took,
                                   vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, p.width, p.height, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// HiDream-O1 edits (i#1513): image is one base64 PNG or JPEG (or a
// data: URL), or an array of up to 8. Without size, one image keeps
// its aspect at about 1024 x 1024 pixels (the reference's
// keep_original_aspect, at 1024 rather than 2048); several give
// 1024 x 1024.
void OpenAiServer::handle_hidream_edit(const json& body,
                                       http::ServerResponse& res,
                                       const http::RequestContext& ctx) {
    try {
        const std::string prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (!body.contains("image") ||
            !(body["image"].is_string() ||
              (body["image"].is_array() && !body["image"].empty() &&
               body["image"].size() <= 8))) {
            throw std::invalid_argument(
                "image must be a base64 PNG or JPEG, a data: URL of one, "
                "or an array of 1 to 8 of them");
        }
        // The lock before the decode (i#1691): a busy server answers
        // 503 without decoding, and one request decodes at a time.
        auto lk = try_image_lock(image_mu_, res, 60);
        if (!lk.owns_lock()) return;
        const json list = body["image"].is_array()
                              ? body["image"]
                              : json::array({body["image"]});
        const std::vector<image::Rgb8> refs = decode_request_images(
            list, opt_.max_body_bytes, image_decodes_);
        image::HiDreamEditParams p;
        hidream_params(body, p.base);
        p.keep_aspect = !body.contains("size") && refs.size() == 1;
        p.aspect_side = 1024;

        using Clock = std::chrono::steady_clock;
        std::vector<std::uint8_t> rgb;
        std::uint32_t w = 0, h = 0;
        Clock::time_point t0, t1;
        {
            t0 = Clock::now();
            rgb = image::hidream_edit(*hidream_, model_, *hidream_vision_,
                                      tok_, prompt, refs, p, w, h, {},
                                      ctx.client_alive);
            t1 = Clock::now();
            lk.unlock();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, w, h, p.base.seed, hidream_headers_,
                    timing_ms("denoise", t0, t1));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// Qwen-Image 2.1 (i#1526): size (multiples of 32, 64 to 2048 a
// side), steps (40, 2 to 100) and seed; no guidance, as the
// pipeline's default.
void OpenAiServer::handle_qwen21(const json& body,
                                 http::ServerResponse& res,
                                 const http::RequestContext& ctx) {
    try {
        image::QwenImage21Pipeline::Request p;
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(body_string(body, "size"));
        }
        read_steps(body, 2, 100, p.steps);
        p.seed = read_seed(body);
        image::QwenImage21Pipeline::validate(p);
        // The transformer on diffusion_engine()'s pick (i#1617), the
        // VAE on vae_engine()'s (i#1661); the text encoder on the
        // CPU.
        const auto& op = *diffusion_engine().ops;
        using Clock = std::chrono::steady_clock;
        std::vector<std::uint8_t> rgb;
        Clock::time_point t0, t1;
        image::QwenImage21Pipeline::Timing took;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            t0 = Clock::now();
            rgb = qwen21_->generate(p, op, ctx.client_alive, &took,
                                    vae_engine().ops);
            t1 = Clock::now();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        // Each stage, as the other image routes give it, and the
        // whole call (i#1617).
        reply_image(res, rgb, p.width, p.height, p.seed, image_headers_,
                    stage_timing(took) + ", " +
                        timing_ms("total", t0, t1));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// POST /v1/images/generations (OpenAI shape): prompt -> Janus-Pro
// image codes (CFG) -> VQ-16 pixels -> PNG, returned as b64_json.
// 503 unless --image-decoder loaded a decoder AND the model is a
// Janus-Pro checkpoint, or --image-model loaded PixArt (then a
// request whose model starts with "pixart", or every request when
// Janus is not loaded, goes to handle_pixart). One image at a time,
// under image_mu_.
void OpenAiServer::handle_images(const http::Request& req,
                                 http::ServerResponse& res,
                                 const http::RequestContext& ctx) {
    auth_event("create", "images.generations", ctx.identity);
    // The body is parsed once (i#1759) and the model picked from
    // one table (image_routes.cpp).
    json body;
    std::exception_ptr bad;
    try {
        body = http::parse_json(req.body);
    } catch (const std::exception&) {
        bad = std::current_exception();
    }
    ImageLoaded on;
    on.ideogram46 = ideogram46_ != nullptr;
    on.qwen21 = qwen21_ != nullptr;
    on.flux2 = flux2_ != nullptr;
    on.hidream = hidream_ != nullptr;
    on.qwen_image = qwen_image_ != nullptr;
    on.flux = flux_ != nullptr;
    on.pixart = pixart_ != nullptr;
    on.janus = vq16_ && janus_;
    // A request naming --image-model-name picks as its family (i#1890).
    const std::string asked = body_model(body);
    const ImageModel pick = pick_image_model(
        pick_name(asked, opt_.image_model_name, renamed_family_), on);
    if (pick == ImageModel::kNone) {
        set_unavailable(res,
                        "image generation is not configured (needs "
                        "--image-decoder and a Janus-Pro model, or "
                        "--image-model)");
        return;
    }
    if (bad) {
        // The 400 the picked handler gave when it parsed again.
        set_parse_error(res, bad);
        return;
    }
    switch (pick) {
    case ImageModel::kIdeogram46:
        handle_ideogram46(body, res, ctx);
        return;
    case ImageModel::kQwen21:
        handle_qwen21(body, res, ctx);
        return;
    case ImageModel::kFlux2:
        handle_flux2(body, res, ctx);
        return;
    case ImageModel::kHidream:
        handle_hidream(body, res, ctx);
        return;
    case ImageModel::kQwenImage:
        handle_qwen_image(body, res, ctx);
        return;
    case ImageModel::kFlux:
        handle_flux(body, res, ctx, false);
        return;
    case ImageModel::kPixart:
        handle_pixart(body, res, ctx);
        return;
    case ImageModel::kNotLoaded:
        set_not_loaded(res, body_model(body), "image generation");
        return;
    case ImageModel::kNeedsName:
        set_error(res, std::invalid_argument(
                           "image generation needs a model here: " +
                           name_one_of(image_model_names(on))));
        return;
    case ImageModel::kJanus:
    case ImageModel::kNone:
        break;
    }
    try {
        const auto prompt = require_prompt(body);
        require_one_image(body);
        // The model makes one fixed size: grid codes per side,
        // upscale() pixels per code (24 * 16 = 384).
        const std::uint32_t side = janus_->grid() * vq16_->upscale();
        const std::string size =
            std::to_string(side) + "x" + std::to_string(side);
        if (body.contains("size") &&
            (!body["size"].is_string() ||
             body["size"].get<std::string>() != size)) {
            throw std::invalid_argument("size must be " + size);
        }
        require_b64_json(body);
        // Guidance and sampling; the defaults are the
        // reference's (CFG 5, temperature 1). temperature 0
        // picks the argmax code at each step.
        image::JanusImageGen::Params p;
        p.cfg = janus_->cfg_scale();
        auto num = [&](const char* k, float& dst) {
            if (!body.contains(k)) return;
            if (!body[k].is_number()) {
                throw std::invalid_argument(
                    std::string(k) + " must be a number");
            }
            dst = checked_float(body[k].get<double>(), k);
        };
        num("cfg", p.cfg);
        num("temperature", p.temperature);
        if (!std::isfinite(p.cfg) || p.cfg < 0.0f ||
            !std::isfinite(p.temperature) || p.temperature < 0.0f) {
            throw std::invalid_argument(
                "need finite cfg >= 0 and temperature >= 0");
        }
        p.seed = read_seed(body);

        using Clock = std::chrono::steady_clock;
        const auto ids = janus_->prompt_ids(tok_, prompt);
        std::vector<std::int32_t> codes;
        std::vector<float> chw;
        Clock::time_point t0, t1, t2;
        {
            const auto lk = try_image_lock(image_mu_, res, 30);
            if (!lk.owns_lock()) return;
            t0 = Clock::now();
            codes = janus_->generate(model_, ids, p,
                                     ctx.client_alive);
            t1 = Clock::now();
            if (codes.size() == janus_->image_tokens()) {
                chw = vq16_->decode(codes, janus_->grid(),
                                    janus_->grid());
            }
            t2 = Clock::now();
        }
        if (chw.empty()) {
            // The client went away mid-generation; nobody reads
            // this.
            res.status = 499;
            return;
        }
        const auto png =
            image::encode_png(image::to_rgb8(chw, side, side),
                              {.w = side, .h = side});
        const auto ms = [](auto a, auto b) {
            return std::to_string(
                std::chrono::duration<double, std::milli>(b - a)
                    .count());
        };
        // The seed actually used, so any image can be replayed;
        // and where the time went (codes, then pixels).
        res.set_header("X-Image-Seed", std::to_string(p.seed));
        set_model_headers(res, janus_headers_);
        res.set_header("Server-Timing", "generate;dur=" +
                                            ms(t0, t1) +
                                            ", decode;dur=" +
                                            ms(t1, t2));
        set_png_reply(res, png);
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// POST /v1/images/edits with Qwen-Image-Edit (i#616): image (a
// base64 PNG or JPEG, or a data: URL of one) and prompt -> the edited
// image, as b64_json. Extensions to the OpenAI shape: negative_prompt
// (true CFG when true_cfg_scale is over 1; default none),
// true_cfg_scale (default 4), steps (2 to 100, default 50) and seed.
// size "WxH" sets the output (default: the reference's aspect at
// about 1024 x 1024 pixels), each side floored to a multiple of 16,
// up to 2048. auto_resize false (default true) encodes the reference
// at the output's area when below about 1024 x 1024 (i#670). One
// image at a time, under image_mu_.
void OpenAiServer::handle_qwen_edit(const json& body,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
    try {
        image::QwenEditPipeline::Request p;
        p.prompt = require_prompt(body);
        // An optional: set, it runs true CFG (true_cfg_scale over 1),
        // so an absent field must leave it empty.
        p.negative_prompt = body_optional_string(body, "negative_prompt");
        require_one_image(body);
        require_b64_json(body);
        if (!body.contains("image")) {
            throw std::invalid_argument(
                "image must be a base64 PNG or JPEG, or a data: URL of "
                "one");
        }
        image::DecodeLimits lim;
        lim.max_bytes = opt_.max_body_bytes;
        p.reference = image::decode_image(
            image_input_bytes(body["image"], opt_.max_body_bytes), lim);
        // Any side from 16 to 2048: the pipeline floors it to 16.
        read_size(body, {.lo = 16, .hi = 2048}, p.width, p.height);
        read_steps(body, 2, 100, p.steps);
        if (body.contains("auto_resize")) {
            if (!body["auto_resize"].is_boolean()) {
                throw std::invalid_argument(
                    "auto_resize must be a boolean");
            }
            p.auto_resize = body["auto_resize"].get<bool>();
        }
        if (body.contains("true_cfg_scale")) {
            const auto& g = body["true_cfg_scale"];
            if (!g.is_number() || !std::isfinite(g.get<double>()) ||
                g.get<double>() < 0.0 || g.get<double>() > 100.0) {
                throw std::invalid_argument(
                    "true_cfg_scale must be from 0 to 100");
            }
            p.true_cfg_scale = static_cast<float>(g.get<double>());
        }
        p.seed = read_seed(body);
        // The MMDiT on diffusion_engine()'s pick (i#1617), the VAE
        // and the vision tower on vae_engine()'s (i#1661); the
        // language model always on the CPU.
        const auto& op = *diffusion_engine().ops;
        image::QwenEditPipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        std::uint32_t w = 0, h = 0;
        {
            const auto lk = try_image_lock(image_mu_, res, 60);
            if (!lk.owns_lock()) return;
            rgb = qwen_edit_->edit(p, op, ctx.client_alive, w, h, &took,
                                   vae_engine().ops);
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, w, h, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// Qwen-Image 2.1 edits (i#1528): image is one base64 PNG or JPEG (or
// a data: URL), or an array of up to 10, each resized to about
// resolution x resolution pixels (the pipeline's output_resolution,
// 1024 by default). Without size, the output takes the last image's
// aspect at that area.
void OpenAiServer::handle_qwen21_edit(const json& body,
                                      http::ServerResponse& res,
                                      const http::RequestContext& ctx) {
    try {
        image::QwenImage21Pipeline::Request p;
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (!body.contains("image") ||
            !(body["image"].is_string() ||
              (body["image"].is_array() && !body["image"].empty() &&
               body["image"].size() <= 10))) {
            throw std::invalid_argument(
                "image must be a base64 PNG or JPEG, a data: URL of one, "
                "or an array of 1 to 10 of them");
        }
        // The lock before the decode (i#1691), as handle_hidream_edit.
        auto lk = try_image_lock(image_mu_, res, 60);
        if (!lk.owns_lock()) return;
        const json list = body["image"].is_array()
                              ? body["image"]
                              : json::array({body["image"]});
        const std::vector<image::Rgb8> refs = decode_request_images(
            list, opt_.max_body_bytes, image_decodes_);
        // The pipeline's output_resolution (1024 by default).
        std::uint32_t resolution = 1024;
        if (body.contains("resolution")) {
            const auto& v = body["resolution"];
            if (!v.is_number_integer() || v.get<std::int64_t>() < 256 ||
                v.get<std::int64_t>() > 2048) {
                throw std::invalid_argument(
                    "resolution must be an integer from 256 to 2048");
            }
            resolution = static_cast<std::uint32_t>(v.get<std::int64_t>());
        }
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(body_string(body, "size"));
        } else {
            std::tie(p.width, p.height) =
                image::QwenImage21Pipeline::dimensions(
                    static_cast<double>(resolution) * resolution,
                    static_cast<double>(refs.back().w) /
                        static_cast<double>(refs.back().h));
        }
        read_steps(body, 2, 100, p.steps);
        p.seed = read_seed(body);
        image::QwenImage21Pipeline::validate(p);
        const auto& op = *diffusion_engine().ops;
        using Clock = std::chrono::steady_clock;
        std::vector<std::uint8_t> rgb;
        Clock::time_point t0, t1;
        {
            t0 = Clock::now();
            rgb = qwen21_->edit(p, refs, resolution, op,
                                ctx.client_alive, vae_engine().ops);
            t1 = Clock::now();
            lk.unlock();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, p.width, p.height, p.seed, image_headers_,
                    timing_ms("total", t0, t1));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// FLUX.2 klein edits (i#1516): image is one base64 PNG or JPEG (or a
// data: URL), or an array of up to 10. Without size, the output takes
// the first reference's prepared size (the pipeline's default).
void OpenAiServer::handle_flux2_edit(const json& body,
                                     http::ServerResponse& res,
                                     const http::RequestContext& ctx) {
    try {
        image::Flux2Pipeline::Request p;
        p.steps = flux2_->default_steps();
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (!body.contains("image") ||
            !(body["image"].is_string() ||
              (body["image"].is_array() && !body["image"].empty() &&
               body["image"].size() <= 10))) {
            throw std::invalid_argument(
                "image must be a base64 PNG or JPEG, a data: URL of one, "
                "or an array of 1 to 10 of them");
        }
        // The lock before the decode (i#1691), as handle_hidream_edit.
        auto lk = try_image_lock(image_mu_, res, 60);
        if (!lk.owns_lock()) return;
        std::vector<image::Flux2Pipeline::Reference> refs;
        const json list = body["image"].is_array()
                              ? body["image"]
                              : json::array({body["image"]});
        for (const auto& img : decode_request_images(
                 list, opt_.max_body_bytes, image_decodes_)) {
            refs.push_back(image::Flux2Pipeline::prepare_reference(img));
        }
        // The reference's default; a wide reference can pass the
        // 2048 cap of size (up to 2896 x 352) at about 2^20 pixels
        // (i#1533).
        p.width = refs.front().w;
        p.height = refs.front().h;
        read_size(body, kFlux2Size, p.width, p.height);
        read_steps(body, 1, 50, p.steps);
        p.seed = read_seed(body);
        read_guidance(body, p.guidance);  // dev's; klein ignores it
        const auto& op = *diffusion_engine().ops;
        image::Flux2Pipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            rgb = flux2_->edit(p, refs, op, ctx.client_alive, &took,
                               vae_engine().ops);
            lk.unlock();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        reply_image(res, rgb, p.width, p.height, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// Ideogram 4.6 dev edits (i#1547): image is one base64 PNG or JPEG
// (or a data: URL), or an array of up to 10. Without size, the image
// is made at the first reference's size snapped to the 32-pixel
// reference grid, then resized (BICUBIC) to that reference's size,
// as the reference's __call__ does. Then, unless snapback is false,
// an output of the first reference's size gets the reference's
// snapback post-process (image::diff_snapback, i#1552).
void OpenAiServer::handle_ideogram46_edit(const json& body,
                                          http::ServerResponse& res,
                                          const http::RequestContext& ctx) {
    try {
        image::Ideogram46Pipeline::Request p;
        p.prompt = require_prompt(body);
        require_one_image(body);
        require_b64_json(body);
        if (!body.contains("image") ||
            !(body["image"].is_string() ||
              (body["image"].is_array() && !body["image"].empty() &&
               body["image"].size() <= 10))) {
            throw std::invalid_argument(
                "image must be a base64 PNG or JPEG, a data: URL of one, "
                "or an array of 1 to 10 of them");
        }
        // The lock before the decode (i#1691), as handle_hidream_edit.
        auto lk = try_image_lock(image_mu_, res, 60);
        if (!lk.owns_lock()) return;
        const json list = body["image"].is_array()
                              ? body["image"]
                              : json::array({body["image"]});
        const std::vector<image::Rgb8> refs = decode_request_images(
            list, opt_.max_body_bytes, image_decodes_);
        std::uint32_t out_w = 0, out_h = 0;  // 0: req's size
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(body_string(body, "size"));
        } else {
            std::tie(p.width, p.height) =
                image::Ideogram46Pipeline::snap_reference_size(
                    refs.front().w, refs.front().h);
            out_w = refs.front().w;
            out_h = refs.front().h;
        }
        read_steps(body, 1, 100, p.steps);
        p.seed = read_seed(body);
        bool snapback = true;
        if (body.contains("snapback")) {
            if (!body["snapback"].is_boolean()) {
                throw std::invalid_argument("snapback must be a boolean");
            }
            snapback = body["snapback"].get<bool>();
        }
        image::Ideogram46Pipeline::validate(p);
        const auto& op = *ideogram_engine().ops;  // as the t2i route
        image::Ideogram46Pipeline::Timing took;
        std::vector<std::uint8_t> rgb;
        {
            rgb = ideogram46_->edit(p, refs, op, ctx.client_alive, &took,
                                    vae_engine().ops);
            lk.unlock();
        }
        if (rgb.empty()) {
            res.status = 499;  // the client went away
            return;
        }
        std::uint32_t w = p.width, h = p.height;
        if (out_w != 0 && (out_w != w || out_h != h)) {
            image::Rgb8 made{w, h, std::move(rgb)};
            rgb = image::resize_bicubic(made, out_w, out_h,
                                        image::Pillow::v13)
                      .rgb;
            w = out_w;
            h = out_h;
        }
        if (snapback && w == refs.front().w && h == refs.front().h) {
            rgb = image::diff_snapback(image::Rgb8{w, h, std::move(rgb)},
                                       refs.front())
                      .rgb;
        }
        reply_image(res, rgb, w, h, p.seed, image_headers_,
                    stage_timing(took));
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

// POST /v1/images/edits: Qwen-Image-Edit (handle_qwen_edit) or FLUX.1
// Kontext (handle_flux): the image and the prompt -> the edited
// image, as b64_json. A JSON body with the image as base64 or a
// data: URL (OpenAI's multipart form is not parsed). 503 unless
// --image-model loaded one of the two.
void OpenAiServer::handle_edits(const http::Request& req,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx) {
    auth_event("create", "images.edits", ctx.identity);
    // Parsed once and picked from one table (i#1759), as the
    // generations. A pipeline edits only with its encoder or tower
    // loaded; a FLUX.1 dev or schnell checkpoint (flux.kontext
    // false) does not edit (i#648).
    json body;
    std::exception_ptr bad;
    try {
        body = http::parse_json(req.body);
    } catch (const std::exception&) {
        bad = std::current_exception();
    }
    EditLoaded on;
    on.ideogram46 = ideogram46_ && ideogram46_->may_edit();
    on.flux2 = flux2_ && flux2_->may_edit();
    on.qwen21 = qwen21_ && qwen21_->may_edit();
    on.hidream = hidream_vision_ != nullptr;
    on.qwen_edit = qwen_edit_ != nullptr;
    on.flux_kontext = flux_ && flux_->may_edit();
    // A request naming --image-model-name picks as its family (i#1890).
    const std::string asked = body_model(body);
    const EditModel pick = pick_edit_model(
        pick_name(asked, opt_.image_model_name, renamed_family_), on);
    if (pick == EditModel::kNone) {
        set_unavailable(res,
                        "image edits are not configured (needs "
                        "--image-model with a Qwen-Image-Edit or "
                        "FLUX.1 Kontext pipeline)");
        return;
    }
    if (bad) {
        set_parse_error(res, bad);
        return;
    }
    switch (pick) {
    case EditModel::kIdeogram46:
        handle_ideogram46_edit(body, res, ctx);
        return;
    case EditModel::kFlux2:
        handle_flux2_edit(body, res, ctx);
        return;
    case EditModel::kQwen21:
        handle_qwen21_edit(body, res, ctx);
        return;
    case EditModel::kHidream:
        handle_hidream_edit(body, res, ctx);
        return;
    case EditModel::kQwenEdit:
        handle_qwen_edit(body, res, ctx);
        return;
    case EditModel::kFluxKontext:
        handle_flux(body, res, ctx, true);
        return;
    case EditModel::kNotLoaded:
        set_not_loaded(res, body_model(body), "image edits");
        return;
    case EditModel::kNeedsName:
        // HiDream-O1 and another edit model: neither takes an
        // unnamed edit (i#1816).
        set_error(res, std::invalid_argument(
                           "image edits need a model here: " +
                           name_one_of(edit_model_names(on))));
        return;
    case EditModel::kNone:
        return;
    }
}

bool OpenAiServer::videos_on(http::ServerResponse& res) {
    if (!video_jobs_) {
        set_unavailable(res, "video generation is not configured "
                             "(needs --video-model)");
        return false;
    }
    if (!ffmpeg_) {
        not_implemented(res, "video needs ffmpeg to encode the MP4: "
                             "install it, or point --ffmpeg at it");
        return false;
    }
    return true;
}

// POST /v1/videos: prompt, size ("WxH", multiples of 32 up to 1280;
// default 512x320), seconds (a string, as OpenAI sends it, or a
// number; default 2), input_reference.image_url (a data: URL: the
// first frame), and locus's fps (default 30), sampling ("stochastic",
// the default, or "deterministic") and seed. The clip has 8 k + 1
// frames, k = round(seconds * fps / 8), at most 257.
void OpenAiServer::handle_videos(const http::Request& req,
                                 http::ServerResponse& res,
                                 const http::RequestContext& ctx) {
    auth_event("create", "videos", ctx.identity);
    if (!videos_on(res)) return;
    try {
        const json body = http::parse_json(req.body);
        if (!body.is_object()) {
            throw std::invalid_argument("the body must be a JSON object");
        }
        image::LtxvPipeline::Request p;
        p.prompt = require_prompt(body);
        std::string size = "512x320";
        if (body.contains("size")) {
            if (!body["size"].is_string()) {
                throw std::invalid_argument("size must be a string");
            }
            size = body["size"].get<std::string>();
        }
        std::tie(p.width, p.height) = parse_size_wxh(size);
        double seconds = 2.0;
        if (body.contains("seconds")) {
            const json& s = body["seconds"];
            if (s.is_number()) {
                seconds = s.get<double>();
            } else if (s.is_string()) {
                const std::string t = s.get<std::string>();
                std::size_t used = 0;
                try {
                    seconds = std::stod(t, &used);
                } catch (const std::exception&) {
                    used = 0;
                }
                if (used == 0 || used != t.size()) {
                    throw std::invalid_argument(
                        "seconds must be a number");
                }
            } else {
                throw std::invalid_argument("seconds must be a number");
            }
        }
        if (!std::isfinite(seconds) || seconds <= 0.0) {
            throw std::invalid_argument("seconds must be positive");
        }
        if (body.contains("fps")) {
            if (!body["fps"].is_number() ||
                !(body["fps"].get<double>() > 0.0 &&
                  body["fps"].get<double>() <= 60.0)) {
                throw std::invalid_argument(
                    "fps must be a number in (0, 60]");
            }
            p.frame_rate = body["fps"].get<float>();
        }
        const double k = std::round(seconds * p.frame_rate / 8.0);
        constexpr std::uint32_t kMaxK =
            (image::LtxvPipeline::kMaxFrames - 1) / 8;  // 32
        if (k > static_cast<double>(kMaxK)) {
            throw std::invalid_argument(
                "seconds * fps must be at most 256 frames");
        }
        p.frames = 8 * static_cast<std::uint32_t>(k) + 1;
        if (body.contains("sampling")) {
            const json& s = body["sampling"];
            if (s == "stochastic") {
                p.stochastic = true;
            } else if (s == "deterministic") {
                p.stochastic = false;
            } else {
                throw std::invalid_argument(
                    "sampling must be \"stochastic\" or "
                    "\"deterministic\"");
            }
        }
        p.seed = read_seed(body);
        if (body.contains("input_reference")) {
            const json& ref = body["input_reference"];
            if (!ref.is_object() || ref.contains("file_id") ||
                !ref.contains("image_url")) {
                throw std::invalid_argument(
                    "input_reference must be {\"image_url\": a data: "
                    "URL} (file ids are not supported)");
            }
            if (!ltxv_->can_condition()) {
                not_implemented(res,
                                "image to video needs the LTX VAE with "
                                "its encoder (reconvert it with "
                                "convert-ltxv.py)");
                return;
            }
            image::DecodeLimits lim;
            lim.max_bytes = opt_.max_body_bytes;
            p.image = image::decode_image(
                data_url_bytes(ref["image_url"], opt_.max_body_bytes),
                lim);
        }
        image::LtxvPipeline::check(p);

        video::VideoJob meta;
        meta.model = "ltx-video";
        meta.prompt = p.prompt;
        meta.size = size;
        char secs[32];
        std::snprintf(secs, sizeof secs, "%g",
                      (p.frames - 1) / static_cast<double>(p.frame_rate));
        meta.seconds = secs;
        // The job: denoise and decode under image_mu_ (so a clip and
        // an image never run together), then ffmpeg. alive() is
        // polled before each of the 8 DiT steps and the decode, which
        // gives the progress.
        const auto job = video_jobs_->submit(
            meta,
            [this, p](const std::string& out,
                      const std::function<void(int)>& progress,
                      const std::function<bool()>& alive) {
                std::vector<std::vector<std::uint8_t>> frames;
                {
                    std::lock_guard<std::mutex> lk(image_mu_);
                    int polls = 0;
                    const auto& op = *video_engine().ops;
                    // The decode takes about three times the 8 DiT
                    // steps (M2 Pro, 512x320x65: 170 s vs 60 s), so
                    // the steps span 0 to 30 and the decode 30 to 90.
                    frames = ltxv_->generate(p, op, [&] {
                        progress(30 * polls++ / 8);
                        return alive();
                    });
                }
                if (frames.empty()) {
                    throw std::runtime_error("cancelled");
                }
                progress(90);
                video::encode_mp4(*ffmpeg_, frames, p.width, p.height,
                                  p.frame_rate, out, alive);
            });
        if (!job) {
            set_unavailable(res, "too many video jobs; retry later", 60);
            return;
        }
        res.set_header("X-Video-Seed", std::to_string(p.seed));
        res.set_content(video_json(*job).dump(-1, ' ', false, kLossy),
                        "application/json");
    } catch (const std::exception& e) {
        set_error(res, e);
    }
}

void OpenAiServer::handle_video_by_id(const http::Request& req,
                                      http::ServerResponse& res) {
    if (!videos_on(res)) return;
    const std::string id = video_id(req.path);
    const auto job = video_jobs_->get(id);
    if (!job) {
        video_not_found(res, id);
        return;
    }
    res.set_content(video_json(*job).dump(-1, ' ', false, kLossy),
                    "application/json");
}

// The MP4 of a completed job; 409 while it is queued or running, or
// when it failed.
void OpenAiServer::handle_video_content(const http::Request& req,
                                        http::ServerResponse& res) {
    if (!videos_on(res)) return;
    const std::string id = video_id(req.path);
    const auto job = video_jobs_->get(id);
    if (!job) {
        video_not_found(res, id);
        return;
    }
    if (job->status != "completed") {
        res.status = 409;
        res.set_content(make_error("video " + id + " is " + job->status +
                                   ", not completed")
                            .dump(-1, ' ', false, kLossy),
                        "application/json");
        return;
    }
    // The file can expire between get() and the open: then a 404.
    std::ifstream f(job->file, std::ios::binary);
    if (!f.is_open()) {
        video_not_found(res, id);
        return;
    }
    std::string mp4((std::istreambuf_iterator<char>(f)),
                    std::istreambuf_iterator<char>());
    if (!f.good() && !f.eof()) {
        set_error(res, std::runtime_error("cannot read the video file"));
        return;
    }
    res.set_content(std::move(mp4), "video/mp4");
}

}  // namespace locus::server
