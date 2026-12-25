#include "locus/server/server.hpp"

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/audio/snac.hpp"
#include "locus/audio/wav.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/http/base64.hpp"
#include "locus/http/json_body.hpp"
#include "locus/http/loop_server.hpp"
#include "locus/http/metrics_text.hpp"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/gpu_profile.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/image/classifier.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/janus.hpp"
#include "locus/image/hidream.hpp"
#include "locus/image/hidream_sampler.hpp"
#include "locus/image/janus_chat.hpp"
#include "locus/image/janus_vision.hpp"
#include "locus/image/qwen_vision.hpp"
#include "locus/image/qwen_vl_chat.hpp"
#include "locus/image/flux2_pipeline.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/pipeline/text_encoder_client.hpp"
#include "locus/image/ideogram46_pipeline.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "locus/image/flux_pipeline.hpp"
#include "locus/image/ltxv_pipeline.hpp"
#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/png.hpp"
#include "locus/image/qwen_edit_pipeline.hpp"
#include "locus/image/qwen_image_pipeline.hpp"
#include "locus/image/snapback.hpp"
#include "locus/image/vq16.hpp"
#include "locus/model/codec.hpp"
#include "locus/model/expert_metrics.hpp"
#include "locus/model/gbnf.hpp"
#include "locus/model/json_schema_gbnf.hpp"
#include "locus/model/sampling.hpp"
#include "locus/server/errors.hpp"
#include "locus/server/image_engine.hpp"
#include "locus/server/request_checks.hpp"
#include "locus/server/responses.hpp"
#include "locus/server/image_lora.hpp"
#include "locus/server/tools.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/helper_spawn.hpp"
#include "locus/sys/meminfo.hpp"
#include "locus/sys/perf_counters.hpp"
#include "locus/video/jobs.hpp"

namespace locus::server {

namespace {

using http::MetricsText;
using nlohmann::json;

/** dump()'s error handler for every response body: invalid UTF-8 (a
 * parse error quoting the request, text cut mid-character) becomes
 * U+FFFD instead of throwing type_error.316 out of a handler (i#243). */
constexpr auto kLossy = json::error_handler_t::replace;

/** One route's engine: the backend's name (for the startup log) and
 *  the ops the route runs with. Each route takes its ops from one of
 *  the *_engine() functions below, and OpenAiServer::engines() its
 *  names, so the log cannot drift from what runs. */
struct EngineChoice {
    std::string_view name;
    const backend::Ops* ops;  // null: encoder_engine()'s CPU
    std::string_view why = {};  // diffusion_engine(): the pick's reason
};

/** The embedding and rerank models' engine for their large passes
 *  (EmbeddingModel::kGpuMacs): the Vulkan image ops where the GPU
 *  imports host memory, as for PixArt (the weights stay in the GGUF
 *  mapping, #512); else the CUDA ops when a CUDA device is usable, the
 *  matrices through its batched matvec (i#519); else the Vulkan image
 *  ops on a device measured faster than the CPU (a discrete GPU), which
 *  copy the weights into the device pool: under 700 MB for these models
 *  (i#680); else the CPU everywhere (null ops). Not on V3D or llvmpipe,
 *  which run these passes slower than the CPU (i#612). */
EngineChoice encoder_engine() {
    if (backend::vulkan_imports_host_memory()) {
        return {"vulkan", &backend::vulkan_image_ops()};
    }
    const backend::Backend* cuda = backend::find_backend("cuda");
    if (cuda != nullptr && cuda->available) {
        return {"cuda", &cuda->ops};
    }
    // vulkan_kernels_build last: on a discrete GPU it builds the State
    // (the kernels) once, which this pick then uses.
    if (backend::vulkan_backend_usable() &&
        backend::vulkan_device_beats_cpu() &&
        backend::vulkan_kernels_build()) {
        return {"vulkan", &backend::vulkan_image_ops()};
    }
    return {backend::best_backend().name, nullptr};
}

const backend::Ops* encoder_gpu_ops() { return encoder_engine().ops; }

/** LTX-Video's engine: its linears on the GPU when the Vulkan device
 *  imports host memory (unified memory: the mmapped weights cost it
 *  nothing), else on the CPU backend, whatever --backend picked for the
 *  LLM. A discrete GPU would copy its weights into the pool, evicting
 *  the LLM's. It has no CUDA path yet (i#1617). */
EngineChoice video_engine() {
    if (backend::vulkan_imports_host_memory()) {
        return {"vulkan", &backend::vulkan_image_ops()};
    }
    const backend::Backend& cpu = backend::best_backend();
    return {cpu.name, &cpu.ops};
}

/** The CUDA device's ops for the diffusion models: cuda_image_ops
 *  (i#1610), so each model's CUDA path (CudaSeq whole steps, conv2d_cuda,
 *  cuda_linear_tokens) takes over where it tests for this object, and
 *  the rest runs its linears through the CUDA batched matvec. */
const backend::Ops& cuda_diffusion_ops() { return backend::cuda_image_ops(); }

/** The diffusion models' engine (PixArt, FLUX, Qwen-Image and its
 *  edits, Qwen-Image 2.1, Ideogram 4.6): pick_image_engine (i#1617), so
 *  unified-memory Vulkan, else the CPU backend, whatever --backend
 *  picked for the LLM; LOCUS_IMAGE_ENGINE=cpu, vulkan or cuda forces
 *  one. Picked once; an engine the host cannot run throws, and the
 *  server calls this when it loads an image model, so that fails at
 *  start. */
EngineChoice diffusion_engine() {
    static const ImageEnginePick pick = [] {
        const char* forced = std::getenv("LOCUS_IMAGE_ENGINE");
        ImageEngineHost host;
        host.unified_vulkan = backend::vulkan_imports_host_memory();
        const backend::Backend* cuda = backend::find_backend("cuda");
        host.cuda_usable = cuda != nullptr && cuda->available;
        // Probed only when asked for: a discrete device is never the
        // automatic pick, and the probe builds its kernels.
        host.vulkan_usable =
            host.unified_vulkan ||
            (forced != nullptr && std::string_view(forced) == "vulkan" &&
             backend::vulkan_backend_usable() &&
             backend::vulkan_kernels_build());
        return pick_image_engine(host, forced);
    }();
    switch (pick.engine) {
        case ImageEngine::kVulkan:
            return {"vulkan", &backend::vulkan_image_ops(), pick.why};
        case ImageEngine::kCuda:
            return {"cuda", &cuda_diffusion_ops(), pick.why};
        case ImageEngine::kCpu:
            break;
    }
    const backend::Backend& cpu = backend::best_backend();
    return {cpu.name, &cpu.ops, pick.why};
}

/** FLUX.1's engine (schnell, dev, Kontext): the Metal image ops where a
 *  Metal device is usable (i#1057): metal::Seq runs a whole DiT step,
 *  and gives the device lock up between batches, so Metal text decode
 *  waits at most one block. M4 Max, Kontext Q8_0 DiT step, Metal
 *  against Vulkan (docs/HOSTS.md, #1044): 512 px 4.30 s against 4.88 s,
 *  1024 px 16.4 s against 17.6 s.
 *  LOCUS_FLUX_METAL=0, or no Metal device: diffusion_engine(). */
EngineChoice flux_engine() {
    static const bool on = [] {
        const char* e = std::getenv("LOCUS_FLUX_METAL");
        return e == nullptr || std::string_view(e) != "0";
    }();
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

/** PixArt's DiT engine: as flux_engine (i#1057), the Metal image ops
 *  where a Metal device is usable; T5 and the VAE stay on
 *  diffusion_engine(). LOCUS_PIXART_METAL=0 keeps diffusion_engine()
 *  for the DiT too. */
EngineChoice pixart_engine() {
    static const bool on = [] {
        const char* e = std::getenv("LOCUS_PIXART_METAL");
        return e == nullptr || std::string_view(e) != "0";
    }();
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

/** Ideogram 4.6's DiT engine (i#1638): as pixart_engine, the Metal image
 *  ops where a Metal device is usable; the VAE stays on
 *  diffusion_engine() and the text encoder on the CPU. M4 Max, one DiT
 *  step, Metal against Vulkan: Q8_0 512 px 2.54 s against 4.03 s,
 *  1024 px 15.2 s against 16.3 s; the VAE decode at 1024 px is faster
 *  on Vulkan (4.27 s against 5.25 s). LOCUS_IDEOGRAM_METAL=0 keeps
 *  diffusion_engine() for the DiT too. A CUDA branch (i#1617) would go
 *  between Metal and diffusion_engine(). */
EngineChoice ideogram_engine() {
    static const bool on = [] {
        const char* e = std::getenv("LOCUS_IDEOGRAM_METAL");
        return e == nullptr || std::string_view(e) != "0";
    }();
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

/** Janus's vision tower: the GPU as for the diffusion models; else the
 *  active backend when it splits rows (a CPU one), else the best CPU
 *  backend, as one device call per linear would be slow. */
EngineChoice vision_engine(const backend::Backend& active) {
    if (backend::vulkan_imports_host_memory()) {
        return {"vulkan", &backend::vulkan_image_ops()};
    }
    if (backend::splits_rows(active.ops)) {
        return {active.name, &active.ops};
    }
    const backend::Backend& cpu = backend::best_backend();
    return {cpu.name, &cpu.ops};
}

/** @returns whether the classifier's convolutions run on Vulkan (they
 *  do not run on CUDA). */
bool classify_on_gpu() { return backend::vulkan_imports_host_memory(); }

/** @returns "<name> (CPU)", or "<name> (GPU: <device>)" for a GPU one. */
std::string engine_label(std::string_view be) {
    std::string dev;
    if (be == "vulkan") {
        dev = backend::vulkan_device_name();
    } else if (be == "cuda") {
        dev = backend::cuda_device_name();
    } else if (be != "metal") {
        return std::string(be) + " (CPU)";
    }
    return std::string(be) + (dev.empty() ? " (GPU)" : " (GPU: " + dev + ")");
}

/** @returns The OpenAI flat error envelope. @param type
 *  invalid_request_error for a request the client got wrong; api_error
 *  for a condition that is not the request's fault (a cancellation). */
json make_error(const std::string& message,
                const char* type = "invalid_request_error") {
    return json{{"error", {{"message", message}, {"type", type}}}};
}

/**
 * Fills res for a request the guard model rejected (i#1106). Flagged:
 * 400, and on the OpenAI endpoints Azure OpenAI's filtered-prompt
 * fields (code "content_filter", param "prompt") plus the categories.
 * A guard that failed: 500, since the request was not judged.
 *
 * @param guard The rejecting guard's name.
 * @param anthropic Use the /v1/messages error shape.
 */
void set_guard_error(http::ServerResponse& res, const std::string& guard,
                     const GuardVerdict& v, bool anthropic) {
    const bool failed = v.kind == GuardVerdict::Kind::kMalformed;
    std::string msg =
        "the guard " + guard + " failed; the request was not run";
    if (!failed) {
        msg = "the request was flagged by the guard " + guard + ":";
        for (std::size_t i = 0; i < v.categories.size(); ++i) {
            msg += (i == 0 ? " " : ", ") + v.categories[i];
        }
    }
    res.status = failed ? 500 : 400;
    json body;
    if (anthropic) {
        body = json{{"type", "error"},
                    {"error",
                     {{"type", failed ? "api_error" : "invalid_request_error"},
                      {"message", msg}}}};
    } else if (failed) {
        body = make_error(msg, "server_error");
    } else {
        body = json{{"error",
                     {{"message", msg},
                      {"type", "invalid_request_error"},
                      {"param", "prompt"},
                      {"code", "content_filter"},
                      {"guard", guard},
                      {"categories", v.categories}}}};
    }
    res.set_content(body.dump(-1, ' ', false, kLossy), "application/json");
}

/** Fills res for an exception a handler caught: 400 with
 * invalid_request_error for a client error, else 500 with server_error
 * (see http_status_for). */
void set_error(http::ServerResponse& res, const std::exception& e) {
    res.status = http_status_for(e);
    const char* type =
        res.status == 400 ? "invalid_request_error" : "server_error";
    res.set_content(json{{"error", {{"message", e.what()}, {"type", type}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
}

/**
 * Fills res with a 503: the feature is off, or busy. The type is
 * server_error, so a client that branches on it does not take the
 * server's state for its own bad request; a busy server also sends
 * Retry-After (in seconds).
 */
void set_unavailable(http::ServerResponse& res, const std::string& message,
                     int retry_after_s = 0) {
    res.status = 503;
    if (retry_after_s > 0) {
        res.set_header("Retry-After", std::to_string(retry_after_s));
    }
    res.set_content(json{{"error", {{"message", message},
                                    {"type", "server_error"}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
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
 * The text of an OpenAI message's content: a string, or an array of
 * parts (the multimodal shape, which some clients send for plain text
 * too) whose "text" parts are joined with newlines, as the vision path
 * joins them. Image requests never get here (parse_vision_chat takes
 * them first), so any other part type is unsupported.
 */
std::string openai_text(const json& content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (!content.is_array()) {
        throw std::invalid_argument(
            "message content must be a string or an array of parts");
    }
    std::string out;
    for (const auto& p : content) {
        const std::string type = p.is_object() ? p.value("type", "") : "";
        if (type != "text" || !p.contains("text") || !p["text"].is_string()) {
            throw std::invalid_argument("unsupported content part: " +
                                        (type.empty() ? "(none)" : type));
        }
        if (!out.empty()) out += "\n";
        out += p["text"].get<std::string>();
    }
    return out;
}

/**
 * Parses and validates the OpenAI messages array. Tool history renders
 * as /v1/responses renders it: an assistant entry's tool_calls become
 * one assistant turn each (render_tool_call; its content, if any,
 * comes first), and a "tool" entry becomes a user turn
 * (render_tool_result) named after its tool_call_id's call.
 *
 * @param has_tool_history Set when the history holds a tool call or
 *     result.
 */
std::vector<chat::Message> parse_messages(const json& messages,
                                          bool* has_tool_history = nullptr) {
    std::vector<chat::Message> out;
    std::map<std::string, std::string> call_names;  // tool_call_id -> name
    const auto text_of = [](const json& m) {
        return m.contains("content") && !m["content"].is_null()
                   ? openai_text(m["content"])
                   : std::string();
    };
    for (const auto& m : messages) {
        if (!m.is_object()) {
            throw std::invalid_argument("messages must be objects");
        }
        const std::string role = m.value("role", "user");
        const bool calls = role == "assistant" && m.contains("tool_calls") &&
                           m["tool_calls"].is_array() &&
                           !m["tool_calls"].empty();
        if (role == "tool") {
            const auto it = call_names.find(m.value("tool_call_id", ""));
            const std::string name =
                it != call_names.end() ? it->second : m.value("name", "");
            out.push_back({"user", render_tool_result(name, text_of(m))});
            if (has_tool_history != nullptr) *has_tool_history = true;
            continue;
        }
        if (role != "system" && role != "user" && role != "assistant") {
            throw std::invalid_argument("unsupported message role: " + role);
        }
        if (!calls && !m.contains("content")) {
            throw std::invalid_argument("message content is missing");
        }
        const std::string text = text_of(m);
        if (!calls || !text.empty()) out.push_back({role, text});
        if (!calls) continue;
        for (const auto& c : m["tool_calls"]) {
            const json f = c.is_object() ? c.value("function", json::object())
                                         : json::object();
            const std::string name = f.value("name", "");
            if (c.is_object() && c.contains("id") && c["id"].is_string()) {
                call_names[c["id"].get<std::string>()] = name;
            }
            out.push_back(
                {"assistant",
                 render_tool_call(name, f.value("arguments", json()))});
        }
        if (has_tool_history != nullptr) *has_tool_history = true;
    }
    return out;
}

/**
 * Anthropic content is either a plain string or an array of content
 * blocks; we take the text of every {"type":"text"} block and
 * ignore the rest (parse_anthropic_messages renders tool_use and
 * tool_result blocks). @returns the text blocks joined with newlines,
 * as the vision
 * path joins them (Claude Code sends its system prompt as several
 * blocks; with no separator their words would run together).
 */
std::string anthropic_text(const json& content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_array()) {
        std::string out;
        for (const auto& block : content) {
            if (block.value("type", "") == "text" &&
                block.contains("text") &&
                block["text"].is_string()) {
                if (!out.empty()) out += "\n";
                out += block["text"].get<std::string>();
            }
        }
        return out;
    }
    throw std::invalid_argument(
        "content must be a string or an array of blocks");
}

/**
 * Parses an Anthropic /v1/messages body into chat::Message list:
 * one leading system message, then each user/assistant entry of
 * messages[]. The system text is the top-level `system` (string or
 * blocks) followed by every system-role entry of messages[], joined
 * with newlines: Claude Code sends one after the first user turn,
 * and chat templates expect a single system message first.
 *
 * Tool history renders as on the OpenAI paths (i#590), in block
 * order: a tool_use block is an assistant turn (render_tool_call of
 * its name and input), a tool_result block a user turn
 * (render_tool_result, named after its tool_use_id's call; an image in
 * it becomes "[image omitted]"); the text blocks around them are turns
 * of the message's role.
 *
 * @param has_tool_history Set when the history holds a tool block.
 */
std::vector<chat::Message> parse_anthropic_messages(
    const json& body, bool* has_tool_history = nullptr) {
    std::vector<chat::Message> out;
    std::string system;
    if (body.contains("system") && !body["system"].is_null()) {
        system = anthropic_text(body["system"]);
    }
    std::map<std::string, std::string> call_names;  // tool_use id -> name
    // A tool_result's content: a string, or blocks (text, images).
    const auto result_text = [](const json& c) {
        if (c.is_string()) return c.get<std::string>();
        std::string t;
        if (!c.is_array()) return t;
        for (const auto& b : c) {
            const std::string type = b.is_object() ? b.value("type", "") : "";
            std::string piece;
            if (type == "text" && b.contains("text") && b["text"].is_string()) {
                piece = b["text"].get<std::string>();
            } else if (type == "image") {
                piece = "[image omitted]";
            } else {
                continue;
            }
            if (!t.empty()) t += "\n";
            t += piece;
        }
        return t;
    };
    for (const auto& m : body.at("messages")) {
        const std::string role = m.value("role", "user");
        if (role != "user" && role != "assistant" && role != "system") {
            throw std::invalid_argument("unsupported message role: " + role);
        }
        if (!m.contains("content")) {
            throw std::invalid_argument(
                "message must have content");
        }
        const json& content = m["content"];
        if (role == "system") {
            const std::string text = anthropic_text(content);
            if (!system.empty() && !text.empty()) system += "\n";
            system += text;
            continue;
        }
        const auto is_tool = [](const json& b) {
            const std::string t = b.is_object() ? b.value("type", "") : "";
            return t == "tool_use" || t == "tool_result";
        };
        const bool tools =
            content.is_array() &&
            std::any_of(content.begin(), content.end(), is_tool);
        if (!tools) {
            out.push_back({role, anthropic_text(content)});
            continue;
        }
        if (has_tool_history != nullptr) *has_tool_history = true;
        std::string text;  // text blocks since the last tool block
        const auto flush = [&] {
            if (!text.empty()) out.push_back({role, std::move(text)});
            text.clear();
        };
        for (const auto& b : content) {
            const std::string type = b.is_object() ? b.value("type", "") : "";
            if (type == "text" && b.contains("text") && b["text"].is_string()) {
                if (!text.empty()) text += "\n";
                text += b["text"].get<std::string>();
            } else if (type == "tool_use") {
                flush();
                const std::string name = b.value("name", "");
                if (b.contains("id") && b["id"].is_string()) {
                    call_names[b["id"].get<std::string>()] = name;
                }
                out.push_back(
                    {"assistant",
                     render_tool_call(name, b.value("input", json()))});
            } else if (type == "tool_result") {
                flush();
                const auto it = call_names.find(b.value("tool_use_id", ""));
                std::string output =
                    b.contains("content") ? result_text(b["content"]) : "";
                if (b.value("is_error", false)) output = "Error: " + output;
                out.push_back(
                    {"user",
                     render_tool_result(
                         it != call_names.end() ? it->second : "", output)});
            }
        }
        flush();
    }
    if (!system.empty()) {
        out.insert(out.begin(), chat::Message{"system", system});
    }
    return out;
}

/**
 * Reads sampling parameters common to both APIs from the request.
 * Unspecified -> greedy default (temperature 0), which keeps
 * responses deterministic unless the caller opts into sampling.
 * @returns {params, seed} (seed 0 = nondeterministic).
 */
std::pair<model::SamplingParams, std::uint64_t> parse_sampling(
    const json& body) {
    model::SamplingParams p;
    const auto num = [&](const char* k, float& dst) {
        if (body.contains(k) && body[k].is_number()) {
            dst = body[k].get<float>();
        }
    };
    num("temperature", p.temperature);
    num("top_p", p.top_p);
    num("min_p", p.min_p);
    num("repeat_penalty", p.repeat_penalty);
    num("frequency_penalty", p.frequency_penalty);
    num("presence_penalty", p.presence_penalty);
    if (body.contains("top_k") && body["top_k"].is_number_unsigned()) {
        p.top_k = body["top_k"].get<std::uint32_t>();
    }
    std::uint64_t seed = 0;
    if (body.contains("seed") && body["seed"].is_number_unsigned()) {
        seed = body["seed"].get<std::uint64_t>();
    }
    return {p, seed};
}

/**
 * The per-route HTTP series (i#285): requests by route and status code
 * (only codes seen), the request and response body sizes, the time from
 * head received to response written, and the requests in flight.
 */
void render_http_metrics(MetricsText& mt, const http::HttpMetrics& hm) {
    constexpr auto kRelaxed = std::memory_order_relaxed;
    const auto names = hm.names();
    mt.family("locus_http_requests_total",
              "HTTP requests answered, by route and status code.",
              "counter");
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto& r = hm.at(i);
        const std::string route = MetricsText::label("route", names[i]);
        for (std::size_t c = 0; c < r.codes.size(); ++c) {
            const std::uint64_t v = r.codes[c].load(kRelaxed);
            if (v == 0) continue;
            mt.value("locus_http_requests_total",
                     route + "," + MetricsText::label(
                                       "code", std::to_string(
                                                   http::HttpMetrics::kMinCode +
                                                   static_cast<int>(c))),
                     v);
        }
        if (const std::uint64_t v = r.out_of_range.load(kRelaxed); v != 0) {
            mt.value("locus_http_requests_total",
                     route + "," + MetricsText::label("code", "other"), v);
        }
    }
    const auto per_route = [&](const char* name, const char* help,
                               auto pick) {
        mt.family(name, help, "histogram");
        for (std::size_t i = 0; i < names.size(); ++i) {
            mt.histogram_series(name, MetricsText::label("route", names[i]),
                                pick(hm.at(i)).snapshot());
        }
    };
    per_route("locus_http_request_bytes", "Request body size, per route.",
              [](const auto& r) -> const auto& { return r.request_bytes; });
    per_route("locus_http_response_bytes",
              "Response body bytes written (stream payload included), per "
              "route.",
              [](const auto& r) -> const auto& { return r.response_bytes; });
    per_route("locus_http_request_seconds",
              "Request head received to response written, per route.",
              [](const auto& r) -> const auto& { return r.seconds; });
    // i#980: a stream whose producer failed after its head went out;
    // the client saw a truncated transfer, so a 200 alone hides it.
    mt.family("locus_http_stream_failures_total",
              "Streamed responses whose producer failed after the head, "
              "by route.",
              "counter");
    for (std::size_t i = 0; i < names.size(); ++i) {
        mt.value("locus_http_stream_failures_total",
                 MetricsText::label("route", names[i]),
                 hm.at(i).stream_failures.load(kRelaxed));
    }
    const std::int64_t f = hm.in_flight.load(kRelaxed);
    mt.gauge("locus_http_requests_in_flight",
             "Requests between head received and response written.",
             f > 0 ? static_cast<std::uint64_t>(f) : 0);
}

/**
 * The forward's wall time per stage and per (layer, stage) (i#285).
 * The per-layer series list each per-layer stage that has any time, for
 * every layer; embed, head and sample belong to no layer.
 */
void render_stage_metrics(MetricsText& mt, const model::StageMetrics& sm) {
    using model::Stage;
    constexpr auto kStages = static_cast<int>(Stage::kCount);
    const auto secs = [](std::uint64_t ns) {
        return static_cast<double>(ns) / 1e9;
    };
    mt.family("locus_stage_seconds_total",
              "Forward wall time per stage (CPU-side; all layers).",
              "counter");
    for (int i = 0; i < kStages; ++i) {
        const auto s = static_cast<Stage>(i);
        mt.value("locus_stage_seconds_total",
                 MetricsText::label("stage", model::stage_name(s)),
                 secs(sm.stage_ns(s)));
    }
    mt.family("locus_layer_seconds_total",
              "Forward wall time per layer and stage (CPU-side).",
              "counter");
    for (const Stage s : {Stage::kNorm, Stage::kAttention, Stage::kFfn,
                          Stage::kMoe, Stage::kLayer, Stage::kPrefetch}) {
        std::uint64_t any = 0;
        for (std::uint32_t l = 0; l < sm.layers(); ++l) any += sm.ns(l, s);
        if (any == 0) continue;  // e.g. moe on a dense model
        const std::string stage = MetricsText::label("stage",
                                                     model::stage_name(s));
        for (std::uint32_t l = 0; l < sm.layers(); ++l) {
            mt.value("locus_layer_seconds_total",
                     MetricsText::label("layer", std::to_string(l)) + "," +
                         stage,
                     secs(sm.ns(l, s)));
        }
    }
}

/**
 * Writes the GPU counters (i#285) of each API this process used: its
 * submits, kernels, host recording and wait time, device time and the
 * memory it holds per kind. An API with no submits and no memory is
 * left out.
 */
void render_gpu_metrics(MetricsText& mt) {
    using backend::GpuApi;
    using backend::MemKind;
    constexpr auto kRelaxed = std::memory_order_relaxed;
    const auto secs = [](std::uint64_t ns) {
        return static_cast<double>(ns) / 1e9;
    };
    std::vector<GpuApi> used;
    for (int a = 0; a < static_cast<int>(GpuApi::kCount); ++a) {
        const backend::GpuMetrics& gm =
            backend::gpu_metrics(static_cast<GpuApi>(a));
        bool any = gm.submits.load(kRelaxed) != 0;
        for (int k = 0; k < static_cast<int>(MemKind::kCount); ++k) {
            any = any || gm.held(static_cast<MemKind>(k)) != 0;
        }
        if (any) used.push_back(static_cast<GpuApi>(a));
    }
    if (used.empty()) return;
    const auto api = [](GpuApi a) {
        return MetricsText::label("api", backend::gpu_api_name(a));
    };
    const auto counter = [&](const char* name, const char* help,
                             auto get) {
        mt.family(name, help, "counter");
        for (const GpuApi a : used) {
            mt.value(name, api(a), get(backend::gpu_metrics(a)));
        }
    };
    counter("locus_gpu_submits_total",
            "Command batches (vulkan, metal) or synchronizing calls (cuda).",
            [&](const backend::GpuMetrics& gm) {
                return static_cast<double>(gm.submits.load(kRelaxed));
            });
    counter("locus_gpu_dispatches_total", "Kernels recorded (vulkan, metal).",
            [&](const backend::GpuMetrics& gm) {
                return static_cast<double>(gm.dispatches.load(kRelaxed));
            });
    // Dispatches by kernel and forward phase (metal, i#1381); only the
    // (kernel, phase) pairs that ran are listed.
    mt.family("locus_gpu_kernel_dispatches_total",
              "Kernels recorded, by kernel name and forward phase (metal).",
              "counter");
    for (const GpuApi a : used) {
        backend::for_each_kernel_count(
            a, [&](const std::string& name, const backend::KernelCount& c) {
                for (std::size_t p = 0; p < backend::kGpuPhaseSlots; ++p) {
                    const std::uint64_t n = c.n[p].load(kRelaxed);
                    if (n == 0) continue;
                    mt.value("locus_gpu_kernel_dispatches_total",
                             api(a) + "," +
                                 MetricsText::label(
                                     "phase",
                                     model::run_phase_name(
                                         static_cast<model::RunPhase>(p))) +
                                 "," + MetricsText::label("kernel", name),
                             static_cast<double>(n));
                }
            });
    }
    counter("locus_gpu_record_seconds_total",
            "Host time recording batches, begin to submit (vulkan).",
            [&](const backend::GpuMetrics& gm) {
                return secs(gm.record_ns.load(kRelaxed));
            });
    counter("locus_gpu_wait_seconds_total",
            "Host time from submit until the device is done.",
            [&](const backend::GpuMetrics& gm) {
                return secs(gm.wait_ns.load(kRelaxed));
            });
    counter("locus_gpu_device_seconds_total",
            "Device time by GPU timestamps: estimated from sampled batches "
            "(vulkan), every batch (metal).",
            [&](const backend::GpuMetrics& gm) {
                return secs(gm.device_ns.load(kRelaxed));
            });
    // Device time by forward phase (metal, every batch); only phases
    // with time are listed.
    mt.family("locus_gpu_device_phase_seconds_total",
              "Device time by forward phase (metal).", "counter");
    for (const GpuApi a : used) {
        const backend::GpuMetrics& gm = backend::gpu_metrics(a);
        for (std::size_t p = 0; p < backend::kGpuPhaseSlots; ++p) {
            const std::uint64_t ns = gm.phase_ns[p].load(kRelaxed);
            if (ns == 0) continue;
            mt.value("locus_gpu_device_phase_seconds_total",
                     api(a) + "," +
                         MetricsText::label(
                             "phase", model::run_phase_name(
                                          static_cast<model::RunPhase>(p))),
                     secs(ns));
        }
    }
    // Device time by forward stage (vulkan); "other" is the time outside
    // a marked stage. Only stages with time are listed.
    mt.family("locus_gpu_device_stage_seconds_total",
              "Device time by forward stage, estimated from sampled "
              "batches, fewer than the device time's (vulkan).",
              "counter");
    for (const GpuApi a : used) {
        const backend::GpuMetrics& gm = backend::gpu_metrics(a);
        for (int i = 0; i < static_cast<int>(model::Stage::kCount); ++i) {
            const std::uint64_t ns = gm.stage_ns[i].load(kRelaxed);
            if (ns == 0) continue;
            mt.value("locus_gpu_device_stage_seconds_total",
                     api(a) + "," +
                         MetricsText::label(
                             "stage",
                             model::stage_name(static_cast<model::Stage>(i))),
                     secs(ns));
        }
        const std::uint64_t rest = gm.unmarked_ns.load(kRelaxed);
        if (rest != 0) {
            mt.value("locus_gpu_device_stage_seconds_total",
                     api(a) + "," + MetricsText::label("stage", "other"),
                     secs(rest));
        }
    }
    counter("locus_gpu_device_samples_total",
            "Batches timed for the device time (vulkan, metal).",
            [&](const backend::GpuMetrics& gm) {
                return static_cast<double>(gm.device_samples.load(kRelaxed));
            });
    counter("locus_gpu_device_stage_samples_total",
            "Batches timed by stage for the device stage estimate (vulkan).",
            [&](const backend::GpuMetrics& gm) {
                return static_cast<double>(gm.stage_samples.load(kRelaxed));
            });
    // An API that tracks no memory (metal) is left out, not shown as 0.
    mt.family("locus_gpu_memory_bytes",
              "Device memory this process holds, per kind.", "gauge");
    for (const GpuApi a : used) {
        const backend::GpuMetrics& gm = backend::gpu_metrics(a);
        bool holds = false;
        for (int k = 0; k < static_cast<int>(MemKind::kCount); ++k) {
            holds = holds || gm.held(static_cast<MemKind>(k)) != 0;
        }
        if (!holds) continue;
        for (int k = 0; k < static_cast<int>(MemKind::kCount); ++k) {
            const auto kind = static_cast<MemKind>(k);
            mt.value("locus_gpu_memory_bytes",
                     api(a) + "," +
                         MetricsText::label("kind",
                                            backend::mem_kind_name(kind)),
                     static_cast<double>(gm.held(kind)));
        }
    }
}

/**
 * Writes locus_fallbacks_total{from,to,reason} (i#285): how often a
 * faster path handed its work to a slower one. Only fallbacks that
 * happened at least once have a series.
 */
void render_fallbacks(MetricsText& mt) {
    mt.family("locus_fallbacks_total",
              "Work a GPU path handed to a slower path, per reason.",
              "counter");
    backend::for_each_fallback([&](const backend::Fallback& f) {
        mt.value("locus_fallbacks_total",
                 MetricsText::label("from", f.from) + "," +
                     MetricsText::label("to", f.to) + "," +
                     MetricsText::label("reason", f.reason),
                 static_cast<double>(f.n.load(std::memory_order_relaxed)));
    });
}

/**
 * Writes locus_moe_expert_calls_total{layer,expert,device,api} (i#252):
 * how often each routed expert ran, and where. Only experts that ran at
 * least once have a series.
 */
void render_expert_calls(MetricsText& mt) {
    // The process's storage reads (i#1219): what the per-expert disk
    // bytes below add up against. Read at scrape time.
    mt.counter("locus_storage_read_bytes_total",
               "Bytes the process read from storage (Linux /proc/self/io "
               "read_bytes, macOS proc_pid_rusage ri_diskio_bytesread).",
               sys::storage_read_bytes());
    const auto calls = model::ExpertCalls::snapshot();
    if (calls.empty()) return;
    const auto where = [](std::uint32_t layer, std::uint32_t expert) {
        return MetricsText::label("layer", std::to_string(layer)) + "," +
               MetricsText::label("expert", std::to_string(expert));
    };
    const auto on = [](std::string_view device, std::string_view api) {
        return MetricsText::label("device", device) + "," +
               MetricsText::label("api", api);
    };
    mt.family("locus_moe_expert_calls_total",
              "Routed MoE expert calls, per layer, expert and device.",
              "counter");
    for (const auto& c : calls) {
        mt.value("locus_moe_expert_calls_total",
                 where(c.layer, c.expert) + "," + on(c.device, c.api),
                 c.calls);
    }
    // Per expert run (i#1219): CPU and CUDA runs only.
    const auto runs = model::ExpertCalls::run_snapshot();
    if (!runs.empty()) {
        mt.family("locus_moe_expert_seconds_total",
                  "Wall time of routed MoE expert runs by the host clock "
                  "(cpu: the compute; cuda: input upload, kernel and copy "
                  "back).",
                  "counter");
        for (const auto& r : runs) {
            mt.value("locus_moe_expert_seconds_total",
                     where(r.layer, r.expert) + "," + on(r.device, r.api),
                     static_cast<double>(r.ns) / 1e9);
        }
        mt.family("locus_moe_expert_runs_total",
                  "Routed MoE expert runs: one weight pass each, a batched "
                  "run over several tokens counted once.",
                  "counter");
        for (const auto& r : runs) {
            mt.value("locus_moe_expert_runs_total",
                     where(r.layer, r.expert) + "," + on(r.device, r.api),
                     r.runs);
        }
    }
    const auto disk = model::ExpertCalls::disk_snapshot();
    if (!disk.empty()) {
        mt.family("locus_moe_expert_disk_bytes_total",
                  "Bytes of an expert's weights not in RAM when it was "
                  "picked (mincore, before the readahead hint); "
                  "file-backed weights only.",
                  "counter");
        for (const auto& d : disk) {
            mt.value("locus_moe_expert_disk_bytes_total",
                     where(d.layer, d.expert), d.bytes);
        }
    }
    const auto tokens = model::ExpertCalls::run_tokens();
    if (!tokens.empty()) {
        mt.family("locus_moe_expert_run_tokens",
                  "Tokens served per routed MoE expert run, over all layers "
                  "and experts.",
                  "histogram");
        for (const auto& t : tokens) {
            mt.histogram_series(
                "locus_moe_expert_run_tokens",
                on(t.device, t.api) + "," +
                    MetricsText::label("phase",
                                       model::run_phase_name(t.phase)),
                t.tokens);
        }
    }
}

/** @returns The --kv-type name of `t`, for the locus_info series. */
std::string kv_type_name(kv::KvType t) {
    switch (t) {
        case kv::KvType::kF32: return "f32";
        case kv::KvType::kF16: return "f16";
        case kv::KvType::kQ8: return "q8";
        case kv::KvType::kQ4: return "q4";
    }
    return "f32";
}

/**
 * The grammar of one output-format object. `nested` is the Chat
 * Completions form (the schema under json_schema.schema); the
 * Responses and Anthropic forms carry it as `schema`. `ptr` is the
 * object's JSON pointer in the body, where the schema is read again
 * with its key order kept.
 */
OutputGrammar format_grammar(const json& f, std::string_view raw,
                             const std::string& ptr, bool nested) {
    if (!f.is_object()) {
        throw std::invalid_argument("the output format must be an object");
    }
    const std::string type = f.value("type", "");
    if (type == "text") {
        return {};
    }
    if (type == "json_object") {
        // OpenAI's JSON mode promises an object, not any value.
        return {model::Gbnf::parse(model::json_value_gbnf(), "object"), true};
    }
    if (type == "json_schema") {
        const json* s = nested && f.contains("json_schema") &&
                                f["json_schema"].is_object() &&
                                f["json_schema"].contains("schema")
                            ? &f["json_schema"]["schema"]
                        : !nested && f.contains("schema") ? &f["schema"]
                                                          : nullptr;
        if (s == nullptr || !(s->is_object() || s->is_boolean())) {
            throw std::invalid_argument(
                nested ? "json_schema.schema must be a JSON Schema object"
                       : "schema must be a JSON Schema object");
        }
        const auto ordered = http::parse_json<nlohmann::ordered_json>(raw);
        const std::string at = ptr + (nested ? "/json_schema/schema" : "/schema");
        return {model::Gbnf::parse(model::json_schema_to_gbnf(
                    ordered.at(nlohmann::ordered_json::json_pointer(at))
                        .dump())),
                true};
    }
    // locus extensions: a GBNF grammar (rule "root") or a regex.
    if (type == "grammar") {
        if (!f.contains("grammar") || !f["grammar"].is_string()) {
            throw std::invalid_argument("grammar must be a GBNF string");
        }
        return {model::Gbnf::parse(f["grammar"].get<std::string>()), false};
    }
    if (type == "regex") {
        if (!f.contains("regex") || !f["regex"].is_string()) {
            throw std::invalid_argument("regex must be a string");
        }
        return {model::Gbnf::parse(
                    "root ::= " +
                    model::regex_to_gbnf(f["regex"].get<std::string>())),
                false};
    }
    throw std::invalid_argument(
        "unsupported output format type '" + type +
        "' (text, json_object, json_schema, grammar or regex)");
}

/**
 * The grammar a request asks its output to follow (i#402), or nullptr
 * for free text. Read from `response_format` (Chat Completions and
 * Completions), `text.format` (Responses), and `output_config.format`
 * or the older `output_format` (Anthropic Messages).
 * @param body The parsed body.
 * @param raw The body text, parsed again only for a schema, so its
 *     properties keep their order.
 * @throws std::invalid_argument on a malformed or unsupported format,
 *     a bad schema, grammar or regex.
 */
OutputGrammar output_grammar(const json& body, std::string_view raw) {
    if (body.contains("response_format") &&
        body["response_format"].is_object()) {
        return format_grammar(body["response_format"], raw,
                              "/response_format", true);
    }
    if (body.contains("output_config") &&
        body["output_config"].is_object() &&
        body["output_config"].contains("format")) {
        return format_grammar(body["output_config"]["format"], raw,
                              "/output_config/format", false);
    }
    if (body.contains("output_format")) {
        return format_grammar(body["output_format"], raw, "/output_format",
                              false);
    }
    if (body.contains("text") && body["text"].is_object() &&
        body["text"].contains("format")) {
        return format_grammar(body["text"]["format"], raw, "/text/format",
                              false);
    }
    return {};
}

}  // namespace

/** A chat request with images (i#241), parsed for vision_chat. */
struct VisionChat {
    bool has_system = false;  ///< the request set a system prompt
    std::string system;
    std::vector<image::ChatTurn> turns;
    std::vector<std::vector<std::byte>> images;  ///< encoded, in order
    std::uint32_t max_tokens = 16;
    model::SamplingParams sampling;
    std::uint64_t seed = 0;
};

namespace {

/** Releases a sequence's KV blocks when the scope ends, however it
 *  ends (a forward can throw on a backend fault; i#1743). */
struct SeqRelease {
    kv::PagedKvCache& cache;
    kv::PagedKvCache::Seq& seq;
    SeqRelease(kv::PagedKvCache& c, kv::PagedKvCache::Seq& s)
        : cache(c), seq(s) {}
    SeqRelease(const SeqRelease&) = delete;
    SeqRelease& operator=(const SeqRelease&) = delete;
    ~SeqRelease() { cache.release(seq); }
};

/** An image chat's text turns, for the guard model (the images are
 *  not judged). */
std::vector<chat::Message> vision_turns(const VisionChat& v) {
    std::vector<chat::Message> out;
    out.reserve(v.turns.size());
    for (const image::ChatTurn& t : v.turns) {
        out.push_back({t.role, t.text});
    }
    return out;
}

/**
 * Checks an OpenAI image_url: a base64 data: URL only.
 * @returns The URL's base64 text (a view into image_url).
 */
std::string_view data_url_base64(const json& image_url) {
    const json* u = &image_url;
    if (image_url.is_object()) {
        const auto it = image_url.find("url");
        if (it == image_url.end()) {
            throw std::invalid_argument("image_url.url must be a string");
        }
        u = &*it;
    }
    if (!u->is_string()) {
        throw std::invalid_argument("image_url.url must be a string");
    }
    const std::string_view url = u->get_ref<const std::string&>();
    if (!url.starts_with("data:")) {
        throw std::invalid_argument(
            "image_url must be a data: URL (locus does not fetch URLs)");
    }
    const std::size_t comma = url.find(',');
    if (comma == std::string::npos || comma < 12 ||
        url.substr(comma - 7, 7) != ";base64") {
        throw std::invalid_argument("image_url data: URL must be base64");
    }
    return url.substr(comma + 1);
}

/** The bytes of an OpenAI image_url: a base64 data: URL only. */
std::vector<std::byte> data_url_bytes(const json& image_url,
                                      std::size_t max_bytes) {
    return http::base64_decode(data_url_base64(image_url), max_bytes);
}

/** @returns The bytes of an image given as a data: URL or as bare
 *  base64 (/v1/classify, image inputs to /v1/embeddings). */
std::vector<std::byte> image_input_bytes(const json& v,
                                         std::size_t max_bytes) {
    if (!v.is_string()) {
        throw std::invalid_argument(
            "an image must be a base64 string or a data: URL");
    }
    const std::string s = v.get<std::string>();
    if (s.rfind("data:", 0) == 0) return data_url_bytes(v, max_bytes);
    return http::base64_decode(s, max_bytes);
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

/** @returns Whether a message's content holds an image part. */
bool has_image_part(const json& content, bool anthropic) {
    if (!content.is_array()) return false;
    for (const auto& p : content) {
        const std::string type = p.value("type", "");
        if (type == (anthropic ? "image" : "image_url")) return true;
    }
    return false;
}

/** Most images one chat request may carry. Each is decoded (up to 4096 x
 *  4096) and run through the vision tower before the prompt length is
 *  known, so the count is capped up front; Janus-Pro spends 576 tokens on
 *  each, so its context holds few more than this anyway. */
constexpr std::size_t kMaxChatImages = 8;

/** What parse_vision_chat does with a request's image parts (i#1755). */
enum class ImageParts {
    kDecode,     ///< decode each (a vision model is loaded)
    kRefuse,     ///< a 400 before any decode (no vision model)
    kCheckOnly,  ///< every check, no decode (the guard reads text only)
};

/**
 * One turn's text from its content: text parts as they are, each image
 * as the placeholder, joined by `sep` (Janus: "\n", the reference's
 * "<image_placeholder>\n<question>" form; Qwen2.5-VL: ""); image bytes
 * are appended to `images`. A text part may not contain the
 * placeholder itself.
 *
 * @param decode false: every check runs (the source, the count, the
 *     size), but each image is appended empty, with no base64 decode.
 */
std::string vision_turn_text(const json& content, bool anthropic,
                             bool allow_images, std::size_t max_bytes,
                             std::vector<std::vector<std::byte>>& images,
                             std::string_view sep, bool decode) {
    const auto checked = [](std::string t) {
        if (t.find(image::kImagePlaceholder) != std::string::npos) {
            throw std::invalid_argument(
                "message text may not contain <image_placeholder>");
        }
        return t;
    };
    if (content.is_string()) return checked(content.get<std::string>());
    if (!content.is_array()) {
        throw std::invalid_argument(
            "content must be a string or an array of parts");
    }
    std::string out;
    for (const auto& p : content) {
        const std::string type = p.value("type", "");
        std::string piece;
        if (type == "text") {
            piece = checked(p.at("text").get<std::string>());
        } else if (type == (anthropic ? "image" : "image_url")) {
            if (!allow_images) {
                throw std::invalid_argument(
                    "images are only accepted in user messages");
            }
            if (images.size() >= kMaxChatImages) {
                throw std::invalid_argument(
                    "at most " + std::to_string(kMaxChatImages) +
                    " images per request");
            }
            if (anthropic) {
                const json& src = p.at("source");
                if (src.value("type", "") != "base64") {
                    throw std::invalid_argument(
                        "image source must be base64 (locus does not "
                        "fetch URLs)");
                }
                const auto& data =
                    src.at("data").get_ref<const std::string&>();
                if (decode) {
                    images.push_back(http::base64_decode(data, max_bytes));
                } else {
                    http::base64_decoded_size(data, max_bytes);
                    images.emplace_back();
                }
            } else if (decode) {
                images.push_back(
                    data_url_bytes(p.at("image_url"), max_bytes));
            } else {
                http::base64_decoded_size(data_url_base64(p.at("image_url")),
                                          max_bytes);
                images.emplace_back();
            }
            piece = std::string(image::kImagePlaceholder);
        } else {
            throw std::invalid_argument("unsupported content part: " +
                                        type);
        }
        if (!out.empty()) out += sep;
        out += piece;
    }
    return out;
}

/**
 * The output limit of a completions or chat body: max_completion_tokens
 * (OpenAI's current name, sent by the Antigravity SDK) or else
 * max_tokens; a null value counts as absent.
 *
 * @param cap The server's --max-tokens; a larger request is clamped.
 * @param dflt The limit when the body sets none.
 * @throws std::invalid_argument when the value is not a positive integer.
 */
std::uint32_t read_max_tokens(const json& body, std::uint32_t cap,
                              std::uint32_t dflt) {
    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        if (!body.contains(key) || body[key].is_null()) continue;
        return read_count(body, key, cap, dflt);
    }
    return dflt;
}

/**
 * The sampling seed of a generation body: its seed, or a random one when
 * the body sets none.
 *
 * @throws std::invalid_argument when seed is not an integer.
 */
std::uint64_t read_seed(const json& body) {
    if (!body.contains("seed")) return std::random_device{}();
    if (!body["seed"].is_number_integer()) {
        throw std::invalid_argument("seed must be an integer");
    }
    return static_cast<std::uint64_t>(body["seed"].get<std::int64_t>());
}

/**
 * The guidance_scale of a generation body, when it sets one.
 *
 * @param out Takes the scale; left alone when the body sets none.
 * @throws std::invalid_argument unless it is a number from 0 to 100.
 */
void read_guidance(const json& body, float& out) {
    if (!body.contains("guidance_scale")) return;
    if (!body["guidance_scale"].is_number()) {
        throw std::invalid_argument("guidance_scale must be a number");
    }
    const double g = body["guidance_scale"].get<double>();
    if (!std::isfinite(g) || g < 0.0 || g > 100.0) {
        throw std::invalid_argument("guidance_scale must be from 0 to 100");
    }
    out = static_cast<float>(g);
}

/**
 * The logprobs request of a completions or chat body, within OpenAI's
 * limits: /v1/completions takes an integer `logprobs` from 0 to 5,
 * /v1/chat/completions a bool `logprobs` and an integer `top_logprobs`
 * from 0 to 20. A reply holds max_tokens x (top + 1) entries, so the cap
 * keeps it small; null or false means off.
 *
 * @throws std::invalid_argument for any other value.
 */
engine::LogprobsOpt read_logprobs(const json& body, bool chat) {
    engine::LogprobsOpt lp;
    const auto count = [&](const char* key, std::int64_t max) {
        const json& v = body[key];
        if (!v.is_number_integer() || v.get<std::int64_t>() < 0 ||
            v.get<std::int64_t>() > max) {
            throw std::invalid_argument(std::string(key) +
                                        " must be an integer from 0 to " +
                                        std::to_string(max));
        }
        return static_cast<std::uint32_t>(v.get<std::int64_t>());
    };
    const bool set = body.contains("logprobs") && !body["logprobs"].is_null();
    if (chat) {
        if (!set) return lp;
        if (!body["logprobs"].is_boolean()) {
            throw std::invalid_argument("logprobs must be a boolean");
        }
        if (!body["logprobs"].get<bool>()) return lp;
        lp.enabled = true;
        if (body.contains("top_logprobs") &&
            !body["top_logprobs"].is_null()) {
            lp.top = count("top_logprobs", 20);
        }
        return lp;
    }
    if (!set || (body["logprobs"].is_boolean() &&
                 !body["logprobs"].get<bool>())) {
        return lp;
    }
    lp.enabled = true;
    lp.top = count("logprobs", 5);
    return lp;
}

/**
 * Parses a chat (OpenAI messages[]) or messages (Anthropic, with a
 * top-level system) body that carries images.
 *
 * @param raw The body as received (for output_grammar; no second dump).
 * @param sep What joins a turn's parts: "\n" for Janus (its reference's
 *     "<image_placeholder>\n<question>"), "" for Qwen2.5-VL (its chat
 *     template adds nothing between parts).
 * @param images What to do with image parts (i#1755).
 * @returns nullopt when no message has an image part, so the request
 *     takes the text path unchanged.
 */
std::optional<VisionChat> parse_vision_chat(const json& body,
                                            std::string_view raw,
                                            bool anthropic,
                                            std::uint32_t max_tokens_cap,
                                            std::size_t max_bytes,
                                            std::string_view sep,
                                            ImageParts images) {
    const json& msgs = body.at("messages");
    bool any = false;
    for (const auto& m : msgs) {
        if (m.contains("content") && has_image_part(m["content"], anthropic)) {
            any = true;
        }
    }
    if (!any) return std::nullopt;
    if (images == ImageParts::kRefuse) {
        throw std::invalid_argument("this model does not accept image input");
    }
    const bool decode = images == ImageParts::kDecode;

    VisionChat vc;
    if (anthropic && body.contains("system") && !body["system"].is_null()) {
        vc.system = anthropic_text(body["system"]);
        vc.has_system = true;
        // Like every turn's text: a typed placeholder would add an
        // image slot with no image.
        if (vc.system.find(image::kImagePlaceholder) != std::string::npos) {
            throw std::invalid_argument(
                "system text may not contain <image_placeholder>");
        }
    }
    for (const auto& m : msgs) {
        const std::string role = m.value("role", "user");
        if (!m.contains("content")) {
            throw std::invalid_argument("message must have content");
        }
        if (role == "system") {
            // Anthropic: as parse_anthropic_messages, after the
            // top-level system text.
            const std::string text = vision_turn_text(
                m["content"], anthropic, false, max_bytes, vc.images, sep,
                decode);
            if (!vc.system.empty() && !text.empty()) vc.system += "\n";
            vc.system += text;
            vc.has_system = true;
        } else if (role == "user" || role == "assistant") {
            vc.turns.push_back(
                {role, vision_turn_text(m["content"], anthropic,
                                        role == "user", max_bytes,
                                        vc.images, sep, decode)});
        } else {
            throw std::invalid_argument("unsupported message role: " + role);
        }
    }
    if (body.value("stream", false)) {
        throw std::invalid_argument(
            "stream is not supported with image input yet");
    }
    if (body.contains("tools") || output_grammar(body, raw)) {
        throw std::invalid_argument(
            "tools and output formats are not supported with image input "
            "yet");
    }
    vc.max_tokens = read_max_tokens(body, max_tokens_cap, vc.max_tokens);
    std::tie(vc.sampling, vc.seed) = parse_sampling(body);
    return vc;
}

}  // namespace

engine::Engine::Config OpenAiServer::resolve_engine_cfg(
    const Options& o) {
    engine::Engine::Config cfg = o.engine;
    cfg.prefix_cache = cfg.prefix_cache || o.prompt_cache;
    return cfg;
}

std::vector<EngineGroup::Slot> OpenAiServer::engine_slots(
    const Options& o) {
    // One disk prefix store serves one engine: several would share its
    // files and helper without a lock between them.
    if (o.engines > 1 && o.engine.disk_prefix) {
        throw std::invalid_argument(
            "several engines cannot share the disk prefix cache");
    }
    return EngineGroup::plan(o.engines, o.engine_devices);
}

OpenAiServer::OpenAiServer(const model::TransformerModel& m,
                           const tok::Tokenizer& tok,
                           Options opt)
    : model_(m),
      tok_(tok),
      opt_(std::move(opt)),
      loop_(m, tok.eos_id(), resolve_engine_cfg(opt_), engine_slots(opt_)),
      n_vocab_(m.hparams().n_vocab) {
    if (!opt_.auth_helper_argv.empty()) {
        std::vector<std::unique_ptr<sys::HelperConnection>> conns;
        for (std::size_t i = 0;
             i < std::max<std::size_t>(1, opt_.auth_helpers); ++i) {
            std::string err;
            auto c = sys::spawn_helper(opt_.auth_helper_argv, &err);
            if (!c) {
                throw std::runtime_error("auth helper spawn: " + err);
            }
            conns.push_back(std::move(c));
        }
        auth_ = std::make_unique<auth::AuthClient>(
            std::move(conns), auth_clock_, opt_.auth_cache);
    }
    if (!opt_.embedding_model_path.empty()) {
        bert_ = embed::EmbeddingModel::load(opt_.embedding_model_path);
        if (bert_->name() == opt_.model_name) {
            throw gguf::Error("--embedding-model " + bert_->name() +
                              " has the chat model's name");
        }
        if (bert_->reranker()) {
            throw gguf::Error("--embedding-model " + bert_->name() +
                              " is a reranker; pass it as --rerank-model");
        }
    }
    {
        // A generating guard's own KV pool: as large as the chat
        // engine's (--ctx), else 4096 positions; a chat past it fails
        // the check, closed.
        const std::uint32_t blocks =
            opt_.engine.n_blocks > 0 ? opt_.engine.n_blocks : 4096 / 16;
        std::vector<std::shared_ptr<Guard>> all;
        if (opt_.guard_classifier) {
            all.push_back(std::make_shared<LlamaGuard>(
                opt_.guard_classifier, opt_.guard_categories));
        } else if (!opt_.guard_model_path.empty()) {
            GuardSpec legacy = parse_guard_spec(
                "kind=llama-guard,model=" + opt_.guard_model_path);
            legacy.labels = opt_.guard_categories;
            // As before --guard: its 400s and metric label say
            // "llama-guard", whatever the file is called.
            legacy.name = "llama-guard";
            all.push_back(make_guard(legacy, model_.active_backend(), blocks));
        }
        for (const GuardSpec& s : opt_.guards) {
            all.push_back(make_guard(s, model_.active_backend(), blocks,
                                     encoder_gpu_ops()));
        }
        for (const auto& g : opt_.extra_guards) all.push_back(g);
        std::set<std::string> names;
        for (auto& g : all) {
            if (!names.insert(g->name()).second) {
                throw std::invalid_argument(
                    "two guards are named '" + g->name() +
                    "'; give one a name= of its own");
            }
            guards_.push_back(std::make_unique<GuardSlot>());
            guards_.back()->guard = std::move(g);
            guards_.back()->batcher =
                std::make_unique<GuardBatcher>(*guards_.back()->guard);
        }
    }
    if (!opt_.rerank_model_path.empty()) {
        rerank_ = embed::EmbeddingModel::load(opt_.rerank_model_path);
        if (!rerank_->reranker()) {
            throw gguf::Error("--rerank-model " + rerank_->name() +
                              " is not a reranker (pooling_type rank)");
        }
        if (rerank_->name() == opt_.model_name ||
            (bert_ && rerank_->name() == bert_->name())) {
            throw gguf::Error("--rerank-model " + rerank_->name() +
                              " has another model's name");
        }
    }
    if (!opt_.image_classifier_path.empty()) {
        classifier_ = image::ImageClassifier::open(opt_.image_classifier_path);
        const std::string& n = classifier_->name();
        if (n == opt_.model_name || (bert_ && n == bert_->name()) ||
            (rerank_ && n == rerank_->name())) {
            throw gguf::Error("--image-classifier " + n +
                              " has another model's name");
        }
    }
    if (!opt_.audio_decoder_path.empty()) {
        auto g = gguf::GgufFile::open(opt_.audio_decoder_path);
        snac_ = std::make_unique<audio::SnacDecoder>(
            audio::SnacDecoder::load(g));
        // Resolve the Orpheus audio band base by name; a non-TTS model
        // lacks <custom_token_10>, which leaves the endpoint a 503.
        try {
            audio_band_base_ = model::orpheus_band_base(tok_);
        } catch (const std::exception&) {
            audio_band_base_ = -1;
        }
        // Speech samples only Orpheus's own tokens, <custom_token_0>
        // (10 below the band: the stop and marker ids) through the
        // end of the 7 code bands, so the head computes just those
        // rows (i#173). If the vocab is not laid out that way, keep
        // the whole head.
        if (audio_band_base_ >= 10) {
            const auto first =
                static_cast<std::uint32_t>(audio_band_base_ - 10);
            const std::uint32_t end = std::min<std::uint32_t>(
                n_vocab_, static_cast<std::uint32_t>(audio_band_base_) +
                              7u * 4096u);
            if (tok_.piece(static_cast<tok::TokenId>(first)) ==
                "<custom_token_0>") {
                audio_rows_ = {first, end};
            }
        }
    }
    if (!opt_.image_decoder_path.empty()) {
        auto g = gguf::GgufFile::open(opt_.image_decoder_path);
        vq16_ = std::make_unique<image::Vq16Decoder>(
            image::Vq16Decoder::load(g));
        // A model without janus.image_tokens is not Janus and leaves the
        // endpoint a 503; one that has it but fails to load is a broken
        // file and stops the server here.
        if (!opt_.model_path.empty()) {
            auto mg = std::make_unique<gguf::GgufFile>(
                gguf::GgufFile::open(opt_.model_path));
            if (mg->find("janus.image_tokens") != nullptr) {
                janus_ = std::make_unique<image::JanusImageGen>(
                    image::JanusImageGen::load(*mg, m.hparams().n_embd));
                janus_gguf_ = std::move(mg);
            }
        }
    }
    // HiDream-O1-Image (i#1489): a --model GGUF with hidream.* is its
    // denoiser; one that has the keys but fails to load stops the server.
    // A backend that cannot run its two-way attention leaves it unloaded
    // (images answer 503) with a warning, not a 400 per request (i#1492).
    if (!opt_.model_path.empty()) {
        auto mg = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(opt_.model_path));
        if (mg->find("hidream.patch_size") != nullptr &&
            !m.supports_bidirectional()) {
            std::fprintf(stderr,
                         "warning: the %s backend cannot run HiDream-O1's "
                         "image tokens (they need a CPU backend); "
                         "/v1/images/generations will answer 503\n",
                         std::string(m.active_backend().name).c_str());
        } else if (mg->find("hidream.patch_size") != nullptr) {
            hidream_ = std::make_unique<image::HiDreamO1>(
                image::HiDreamO1::load(*mg, m));
            // Edits (i#1513) need the vision tower, which a GGUF converted
            // before it was written lacks.
            if (image::Qwen3Vision::present(*mg)) {
                hidream_vision_ = std::make_unique<image::Qwen3Vision>(
                    image::Qwen3Vision::load(*mg));
            }
            hidream_gguf_ = std::move(mg);
        }
    }
    // A broken image pipeline directory stops the server here too. A
    // flux or clip_text GGUF (parts only FLUX.1 has) makes it a FLUX.1
    // pipeline, so a FLUX set missing a part names the FLUX parts; a
    // qwen_image GGUF makes it Qwen-Image-Edit with the vision tower (a
    // clip GGUF) and Qwen-Image text to image without it (with
    // --text-encoder, the transformer's checkpoint kind decides); else
    // PixArt, whose error names both sets.
    if (opt_.image_model_dir.empty() && !opt_.text_encoder.empty()) {
        throw gguf::Error("--text-encoder needs --image-model with FLUX.2, "
                          "FLUX.1, PixArt, Qwen-Image (or its Edit), "
                          "Qwen-Image 2.1 or Ideogram 4.6");
    }
    // --text-encoder's address and key (i#1621, i#1626). The metadata
    // comes at connect, so a wrong encoder fails at startup. 10 minutes:
    // a CPU encode of a long dev prompt takes tens of seconds, and one
    // request may wait behind other image servers' prompts.
    std::string te_host, te_key;
    int te_port = 0;
    constexpr int kTextEncoderTimeoutMs = 600000;
    if (!opt_.text_encoder.empty()) {
        if (!pipeline::parse_hostport(opt_.text_encoder, te_host, te_port)) {
            throw gguf::Error("--text-encoder wants HOST:PORT, not " +
                              opt_.text_encoder);
        }
        if (!opt_.text_encoder_key_file.empty()) {
            te_key = pipeline::read_key_file(opt_.text_encoder_key_file);
        }
    }
    const auto remote_t5 = [&]() -> std::unique_ptr<image::T5TextEncoder> {
        if (opt_.text_encoder.empty()) return nullptr;
        return std::make_unique<pipeline::RemoteT5Encoder>(
            te_host, te_port, te_key, kTextEncoderTimeoutMs);
    };
    if (!opt_.image_model_dir.empty()) {
        bool flux = false, flux2 = false, qwen21 = false, qwen = false,
             clip = false, ideogram46 = false, qwen_edit_dit = false;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(
                 opt_.image_model_dir, ec)) {
            if (!e.is_regular_file() || e.path().extension() != ".gguf") {
                continue;
            }
            // arch views into g, so g must outlive the comparison.
            const auto g = gguf::GgufFile::open(e.path().string());
            const auto arch = g.get_string("general.architecture");
            if (arch == "flux" || arch == "clip_text") flux = true;
            if (arch == "flux2") flux2 = true;
            if (arch == "ideogram46") ideogram46 = true;
            if (arch == "qwen_image_21") qwen21 = true;
            if (arch == "qwen_image") {
                qwen = true;
                // An edit checkpoint, for a remote text encoder (whose
                // folder needs no clip GGUF).
                const auto kind = g.get_string("qwen_image.pipeline");
                qwen_edit_dit = kind == "edit" || kind == "edit-plus";
            }
            if (arch == "clip") clip = true;
        }
        if (flux2) {
            // FLUX.2 klein or dev: a flux2, a qwen3 (klein) or llama (dev)
            // and an autoencoder_kl GGUF (convert-flux2.py).
            std::unique_ptr<image::Flux2TextEncoder> enc;
            if (!opt_.text_encoder.empty()) {
                enc = std::make_unique<pipeline::RemoteTextEncoder>(
                    te_host, te_port, te_key, kTextEncoderTimeoutMs);
            }
            flux2_ = image::Flux2Pipeline::load_dir(opt_.image_model_dir,
                                                    std::move(enc));
        } else if (ideogram46) {
            // Ideogram 4.6 dev: an ideogram46, a qwen3vl and an
            // autoencoder_kl GGUF (convert-ideogram46.py).
            std::unique_ptr<image::Ideogram46TextEncoder> enc;
            if (!opt_.text_encoder.empty()) {
                enc = std::make_unique<pipeline::RemoteIdeogram46Encoder>(
                    te_host, te_port, te_key, kTextEncoderTimeoutMs);
            }
            ideogram46_ = image::Ideogram46Pipeline::load_dir(
                opt_.image_model_dir, std::move(enc));
        } else if (qwen21) {
            // Qwen-Image 2.1: a qwen_image_21, a qwen3vl and a
            // qwen_image_vae GGUF (convert-qwen-image-21.py). With
            // --text-encoder, edits run when that encoder has the vision
            // tower (its kTextInfo says so).
            std::unique_ptr<image::QwenImage21TextEncoder> enc;
            if (!opt_.text_encoder.empty()) {
                enc = std::make_unique<pipeline::RemoteQwenImage21Encoder>(
                    te_host, te_port, te_key, kTextEncoderTimeoutMs);
            }
            qwen21_ = image::QwenImage21Pipeline::load_dir(
                opt_.image_model_dir, std::move(enc));
        } else if (qwen && !opt_.text_encoder.empty()) {
            // Qwen-Image or Qwen-Image-Edit (by the transformer's
            // checkpoint kind) with the Qwen2.5-VL elsewhere; an edit
            // needs that encoder's vision tower.
            auto enc = std::make_unique<pipeline::RemoteQwenImageEncoder>(
                te_host, te_port, te_key, kTextEncoderTimeoutMs);
            if (qwen_edit_dit) {
                qwen_edit_ = image::QwenEditPipeline::load_dir(
                    opt_.image_model_dir, std::move(enc));
            } else {
                qwen_image_ = image::QwenImagePipeline::load_dir(
                    opt_.image_model_dir, std::move(enc));
            }
        } else if (qwen && clip) {
            qwen_edit_ =
                image::QwenEditPipeline::load_dir(opt_.image_model_dir);
        } else if (qwen) {
            qwen_image_ =
                image::QwenImagePipeline::load_dir(opt_.image_model_dir);
        } else if (flux) {
            flux_ = image::FluxPipeline::load_dir(opt_.image_model_dir,
                                                  remote_t5());
        } else {
            try {
                pixart_ = image::PixArtPipeline::load_dir(
                    opt_.image_model_dir, remote_t5());
            } catch (const gguf::Error& e) {
                throw gguf::Error(std::string(e.what()) +
                                  " (or, for FLUX.1, a flux, a clip_text, a "
                                  "t5encoder and an autoencoder_kl GGUF)");
            }
        }
    }
    // FLUX.1 LoRAs (--lora-dir): every one is checked against the DiT
    // now, so a LoRA for another model stops the server, not a request.
    if (!opt_.lora_dir.empty()) {
        if (!flux_) {
            throw gguf::Error("--lora-dir needs --image-model with FLUX.1");
        }
        loras_ = image::LoraLibrary::load_dir(opt_.lora_dir);
        for (const std::string& name : loras_->names()) {
            const image::LoraPick pick{name, 1.0f};
            try {
                flux_->check_lora(loras_->select({&pick, 1}));
            } catch (const std::invalid_argument& e) {
                throw gguf::Error("lora " + name + ": " + e.what());
            }
        }
    }
    // Video (--video-model): a broken directory stops the server; a
    // missing ffmpeg only turns the video routes into 501s.
    if (!opt_.video_model_dir.empty()) {
        ltxv_ = image::LtxvPipeline::load_dir(opt_.video_model_dir);
        ffmpeg_ = video::probe_ffmpeg(opt_.ffmpeg_path);
        if (!ffmpeg_) {
            std::fprintf(stderr,
                         "warning: no usable ffmpeg at \"%s\" (--ffmpeg); "
                         "/v1/videos will answer 501\n",
                         opt_.ffmpeg_path.c_str());
        }
        // At most 4 clips queued or running; a finished one is kept an
        // hour. The clips go to a private directory VideoJobs makes
        // (mkdtemp, mode 0700), not a predictable name in a shared /tmp.
        video_jobs_ = std::make_unique<video::VideoJobs>("", 4, 3600);
    }
    // Image input (i#241): on when the model's GGUF carries the Janus
    // vision tower. A tower that is present but broken stops the
    // server here, like the image heads above.
    if (!opt_.model_path.empty()) {
        auto vg = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(opt_.model_path));
        if (vg->find_tensor("vit.patch_embd.weight") != nullptr) {
            vision_ = std::make_unique<image::JanusVision>(
                image::JanusVision::load(*vg, m.hparams().n_embd));
            vision_gguf_ = std::move(vg);
        }
    }
    // Image input on Qwen2.5-VL (i#1092): --mmproj with a qwen2vl model.
    // Its M-RoPE forward runs on the CPU backends only, so a GPU one
    // (vulkan, cuda, metal) is refused here, not on the first image.
    if (!opt_.mmproj_path.empty()) {
        const auto mg = gguf::GgufFile::open(opt_.model_path);
        if (mg.get_string("general.architecture") != "qwen2vl") {
            throw gguf::Error(
                "--mmproj needs a Qwen2.5-VL model (architecture "
                "qwen2vl)");
        }
        const backend::Backend& be = m.active_backend();
        if (!be.ops.cpu || be.name == "metal") {
            throw gguf::Error(
                "--mmproj needs the language model on a CPU backend "
                "(its M-RoPE forward is CPU-only); got " +
                std::string(be.name));
        }
        auto vg = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(opt_.mmproj_path));
        auto v = std::make_unique<image::QwenVision>(
            image::QwenVision::load(*vg));
        if (v->out_dim() != m.hparams().n_embd) {
            throw gguf::Error(
                "--mmproj: the vision tower's width is not the model's");
        }
        qwen_vision_ = std::move(v);
        qwen_vision_gguf_ = std::move(vg);
    }
    build_model_headers();
    // Hardware names for /metrics (i#285), read once here: the GPU
    // names take the GPU lock, which a scrape must never wait on. Only
    // devices this server uses: the language model's GPU backend, and
    // Vulkan when the PixArt models run there (see handle_pixart).
    cpu_name_ = sys::cpu_name();
    const std::string_view be = m.active_backend().name;
    if (be == "vulkan" && !opt_.engine_devices.empty()) {
        // One engine per device (i#929): each by name, without opening
        // it (vulkan_devices opens none).
        const auto all = backend::vulkan_devices();
        for (const int d : opt_.engine_devices) {
            devices_.push_back(
                {"vulkan", d >= 0 && static_cast<std::size_t>(d) < all.size()
                               ? all[static_cast<std::size_t>(d)].name
                               : std::string()});
        }
    } else if (be == "vulkan") {
        devices_.push_back({"vulkan", backend::vulkan_device_name()});
    } else if (be == "cuda") {
        devices_.push_back({"cuda", backend::cuda_device_name()});
    }
    // The diffusion models' engine, picked here so a LOCUS_IMAGE_ENGINE
    // the host cannot run fails at start (i#1617). FLUX on Metal still
    // runs CLIP, T5 and the VAE on it.
    if (pixart_ || flux_ || flux2_ || ideogram46_ || qwen21_ || qwen_edit_ ||
        qwen_image_) {
        const std::string_view img = diffusion_engine().name;
        if (img == "vulkan" && be != "vulkan") {
            devices_.push_back({"vulkan", backend::vulkan_device_name()});
        } else if (img == "cuda" && be != "cuda") {
            devices_.push_back({"cuda", backend::cuda_device_name()});
        }
    }
    install_routes();
}

void OpenAiServer::build_model_headers() {
    // The X-Model token of a GGUF: its general.architecture.
    const auto arch_of = [](const std::string& path) {
        const auto g = gguf::GgufFile::open(path);
        return std::string(g.get_string("general.architecture").value_or(""));
    };
    if (!opt_.model_path.empty()) {
        std::vector<std::string> files{opt_.model_path};
        if (qwen_vision_) files.push_back(opt_.mmproj_path);
        text_headers_ = model_headers(arch_of(opt_.model_path), files);
        if (snac_) {
            audio_headers_ = model_headers(
                text_headers_.model,
                std::vector<std::string>{opt_.model_path,
                                         opt_.audio_decoder_path});
        }
        if (janus_) {
            janus_headers_ = model_headers(
                "janus-pro",
                std::vector<std::string>{opt_.model_path,
                                         opt_.image_decoder_path});
        }
        if (hidream_) {
            hidream_headers_ = model_headers(
                "hidream-o1", std::vector<std::string>{opt_.model_path});
        }
    }
    for (auto [path, out] :
         {std::pair{&opt_.embedding_model_path, &embed_headers_},
          std::pair{&opt_.rerank_model_path, &rerank_headers_},
          std::pair{&opt_.image_classifier_path, &classify_headers_}}) {
        if (!path->empty()) {
            *out = model_headers(arch_of(*path),
                                 std::vector<std::string>{*path});
        }
    }
    // The pipelines list the GGUFs they loaded, so a file kept in the
    // folder but not used is not named.
    if (qwen_edit_) {
        image_headers_ =
            model_headers("qwen-image-edit", qwen_edit_->file_paths());
    } else if (qwen_image_) {
        image_headers_ =
            model_headers("qwen-image", qwen_image_->file_paths());
    } else if (flux_) {
        image_headers_ =
            model_headers(flux_->may_edit() ? "flux-kontext" : "flux",
                          flux_->file_paths());
    } else if (flux2_) {
        image_headers_ =
            model_headers(flux2_->is_dev() ? "flux2-dev" : "flux2-klein",
                          flux2_->file_paths());
    } else if (ideogram46_) {
        image_headers_ =
            model_headers("ideogram-4.6", ideogram46_->file_paths());
    } else if (qwen21_) {
        image_headers_ =
            model_headers("qwen-image-2.1", qwen21_->file_paths());
    } else if (pixart_) {
        image_headers_ = model_headers("pixart", pixart_->file_paths());
    }
    if (ltxv_) {
        video_headers_ = model_headers("ltx-video", ltxv_->file_paths());
    }
    for (const ModelHeaders* h :
         {&text_headers_, &audio_headers_, &janus_headers_, &embed_headers_,
          &rerank_headers_, &classify_headers_}) {
        if (!h->files.empty() && h->model.empty()) {
            std::fprintf(stderr,
                         "locus-server: a model's general.architecture is "
                         "not a header token; replies leave out X-Model\n");
            break;
        }
    }
}

void OpenAiServer::set_model_headers(http::ServerResponse& res,
                                     const ModelHeaders& h) {
    if (!h.model.empty()) res.set_header("X-Model", h.model);
    if (!h.files.empty()) res.set_header("X-Model-Files", h.files);
}

std::vector<std::pair<std::string, std::string>> OpenAiServer::engines()
    const {
    const backend::Backend& active = model_.active_backend();
    const std::string diffusion = engine_label(diffusion_engine().name);
    std::vector<std::pair<std::string, std::string>> out;
    out.emplace_back("text", engine_label(active.name));
    if (vision_) {
        out.emplace_back("image input",
                         engine_label(vision_engine(active).name));
    }
    if (qwen_vision_) {
        out.emplace_back("image input (Qwen2.5-VL)",
                         engine_label(active.name));
    }
    const std::string flux =
        flux_engine().name == diffusion_engine().name
            ? diffusion
            : engine_label(flux_engine().name) +
                  "; CLIP, T5 and the VAE on " + diffusion;
    if (flux_) {
        out.emplace_back("images (FLUX.1)", flux);
    } else if (pixart_) {
        out.emplace_back(
            "images (PixArt)",
            pixart_engine().name == diffusion_engine().name
                ? diffusion
                : engine_label(pixart_engine().name) +
                      "; T5 and the VAE on " + diffusion);
    }
    if (qwen_image_) {
        out.emplace_back("images (Qwen-Image)",
                         diffusion + "; its language model on the CPU");
    }
    if (ideogram46_) {
        out.emplace_back(
            "images (Ideogram 4.6)",
            (ideogram_engine().name == diffusion_engine().name
                 ? diffusion
                 : engine_label(ideogram_engine().name) + "; the VAE on " +
                       diffusion) +
                "; its text encoder on the CPU");
    }
    if (flux2_) {
        out.emplace_back("images (FLUX.2)", diffusion);
    }
    if (qwen21_) {
        out.emplace_back("images (Qwen-Image 2.1)", diffusion);
    }
    if (qwen_edit_) {
        out.emplace_back("image edits (Qwen-Image-Edit)",
                         diffusion + "; its language model on the CPU");
    } else if (flux_ && flux_->may_edit()) {
        out.emplace_back("image edits (FLUX.1 Kontext)", flux);
    }
    // Why the image models run where they do (i#1617), so a wrong pick
    // shows in the start log.
    if (pixart_ || flux_ || flux2_ || ideogram46_ || qwen21_ || qwen_edit_ ||
        qwen_image_) {
        out.emplace_back("image engine pick",
                         std::string(diffusion_engine().why));
    }
    if (ltxv_) {
        out.emplace_back("video (LTX-Video)",
                         engine_label(video_engine().name));
    }
    if (bert_ || rerank_) {
        out.emplace_back(bert_ && rerank_ ? "embeddings, rerank"
                         : bert_          ? "embeddings"
                                          : "rerank",
                         engine_label(encoder_engine().name));
    }
    if (classifier_) {
        out.emplace_back("classify", classify_on_gpu()
                                         ? engine_label("vulkan")
                                         : std::string("CPU"));
    }
    return out;
}

bool OpenAiServer::authorize(const http::Request& req,
                             http::ServerResponse& res,
                             std::string& identity) {
    if (!auth_) {
        identity.clear();
        return true;  // auth disabled -> open
    }
    // Accept "Authorization: Bearer <token>" or "x-api-key: <token>".
    std::string cred;
    if (req.has_header("Authorization")) {
        const std::string h = req.get_header_value("Authorization");
        const std::string kw = "Bearer ";
        cred = (h.rfind(kw, 0) == 0) ? h.substr(kw.size()) : h;
    } else if (req.has_header("x-api-key")) {
        cred = req.get_header_value("x-api-key");
    }
    auth::AuthClient::Result r =
        cred.empty() ? auth::AuthClient::Result{}
                     : auth_->resolve(cred);
    if (!r.ok) {
        res.status = 401;
        res.set_content(
            json{{"error",
                  {{"type", "authentication_error"},
                   {"message", "invalid or missing credential"}}}}
                .dump(-1, ' ', false, kLossy),
            "application/json");
        return false;
    }
    identity = std::move(r.identity);
    return true;
}

void OpenAiServer::auth_event(const char* event,
                              const std::string& kind,
                              const std::string& identity) {
    if (!auth_) {
        return;
    }
    sys::HelperMessage ev;
    ev.type = "request";
    ev.set("event", event);
    ev.set("kind", kind);
    ev.set("model", opt_.model_name);
    if (!identity.empty()) {
        ev.set("identity", identity);
    }
    auth_->report_event(std::move(ev));
}

std::pair<std::uint32_t, std::uint32_t> OpenAiServer::embed_cache_usage() {
    std::lock_guard<std::mutex> lk(embed_mu_);
    if (!embed_cache_) {
        return {0, 0};
    }
    return {embed_cache_->free_blocks(), embed_cache_->geometry().n_blocks};
}

std::vector<float> OpenAiServer::embed_text(const std::string& text) {
    std::call_once(embed_once_, [this] {
        auto cache = std::make_unique<kv::PagedKvCache>(
            model_.make_cache(opt_.embed_cache_blocks));
        std::lock_guard<std::mutex> lk(embed_mu_);
        embed_cache_ = std::move(cache);
        embed_ws_ = model_.make_workspace();
    });
    const auto ids = tok_.encode(text, true);
    const auto n = ids.size();
    if (n == 0) {
        throw std::invalid_argument("embedding input is empty");
    }
    const std::uint32_t n_ctx = model_.hparams().n_ctx;
    if (n > n_ctx) {
        throw std::invalid_argument(
            "embedding input is " + std::to_string(n) +
            " tokens; the model takes at most " + std::to_string(n_ctx));
    }
    std::vector<float> emb(model_.hparams().n_embd);
    {
        std::lock_guard<std::mutex> lk(embed_mu_);
        kv::PagedKvCache::Seq seq;
        // The guard is the fix (a forward can throw on a backend fault);
        // the up-front reserve only turns a long input into a clear 400
        // that takes no block (ensure_capacity is all or nothing). With
        // the whole input reserved, embed's per-token ensure_capacity(1)
        // finds the room there and takes no block.
        const SeqRelease release(*embed_cache_, seq);
        if (!embed_cache_->ensure_capacity(seq,
                                           static_cast<std::uint32_t>(n))) {
            const auto& g = embed_cache_->geometry();
            throw std::invalid_argument(
                "embedding input is " + std::to_string(n) +
                " tokens; the embedding cache holds " +
                std::to_string(std::size_t{g.n_blocks} * g.block_tokens));
        }
        model_.embed(ids, *embed_cache_, seq, embed_ws_, emb);
    }
    double norm = 0.0;
    for (float v : emb) {
        norm += static_cast<double>(v) * v;
    }
    norm = std::sqrt(norm);
    if (norm > 0.0) {
        for (float& v : emb) {
            v = static_cast<float>(v / norm);
        }
    }
    return emb;
}

namespace {

/** An image chat's reply in the /v1/messages (anthropic) or the chat
 *  completions shape. */
json vision_reply_json(bool anthropic, const std::string& model,
                       const std::string& rid, const std::string& reply,
                       bool hit_eos, std::uint32_t n_prompt,
                       std::uint32_t n_out) {
    if (anthropic) {
        return {{"id", "msg_locus-vision-" + rid},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model},
                {"content",
                 json::array({{{"type", "text"}, {"text", reply}}})},
                {"stop_reason", hit_eos ? "end_turn" : "max_tokens"},
                {"stop_sequence", nullptr},
                {"usage",
                 {{"input_tokens", n_prompt},
                  {"output_tokens", n_out},
                  {"cache_read_input_tokens", 0},
                  {"cache_creation_input_tokens", 0}}}};
    }
    return {{"id", "locus-vision-" + rid},
            {"object", "chat.completion"},
            {"model", model},
            {"choices",
             json::array({{{"index", 0},
                           {"message",
                            {{"role", "assistant"}, {"content", reply}}},
                           {"finish_reason", hit_eos ? "stop" : "length"}}})},
            {"usage",
             {{"prompt_tokens", n_prompt},
              {"completion_tokens", n_out},
              {"total_tokens", n_prompt + n_out}}}};
}

/** Each API's own error envelope for an image chat. */
void vision_fail(http::ServerResponse& res, bool anthropic, int status,
                 const std::string& msg) {
    res.status = status;
    const char* type = status == 400
                           ? "invalid_request_error"
                           : (anthropic ? "api_error" : "server_error");
    const json body =
        anthropic ? json{{"type", "error"},
                         {"error", {{"type", type}, {"message", msg}}}}
                  : json{{"error", {{"message", msg}, {"type", type}}}};
    res.set_content(body.dump(-1, ' ', false, kLossy), "application/json");
}

/**
 * Takes a model's gate for one request (i#1745). When the model is busy
 * past its waiters, the gates' budget is spent, or the client left
 * while waiting, res holds a 503 with Retry-After.
 *
 * @param what The model, for the message ("the speech model is busy").
 * @param anthropic Answer in the /v1/messages error shape.
 * @returns The lease; when it is not held, res holds the 503.
 */
ModelGate::Lease take_model(ModelGate& gate, http::ServerResponse& res,
                            const http::RequestContext& ctx,
                            int retry_after_s, const std::string& what,
                            bool anthropic = false) {
    ModelGate::Outcome out = ModelGate::Outcome::kBusy;
    auto lease = gate.acquire(ctx.client_alive, out);
    if (!lease.held()) {
        const std::string msg =
            out == ModelGate::Outcome::kGone
                ? "the client went away while waiting for the " + what +
                      " model"
                : "the " + what + " model is busy; retry later";
        vision_fail(res, anthropic, 503, msg);
        res.set_header("Retry-After", std::to_string(retry_after_s));
    }
    return lease;
}

}  // namespace

ModelGate& OpenAiServer::gate_named(const std::string& name) {
    if (name == "embed") return embed_gate_;
    if (name == "bert") return bert_gate_;
    if (name == "rerank") return rerank_gate_;
    if (name == "classifier") return classifier_gate_;
    if (name == "audio") return audio_gate_;
    if (name == "vision") return vision_gate_;
    throw std::invalid_argument("no model gate named " + name);
}

ModelGate::Lease OpenAiServer::test_hold_model_lock(const std::string& name) {
    return gate_named(name).hold();
}

std::size_t OpenAiServer::test_model_waiters(const std::string& name) {
    return gate_named(name).waiters();
}

void OpenAiServer::qwen_vision_chat(bool anthropic, const VisionChat& chat,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
    const auto alive = [&] { return !ctx.client_alive || ctx.client_alive(); };
    try {
        // The tower runs on the language model's backend, a CPU one
        // (checked at startup: the M-RoPE forward is CPU-only).
        const auto& op = model_.active_backend().ops;
        const auto lease =
            take_model(vision_gate_, res, ctx, 10, "vision", anthropic);
        if (!lease.held()) return;
        // Each image's size first (no patches yet), then its merged grid
        // for the prompt's pads: a prompt that does not fit the context
        // is refused before the patches are built (about 300 MB an image
        // at the processor's pixel bound).
        image::DecodeLimits lim;
        lim.max_bytes = opt_.max_body_bytes;
        std::vector<image::Rgb8> decoded;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> grids;
        const std::uint32_t ps = qwen_vision_->patch_size();
        const std::uint32_t mg = qwen_vision_->merge_size();
        for (const auto& bytes : chat.images) {
            decoded.push_back(image::decode_image(bytes, lim));
            const auto [h, w] = image::qwen_vl_size(*qwen_vision_,
                                                    decoded.back());
            grids.emplace_back(h / ps / mg, w / ps / mg);
        }
        std::vector<tok::TextRange> content;
        const std::string text = image::qwen_vl_chat_text(
            chat.turns,
            chat.has_system ? std::optional<std::string>(chat.system)
                            : std::nullopt,
            &content);
        const auto p = image::qwen_vl_chat_ids(tok_, text, grids, content);

        if (!vision_cache_) {
            vision_cache_ =
                std::make_unique<kv::PagedKvCache>(model_.make_cache());
            vision_ws_ = model_.make_workspace();
        }
        kv::PagedKvCache::Seq seq;
        const SeqRelease release(*vision_cache_, seq);
        const auto need =
            static_cast<std::uint32_t>(p.ids.size() + chat.max_tokens);
        if (!vision_cache_->ensure_capacity(seq, need)) {
            throw std::invalid_argument(
                "the prompt (" + std::to_string(p.ids.size()) +
                " tokens with the images) plus max_tokens does not fit the "
                "context");
        }
        // It fits: now the patches (each decoded image is freed after).
        std::vector<image::QwenVlImage> images;
        for (const auto& img : decoded) {
            images.push_back(image::qwen_vl_image(*qwen_vision_, img));
        }
        decoded.clear();
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(p.ids.size(),
                                       std::memory_order_relaxed);
        std::vector<float> logits(n_vocab_);
        if (!image::qwen_vl_prefill(model_, *qwen_vision_, p, images,
                                    *vision_cache_, seq, vision_ws_, logits,
                                    op, alive)) {
            res.status = 499;
            return;
        }

        // Decode to eos (or <|im_end|>, the template's turn end) or
        // max_tokens; each token at the next M-RoPE position.
        const auto im_end = tok_.encode("<|im_end|>", false);
        std::mt19937_64 rng(chat.seed != 0 ? chat.seed
                                           : std::random_device{}());
        std::vector<tok::TokenId> history(p.ids.begin(), p.ids.end());
        std::vector<tok::TokenId> out;
        bool hit_eos = false;
        for (std::uint32_t n = 0; n < chat.max_tokens; ++n) {
            if (!alive()) {
                res.status = 499;
                return;
            }
            const tok::TokenId t =
                model::sample(logits, chat.sampling, history, rng);
            if (t == tok_.eos_id() ||
                (im_end.size() == 1 && t == im_end[0])) {
                hit_eos = true;
                break;
            }
            out.push_back(t);
            history.push_back(t);
            if (n + 1 == chat.max_tokens) break;
            image::qwen_vl_step(model_, t, p.next + n, *vision_cache_, seq,
                                vision_ws_, logits);
        }
        const auto n_prompt = static_cast<std::uint32_t>(p.ids.size());
        const auto n_out = static_cast<std::uint32_t>(out.size() + hit_eos);
        completion_tokens_total_.fetch_add(n_out, std::memory_order_relaxed);
        res.set_content(
            vision_reply_json(
                anthropic, opt_.model_name,
                std::to_string(
                    requests_total_.load(std::memory_order_relaxed)),
                tok_.decode(out), hit_eos, n_prompt, n_out)
                .dump(-1, ' ', false, kLossy),
            "application/json");
    } catch (const std::exception& e) {
        vision_fail(res, anthropic, http_status_for(e), e.what());
    }
}

void OpenAiServer::vision_chat(bool anthropic, const VisionChat& chat,
                               http::ServerResponse& res,
                               const http::RequestContext& ctx) {
    if (qwen_vision_) {
        qwen_vision_chat(anthropic, chat, res, ctx);
        return;
    }
    const auto fail = [&](int status, const std::string& msg) {
        vision_fail(res, anthropic, status, msg);
    };
    if (!vision_) {
        fail(400, "this model does not accept image input");
        return;
    }
    const auto alive = [&] { return !ctx.client_alive || ctx.client_alive(); };
    try {
        // With host-memory import (unified memory, as for PixArt and
        // FLUX) the image tower runs on the GPU with its activations
        // resident (JanusVision::features_vulkan), whatever backend the
        // language model uses. Otherwise per op it would make each
        // linear a separate device call, so it runs on the active
        // backend when that is a CPU one, else on the best CPU backend.
        const auto& op = *vision_engine(model_.active_backend()).ops;
        const auto& hp = model_.hparams();
        const auto lease =
            take_model(vision_gate_, res, ctx, 10, "vision", anthropic);
        if (!lease.held()) return;

        // Each image: decode, the reference preprocessing (the long side
        // to image_size, at least min_size 14, padded with gray 127, as
        // in the Janus preprocessor_config.json), then tower + aligner.
        image::DecodeLimits lim;
        lim.max_bytes = opt_.max_body_bytes;
        std::vector<std::vector<float>> embs;
        for (const auto& bytes : chat.images) {
            const auto sq = image::fit_square(image::decode_image(bytes, lim),
                                              vision_->image_size(), 14,
                                              {127, 127, 127});
            embs.push_back(vision_->align(
                vision_->features(vision_->to_pixels(sq.rgb), op), op));
        }
        std::vector<tok::TextRange> content;
        const std::string text = image::janus_chat_text(
            chat.turns,
            chat.has_system ? std::string_view(chat.system)
                            : image::kJanusSystemPrompt,
            tok_.piece(tok_.eos_id()), &content);
        std::size_t n_images = 0;
        const auto ids =
            image::janus_chat_ids(tok_, text, *vision_, n_images, content);
        if (n_images != embs.size()) {
            throw std::runtime_error("vision chat: image count mismatch");
        }

        if (!vision_cache_) {
            vision_cache_ =
                std::make_unique<kv::PagedKvCache>(model_.make_cache());
            vision_ws_ = model_.make_workspace();
        }
        kv::PagedKvCache::Seq seq;
        const SeqRelease release(*vision_cache_, seq);
        const auto need =
            static_cast<std::uint32_t>(ids.size() + chat.max_tokens);
        if (!vision_cache_->ensure_capacity(seq, need)) {
            throw std::invalid_argument(
                "the prompt (" + std::to_string(ids.size()) +
                " tokens with the images) plus max_tokens does not fit the "
                "context");
        }
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(ids.size(), std::memory_order_relaxed);

        // Prefill. The image's embeddings take its placeholder slots in
        // order. Where the backend has a batched prefill the prompt
        // runs in chunks (i#257: each weight read once per chunk, not
        // once per position); otherwise one position at a time, where
        // only the last position computes the whole head (the others
        // need no logits, so one row keeps the head cheap).
        std::vector<float> logits(n_vocab_);
        std::vector<const float*> embd(ids.size(), nullptr);
        {
            std::size_t img = 0, row = 0;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] != vision_->placeholder()) continue;
                embd[i] = embs[img].data() + row * hp.n_embd;
                if (++row == vision_->tokens()) {
                    row = 0;
                    ++img;
                }
            }
        }
        if (model_.supports_batch_prefill()) {
            // At most 64 positions between client checks: on vulkan a
            // chunk with embeddings runs one GPU forward per position,
            // so its 512-token prefill_chunk would check almost never.
            const std::size_t chunk =
                std::min<std::size_t>(model_.prefill_chunk(), 64);
            for (std::size_t at = 0; at < ids.size(); at += chunk) {
                if (!alive()) {
                    res.status = 499;
                    return;
                }
                const std::size_t nb = std::min(chunk, ids.size() - at);
                model_.forward_batch(
                    std::span<const tok::TokenId>(ids.data() + at, nb),
                    *vision_cache_, seq, vision_ws_, logits, false,
                    std::span<const float* const>(embd.data() + at, nb));
            }
        } else {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (!alive()) {
                    res.status = 499;
                    return;
                }
                const model::LogitRows rows = i + 1 == ids.size()
                                                  ? model::LogitRows{}
                                                  : model::LogitRows{0, 1};
                const auto emb =
                    embd[i] != nullptr
                        ? std::span<const float>(embd[i], hp.n_embd)
                        : std::span<const float>();
                model_.forward_layers(embd[i] != nullptr ? 0 : ids[i], emb,
                                      0, hp.n_layers, *vision_cache_, seq,
                                      vision_ws_, logits, rows);
            }
        }

        // Decode to eos or max_tokens.
        std::mt19937_64 rng(chat.seed != 0 ? chat.seed
                                           : std::random_device{}());
        std::vector<tok::TokenId> history(ids.begin(), ids.end());
        std::vector<tok::TokenId> out;
        bool hit_eos = false;
        for (std::uint32_t n = 0; n < chat.max_tokens; ++n) {
            if (!alive()) {
                res.status = 499;
                return;
            }
            const tok::TokenId t =
                model::sample(logits, chat.sampling, history, rng);
            if (t == tok_.eos_id()) {
                hit_eos = true;
                break;
            }
            out.push_back(t);
            history.push_back(t);
            if (n + 1 == chat.max_tokens) break;
            model_.forward_layers(t, {}, 0, hp.n_layers, *vision_cache_, seq,
                                  vision_ws_, logits);
        }
        const auto n_prompt = static_cast<std::uint32_t>(ids.size());
        const auto n_out = static_cast<std::uint32_t>(out.size() + hit_eos);
        completion_tokens_total_.fetch_add(n_out, std::memory_order_relaxed);
        res.set_content(
            vision_reply_json(
                anthropic, opt_.model_name,
                std::to_string(
                    requests_total_.load(std::memory_order_relaxed)),
                tok_.decode(out), hit_eos, n_prompt, n_out)
                .dump(-1, ' ', false, kLossy),
            "application/json");
    } catch (const std::exception& e) {
        fail(http_status_for(e), e.what());
    }
}

std::shared_ptr<const model::TokenTrie> OpenAiServer::token_trie() {
    std::call_once(trie_once_, [this] {
        auto pieces = std::make_shared<std::vector<std::string>>();
        pieces->reserve(n_vocab_);
        for (std::uint32_t t = 0; t < n_vocab_; ++t) {
            const tok::TokenId id = static_cast<tok::TokenId>(t);
            pieces->push_back(tok_.decode({&id, 1}));
        }
        trie_ = std::make_shared<const model::TokenTrie>(std::move(pieces));
    });
    return trie_;
}

std::unique_ptr<model::TokenConstraint> OpenAiServer::output_constraint(
    OutputGrammar g) {
    if (g.g == nullptr) {
        return nullptr;
    }
    return std::make_unique<model::GrammarConstraint>(
        std::move(g.g), token_trie(), tok_.eos_id(), g.json);
}

OpenAiServer::~OpenAiServer() { stop(); }

std::optional<std::pair<std::string, GuardVerdict>>
OpenAiServer::guard_flags(std::span<const chat::Message> turns) {
    const Guard::Runner run = [this](std::function<void()> f) {
        loop_.run_on_worker(std::move(f));
    };
    for (const auto& slot : guards_) {
        Guard& g = *slot->guard;
        const auto t0 = std::chrono::steady_clock::now();
        const GuardVerdict v = slot->batcher->check(turns, run);
        slot->check_ns.fetch_add(
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count()),
            std::memory_order_relaxed);
        slot->checks.fetch_add(1, std::memory_order_relaxed);
        if (!g.rejects(v)) continue;
        if (v.kind == GuardVerdict::Kind::kMalformed) {
            slot->failures.fetch_add(1, std::memory_order_relaxed);
            // This request's own reason (another batch may have run).
            std::fprintf(stderr, "locus-server: guard %s failed%s%s\n",
                         g.name().c_str(), v.error.empty() ? "" : ": ",
                         v.error.c_str());
        } else {
            std::lock_guard<std::mutex> lk(slot->mu);
            for (const std::string& c : v.categories) ++slot->flagged[c];
        }
        return std::pair{g.name(), v};
    }
    return std::nullopt;
}

void OpenAiServer::answer(std::uint64_t id, GenReply gr,
                          http::ServerResponse& res,
                          const http::RequestContext& ctx) {
    if (pump_ && ctx.defer) {
        http::Response head;
        head.status = res.status;
        head.headers = res.headers;
        if (gr.stream) {
            head.set_header("Content-Type", "text/event-stream");
        }
        pump_->add(id, std::move(gr), ctx.defer(), std::move(head));
        return;
    }
    serve_generation(loop_, id, std::move(gr), res, ctx,
                     std::chrono::milliseconds(opt_.sse_keepalive_ms));
}

OpenAiServer::Route OpenAiServer::route_of(const std::string& method,
                                           const std::string& path) const {
    const bool get_like = (method == "GET" || method == "HEAD");
    if (get_like) {
        // metrics_path is configurable, so match it first.
        if (path == opt_.metrics_path) {
            return Route::kMetrics;
        }
        if (path == "/health") {
            return Route::kHealth;
        }
        if (path == "/debug/pprof/gpu") {
            return Route::kGpuProfile;
        }
        if (path == "/v1/models") {
            return Route::kModels;
        }
        static const std::string kModelsPrefix = "/v1/models/";
        if (path.rfind(kModelsPrefix, 0) == 0 &&
            path.size() > kModelsPrefix.size()) {
            return Route::kModelById;
        }
        // /v1/videos/{id} and /v1/videos/{id}/content; an id has no '/'.
        static const std::string kVideosPrefix = "/v1/videos/";
        static const std::string kContent = "/content";
        if (path.rfind(kVideosPrefix, 0) == 0) {
            std::string_view rest(path);
            rest.remove_prefix(kVideosPrefix.size());
            const bool content =
                rest.size() > kContent.size() &&
                rest.substr(rest.size() - kContent.size()) == kContent;
            if (content) rest.remove_suffix(kContent.size());
            if (!rest.empty() && rest.find('/') == std::string_view::npos) {
                return content ? Route::kVideoContent : Route::kVideoById;
            }
        }
        return Route::kUnknown;
    }
    if (method == "POST") {
        if (path == "/v1/completions") {
            return Route::kCompletions;
        }
        if (path == "/v1/chat/completions") {
            return Route::kChat;
        }
        if (path == "/v1/messages") {
            return Route::kMessages;
        }
        if (path == "/v1/responses") {
            return Route::kResponses;
        }
        if (path == "/v1/guard/chat/completions" ||
            path == "/v1/guard/completions" || path == "/v1/guard/messages" ||
            path == "/v1/guard/responses") {
            return Route::kGuard;
        }
        if (path == "/v1/embeddings") {
            return Route::kEmbeddings;
        }
        if (path == "/v1/rerank" || path == "/rerank") {
            return Route::kRerank;
        }
        if (path == "/v1/classify") {
            return Route::kClassify;
        }
        if (path == "/v1/audio/speech") {
            return Route::kAudioSpeech;
        }
        if (path == "/v1/images/generations") {
            return Route::kImages;
        }
        if (path == "/v1/images/edits") {
            return Route::kImageEdits;
        }
        if (path == "/v1/videos") {
            return Route::kVideos;
        }
        return Route::kUnknown;
    }
    return Route::kUnknown;
}

int OpenAiServer::build_and_start(const std::string& host, int port) {
    http::ServerConfig cfg;
    cfg.host = host;
    cfg.port = port;
    // The oversize-body cap: the parser answers 413 to a too-large
    // declared body on the head, before the body is read.
    cfg.limits.max_body_bytes = opt_.max_body_bytes;
    cfg.max_conns_per_ip = opt_.max_conns_per_ip;
    cfg.worker_threads = opt_.http_threads;
    cfg.keepalive_idle_s = opt_.keepalive_idle_s;
    cfg.keepalive_intvl_s = opt_.keepalive_intvl_s;
    cfg.keepalive_count = opt_.keepalive_count;
    // Serve the cheap monitoring routes on the acceptor's fast path so
    // they answer even when every worker is busy in a generation.
    // serve_connection still runs the head stage, so auth on /metrics
    // (when enabled) is unchanged -- only the serving thread differs.
    // A fast-path route must answer at once and never stream: on the
    // event loop it runs on the I/O thread itself. So there only
    // /health takes it; /metrics waits up to one engine step for the
    // engine's gauges (and may call the auth helper), which would stall
    // every connection's I/O, so it runs on the job pool.
    cfg.fast_path = [mp = opt_.metrics_path, loop = opt_.event_loop](
                        std::string_view method, std::string_view target) {
        return method == "GET" &&
               (target == "/health" || (!loop && target == mp));
    };
    // Every route route_of serves; anything else counts as "other".
    http_metrics_ = std::make_shared<http::HttpMetrics>(
        std::vector<std::string>{
            opt_.metrics_path, "/health", "/debug/pprof/gpu", "/v1/models",
            "/v1/models/",
            "/v1/completions", "/v1/chat/completions", "/v1/messages",
            "/v1/responses", "/v1/embeddings", "/v1/rerank", "/rerank",
            "/v1/classify", "/v1/audio/speech",
            "/v1/images/generations", "/v1/images/edits"});
    cfg.metrics = http_metrics_;
    if (opt_.event_loop) {
        pump_ = std::make_unique<GenPump>(
            loop_, std::chrono::milliseconds(opt_.sse_keepalive_ms));
        http_ = std::make_unique<http::LoopServer>(std::move(cfg),
                                                   route_handler_, auth_head_);
    } else {
        http_ = std::make_unique<http::Server>(std::move(cfg), route_handler_,
                                               auth_head_);
    }
    return http_->start();
}

bool OpenAiServer::listen(const std::string& host, int port) {
    if (build_and_start(host, port) < 0) {
        return false;
    }
    http_->wait();  // serve until stop()
    return true;
}

int OpenAiServer::bind_any_port(const std::string& host) {
    return build_and_start(host, 0);
}

bool OpenAiServer::listen_after_bind() {
    if (!http_) {
        return false;
    }
    http_->wait();
    return true;
}

void OpenAiServer::stop() {
    // The pump first: it writes to the HTTP server's replies, whose wake
    // pipe the server closes as it stops, so it must be done writing by
    // then. Its generations are cancelled and released unanswered; a job
    // that defers after this is dropped the same way (GenPump::add).
    if (pump_) {
        pump_->stop();
    }
    if (http_) {
        http_->stop();
    }
}

void OpenAiServer::install_routes() {
    auto handle_health = [](const http::Request&,
                            http::ServerResponse& res) {
        res.set_content(json{{"status", "ok"}}.dump(-1, ' ', false, kLossy),
                        "application/json");
    };

    // OpenAI model listing: the chat model, then the embedding model
    // when one is loaded. Auth (when on) is enforced by the head stage
    // before this runs. `locus_kinds` (an extension OpenAI clients
    // ignore) lists the request kinds this instance serves, for
    // locus-router (#388), which routes by these ids.
    auto handle_models = [this](const http::Request&,
                                http::ServerResponse& res) {
            json data = json::array({json{{"id", opt_.model_name},
                                          {"object", "model"},
                                          {"created", 0},
                                          {"owned_by", "locus"}}});
            for (const auto* m : {bert_.get(), rerank_.get()}) {
                if (m == nullptr) continue;
                data.push_back({{"id", m->name()},
                                {"object", "model"},
                                {"created", 0},
                                {"owned_by", "locus"}});
            }
            if (classifier_) {
                data.push_back({{"id", classifier_->name()},
                                {"object", "model"},
                                {"created", 0},
                                {"owned_by", "locus"}});
            }
            json kinds = json::array({"text"});
            if (vision_ || qwen_vision_) kinds.push_back("image-to-text");
            // Generations and edits apart (i#633): FLUX.1 Kontext serves
            // both, other FLUX.1 checkpoints generate (i#648),
            // Qwen-Image-Edit edits only, Janus, PixArt and Qwen-Image
            // generate only.
            if (janus_ || pixart_ || flux_ || flux2_ || qwen21_ ||
                qwen_image_ || hidream_ || ideogram46_) {
                kinds.push_back("image");
            }
            if ((flux_ && flux_->may_edit()) || qwen_edit_ ||
                hidream_vision_ || (qwen21_ && qwen21_->may_edit()) ||
                (flux2_ && flux2_->may_edit()) ||
                (ideogram46_ && ideogram46_->may_edit())) {
                kinds.push_back("image-edit");
            }
            if (ltxv_) kinds.push_back("video");
            if (snac_) kinds.push_back("speech");
            if (rerank_) kinds.push_back("rerank");
            if (classifier_) kinds.push_back("classify");
            // POST /v1/guard/{api} answers (i#1161).
            if (!guards_.empty()) kinds.push_back("guard");
            res.set_content(
                json{{"object", "list"},
                     {"data", data},
                     {"locus_kinds", kinds}}
                    .dump(-1, ' ', false, kLossy),
                "application/json");
    };
    // Retrieve a single model by id (OpenAI GET /v1/models/{id}). The id
    // is the path suffix after "/v1/models/" (prefix match; the regex
    // route retired). Auth enforced by the head stage.
    auto handle_model_by_id = [this](const http::Request& req,
                                     http::ServerResponse& res) {
            const std::string model_id =
                req.path.substr(std::string("/v1/models/").size());
            if (model_id != opt_.model_name &&
                !(bert_ && model_id == bert_->name()) &&
                !(rerank_ && model_id == rerank_->name()) &&
                !(classifier_ && model_id == classifier_->name())) {
                res.status = 404;
                res.set_content(
                    make_error("model not found").dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            res.set_content(json{{"id", model_id},
                                 {"object", "model"},
                                 {"created", 0},
                                 {"owned_by", "locus"}}
                                .dump(-1, ' ', false, kLossy),
                            "application/json");
    };

    // Prometheus text-format metrics: request/token counters plus
    // engine gauges (KV pool, prefix reuse, speculative accepts). Auth
    // (when on) is enforced by the head stage before this runs.
    auto handle_metrics = [this](const http::Request&,
                                 http::ServerResponse& res) {
            const auto s = loop_.stats();
            // Every series carries the model and backend (i#285).
            const std::string backend(model_.active_backend().name);
            MetricsText mt({{"model", opt_.model_name},
                            {"backend", backend}});
            auto counter = [&](const char* name, const char* help,
                               std::uint64_t v) {
                mt.counter(name, help, v);
            };
            auto gauge = [&](const char* name, const char* help,
                             std::uint64_t v) {
                mt.gauge(name, help, v);
            };
            mt.info("locus_info", "What this server runs.",
                    {{"arch", opt_.model_arch},
                     {"chat_template",
                      std::string(opt_.chat_template.name())},
                     {"kv_type", kv_type_name(loop_.kv_type())},
                     {"cpu", cpu_name_},
                     {"gpu", devices_.empty() ? std::string()
                                              : devices_.front().second}});
            // Each device this server uses, with its role in the name's
            // kind (i#285); a CPU-only server lists just the CPU.
            mt.family("locus_device_info",
                      "The devices this server computes on.", "gauge");
            mt.value("locus_device_info",
                     MetricsText::label("kind", "cpu") + "," +
                         MetricsText::label("name", cpu_name_),
                     std::uint64_t{1});
            for (const auto& [kind, name] : devices_) {
                mt.value("locus_device_info",
                         MetricsText::label("kind", kind) + "," +
                             MetricsText::label("name", name),
                         std::uint64_t{1});
            }
            counter("locus_requests_total",
                    "Completion requests accepted.",
                    requests_total_.load());
            counter("locus_generations_failed_total",
                    "Generations that ended in an engine failure, "
                    "streamed or not.",
                    generations_failed_total_.load());
            if (!guards_.empty()) {
                const auto per_guard = [&](const char* name,
                                           const char* help, auto get) {
                    mt.family(name, help, "counter");
                    for (const auto& slot : guards_) {
                        mt.value(name,
                                 MetricsText::label("guard",
                                                    slot->guard->name()),
                                 get(*slot));
                    }
                };
                per_guard("locus_guard_checks_total",
                          "Requests a guard judged.",
                          [](GuardSlot& s) { return s.checks.load(); });
                per_guard("locus_guard_failures_total",
                          "Checks that failed (the request is rejected).",
                          [](GuardSlot& s) { return s.failures.load(); });
                per_guard("locus_guard_check_seconds_total",
                          "Time a guard's checks took, per request, "
                          "including the wait for a batch.",
                          [](GuardSlot& s) {
                              return static_cast<double>(s.check_ns.load()) *
                                     1e-9;
                          });
                mt.family("locus_guard_flagged_total",
                          "Requests a guard rejected, by label.", "counter");
                for (const auto& slot : guards_) {
                    std::lock_guard<std::mutex> gk(slot->mu);
                    for (const auto& [cat, n] : slot->flagged) {
                        mt.value("locus_guard_flagged_total",
                                 MetricsText::label("guard",
                                                    slot->guard->name()) +
                                     "," + MetricsText::label("category", cat),
                                 n);
                    }
                }
            }
            counter("locus_prompt_tokens_total",
                    "Prompt tokens submitted.",
                    prompt_tokens_total_.load());
            counter("locus_completion_tokens_total",
                    "Tokens generated.",
                    completion_tokens_total_.load());
            counter("locus_grammar_stack_overflows_total",
                    "Structured-output replies whose grammar state had "
                    "more parse stacks than the cap and dropped the rest.",
                    model::gbnf_stack_overflows());
            counter("locus_prefix_reused_tokens_total",
                    "Prompt tokens served from the prefix cache.",
                    s.prefix_reused_tokens);
            counter("locus_disk_prefix_hits_total",
                    "Requests whose prefix was read from the disk tier.",
                    s.disk_hits);
            counter("locus_disk_prefix_loaded_tokens_total",
                    "Positions read back from the disk tier.",
                    s.disk_loaded_tokens);
            counter("locus_disk_prefix_swapped_tokens_total",
                    "Positions of preempted sequences written to the disk "
                    "tier.",
                    s.disk_swapped_tokens);
            counter("locus_disk_prefix_refused_tokens_total",
                    "Positions of preempted sequences the disk tier "
                    "refused, recomputed on readmission.",
                    s.disk_refused_tokens);
            counter("locus_spec_accepted_tokens_total",
                    "Speculative draft tokens accepted.",
                    s.spec_accepted_tokens);
            counter("locus_spec_steps_total",
                    "Speculative verify forwards run.",
                    s.spec_steps);
            counter("locus_spec_drafted_tokens_total",
                    "Speculative draft tokens verified, accepted or not.",
                    s.spec_drafted_tokens);
            if (!s.spec_draft_counts.empty()) {
                mt.family("locus_spec_verifies_total",
                          "Speculative verify forwards by draft length.",
                          "counter");
                for (std::size_t d = 0; d < s.spec_draft_counts.size();
                     ++d) {
                    if (s.spec_draft_counts[d] > 0) {
                        mt.value("locus_spec_verifies_total",
                                 MetricsText::label("draft_tokens",
                                                    std::to_string(d)),
                                 s.spec_draft_counts[d]);
                    }
                }
            }
            gauge("locus_kv_blocks_total", "KV cache pool size.",
                  s.total_blocks);
            gauge("locus_kv_blocks_free", "Free KV cache blocks.",
                  s.free_blocks);
            // Timings and scheduler state, read without the engine
            // lock. Phase times are per-request wall time, so with
            // concurrent requests their sums exceed the elapsed time;
            // engine_busy is the engine's own step time.
            // With several engines (i#929) every series is their sum.
            constexpr auto kRelaxed = std::memory_order_relaxed;
            auto secs = [](std::uint64_t ns) {
                return static_cast<double>(ns) / 1e9;
            };
            auto total = [&](auto field) {
                std::uint64_t t = 0;
                for (std::size_t e = 0; e < loop_.size(); ++e) {
                    t += (loop_.metrics(e).*field).load(kRelaxed);
                }
                return t;
            };
            auto hist = [&](engine::Histogram engine::EngineMetrics::*h) {
                engine::Histogram::Snapshot s;
                for (std::size_t e = 0; e < loop_.size(); ++e) {
                    s.add((loop_.metrics(e).*h).snapshot());
                }
                return s;
            };
            using EM = engine::EngineMetrics;
            mt.histogram("locus_queue_seconds",
                         "Submit to first admission, per request.",
                         hist(&EM::queue));
            mt.histogram("locus_prefill_seconds",
                         "First admission to first token, per request.",
                         hist(&EM::prefill));
            mt.histogram("locus_time_to_first_token_seconds",
                         "Submit to first token, per request.",
                         hist(&EM::ttft));
            mt.histogram("locus_decode_token_seconds",
                         "Time per generated token after the first, per "
                         "request.",
                         hist(&EM::decode_token));
            mt.histogram("locus_request_seconds",
                         "Submit to done, per completed request.",
                         hist(&EM::request));
            // Per forward call, by phase (i#1220); a phase with no
            // observation yet has no series.
            const auto step_hist =
                [&](const char* name, const char* help,
                    std::array<engine::Histogram, EM::kPhases>
                        EM::*field) {
                    bool head = false;
                    for (std::size_t p = 0; p < EM::kPhases; ++p) {
                        engine::Histogram::Snapshot s;
                        for (std::size_t e = 0; e < loop_.size(); ++e) {
                            s.add((loop_.metrics(e).*field)[p].snapshot());
                        }
                        if (s.count == 0) continue;
                        if (!head) {
                            mt.family(name, help, "histogram");
                            head = true;
                        }
                        mt.histogram_series(
                            name,
                            MetricsText::label(
                                "phase", EM::phase_name(
                                             static_cast<EM::Phase>(p))),
                            s);
                    }
                };
            step_hist("locus_step_tokens",
                      "Tokens computed per forward call, by phase "
                      "(prefill chunk, decode of the running requests, "
                      "speculative verify).",
                      &EM::step_tokens);
            step_hist("locus_step_seconds",
                      "Wall time per forward call, by phase.",
                      &EM::step_seconds);
            counter("locus_prefill_tokens_total",
                    "Prompt tokens computed (not reused) by completed "
                    "requests.",
                    total(&EM::prefill_tokens));
            // Prefill wall time is locus_prefill_seconds_sum: a
            // locus_prefill_seconds_total counter would repeat it and
            // share the histogram's OpenMetrics family name.
            counter("locus_decode_tokens_total",
                    "Tokens after the first, of completed requests.",
                    total(&EM::decode_tokens));
            mt.counter("locus_decode_seconds_total",
                       "Decode wall time of completed requests.",
                       secs(total(&EM::decode_ns)));
            mt.counter("locus_engine_busy_seconds_total",
                       "Time the engine spent in scheduling steps.",
                       secs(total(&EM::busy_ns)));
            counter("locus_engine_steps_total", "Engine scheduling steps.",
                    total(&EM::steps));
            gauge("locus_engines", "Engines serving the language model.",
                  loop_.size());
            gauge("locus_sequences_running",
                  "Sequences running after the last step.",
                  total(&EM::running));
            gauge("locus_requests_waiting",
                  "Requests waiting for admission after the last step.",
                  total(&EM::waiting));
            gauge("locus_batch_tokens",
                  "Tokens the model computed in the last engine step "
                  "(prefill, decode and speculative verify); 0 when "
                  "idle.",
                  total(&EM::batch_tokens));
            // Each block in use counted once; with locus_kv_blocks_free
            // the three sum to locus_kv_blocks_total.
            mt.family("locus_kv_blocks_used",
                      "KV blocks in use after the last step, by what holds "
                      "them: a prefilling sequence, else a decoding one, "
                      "else only the prefix cache.",
                      "gauge");
            for (const auto& [state, v] :
                 {std::pair<const char*, std::uint64_t>{
                      "prefilling", total(&EM::kv_blocks_prefilling)},
                  {"decoding", total(&EM::kv_blocks_decoding)},
                  {"cached", total(&EM::kv_blocks_cached)}}) {
                mt.value("locus_kv_blocks_used",
                         MetricsText::label("state", state),
                         std::uint64_t{v});
            }
            // CPU cache counters for the inference compute threads
            // (Linux perf). Absent -- not zero -- when unavailable
            // (non-Linux, or perf_event_paranoid denies it), so a
            // scraper can tell "no counters" from "no misses". Read is a
            // few fds summed under a short lock, cheap enough for the
            // acceptor path this handler runs on (i#85).
            if (locus::sys::perf::available()) {
                const locus::sys::perf::Totals pc =
                    locus::sys::perf::read_totals();
                // Emit each only if its event is implemented on this PMU
                // (have_*): an unimplemented event is ABSENT, never a
                // misleading 0 (ARM often lacks the LLC event).
                if (pc.have_references) {
                    counter("locus_cpu_cache_references_total",
                            "CPU cache references, inference compute "
                            "threads.",
                            pc.cache_references);
                }
                if (pc.have_misses) {
                    counter("locus_cpu_cache_misses_total",
                            "CPU cache misses, inference compute threads.",
                            pc.cache_misses);
                }
                if (pc.have_llc) {
                    counter("locus_cpu_llc_load_misses_total",
                            "LLC load misses, inference compute threads "
                            "(DRAM-traffic signal).",
                            pc.llc_load_misses);
                }
            }
            if (http_metrics_) render_http_metrics(mt, *http_metrics_);
            if (const model::StageMetrics* sm = model_.stage_metrics()) {
                render_stage_metrics(mt, *sm);
            }
            render_gpu_metrics(mt);
            render_fallbacks(mt);
            render_expert_calls(mt);
            res.set_content(mt.text(), "text/plain; version=0.0.4");
    };

    // Both endpoints share one implementation; `chat` only changes
    // how the prompt is built and how the response is shaped. Auth runs
    // in the head stage; ctx.identity carries the authenticated id here.
    auto handle = [this](const http::Request& req,
                         http::ServerResponse& res,
                         const http::RequestContext& ctx, bool chat) {
        auth_event("create", chat ? "chat" : "completion", ctx.identity);
        json body;
        // A raw /v1/completions prompt has no content ranges: there the
        // client writes the control tokens on purpose.
        chat::ChatTemplate::Prompt prompt;
        std::uint32_t max_tokens = 16;
        bool stream = false;
        std::vector<ToolSpec> tools;
        std::optional<VisionChat> vision;  // a chat with images (i#241)
        OutputGrammar grammar;  // an output format
        engine::LogprobsOpt lp;
        std::vector<chat::Message> guard_turns;  // what the guard judges
        try {
            body = http::parse_json(req.body);
            if (chat) {
                if (!body.contains("messages") ||
                    !body["messages"].is_array() ||
                    body["messages"].empty()) {
                    throw std::invalid_argument(
                        "messages must be a non-empty array");
                }
                vision = parse_vision_chat(
                    body, req.body, false, opt_.max_tokens_cap,
                    opt_.max_body_bytes, qwen_vision_ ? "" : "\n",
                    vision_ || qwen_vision_ ? ImageParts::kDecode
                                            : ImageParts::kRefuse);
            }
            if (chat && !vision) {
                bool tool_history = false;
                auto msgs = parse_messages(body["messages"], &tool_history);
                guard_turns = msgs;
                tools = parse_tools(body, /*anthropic=*/false);
                if (!tools.empty()) {
                    msgs.insert(msgs.begin(),
                                {"system",
                                 render_tools_system(tools) +
                                     (tool_history ? kToolResultNote : "")});
                }
                prompt = opt_.chat_template.render(msgs);
            } else if (!chat) {
                if (!body.contains("prompt") ||
                    !body["prompt"].is_string()) {
                    throw std::invalid_argument(
                        "prompt must be a string");
                }
                prompt.text = body["prompt"].get<std::string>();
                guard_turns = {{"user", prompt.text}};
            }
            max_tokens =
                read_max_tokens(body, opt_.max_tokens_cap, max_tokens);
            stream = body.value("stream", false);
            if (!vision) {
                grammar = output_grammar(body, req.body);
            }
            lp = read_logprobs(body, chat);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(make_error(e.what()).dump(-1, ' ', false, kLossy),
                            "application/json");
            return;
        }
        if (vision) {
            guard_turns = vision_turns(*vision);
        }
        if (const auto flagged = guard_flags(guard_turns)) {
            set_guard_error(res, flagged->first, flagged->second, false);
            return;
        }
        if (vision) {
            vision_chat(false, *vision, res, ctx);
            return;
        }

        auto [sampling, seed] = parse_sampling(body);
        std::unique_ptr<model::TokenConstraint> constraint =
            output_constraint(std::move(grammar));
        auto prompt_ids =
            tok_.encode_literal(prompt.text, true, prompt.content);
        const std::uint32_t n_prompt =
            static_cast<std::uint32_t>(prompt_ids.size());
        // Reject a prompt the KV pool can never hold BEFORE it enters
        // the wait queue; an un-admissible request left waiting would
        // otherwise starve the queue (and, pre-fix, wedge the loop).
        if (const std::string why = loop_.admit_error(n_prompt);
            !why.empty()) {
            res.status = 400;
            res.set_content(make_error(why).dump(-1, ' ', false, kLossy),
                            "application/json");
            return;
        }
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(n_prompt,
                                       std::memory_order_relaxed);
        const std::uint64_t id = loop_.submit(
            std::move(prompt_ids), max_tokens, sampling, seed,
            std::move(constraint), lp);
        const std::string object =
            chat ? "chat.completion" : "text_completion";
        const std::string sse_object =
            chat ? "chat.completion.chunk" : "text_completion";
        const std::string rid =
            "locus-" + std::to_string(id);

        // The answer as steps over the request's snapshot (i#932): on the
        // job thread, or driven by the engine's progress on the event loop.
        GenReply gr;
        gr.stream = stream;
        // Buffered: the driver waits for the end, cancelling when the
        // client disconnects (not running the abandoned request to
        // max_tokens), and releases the request first.
        gr.finish = [this, id, chat, rid, object, n_prompt, lp, tools](
                        const EngineLoop::View& v, http::ServerResponse& res) {
            if (v.status == engine::Status::kCancelled) {
                // Client disconnected before the response. Emit a
                // diagnosable 499 rather than the default 200/empty: a
                // client that merely half-closed its write side
                // (indistinguishable from abandonment over TCP -- see
                // http::RequestContext::client_alive) would otherwise
                // read a bare 200 as a valid empty completion. The write
                // is discarded when the client really is gone.
                res.status = 499;
                res.set_content(
                    make_error("request cancelled: client closed the "
                               "connection",
                               "api_error")
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            if (v.status == engine::Status::kFailed) {
                generations_failed_total_.fetch_add(
                    1, std::memory_order_relaxed);
                res.status = 500;
                res.set_content(
                    make_error(v.error).dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            std::string text = tok_.decode(v.generated);
            const bool hit_eos =
                !v.generated.empty() &&
                v.generated.back() == tok_.eos_id();
            json choice;
            if (auto tc = detect_tool_call(text, tools)) {
                json call{{"id", "call_" + std::to_string(id)},
                          {"type", "function"},
                          {"function",
                           {{"name", tc->name},
                            {"arguments",
                             tc->arguments.dump(-1, ' ', false, kLossy)}}}};
                choice = {{"index", 0},
                          {"message",
                           {{"role", "assistant"},
                            {"content", nullptr},
                            {"tool_calls", json::array({call})}}},
                          {"finish_reason", "tool_calls"}};
            } else if (chat) {
                choice = {{"index", 0},
                          {"message",
                           {{"role", "assistant"},
                            {"content", text}}},
                          {"finish_reason",
                           hit_eos ? "stop" : "length"}};
            } else {
                choice = {{"index", 0},
                          {"text", text},
                          {"finish_reason",
                           hit_eos ? "stop" : "length"}};
            }
            if (lp.enabled &&
                choice.value("finish_reason", "") != "tool_calls") {
                auto piece = [this](tok::TokenId t) {
                    return tok_.decode({&t, 1});
                };
                if (chat) {
                    // Chat shape: logprobs.content[] with per-token
                    // {token, logprob, top_logprobs[]}.
                    json content = json::array();
                    for (const auto& e : v.logprobs) {
                        json tops = json::array();
                        for (const auto& a : e.top) {
                            tops.push_back(
                                {{"token", piece(a.token)},
                                 {"logprob", a.logprob}});
                        }
                        content.push_back(
                            {{"token", piece(e.token)},
                             {"logprob", e.logprob},
                             {"top_logprobs", tops}});
                    }
                    choice["logprobs"] = {{"content", content}};
                } else {
                    // Completions shape: parallel arrays.
                    json toks = json::array();
                    json tlp = json::array();
                    json tops = json::array();
                    for (const auto& e : v.logprobs) {
                        toks.push_back(piece(e.token));
                        tlp.push_back(e.logprob);
                        json m = json::object();
                        for (const auto& a : e.top) {
                            m[piece(a.token)] = a.logprob;
                        }
                        tops.push_back(m);
                    }
                    choice["logprobs"] = {{"tokens", toks},
                                          {"token_logprobs", tlp},
                                          {"top_logprobs", tops}};
                }
            }
            const auto n_completion =
                static_cast<std::uint32_t>(v.generated.size());
            completion_tokens_total_.fetch_add(
                n_completion, std::memory_order_relaxed);
            json out{{"id", rid},
                     {"object", object},
                     {"model", opt_.model_name},
                     {"choices", json::array({choice})},
                     {"usage",
                      {{"prompt_tokens", n_prompt},
                       {"completion_tokens", n_completion},
                       {"total_tokens", n_prompt + n_completion},
                       // OpenAI shape: cached_tokens is a SUBSET of
                       // prompt_tokens (prompt-cache KV reuse).
                       {"prompt_tokens_details",
                        {{"cached_tokens",
                          v.reused_prefix_tokens}}}}}};
            res.set_content(out.dump(-1, ' ', false, kLossy),
                            "application/json");
        };

        // SSE streaming: one chunk per token, then [DONE]. When
        // tools are supplied (chat only) locus cannot recognize a
        // tool call until the whole completion is parsed, so it
        // BUFFERS -- emitting nothing token-by-token and, at the end,
        // either a tool_calls delta or the buffered text -- so a
        // streaming agent (Copilot CLI, etc.) never sees raw tool
        // JSON as content.
        auto state = std::make_shared<std::size_t>(0);
        auto tools_sp =
            std::make_shared<std::vector<ToolSpec>>(std::move(tools));
        const bool buffer_tools = chat && !tools_sp->empty();
        gr.step =
            [this, id, chat, rid, sse_object, state, tools_sp,
             buffer_tools](const EngineLoop::View& v, std::string& payload) {
                if (!buffer_tools) {
                    for (std::size_t i = *state;
                         i < v.generated.size(); ++i) {
                        const tok::TokenId t = v.generated[i];
                        if (t == tok_.eos_id()) {
                            continue;
                        }
                        const std::string piece =
                            tok_.decode({&t, 1});
                        json delta =
                            chat ? json{{"index", 0},
                                        {"delta",
                                         {{"content", piece}}}}
                                 : json{{"index", 0},
                                        {"text", piece}};
                        json chunk{{"id", rid},
                                   {"object", sse_object},
                                   {"choices",
                                    json::array({delta})}};
                        payload += "data: " +
                                   chunk.dump(-1, ' ', false, kLossy) +
                                   "\n\n";
                    }
                }
                *state = v.generated.size();
                const bool terminal =
                    v.status == engine::Status::kDone ||
                    v.status == engine::Status::kFailed;
                if (terminal) {
                    completion_tokens_total_.fetch_add(
                        v.generated.size(),
                        std::memory_order_relaxed);
                    if (v.status == engine::Status::kFailed) {
                        // An error chunk and no finish_reason, so a
                        // client cannot take the cut reply for a whole
                        // one (i#1753). Buffered tool text is dropped.
                        generations_failed_total_.fetch_add(
                            1, std::memory_order_relaxed);
                        json err{{"error",
                                  {{"message", v.error},
                                   {"type", "server_error"},
                                   {"code", "server_error"}}}};
                        payload += "data: " +
                                   err.dump(-1, ' ', false, kLossy) +
                                   "\n\ndata: [DONE]\n\n";
                        return terminal;
                    }
                    if (buffer_tools) {
                        // Emit the final chat chunk: a tool_calls
                        // delta if the buffered completion parsed as
                        // a call, else the buffered text as content.
                        const bool hit_eos =
                            !v.generated.empty() &&
                            v.generated.back() == tok_.eos_id();
                        const std::string text =
                            tok_.decode(v.generated);
                        json delta;
                        std::string finish =
                            hit_eos ? "stop" : "length";
                        if (auto tc =
                                detect_tool_call(text, *tools_sp)) {
                            json call{
                                {"index", 0},
                                {"id",
                                 "call_" + std::to_string(id)},
                                {"type", "function"},
                                {"function",
                                 {{"name", tc->name},
                                  {"arguments",
                                   tc->arguments.dump(-1, ' ', false,
                                                      kLossy)}}}};
                            delta = {{"role", "assistant"},
                                     {"tool_calls",
                                      json::array({call})}};
                            finish = "tool_calls";
                        } else {
                            delta = {{"content", text}};
                        }
                        json chunk{
                            {"id", rid},
                            {"object", sse_object},
                            {"choices",
                             json::array({{{"index", 0},
                                           {"delta", delta},
                                           {"finish_reason",
                                            finish}}})}};
                        payload += "data: " +
                                   chunk.dump(-1, ' ', false, kLossy) +
                                   "\n\n";
                    } else {
                        // The OpenAI stream ends with an empty delta
                        // that carries the finish reason, as the
                        // non-streamed reply does.
                        const bool hit_eos =
                            !v.generated.empty() &&
                            v.generated.back() == tok_.eos_id();
                        json last{{"index", 0},
                                  {"finish_reason",
                                   hit_eos ? "stop" : "length"}};
                        if (chat) {
                            last["delta"] = json::object();
                        } else {
                            last["text"] = "";
                        }
                        json chunk{{"id", rid},
                                   {"object", sse_object},
                                   {"choices", json::array({last})}};
                        payload += "data: " +
                                   chunk.dump(-1, ' ', false, kLossy) +
                                   "\n\n";
                    }
                    payload += "data: [DONE]\n\n";
                }
                return terminal;
            };
        answer(id, std::move(gr), res, ctx);
    };

    // Anthropic Messages API (POST /v1/messages): same engine, its
    // own request/response shape and SSE event sequence, so Claude
    // Code and the Anthropic SDK can target locus directly.
    auto handle_messages = [this](const http::Request& req,
                                  http::ServerResponse& res,
                                  const http::RequestContext& ctx) {
        auth_event("create", "messages", ctx.identity);
        chat::ChatTemplate::Prompt prompt;
        std::uint32_t max_tokens = 16;
        std::uint32_t input_tokens = 0;
        bool stream = false;
        std::vector<tok::TokenId> ids;
        std::vector<ToolSpec> tools;
        model::SamplingParams sampling;
        std::uint64_t seed = 0;
        std::unique_ptr<model::TokenConstraint> constraint;
        std::optional<VisionChat> vision;  // a chat with images (i#241)
        std::vector<chat::Message> guard_turns;  // what the guard judges
        try {
            const json body = http::parse_json(req.body);
            if (!body.contains("messages") ||
                !body["messages"].is_array() ||
                body["messages"].empty()) {
                throw std::invalid_argument(
                    "messages must be a non-empty array");
            }
            vision = parse_vision_chat(
                body, req.body, true, opt_.max_tokens_cap,
                opt_.max_body_bytes, qwen_vision_ ? "" : "\n",
                vision_ || qwen_vision_ ? ImageParts::kDecode
                                        : ImageParts::kRefuse);
            if (!vision) {
                constraint =
                    output_constraint(output_grammar(body, req.body));
                bool tool_history = false;
                auto msgs = parse_anthropic_messages(body, &tool_history);
                guard_turns = msgs;
                tools = parse_tools(body, /*anthropic=*/true);
                if (!tools.empty()) {
                    msgs.insert(msgs.begin(),
                                {"system",
                                 render_tools_system(tools) +
                                     (tool_history ? kToolResultNote : "")});
                }
                prompt = opt_.chat_template.render(msgs);
                max_tokens = read_count(body, "max_tokens",
                                        opt_.max_tokens_cap, max_tokens);
                stream = body.value("stream", false);
                std::tie(sampling, seed) = parse_sampling(body);
                ids = tok_.encode_literal(prompt.text, true, prompt.content);
                input_tokens = static_cast<std::uint32_t>(ids.size());
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(
                json{{"type", "error"},
                     {"error",
                      {{"type", "invalid_request_error"},
                       {"message", e.what()}}}}
                    .dump(-1, ' ', false, kLossy),
                "application/json");
            return;
        }
        if (vision) {
            guard_turns = vision_turns(*vision);
        }
        if (const auto flagged = guard_flags(guard_turns)) {
            set_guard_error(res, flagged->first, flagged->second, true);
            return;
        }
        if (vision) {
            vision_chat(true, *vision, res, ctx);
            return;
        }
        // As the OpenAI endpoints: a prompt the KV pool can never hold
        // is a 400 now, not a queue front that parks every later
        // request until its client leaves (i#927).
        if (const std::string why = loop_.admit_error(input_tokens);
            !why.empty()) {
            res.status = 400;
            res.set_content(json{{"type", "error"},
                                 {"error",
                                  {{"type", "invalid_request_error"},
                                   {"message", why}}}}
                                .dump(-1, ' ', false, kLossy),
                            "application/json");
            return;
        }

        requests_total_.fetch_add(1, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(input_tokens,
                                       std::memory_order_relaxed);
        const std::uint64_t id =
            loop_.submit(std::move(ids), max_tokens, sampling, seed,
                         std::move(constraint));
        const std::string rid = "msg_locus-" + std::to_string(id);

        // As the completions path (i#932): the driver waits for the end
        // (cancelling when the client disconnects) and releases first.
        GenReply gr;
        gr.stream = stream;
        gr.finish = [this, id, rid, input_tokens, tools](
                        const EngineLoop::View& v, http::ServerResponse& res) {
            if (v.status == engine::Status::kCancelled) {
                // Client disconnected before the response (see the
                // completions path and client_alive): 499 + the
                // Anthropic error envelope, never a default 200/empty.
                res.status = 499;
                res.set_content(
                    json{{"type", "error"},
                         {"error",
                          {{"type", "api_error"},
                           {"message", "request cancelled: client "
                                       "closed the connection"}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            if (v.status == engine::Status::kFailed) {
                generations_failed_total_.fetch_add(
                    1, std::memory_order_relaxed);
                res.status = 500;
                res.set_content(
                    json{{"type", "error"},
                         {"error",
                          {{"type", "api_error"},
                           {"message", v.error}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            const std::string text = tok_.decode(v.generated);
            const bool hit_eos =
                !v.generated.empty() &&
                v.generated.back() == tok_.eos_id();
            json content;
            std::string stop_reason;
            if (auto tc = detect_tool_call(text, tools)) {
                content = json::array(
                    {{{"type", "tool_use"},
                      {"id", "toolu_locus-" + std::to_string(id)},
                      {"name", tc->name},
                      {"input", tc->arguments}}});
                stop_reason = "tool_use";
            } else {
                content = json::array(
                    {{{"type", "text"}, {"text", text}}});
                stop_reason = hit_eos ? "end_turn" : "max_tokens";
            }
            json out{
                {"id", rid},
                {"type", "message"},
                {"role", "assistant"},
                {"model", opt_.model_name},
                {"content", content},
                {"stop_reason", stop_reason},
                {"stop_sequence", nullptr},
                {"usage",
                 // Anthropic shape: input_tokens is the UNCACHED
                 // remainder; cache_read + cache_creation are separate
                 // and the three sum to the full prompt length.
                 {{"input_tokens", input_tokens -
                                       v.reused_prefix_tokens -
                                       v.cached_prefix_tokens},
                  {"output_tokens",
                   static_cast<std::uint32_t>(v.generated.size())},
                  {"cache_read_input_tokens", v.reused_prefix_tokens},
                  {"cache_creation_input_tokens",
                   v.cached_prefix_tokens}}}};
            completion_tokens_total_.fetch_add(
                v.generated.size(), std::memory_order_relaxed);
            res.set_content(out.dump(-1, ' ', false, kLossy),
                            "application/json");
        };

        // Anthropic SSE: message_start -> content_block_start ->
        // content_block_delta* -> content_block_stop ->
        // message_delta -> message_stop.
        struct St {
            std::size_t emitted = 0;
            bool started = false;
        };
        auto st = std::make_shared<St>();
        auto tools_sp =
            std::make_shared<std::vector<ToolSpec>>(std::move(tools));
        // With tools, buffer until the whole completion is parsed:
        // defer the content_block_start until we know whether it is a
        // text or tool_use block (Anthropic streaming shape).
        const bool buffer_tools = !tools_sp->empty();
        gr.step =
            [this, id, rid, input_tokens, st, tools_sp, buffer_tools](
                const EngineLoop::View& v, std::string& payload) {
                if (!st->started) {
                    json start{
                        {"type", "message_start"},
                        {"message",
                         {{"id", rid},
                          {"type", "message"},
                          {"role", "assistant"},
                          {"model", opt_.model_name},
                          {"content", json::array()},
                          {"stop_reason", nullptr},
                          {"stop_sequence", nullptr},
                          {"usage",
                           {{"input_tokens", input_tokens},
                            {"output_tokens", 0}}}}}};
                    payload += "event: message_start\ndata: " +
                               start.dump(-1, ' ', false, kLossy) + "\n\n";
                    if (!buffer_tools) {
                        payload +=
                            "event: content_block_start\ndata: " +
                            json{{"type", "content_block_start"},
                                 {"index", 0},
                                 {"content_block",
                                  {{"type", "text"},
                                   {"text", ""}}}}
                                .dump(-1, ' ', false, kLossy) +
                            "\n\n";
                    }
                    st->started = true;
                }
                if (!buffer_tools) {
                    for (std::size_t i = st->emitted;
                         i < v.generated.size(); ++i) {
                        const tok::TokenId t = v.generated[i];
                        if (t == tok_.eos_id()) {
                            continue;
                        }
                        payload +=
                            "event: content_block_delta\ndata: " +
                            json{{"type", "content_block_delta"},
                                 {"index", 0},
                                 {"delta",
                                  {{"type", "text_delta"},
                                   {"text", tok_.decode({&t, 1})}}}}
                                .dump(-1, ' ', false, kLossy) +
                            "\n\n";
                    }
                }
                st->emitted = v.generated.size();
                const bool terminal =
                    v.status == engine::Status::kDone ||
                    v.status == engine::Status::kFailed;
                if (terminal && v.status == engine::Status::kFailed) {
                    // Anthropic ends a failed stream with an error event
                    // and no message_delta / message_stop (i#1753).
                    generations_failed_total_.fetch_add(
                        1, std::memory_order_relaxed);
                    completion_tokens_total_.fetch_add(
                        st->emitted, std::memory_order_relaxed);
                    payload += "event: error\ndata: " +
                               json{{"type", "error"},
                                    {"error",
                                     {{"type", "api_error"},
                                      {"message", v.error}}}}
                                   .dump(-1, ' ', false, kLossy) +
                               "\n\n";
                    return terminal;
                }
                if (terminal) {
                    const bool hit_eos =
                        !v.generated.empty() &&
                        v.generated.back() == tok_.eos_id();
                    std::string stop_reason =
                        hit_eos ? "end_turn" : "max_tokens";
                    if (buffer_tools) {
                        // Emit the deferred block now that the type
                        // is known: tool_use if the buffered text
                        // parsed as a call, else a text block.
                        const std::string text =
                            tok_.decode(v.generated);
                        if (auto tc =
                                detect_tool_call(text, *tools_sp)) {
                            payload +=
                                "event: content_block_start\n"
                                "data: " +
                                json{{"type", "content_block_start"},
                                     {"index", 0},
                                     {"content_block",
                                      {{"type", "tool_use"},
                                       {"id",
                                        "toolu_locus-" +
                                            std::to_string(id)},
                                       {"name", tc->name},
                                       {"input", json::object()}}}}
                                    .dump(-1, ' ', false, kLossy) +
                                "\n\n";
                            payload +=
                                "event: content_block_delta\n"
                                "data: " +
                                json{{"type", "content_block_delta"},
                                     {"index", 0},
                                     {"delta",
                                      {{"type", "input_json_delta"},
                                       {"partial_json",
                                        tc->arguments.dump(-1, ' ', false,
                                                           kLossy)}}}}
                                    .dump(-1, ' ', false, kLossy) +
                                "\n\n";
                            stop_reason = "tool_use";
                        } else {
                            payload +=
                                "event: content_block_start\n"
                                "data: " +
                                json{{"type", "content_block_start"},
                                     {"index", 0},
                                     {"content_block",
                                      {{"type", "text"},
                                       {"text", ""}}}}
                                    .dump(-1, ' ', false, kLossy) +
                                "\n\n";
                            payload +=
                                "event: content_block_delta\n"
                                "data: " +
                                json{{"type", "content_block_delta"},
                                     {"index", 0},
                                     {"delta",
                                      {{"type", "text_delta"},
                                       {"text", text}}}}
                                    .dump(-1, ' ', false, kLossy) +
                                "\n\n";
                        }
                    }
                    payload +=
                        "event: content_block_stop\ndata: " +
                        json{{"type", "content_block_stop"},
                             {"index", 0}}
                            .dump(-1, ' ', false, kLossy) +
                        "\n\n";
                    payload +=
                        "event: message_delta\ndata: " +
                        json{{"type", "message_delta"},
                             {"delta",
                              {{"stop_reason", stop_reason},
                               {"stop_sequence", nullptr}}},
                             // Prompt-cache fields land here at
                             // stream end (cache_creation is only
                             // known once the request finishes).
                             {"usage",
                              {{"output_tokens",
                                static_cast<std::uint32_t>(
                                    st->emitted)},
                               {"cache_read_input_tokens",
                                v.reused_prefix_tokens},
                               {"cache_creation_input_tokens",
                                v.cached_prefix_tokens}}}}
                            .dump(-1, ' ', false, kLossy) +
                        "\n\n";
                    payload += "event: message_stop\ndata: " +
                               json{{"type", "message_stop"}}
                                   .dump(-1, ' ', false, kLossy) +
                               "\n\n";
                    completion_tokens_total_.fetch_add(
                        st->emitted, std::memory_order_relaxed);
                }
                return terminal;
            };
        answer(id, std::move(gr), res, ctx);
    };

    // OpenAI embeddings, L2-normalized. `input` is a string or an array
    // of strings. With --embedding-model, the embedding model serves
    // every request whose model is not the chat model's name (clients
    // often send an OpenAI model name), in one batch; else the chat
    // model's last-token hidden state, one input at a time. Auth runs
    // in the head stage.
    auto handle_embeddings = [this](const http::Request& req,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
            auth_event("create", "embeddings", ctx.identity);
            try {
                const json body = http::parse_json(req.body);
                std::vector<std::string> inputs;
                if (body.contains("input") &&
                    body["input"].is_string()) {
                    inputs.push_back(
                        body["input"].get<std::string>());
                } else if (body.contains("input") &&
                           body["input"].is_array()) {
                    if (body["input"].size() >
                        opt_.max_embeddings_inputs) {
                        throw std::invalid_argument(
                            "input array exceeds the " +
                            std::to_string(
                                opt_.max_embeddings_inputs) +
                            "-element limit");
                    }
                    for (const auto& s : body["input"]) {
                        inputs.push_back(s.get<std::string>());
                    }
                }
                if (inputs.empty()) {
                    throw std::invalid_argument(
                        "input must be a string or array of "
                        "strings");
                }
                // The image classifier's name: each input is an image
                // (base64 or a data: URL), its pooled CNN feature out.
                if (classifier_ && body.contains("model") &&
                    body["model"].is_string() &&
                    body["model"].get<std::string>() ==
                        classifier_->name()) {
                    image::DecodeLimits lim;
                    lim.max_bytes = opt_.max_body_bytes;
                    json data = json::array();
                    // Once for the whole array, so a busy model is a 503
                    // before the first input, never halfway.
                    const auto lease = take_model(classifier_gate_, res,
                                                  ctx, 1, "image classifier");
                    if (!lease.held()) return;
                    for (std::size_t i = 0; i < inputs.size(); ++i) {
                        const auto img = image::decode_image(
                            image_input_bytes(json(inputs[i]),
                                              opt_.max_body_bytes),
                            lim);
                        // Its convs run on Vulkan only (not CUDA).
                        std::vector<float> e =
                            classifier_->run(img, classify_on_gpu())
                                .embedding;
                        data.push_back({{"object", "embedding"},
                                        {"index", i},
                                        {"embedding", std::move(e)}});
                    }
                    set_model_headers(res, classify_headers_);
                    res.set_content(
                        json{{"object", "list"},
                             {"data", data},
                             {"model", classifier_->name()},
                             {"usage",
                              {{"prompt_tokens", 0}, {"total_tokens", 0}}}}
                            .dump(-1, ' ', false, kLossy),
                        "application/json");
                    return;
                }
                const bool chat = !bert_ ||
                                  (body.contains("model") &&
                                   body["model"].is_string() &&
                                   body["model"].get<std::string>() ==
                                       opt_.model_name);
                json data = json::array();
                if (chat) {
                    const auto lease =
                        take_model(embed_gate_, res, ctx, 1, "embedding");
                    if (!lease.held()) return;
                    for (std::size_t i = 0; i < inputs.size(); ++i) {
                        data.push_back(
                            {{"object", "embedding"},
                             {"index", i},
                             {"embedding", embed_text(inputs[i])}});
                    }
                    set_model_headers(res, text_headers_);
                    res.set_content(
                        json{{"object", "list"},
                             {"data", data},
                             {"model", opt_.model_name}}
                            .dump(-1, ' ', false, kLossy),
                        "application/json");
                    return;
                }
                std::size_t tokens = 0;
                std::vector<std::vector<float>> vectors;
                {
                    const auto lease =
                        take_model(bert_gate_, res, ctx, 1, "embedding");
                    if (!lease.held()) return;
                    vectors = bert_->embed(inputs,
                                           backend::best_backend().ops,
                                           &tokens, encoder_gpu_ops());
                }
                for (std::size_t i = 0; i < vectors.size(); ++i) {
                    data.push_back({{"object", "embedding"},
                                    {"index", i},
                                    {"embedding", std::move(vectors[i])}});
                }
                set_model_headers(res, embed_headers_);
                res.set_content(
                    json{{"object", "list"},
                         {"data", data},
                         {"model", bert_->name()},
                         {"usage",
                          {{"prompt_tokens", tokens},
                           {"total_tokens", tokens}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(
                    make_error(e.what()).dump(-1, ' ', false, kLossy),
                    "application/json");
            }
    };

    // POST /v1/classify, Hugging Face's image-classification shape:
    // {image, top_k?} -> [{label, score}], the highest softmax
    // probabilities first, top_k of them (5 by default). The image is
    // base64 or a data: URL; locus never fetches one. 503 without
    // --image-classifier.
    auto handle_classify = [this](const http::Request& req,
                                  http::ServerResponse& res,
                                  const http::RequestContext& ctx) {
            auth_event("create", "classify", ctx.identity);
            const auto fail = [&](int status, const std::string& msg) {
                res.status = status;
                res.set_content(make_error(msg).dump(-1, ' ', false, kLossy),
                                "application/json");
            };
            if (!classifier_) {
                fail(503, "no image classifier loaded (start locus-server "
                          "with --image-classifier)");
                return;
            }
            try {
                const json body = http::parse_json(req.body);
                if (!body.contains("image")) {
                    throw std::invalid_argument("image is required");
                }
                if (body.contains("model") &&
                    (!body["model"].is_string() ||
                     body["model"].get<std::string>() !=
                         classifier_->name())) {
                    throw std::invalid_argument(
                        "model must be " + classifier_->name());
                }
                std::int64_t k = 5;
                if (body.contains("top_k")) {
                    if (!body["top_k"].is_number_integer()) {
                        throw std::invalid_argument(
                            "top_k must be an integer");
                    }
                    k = body["top_k"].get<std::int64_t>();
                }
                if (k < 1 || k > classifier_->num_classes()) {
                    throw std::invalid_argument(
                        "top_k must be 1 to " +
                        std::to_string(classifier_->num_classes()));
                }
                image::DecodeLimits lim;
                lim.max_bytes = opt_.max_body_bytes;
                const auto img = image::decode_image(
                    image_input_bytes(body["image"], opt_.max_body_bytes),
                    lim);
                std::vector<float> logits;
                {
                    const auto lease = take_model(classifier_gate_, res, ctx,
                                                  1, "image classifier");
                    if (!lease.held()) return;
                    // The convs on the GPU where it shares host memory
                    // (Apple), as the embedding encoders (#512); they
                    // run on Vulkan only, so not on CUDA.
                    logits = classifier_
                                 ->run(img, classify_on_gpu())
                                 .logits;
                }
                json out = json::array();
                for (const auto& [c, p] : image::cnn::top_k(
                         logits, static_cast<std::uint32_t>(k))) {
                    out.push_back(
                        {{"label", classifier_->label(c)}, {"score", p}});
                }
                res.set_content(out.dump(-1, ' ', false, kLossy),
                                "application/json");
            } catch (const std::exception& e) {
                fail(400, e.what());
            }
    };

    // POST /v1/rerank (and /rerank), the shape Jina, Cohere and
    // llama-server share: {query, documents, top_n?, return_documents?}
    // -> {results: [{index, relevance_score[, document]}]}, best first,
    // top_n of them (all by default). The score is the reranker's raw
    // logit, as llama-server gives it. 503 without --rerank-model.
    auto handle_rerank = [this](const http::Request& req,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx) {
            auth_event("create", "rerank", ctx.identity);
            const auto fail = [&](int status, const std::string& msg) {
                res.status = status;
                res.set_content(make_error(msg).dump(-1, ' ', false, kLossy),
                                "application/json");
            };
            if (!rerank_) {
                fail(503, "no reranker loaded (start with --rerank-model)");
                return;
            }
            try {
                const json body = http::parse_json(req.body);
                if (!body.contains("query") || !body["query"].is_string()) {
                    throw std::invalid_argument("query must be a string");
                }
                if (!body.contains("documents") ||
                    !body["documents"].is_array() ||
                    body["documents"].empty()) {
                    throw std::invalid_argument(
                        "documents must be a non-empty array");
                }
                if (body["documents"].size() > opt_.max_rerank_documents) {
                    throw std::invalid_argument(
                        "documents exceeds the " +
                        std::to_string(opt_.max_rerank_documents) +
                        "-document limit");
                }
                // A document is a string or, as Jina sends it, {text}.
                std::vector<std::string> docs;
                for (const auto& d : body["documents"]) {
                    if (d.is_string()) {
                        docs.push_back(d.get<std::string>());
                    } else if (d.is_object() && d.contains("text") &&
                               d["text"].is_string()) {
                        docs.push_back(d["text"].get<std::string>());
                    } else {
                        throw std::invalid_argument(
                            "a document must be a string or {\"text\": "
                            "string}");
                    }
                }
                std::size_t top_n = docs.size();
                if (body.contains("top_n") && !body["top_n"].is_null()) {
                    if (!body["top_n"].is_number_integer() ||
                        body["top_n"].get<std::int64_t>() < 1) {
                        throw std::invalid_argument(
                            "top_n must be a positive integer");
                    }
                    top_n = std::min(
                        top_n, static_cast<std::size_t>(
                                   body["top_n"].get<std::int64_t>()));
                }
                const bool with_docs =
                    body.value("return_documents", false) == true;
                std::size_t tokens = 0;
                std::vector<float> scores;
                {
                    const auto lease =
                        take_model(rerank_gate_, res, ctx, 1, "rerank");
                    if (!lease.held()) return;
                    scores = rerank_->rank(body["query"].get<std::string>(),
                                           docs, backend::best_backend().ops,
                                           &tokens, encoder_gpu_ops());
                }
                std::vector<std::size_t> order(docs.size());
                for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(),
                                 [&](std::size_t a, std::size_t b) {
                                     return scores[a] > scores[b];
                                 });
                json results = json::array();
                for (std::size_t k = 0; k < top_n; ++k) {
                    const std::size_t i = order[k];
                    json r{{"index", i}, {"relevance_score", scores[i]}};
                    if (with_docs) r["document"] = {{"text", docs[i]}};
                    results.push_back(std::move(r));
                }
                res.set_content(
                    json{{"object", "list"},
                         {"model", rerank_->name()},
                         {"results", results},
                         {"usage",
                          {{"prompt_tokens", tokens},
                           {"total_tokens", tokens}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
            } catch (const std::exception& e) {
                fail(400, e.what());
            }
    };

    // POST /v1/audio/speech (OpenAI shape): text -> Orpheus tokens ->
    // SNAC waveform. 503 unless --audio-decoder loaded a decoder AND the
    // model is an Orpheus-TTS checkpoint (audio_band_base_ >= 0). The
    // decode is serialized on a dedicated cache, like embeddings.
    auto handle_audio = [this](const http::Request& req,
                               http::ServerResponse& res,
                               const http::RequestContext& ctx) {
            auth_event("create", "audio.speech", ctx.identity);
            if (!snac_ || audio_band_base_ < 0) {
                set_unavailable(res,
                                "audio speech is not configured (needs "
                                "--audio-decoder and an Orpheus-TTS model)");
                return;
            }
            try {
                const json body = http::parse_json(req.body);
                if (!body.contains("input") ||
                    !body["input"].is_string()) {
                    throw std::invalid_argument("input must be a string");
                }
                const auto input = body["input"].get<std::string>();
                std::string voice = "tara";
                if (body.contains("voice") && body["voice"].is_string()) {
                    voice = body["voice"].get<std::string>();
                }
                std::string fmt = "wav";
                if (body.contains("response_format") &&
                    body["response_format"].is_string()) {
                    fmt = body["response_format"].get<std::string>();
                }
                audio::WaveFormat wf;
                std::string ctype;
                if (fmt == "wav") {
                    wf = audio::WaveFormat::kWav;
                    ctype = "audio/wav";
                } else if (fmt == "pcm") {
                    wf = audio::WaveFormat::kPcm16;
                    ctype = "audio/L16";
                } else {
                    throw std::invalid_argument(
                        "response_format must be wav or pcm");
                }

                auto ids = model::orpheus_prompt_ids(tok_, voice, input);

                // Sampling. Defaults are the Orpheus reference settings
                // (temperature 0.6, top_p 0.8, repetition penalty 1.3);
                // greedy decoding never ends the utterance and decodes
                // to near-silence on this model. temperature 0 is
                // deterministic but is argmax AFTER the repetition
                // penalty (as in vLLM); true greedy also needs
                // repetition_penalty 1.
                auto num = [&](const char* k, double def) {
                    if (!body.contains(k)) return def;
                    if (!body[k].is_number()) {
                        throw std::invalid_argument(
                            std::string(k) + " must be a number");
                    }
                    return body[k].get<double>();
                };
                model::SamplingParams sp;
                sp.temperature = static_cast<float>(num("temperature", 0.6));
                sp.top_p = static_cast<float>(num("top_p", 0.8));
                sp.repeat_penalty =
                    static_cast<float>(num("repetition_penalty", 1.3));
                // Penalize over the whole history (prompt + generated),
                // as HF/vLLM repetition_penalty does, not a 64 window.
                sp.repeat_last_n = UINT32_MAX;
                if (sp.temperature < 0.0f || sp.top_p <= 0.0f ||
                    sp.top_p > 1.0f || sp.repeat_penalty <= 0.0f) {
                    throw std::invalid_argument(
                        "need temperature >= 0, 0 < top_p <= 1, "
                        "repetition_penalty > 0");
                }
                const std::uint32_t cap =
                    read_count(body, "max_tokens", opt_.audio_max_tokens,
                               opt_.audio_max_tokens);
                const std::uint64_t seed = read_seed(body);
                bool stream = false;
                if (body.contains("stream")) {
                    if (!body["stream"].is_boolean()) {
                        throw std::invalid_argument(
                            "stream must be a boolean");
                    }
                    stream = body["stream"].get<bool>();
                }

                // The speech model for the whole reply, taken before any
                // header goes out, so a busy model is a clean 503 and
                // never a cut stream. A stream's body provider keeps it
                // (shared: the provider is copied) until the body ends.
                const auto lease = std::make_shared<ModelGate::Lease>(
                    take_model(audio_gate_, res, ctx, 10, "speech"));
                if (!lease->held()) return;

                // Prefill + sampling on the dedicated cache, under
                // audio_gate_. on_frame runs after each token that
                // completes a frame and returns false to stop early;
                // alive (may be empty) is polled before each token.
                // Returns the audio tokens generated and the prefill /
                // generate end times.
                using Clock = std::chrono::steady_clock;
                struct Run {
                    std::uint32_t generated = 0;
                    Clock::time_point t0, t1, t2;
                };
                auto run = [this, ids, sp, cap](
                               std::mt19937_64& rng,
                               model::OrpheusCodecSampler& sampler,
                               const std::function<bool()>& on_frame,
                               const std::function<bool()>& alive) {
                    Run r;
                    std::vector<tok::TokenId> history = ids;
                    if (!audio_cache_) {
                        audio_cache_ = std::make_unique<kv::PagedKvCache>(
                            model_.make_cache());
                        audio_ws_ = model_.make_workspace();
                    }
                    std::vector<float> logits(n_vocab_);
                    kv::PagedKvCache::Seq seq;
                    const SeqRelease release(*audio_cache_, seq);
                    bool ok = true;
                    // Prompt in chunks through the batched forward where
                    // the backend has one (one token at a time otherwise),
                    // the way the engine prefills.
                    r.t0 = Clock::now();
                    const std::size_t chunk = model_.prefill_chunk();
                    for (std::size_t at = 0; ok && at < ids.size();) {
                        const std::size_t nb =
                            std::min(chunk, ids.size() - at);
                        if (!audio_cache_->ensure_capacity(
                                seq, static_cast<std::uint32_t>(nb))) {
                            ok = false;
                            break;
                        }
                        if (nb >= 2 && model_.supports_batch_prefill()) {
                            model_.forward_batch(
                                std::span<const tok::TokenId>(
                                    ids.data() + at, nb),
                                *audio_cache_, seq, audio_ws_, logits);
                        } else {
                            for (std::size_t k = 0; k < nb; ++k) {
                                model_.forward(ids[at + k], *audio_cache_,
                                               seq, audio_ws_, logits,
                                               audio_rows_);
                            }
                        }
                        at += nb;
                    }
                    // The batched prefill computes the whole head; mask
                    // it to the same rows the decode steps compute, so
                    // the first draw sees the same candidate set.
                    if (audio_rows_.end != 0) {
                        const float ninf =
                            -std::numeric_limits<float>::infinity();
                        std::fill(logits.begin(),
                                  logits.begin() + audio_rows_.begin, ninf);
                        std::fill(logits.begin() + audio_rows_.end,
                                  logits.end(), ninf);
                    }
                    r.t1 = Clock::now();
                    for (std::uint32_t i = 0; ok && i < cap; ++i) {
                        if (alive && !alive()) break;
                        const auto next =
                            model::sample(logits, sp, history, rng);
                        const std::size_t before = sampler.frames();
                        if (sampler.push(next) ==
                            model::OrpheusCodecSampler::Status::kStop) {
                            break;
                        }
                        history.push_back(next);
                        ++r.generated;
                        if (sampler.frames() > before && !on_frame()) break;
                        if (!audio_cache_->ensure_capacity(seq, 1)) break;
                        model_.forward(next, *audio_cache_, seq, audio_ws_,
                                       logits, audio_rows_);
                    }
                    r.t2 = Clock::now();
                    return r;
                };

                // The seed actually used (drawn by the server when the
                // request sent none), so any utterance can be replayed.
                res.set_header("X-Audio-Seed", std::to_string(seed));

                if (stream) {
                    // Chunked body: each frame range goes out as soon as
                    // the context_frames() frames after it exist (that is
                    // all decode_range reads), so playback starts after
                    // the first few frames. The bytes equal the buffered
                    // response's, except that a WAV header carries
                    // 0xFFFFFFFF sizes. The token count and stop token
                    // are not known when the head is sent, so they are
                    // not reported.
                    res.set_chunked_content_provider(
                        ctype,
                        [this, run, seed, wf, lease](http::Sink& sink) {
                            (void)lease;  // the model, until the body ends
                            const std::uint32_t rate = snac_->sample_rate();
                            const std::uint32_t lookahead =
                                snac_->context_frames();
                            std::mt19937_64 rng(seed);
                            model::OrpheusCodecSampler sampler(
                                audio_band_base_);
                            std::uint32_t emitted = 0;
                            bool alive = true;
                            auto send = [&](const std::vector<std::byte>& b) {
                                alive = alive &&
                                        sink.write(std::string_view(
                                            reinterpret_cast<const char*>(
                                                b.data()),
                                            b.size()));
                                return alive;
                            };
                            // Decodes and sends frames [emitted, upto).
                            auto emit = [&](const model::SnacCodes& codes,
                                            std::uint32_t upto) {
                                if (upto <= emitted) return alive;
                                const auto pcm = snac_->decode_range(
                                    codes, emitted, upto);
                                emitted = upto;
                                return send(audio::encode_pcm(
                                    pcm, rate, audio::WaveFormat::kPcm16));
                            };
                            try {
                                if (wf == audio::WaveFormat::kWav &&
                                    !send(audio::wav_stream_header(rate))) {
                                    return;
                                }
                                run(rng, sampler,
                                    [&] {
                                        const auto codes =
                                            sampler.codes_lenient();
                                        const auto n =
                                            static_cast<std::uint32_t>(
                                                codes.coarse.size());
                                        const std::uint32_t ready =
                                            n > lookahead ? n - lookahead
                                                          : 0;
                                        // One frame first (latency),
                                        // then 8-frame runs (the window
                                        // overhead per run is fixed).
                                        const std::uint32_t min_run =
                                            emitted == 0 ? 1 : 8;
                                        if (ready >= emitted + min_run) {
                                            return emit(codes, ready);
                                        }
                                        return alive;
                                    },
                                    {});
                                if (alive) {
                                    const auto codes =
                                        sampler.codes_lenient();
                                    emit(codes, static_cast<std::uint32_t>(
                                                    codes.coarse.size()));
                                }
                            } catch (const std::exception&) {
                                // The head is out: the server ends the
                                // transfer truncated, logs the reason
                                // and counts it (i#980); returning here
                                // instead sent a clean, empty end.
                                throw;
                            }
                        });
                    return;
                }

                model::OrpheusCodecSampler sampler(audio_band_base_);
                std::mt19937_64 rng(seed);
                const Run r = run(rng, sampler, [] { return true; },
                                  ctx.client_alive);
                const auto t3a = Clock::now();
                const auto wav = snac_->decode(sampler.codes_lenient());
                const auto t3 = Clock::now();
                const std::uint32_t generated = r.generated;
                const auto ms = [](auto a, auto b) {
                    return std::to_string(
                        std::chrono::duration<double, std::milli>(b - a)
                            .count());
                };
                // Where the time went: prompt prefill, token generation
                // and the SNAC decode (i#173).
                const std::string timing = "prefill;dur=" + ms(r.t0, r.t1) +
                                           ", generate;dur=" +
                                           ms(r.t1, r.t2) +
                                           ", decode;dur=" + ms(t3a, t3);
                auto bytes =
                    audio::encode_pcm(wav, snac_->sample_rate(), wf);
                // How generation ended: the stop token id when the model
                // ended speech itself, -1 when it ran to the cap.
                res.set_header("X-Audio-Tokens", std::to_string(generated));
                res.set_header("X-Audio-Stop-Token",
                               std::to_string(sampler.stop_token()));
                res.set_header("Server-Timing", timing);
                res.set_content(
                    std::string(
                        reinterpret_cast<const char*>(bytes.data()),
                        bytes.size()),
                    ctype);
            } catch (const std::exception& e) {
                set_error(res, e);
            }
    };

    // POST /v1/images/generations with the PixArt pipeline
    // (--image-model): prompt -> T5 -> DiT and DPM-Solver++ with CFG ->
    // VAE -> PNG, as b64_json. Extensions to the OpenAI shape:
    // negative_prompt, steps (default 20), guidance_scale (default the
    // GGUF's, 4.5) and seed. One image at a time, under image_mu_.
    auto handle_pixart = [this](const http::Request& req,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx) {
            try {
                const json body = http::parse_json(req.body);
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
                if (body.contains("steps")) {
                    if (!body["steps"].is_number_integer() ||
                        body["steps"].get<std::int64_t>() < 1 ||
                        body["steps"].get<std::int64_t>() > 100) {
                        throw std::invalid_argument(
                            "steps must be an integer from 1 to 100");
                    }
                    p.steps = static_cast<std::uint32_t>(
                        body["steps"].get<std::int64_t>());
                }
                p.guidance = pixart_->default_guidance();
                if (body.contains("guidance_scale")) {
                    if (!body["guidance_scale"].is_number()) {
                        throw std::invalid_argument(
                            "guidance_scale must be a number");
                    }
                    // Checked as a double: a JSON value past float's range
                    // would make the cast undefined.
                    const double g = body["guidance_scale"].get<double>();
                    if (!std::isfinite(g) || g < 0.0 || g > 100.0) {
                        throw std::invalid_argument(
                            "guidance_scale must be from 0 to 100");
                    }
                    p.guidance = static_cast<float>(g);
                }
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
                                            diffusion_engine().ops);
                }
                if (rgb.empty()) {
                    res.status = 499;  // the client went away
                    return;
                }
                const auto png =
                    image::encode_png(rgb, {.w = side, .h = side});
                res.set_header("X-Image-Seed", std::to_string(p.seed));
                set_model_headers(res, image_headers_);
                res.set_header(
                    "Server-Timing",
                    "encode;dur=" + std::to_string(took.encode) +
                        ", denoise;dur=" + std::to_string(took.denoise) +
                        ", decode;dur=" + std::to_string(took.decode));
                set_png_reply(res, png);
            } catch (const std::exception& e) {
                set_error(res, e);
            }
    };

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
    auto handle_flux = [this](const http::Request& req,
                              http::ServerResponse& res,
                              const http::RequestContext& ctx, bool edit) {
            try {
                const json body = http::parse_json(req.body);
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
                if (body.contains("steps")) {
                    p.steps =
                        static_cast<std::uint32_t>(integer("steps", 1, 100));
                }
                if (body.contains("max_sequence_length")) {
                    p.max_sequence_length = static_cast<std::uint32_t>(
                        integer("max_sequence_length", 1, 512));
                }
                if (body.contains("guidance_scale")) {
                    if (!body["guidance_scale"].is_number()) {
                        throw std::invalid_argument(
                            "guidance_scale must be a number");
                    }
                    const double g = body["guidance_scale"].get<double>();
                    if (!std::isfinite(g) || g < 0.0 || g > 100.0) {
                        throw std::invalid_argument(
                            "guidance_scale must be from 0 to 100");
                    }
                    p.guidance = static_cast<float>(g);
                }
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
                // diffusion_engine()'s ops. Else the CPU backend. A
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
                                          diffusion_engine().ops);
                }
                if (rgb.empty()) {
                    res.status = 499;  // the client went away
                    return;
                }
                const auto png =
                    image::encode_png(rgb, {.w = p.width, .h = p.height});
                res.set_header("X-Image-Seed", std::to_string(p.seed));
                set_model_headers(res, image_headers_);
                if (!picks.empty()) {
                    res.set_header("X-Image-Lora", lora_header(picks));
                }
                res.set_header(
                    "Server-Timing",
                    "encode;dur=" + std::to_string(took.encode) +
                        ", denoise;dur=" + std::to_string(took.denoise) +
                        ", decode;dur=" + std::to_string(took.decode));
                set_png_reply(res, png);
            } catch (const std::exception& e) {
                set_error(res, e);
            }
    };

    // POST /v1/images/generations (OpenAI shape): prompt -> Janus-Pro
    // image codes (CFG) -> VQ-16 pixels -> PNG, returned as b64_json.
    // 503 unless --image-decoder loaded a decoder AND the model is a
    // Janus-Pro checkpoint, or --image-model loaded PixArt (then a
    // request whose model starts with "pixart", or every request when
    // Janus is not loaded, goes to handle_pixart). One image at a time,
    // under image_mu_.
    // POST /v1/images/generations with Qwen-Image (i#1091): prompt -> the
    // image, as b64_json. Extensions to the OpenAI shape, as diffusers'
    // QwenImagePipeline takes them: negative_prompt (true CFG when
    // true_cfg_scale is over 1; default none), true_cfg_scale (default
    // 4), steps (2 to 100, default 50), max_sequence_length (1 to 1024,
    // default 512) and seed. size "WxH" (default 1024x1024), each side
    // from 16 to 2048, floored to a multiple of 16. One image at a time,
    // under image_mu_.
    auto handle_qwen_image = [this](const http::Request& req,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
            image::QwenImagePipeline::Request p;
            p.prompt = require_prompt(body);
            // An optional: set, it runs true CFG (true_cfg_scale over 1),
            // so an absent field must leave it empty.
            p.negative_prompt = body_optional_string(body, "negative_prompt");
            require_one_image(body);
            require_b64_json(body);
            if (body.contains("size")) {
                std::tie(p.width, p.height) =
                    parse_size_wxh(body_string(body, "size"));
                if (p.width < 16 || p.height < 16 || p.width > 2048 ||
                    p.height > 2048) {
                    throw std::invalid_argument(
                        "size sides must be from 16 to 2048");
                }
            }
            const auto integer = [&](const char* k, std::int64_t lo,
                                     std::int64_t hi, std::uint32_t& out) {
                if (!body.contains(k)) return;
                const auto& v = body[k];
                if (!v.is_number_integer() || v.get<std::int64_t>() < lo ||
                    v.get<std::int64_t>() > hi) {
                    throw std::invalid_argument(
                        std::string(k) + " must be an integer from " +
                        std::to_string(lo) + " to " + std::to_string(hi));
                }
                out = static_cast<std::uint32_t>(v.get<std::int64_t>());
            };
            integer("steps", 2, 100, p.steps);
            integer("max_sequence_length", 1, 1024, p.max_sequence_length);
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
            // The MMDiT and the VAE run on diffusion_engine()'s pick
            // (i#1617); the language model always on the CPU.
            const auto& op = *diffusion_engine().ops;
            image::QwenImagePipeline::Timing took;
            std::vector<std::uint8_t> rgb;
            std::uint32_t w = 0, h = 0;
            {
                const auto lk = try_image_lock(image_mu_, res, 60);
                if (!lk.owns_lock()) return;
                rgb = qwen_image_->generate(p, op, ctx.client_alive, w, h,
                                            &took);
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png = image::encode_png(rgb, {.w = w, .h = h});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // HiDream-O1-Image (i#1489): the chat model is the denoiser. size
    // (multiples of 32, 64 to 2048 a side), steps, guidance_scale and
    // seed; the defaults are the full model's (1024x1024, 50, 5).
    // HiDream-O1's request fields, for generations and edits: size,
    // steps and guidance_scale (each checked), seed.
    const auto hidream_params = [](const json& body,
                                   image::HiDreamParams& p) {
        if (body.contains("size")) {
            std::tie(p.width, p.height) =
                parse_size_wxh(body_string(body, "size"));
            if (p.width < 64 || p.height < 64 || p.width > 2048 ||
                p.height > 2048 || p.width % 32 != 0 || p.height % 32 != 0) {
                throw std::invalid_argument(
                    "size sides must be multiples of 32 from 64 to 2048");
            }
        }
        if (body.contains("steps")) {
            const auto& v = body["steps"];
            if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                v.get<std::int64_t>() > 100) {
                throw std::invalid_argument(
                    "steps must be an integer from 1 to 100");
            }
            p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
        }
        if (body.contains("guidance_scale")) {
            const auto& g = body["guidance_scale"];
            if (!g.is_number() || !std::isfinite(g.get<double>()) ||
                g.get<double>() < 0.0 || g.get<double>() > 20.0) {
                throw std::invalid_argument(
                    "guidance_scale must be from 0 to 20");
            }
            p.guidance = static_cast<float>(g.get<double>());
        }
        p.seed = read_seed(body);
    };

    auto handle_hidream = [this, hidream_params](
                              const http::Request& req,
                              http::ServerResponse& res,
                              const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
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
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, hidream_headers_);
            res.set_header(
                "Server-Timing",
                "denoise;dur=" +
                    std::to_string(
                        std::chrono::duration<double, std::milli>(t1 - t0)
                            .count()));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // FLUX.2 klein (i#1506): size (multiples of 16, 64 to 2048 a side, at
    // most 2048 x 2048 pixels), steps (4, 1 to 50) and seed. The
    // distilled model takes no guidance.
    // Ideogram 4.6 dev text to image (i#1546): size any "WxH" the
    // reference accepts (Ideogram46Pipeline::validate), steps the
    // sampler preset's 12 unless given.
    auto handle_ideogram46 = [this](const http::Request& req,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
            image::Ideogram46Pipeline::Request p;
            p.prompt = require_prompt(body);
            require_one_image(body);
            require_b64_json(body);
            if (body.contains("size")) {
                std::tie(p.width, p.height) =
                    parse_size_wxh(body_string(body, "size"));
            }
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                    v.get<std::int64_t>() > 100) {
                    throw std::invalid_argument(
                        "steps must be an integer from 1 to 100");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
            p.seed = read_seed(body);
            image::Ideogram46Pipeline::validate(p);
            // The DiT on ideogram_engine() (Metal where usable), the VAE
            // on diffusion_engine(), the text encoder on the CPU.
            const auto& op = *ideogram_engine().ops;
            image::Ideogram46Pipeline::Timing took;
            std::vector<std::uint8_t> rgb;
            {
                const auto lk = try_image_lock(image_mu_, res, 60);
                if (!lk.owns_lock()) return;
                rgb = ideogram46_->generate(p, op, ctx.client_alive, &took,
                                            diffusion_engine().ops);
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    auto handle_flux2 = [this](const http::Request& req,
                               http::ServerResponse& res,
                               const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
            image::Flux2Pipeline::Request p;
            p.steps = flux2_->default_steps();
            p.prompt = require_prompt(body);
            require_one_image(body);
            require_b64_json(body);
            if (body.contains("size")) {
                std::tie(p.width, p.height) =
                    parse_size_wxh(body_string(body, "size"));
                if (p.width < 64 || p.height < 64 || p.width > 2048 ||
                    p.height > 2048 || p.width % 16 != 0 ||
                    p.height % 16 != 0) {
                    throw std::invalid_argument(
                        "size sides must be multiples of 16 from 64 to "
                        "2048");
                }
            }
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                    v.get<std::int64_t>() > 50) {
                    throw std::invalid_argument(
                        "steps must be an integer from 1 to 50");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
            p.seed = read_seed(body);
            read_guidance(body, p.guidance);  // dev's; klein ignores it
            // The DiT and the VAE run on the diffusion engine's ops (the
            // DiT a whole step on the GPU there, i#1517); the text
            // encoder on the CPU. M4 Max, BF16, 1024 x 1024, 4 steps:
            // Vulkan denoises in 27.7 s, Metal in 49.0 s.
            const auto& op = *diffusion_engine().ops;
            image::Flux2Pipeline::Timing took;
            std::vector<std::uint8_t> rgb;
            {
                const auto lk = try_image_lock(image_mu_, res, 60);
                if (!lk.owns_lock()) return;
                rgb = flux2_->generate(p, op, ctx.client_alive, &took);
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // HiDream-O1 edits (i#1513): image is one base64 PNG or JPEG (or a
    // data: URL), or an array of up to 8. Without size, one image keeps
    // its aspect at about 1024 x 1024 pixels (the reference's
    // keep_original_aspect, at 1024 rather than 2048); several give
    // 1024 x 1024.
    auto handle_hidream_edit = [this, hidream_params](
                                   const http::Request& req,
                                   http::ServerResponse& res,
                                   const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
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
            const auto png = image::encode_png(rgb, {.w = w, .h = h});
            res.set_header("X-Image-Seed", std::to_string(p.base.seed));
            set_model_headers(res, hidream_headers_);
            res.set_header(
                "Server-Timing",
                "denoise;dur=" +
                    std::to_string(
                        std::chrono::duration<double, std::milli>(t1 - t0)
                            .count()));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // Qwen-Image 2.1 (i#1526): size (multiples of 32, 64 to 2048 a
    // side), steps (40, 2 to 100) and seed; no guidance, as the
    // pipeline's default.
    auto handle_qwen21 = [this](const http::Request& req,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
            image::QwenImage21Pipeline::Request p;
            p.prompt = require_prompt(body);
            require_one_image(body);
            require_b64_json(body);
            if (body.contains("size")) {
                std::tie(p.width, p.height) =
                    parse_size_wxh(body_string(body, "size"));
            }
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 2 ||
                    v.get<std::int64_t>() > 100) {
                    throw std::invalid_argument(
                        "steps must be an integer from 2 to 100");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
            p.seed = read_seed(body);
            image::QwenImage21Pipeline::validate(p);
            // The transformer and the VAE on diffusion_engine()'s pick
            // (i#1617); the text encoder on the CPU.
            const auto& op = *diffusion_engine().ops;
            using Clock = std::chrono::steady_clock;
            std::vector<std::uint8_t> rgb;
            Clock::time_point t0, t1;
            image::QwenImage21Pipeline::Timing took;
            {
                const auto lk = try_image_lock(image_mu_, res, 60);
                if (!lk.owns_lock()) return;
                t0 = Clock::now();
                rgb = qwen21_->generate(p, op, ctx.client_alive, &took);
                t1 = Clock::now();
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            // Each stage, as the other image routes give it, and the
            // whole call (i#1617).
            res.set_header(
                "Server-Timing",
                "encode;dur=" + std::to_string(took.encode) +
                    ", denoise;dur=" + std::to_string(took.denoise) +
                    ", decode;dur=" + std::to_string(took.decode) +
                    ", total;dur=" +
                    std::to_string(
                        std::chrono::duration<double, std::milli>(t1 - t0)
                            .count()));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    auto handle_images = [this, handle_pixart, handle_flux,
                          handle_qwen_image, handle_hidream, handle_flux2,
                          handle_qwen21, handle_ideogram46](
                             const http::Request& req,
                             http::ServerResponse& res,
                             const http::RequestContext& ctx) {
            auth_event("create", "images.generations", ctx.identity);
            // Ideogram 4.6, as FLUX.2: a model that starts with
            // "ideogram", or every request when Janus is not loaded.
            if (ideogram46_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("ideogram",
                                                                0) == 0;
                } catch (const std::exception&) {
                    // handle_ideogram46 reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_ideogram46(req, res, ctx);
                    return;
                }
            }
            // Qwen-Image 2.1, as FLUX.2: a model that starts with
            // "qwen-image-2.1", or every request when Janus is not loaded.
            if (qwen21_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind(
                                "qwen-image-2.1", 0) == 0;
                } catch (const std::exception&) {
                    // handle_qwen21 reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_qwen21(req, res, ctx);
                    return;
                }
            }
            // FLUX.2 klein, as Qwen-Image: a model that starts with
            // "flux2", or every request when Janus is not loaded.
            if (flux2_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("flux2",
                                                                0) == 0;
                } catch (const std::exception&) {
                    // handle_flux2 reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_flux2(req, res, ctx);
                    return;
                }
            }
            // HiDream-O1: a model that starts with "hidream", or every
            // request when no other image model is loaded.
            if (hidream_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("hidream",
                                                                0) == 0;
                } catch (const std::exception&) {
                    // handle_hidream reports the parse error
                }
                if (named || (!qwen_image_ && !flux_ && !flux2_ &&
                              !qwen21_ && !ideogram46_ && !pixart_ &&
                              !(vq16_ && janus_))) {
                    handle_hidream(req, res, ctx);
                    return;
                }
            }
            // Qwen-Image, as FLUX.1: a model that starts with "qwen", or
            // every request when Janus is not loaded.
            if (qwen_image_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("qwen", 0) ==
                                0;
                } catch (const std::exception&) {
                    // handle_qwen_image reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_qwen_image(req, res, ctx);
                    return;
                }
            }
            if (flux_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("flux", 0) ==
                                0;
                } catch (const std::exception&) {
                    // handle_flux reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_flux(req, res, ctx, false);
                    return;
                }
            }
            if (pixart_) {
                bool named = false;
                try {
                    const json b = http::parse_json(req.body);
                    named = b.contains("model") && b["model"].is_string() &&
                            b["model"].get<std::string>().rfind("pixart",
                                                                0) == 0;
                } catch (const std::exception&) {
                    // handle_pixart reports the parse error
                }
                if (named || !vq16_ || !janus_) {
                    handle_pixart(req, res, ctx);
                    return;
                }
            }
            if (!vq16_ || !janus_) {
                set_unavailable(res,
                                "image generation is not configured (needs "
                                "--image-decoder and a Janus-Pro model, or "
                                "--image-model)");
                return;
            }
            try {
                const json body = http::parse_json(req.body);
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
                    dst = body[k].get<float>();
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
    };

    // OpenAI Responses API (POST /v1/responses), stateless (i#279):
    // OpenAI Codex speaks only this. The request becomes chat messages
    // (responses.hpp); the reply is one output item, a message or a
    // function call. With tools offered the text is buffered until the
    // end, as on the chat path, so a tool call never streams as text.
    auto handle_responses = [this](const http::Request& req,
                                   http::ServerResponse& res,
                                   const http::RequestContext& ctx) {
        auth_event("create", "responses", ctx.identity);
        json body;
        ResponsesRequest rq;
        OutputGrammar grammar;  // text.format
        try {
            body = http::parse_json(req.body);
            rq = parse_responses_request(body);
            grammar = output_grammar(body, req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(make_error(e.what()).dump(-1, ' ', false, kLossy),
                            "application/json");
            return;
        }
        // No max_output_tokens means "as long as needed" in this API
        // (Codex sends none), so the cap is the default here.
        const auto max_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                rq.max_output_tokens.value_or(opt_.max_tokens_cap),
                opt_.max_tokens_cap));
        if (const auto flagged = guard_flags(rq.messages)) {
            set_guard_error(res, flagged->first, flagged->second, false);
            return;
        }
        auto [sampling, seed] = parse_sampling(body);
        const auto prompt = opt_.chat_template.render(rq.messages);
        auto prompt_ids =
            tok_.encode_literal(prompt.text, true, prompt.content);
        const auto n_prompt = static_cast<std::uint32_t>(prompt_ids.size());
        if (const std::string why = loop_.admit_error(n_prompt);
            !why.empty()) {
            res.status = 400;
            res.set_content(make_error(why).dump(-1, ' ', false, kLossy),
                            "application/json");
            return;
        }
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        prompt_tokens_total_.fetch_add(n_prompt, std::memory_order_relaxed);
        const std::uint64_t id = loop_.submit(
            std::move(prompt_ids), max_tokens, sampling, seed,
            output_constraint(std::move(grammar)), {});
        auto r = std::make_shared<ResponsesResult>();
        r->id = "resp_" + std::to_string(id);
        r->model = opt_.model_name;
        r->created_at = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now()
                                .time_since_epoch())
                            .count();
        r->input_tokens = n_prompt;
        auto rq_sp = std::make_shared<ResponsesRequest>(std::move(rq));
        // Fills r from a finished generation.
        auto settle = [this, r, rq_sp](const EngineLoop::View& v) {
            const bool hit_eos = !v.generated.empty() &&
                                 v.generated.back() == tok_.eos_id();
            r->text = tok_.decode(v.generated);
            r->call = detect_tool_call(r->text, rq_sp->tools);
            if (r->call) r->text.clear();
            r->incomplete = !hit_eos && !r->call;
            r->cached_tokens = v.reused_prefix_tokens;
            r->output_tokens = static_cast<std::uint32_t>(v.generated.size());
            completion_tokens_total_.fetch_add(r->output_tokens,
                                               std::memory_order_relaxed);
        };

        // As the completions path (i#932): the driver waits for the end
        // (cancelling when the client disconnects) and releases first.
        GenReply gr;
        gr.stream = rq_sp->stream;
        gr.finish = [this, r, rq_sp, settle](const EngineLoop::View& v,
                                             http::ServerResponse& res) {
            if (v.status == engine::Status::kCancelled) {
                res.status = 499;
                res.set_content(
                    make_error("request cancelled: client closed the "
                               "connection",
                               "api_error")
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
                return;
            }
            if (v.status == engine::Status::kFailed) {
                generations_failed_total_.fetch_add(
                    1, std::memory_order_relaxed);
                res.status = 500;
                res.set_content(make_error(v.error).dump(-1, ' ', false, kLossy),
                                "application/json");
                return;
            }
            settle(v);
            res.set_content(
                responses_object(*r,
                                 json::array({responses_output_item(*r,
                                                                    *rq_sp)}),
                                 r->incomplete ? "incomplete" : "completed")
                    .dump(-1, ' ', false, kLossy),
                "application/json");
        };

        struct St {
            ResponsesSse sse;
            std::size_t seen = 0;
            bool begun = false;
            bool opened = false;
        };
        auto st = std::make_shared<St>();
        gr.step = [this, r, rq_sp, settle, st](const EngineLoop::View& v,
                                               std::string& payload) {
            const bool live = rq_sp->tools.empty();
            if (!st->begun) {
                payload += st->sse.start(*r);
                st->begun = true;
            }
            if (live) {
                for (std::size_t i = st->seen; i < v.generated.size(); ++i) {
                    const tok::TokenId t = v.generated[i];
                    if (t == tok_.eos_id()) continue;
                    if (!st->opened) {
                        payload += st->sse.message_open(*r);
                        st->opened = true;
                    }
                    payload += st->sse.text_delta(*r, tok_.decode({&t, 1}));
                }
            }
            st->seen = v.generated.size();
            const bool terminal = v.status == engine::Status::kDone ||
                                  v.status == engine::Status::kFailed;
            if (terminal) {
                if (v.status == engine::Status::kFailed) {
                    generations_failed_total_.fetch_add(
                        1, std::memory_order_relaxed);
                    payload += st->sse.event(
                        {{"type", "response.failed"},
                         {"response",
                          [&] {
                              json o = responses_object(*r, json::array(),
                                                        "failed");
                              o["error"] = {{"code", "server_error"},
                                            {"message", v.error}};
                              return o;
                          }()}});
                } else {
                    settle(v);
                    payload += st->sse.finish(*r, *rq_sp, st->opened);
                }
            }
            return terminal;
        };
        answer(id, std::move(gr), res, ctx);
    };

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
    auto handle_qwen_edit = [this](const http::Request& req,
                                   http::ServerResponse& res,
                                   const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
            const auto str = [&](const char* k) {
                return body_string(body, k);
            };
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
            if (body.contains("size")) {
                std::tie(p.width, p.height) = parse_size_wxh(str("size"));
                if (p.width < 16 || p.height < 16 || p.width > 2048 ||
                    p.height > 2048) {
                    throw std::invalid_argument(
                        "size sides must be from 16 to 2048");
                }
            }
            if (body.contains("steps")) {
                const auto& s = body["steps"];
                if (!s.is_number_integer() || s.get<std::int64_t>() < 2 ||
                    s.get<std::int64_t>() > 100) {
                    throw std::invalid_argument(
                        "steps must be an integer from 2 to 100");
                }
                p.steps = static_cast<std::uint32_t>(s.get<std::int64_t>());
            }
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
            // The MMDiT and the VAE run on diffusion_engine()'s pick
            // (i#1617); the language model always on the CPU.
            const auto& op = *diffusion_engine().ops;
            image::QwenEditPipeline::Timing took;
            std::vector<std::uint8_t> rgb;
            std::uint32_t w = 0, h = 0;
            {
                const auto lk = try_image_lock(image_mu_, res, 60);
                if (!lk.owns_lock()) return;
                rgb = qwen_edit_->edit(p, op, ctx.client_alive, w, h, &took);
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png = image::encode_png(rgb, {.w = w, .h = h});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // POST /v1/images/edits: Qwen-Image-Edit (handle_qwen_edit) or FLUX.1
    // Kontext (handle_flux): the image and the prompt -> the edited
    // image, as b64_json. A JSON body with the image as base64 or a
    // data: URL (OpenAI's multipart form is not parsed). 503 unless
    // --image-model loaded one of the two.
    // Qwen-Image 2.1 edits (i#1528): image is one base64 PNG or JPEG (or
    // a data: URL), or an array of up to 10, each resized to about
    // resolution x resolution pixels (the pipeline's output_resolution,
    // 1024 by default). Without size, the output takes the last image's
    // aspect at that area.
    auto handle_qwen21_edit = [this](const http::Request& req,
                                     http::ServerResponse& res,
                                     const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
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
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 2 ||
                    v.get<std::int64_t>() > 100) {
                    throw std::invalid_argument(
                        "steps must be an integer from 2 to 100");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
            p.seed = read_seed(body);
            image::QwenImage21Pipeline::validate(p);
            const auto& op = *diffusion_engine().ops;
            using Clock = std::chrono::steady_clock;
            std::vector<std::uint8_t> rgb;
            Clock::time_point t0, t1;
            {
                t0 = Clock::now();
                rgb = qwen21_->edit(p, refs, resolution, op,
                                    ctx.client_alive);
                t1 = Clock::now();
                lk.unlock();
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header(
                "Server-Timing",
                "total;dur=" +
                    std::to_string(
                        std::chrono::duration<double, std::milli>(t1 - t0)
                            .count()));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // FLUX.2 klein edits (i#1516): image is one base64 PNG or JPEG (or a
    // data: URL), or an array of up to 10. Without size, the output takes
    // the first reference's prepared size (the pipeline's default).
    auto handle_flux2_edit = [this](const http::Request& req,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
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
            if (body.contains("size")) {
                std::tie(p.width, p.height) =
                    parse_size_wxh(body_string(body, "size"));
                if (p.width < 64 || p.height < 64 || p.width > 2048 ||
                    p.height > 2048 || p.width % 16 != 0 ||
                    p.height % 16 != 0) {
                    throw std::invalid_argument(
                        "size sides must be multiples of 16 from 64 to "
                        "2048");
                }
            }
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                    v.get<std::int64_t>() > 50) {
                    throw std::invalid_argument(
                        "steps must be an integer from 1 to 50");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
            p.seed = read_seed(body);
            read_guidance(body, p.guidance);  // dev's; klein ignores it
            const auto& op = *diffusion_engine().ops;
            image::Flux2Pipeline::Timing took;
            std::vector<std::uint8_t> rgb;
            {
                rgb = flux2_->edit(p, refs, op, ctx.client_alive, &took);
                lk.unlock();
            }
            if (rgb.empty()) {
                res.status = 499;  // the client went away
                return;
            }
            const auto png =
                image::encode_png(rgb, {.w = p.width, .h = p.height});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    // Ideogram 4.6 dev edits (i#1547): image is one base64 PNG or JPEG
    // (or a data: URL), or an array of up to 10. Without size, the image
    // is made at the first reference's size snapped to the 32-pixel
    // reference grid, then resized (BICUBIC) to that reference's size,
    // as the reference's __call__ does. Then, unless snapback is false,
    // an output of the first reference's size gets the reference's
    // snapback post-process (image::diff_snapback, i#1552).
    auto handle_ideogram46_edit = [this](const http::Request& req,
                                         http::ServerResponse& res,
                                         const http::RequestContext& ctx) {
        try {
            const json body = http::parse_json(req.body);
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
            if (body.contains("steps")) {
                const auto& v = body["steps"];
                if (!v.is_number_integer() || v.get<std::int64_t>() < 1 ||
                    v.get<std::int64_t>() > 100) {
                    throw std::invalid_argument(
                        "steps must be an integer from 1 to 100");
                }
                p.steps = static_cast<std::uint32_t>(v.get<std::int64_t>());
            }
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
                                        diffusion_engine().ops);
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
            const auto png = image::encode_png(rgb, {.w = w, .h = h});
            res.set_header("X-Image-Seed", std::to_string(p.seed));
            set_model_headers(res, image_headers_);
            res.set_header("Server-Timing",
                           "encode;dur=" + std::to_string(took.encode) +
                               ", denoise;dur=" +
                               std::to_string(took.denoise) +
                               ", decode;dur=" + std::to_string(took.decode));
            set_png_reply(res, png);
        } catch (const std::exception& e) {
            set_error(res, e);
        }
    };

    auto handle_edits = [this, handle_flux, handle_qwen_edit,
                         handle_hidream_edit, handle_qwen21_edit,
                         handle_flux2_edit, handle_ideogram46_edit](
                            const http::Request& req,
                            http::ServerResponse& res,
                            const http::RequestContext& ctx) {
        auth_event("create", "images.edits", ctx.identity);
        // Ideogram 4.6 (its VAE GGUF with the encoder): a model that
        // starts with "ideogram", or every edit when HiDream-O1's tower is
        // not loaded.
        const bool ideogram46_edits = ideogram46_ && ideogram46_->may_edit();
        if (ideogram46_edits) {
            bool named = false;
            try {
                const json b = http::parse_json(req.body);
                named = b.contains("model") && b["model"].is_string() &&
                        b["model"].get<std::string>().rfind("ideogram", 0) ==
                            0;
            } catch (const std::exception&) {
                // handle_ideogram46_edit reports the parse error
            }
            if (named || !hidream_vision_) {
                handle_ideogram46_edit(req, res, ctx);
                return;
            }
        }
        // FLUX.2 klein (its VAE GGUF with the encoder): a model that
        // starts with "flux2", or every edit when HiDream-O1's tower is
        // not loaded.
        const bool flux2_edits = flux2_ && flux2_->may_edit();
        if (flux2_edits) {
            bool named = false;
            try {
                const json b = http::parse_json(req.body);
                named = b.contains("model") && b["model"].is_string() &&
                        b["model"].get<std::string>().rfind("flux2", 0) == 0;
            } catch (const std::exception&) {
                // handle_flux2_edit reports the parse error
            }
            if (named || !hidream_vision_) {
                handle_flux2_edit(req, res, ctx);
                return;
            }
        }
        // Qwen-Image 2.1 (its text GGUF with the vision tower): a model
        // that starts with "qwen-image-2.1", or every edit when
        // HiDream-O1's tower is not loaded.
        const bool qwen21_edits = qwen21_ && qwen21_->may_edit();
        if (qwen21_edits) {
            bool named = false;
            try {
                const json b = http::parse_json(req.body);
                named = b.contains("model") && b["model"].is_string() &&
                        b["model"].get<std::string>().rfind(
                            "qwen-image-2.1", 0) == 0;
            } catch (const std::exception&) {
                // handle_qwen21_edit reports the parse error
            }
            if (named || !hidream_vision_) {
                handle_qwen21_edit(req, res, ctx);
                return;
            }
        }
        // HiDream-O1 (its GGUF with the vision tower): a model that
        // starts with "hidream", or every request when no other edit
        // model is loaded.
        if (hidream_vision_) {
            bool named = false;
            try {
                const json b = http::parse_json(req.body);
                named = b.contains("model") && b["model"].is_string() &&
                        b["model"].get<std::string>().rfind("hidream", 0) ==
                            0;
            } catch (const std::exception&) {
                // handle_hidream_edit reports the parse error
            }
            if (named || (!qwen_edit_ && !(flux_ && flux_->may_edit()) &&
                          !qwen21_edits && !flux2_edits &&
                          !ideogram46_edits)) {
                handle_hidream_edit(req, res, ctx);
                return;
            }
        }
        if (qwen_edit_) {
            handle_qwen_edit(req, res, ctx);
            return;
        }
        // A FLUX.1 dev or schnell checkpoint (flux.kontext false) does
        // not edit (i#648).
        if (!flux_ || !flux_->may_edit()) {
            set_unavailable(res,
                            "image edits are not configured (needs "
                            "--image-model with a Qwen-Image-Edit or "
                            "FLUX.1 Kontext pipeline)");
            return;
        }
        handle_flux(req, res, ctx, true);
    };

    // /v1/videos (i#384), as OpenAI's Videos API shapes it: POST starts
    // an LTX-Video job, GET /v1/videos/{id} reports it, and GET
    // /v1/videos/{id}/content returns the MP4, which ffmpeg encodes. 503
    // without --video-model; 501 without a usable ffmpeg.
    const auto video_json = [](const video::VideoJob& j) {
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
    };
    const auto not_implemented = [](http::ServerResponse& res,
                                    const std::string& message) {
        res.status = 501;
        res.set_content(json{{"error", {{"message", message},
                                        {"type", "server_error"}}}}
                            .dump(-1, ' ', false, kLossy),
                        "application/json");
    };
    const auto videos_on = [this, not_implemented](
                               http::ServerResponse& res) {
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
    };
    const auto video_not_found = [](http::ServerResponse& res,
                                    const std::string& id) {
        res.status = 404;
        res.set_content(make_error("no video " + id).dump(-1, ' ', false,
                                                          kLossy),
                        "application/json");
    };
    // The {id} of /v1/videos/{id}[/content] (route_of checked the shape).
    const auto video_id = [](const std::string& path) {
        std::string id = path.substr(std::string("/v1/videos/").size());
        const std::size_t slash = id.find('/');
        if (slash != std::string::npos) id.resize(slash);
        return id;
    };

    // POST /v1/videos: prompt, size ("WxH", multiples of 32 up to 1280;
    // default 512x320), seconds (a string, as OpenAI sends it, or a
    // number; default 2), input_reference.image_url (a data: URL: the
    // first frame), and locus's fps (default 30), sampling ("stochastic",
    // the default, or "deterministic") and seed. The clip has 8 k + 1
    // frames, k = round(seconds * fps / 8), at most 257.
    auto handle_videos = [this, video_json, videos_on, not_implemented](
                             const http::Request& req,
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
    };

    auto handle_video_by_id = [this, video_json, videos_on, video_not_found,
                               video_id](const http::Request& req,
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
    };

    // The MP4 of a completed job; 409 while it is queued or running, or
    // when it failed.
    auto handle_video_content = [this, videos_on, video_not_found,
                                 video_id](const http::Request& req,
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
    };

    // POST /v1/guard/{api} (i#1161): the verdict of this instance's
    // guards on that API's request body, for a locus-router that checks
    // requests before routing them. The body is the client's, parsed
    // as its own endpoint parses it, so the guards judge the same
    // turns. 200 {"allow": true}, or exactly the 400 / 500 that
    // endpoint gives a flagged or failed request, which the router
    // relays as is.
    auto handle_guard = [this](const http::Request& req,
                               http::ServerResponse& res,
                               const http::RequestContext& ctx) {
        auth_event("create", "guard", ctx.identity);
        constexpr std::string_view kPrefix = "/v1/guard/";
        const std::string api = req.path.substr(kPrefix.size());
        const bool anthropic = api == "messages";
        const auto fail = [&](int status, const std::string& msg) {
            res.status = status;
            const json body =
                anthropic ? json{{"type", "error"},
                                 {"error",
                                  {{"type", "invalid_request_error"},
                                   {"message", msg}}}}
                          : make_error(msg);
            res.set_content(body.dump(-1, ' ', false, kLossy),
                            "application/json");
        };
        if (guards_.empty()) {
            fail(404, "this instance runs no guard");
            return;
        }
        // Marks every reply from here (allow, flagged, failed guard, a
        // bad body) as this endpoint's: the router trusts only marked
        // replies, so a proxy or other service at a guard's address
        // never decides what passes.
        res.set_header("X-Locus-Guard", "verdict");
        std::vector<chat::Message> turns;
        try {
            const json body = http::parse_json(req.body);
            if (api == "completions") {
                if (!body.contains("prompt") || !body["prompt"].is_string()) {
                    throw std::invalid_argument("prompt must be a string");
                }
                turns = {{"user", body["prompt"].get<std::string>()}};
            } else if (api == "responses") {
                turns = parse_responses_request(body).messages;
            } else {
                if (!body.contains("messages") ||
                    !body["messages"].is_array() ||
                    body["messages"].empty()) {
                    throw std::invalid_argument(
                        "messages must be a non-empty array");
                }
                // The guard judges the turns' text: the image checks
                // run, but no image is decoded (i#1755).
                const auto vision = parse_vision_chat(
                    body, req.body, anthropic, opt_.max_tokens_cap,
                    opt_.max_body_bytes, qwen_vision_ ? "" : "\n",
                    ImageParts::kCheckOnly);
                if (vision) {
                    turns = vision_turns(*vision);
                } else if (anthropic) {
                    bool tool_history = false;
                    turns = parse_anthropic_messages(body, &tool_history);
                } else {
                    bool tool_history = false;
                    turns = parse_messages(body["messages"], &tool_history);
                }
            }
        } catch (const std::exception& e) {
            fail(400, e.what());
            return;
        }
        if (const auto flagged = guard_flags(turns)) {
            set_guard_error(res, flagged->first, flagged->second, anthropic);
            return;
        }
        res.set_content(R"({"allow":true})", "application/json");
    };

    // GPU time by phase, layer and kernel, as a pprof profile of the
    // last ?seconds=N seconds (default 15), for Alloy's pyroscope.scrape
    // (i#1395). Empty unless LOCUS_GPU_PROFILE=1. Auth as /metrics.
    auto handle_gpu_profile = [](const http::Request& req,
                                 http::ServerResponse& res) {
        std::uint32_t seconds = 15;
        std::string_view q(req.query);
        while (!q.empty()) {
            const std::size_t amp = q.find('&');
            const std::string_view kv = q.substr(0, amp);
            if (kv.rfind("seconds=", 0) == 0) {
                std::uint32_t v = 0;
                const std::string_view num = kv.substr(8);
                const auto r =
                    std::from_chars(num.data(), num.data() + num.size(), v);
                if (r.ec == std::errc() && r.ptr == num.data() + num.size()) {
                    seconds = v;
                }
            }
            if (amp == std::string_view::npos) break;
            q.remove_prefix(amp + 1);
        }
        const std::int64_t unix_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count();
        res.set_content(
            backend::gpu_profile_pprof(backend::gpu_profile(),
                                       backend::gpu_profile_now_ns(),
                                       seconds, unix_ns),
            "application/octet-stream");
    };

    // One dispatch handler over all routes (route_of is the single home
    // for routing, shared with the auth head stage below).
    route_handler_ = [this, handle_health, handle_models,
                      handle_model_by_id, handle_metrics, handle_gpu_profile,
                      handle,
                      handle_messages, handle_responses, handle_embeddings,
                      handle_rerank, handle_classify, handle_audio,
                      handle_images, handle_edits, handle_videos,
                      handle_video_by_id, handle_video_content, handle_guard](
                         const http::Request& req, http::ServerResponse& res,
                         const http::RequestContext& ctx) {
        // Which models answer (i#1107). The embeddings and image handlers
        // set their own: the request's model picks which one runs.
        switch (route_of(req.method, req.path)) {
            case Route::kCompletions:
            case Route::kChat:
            case Route::kMessages:
            case Route::kResponses:
                set_model_headers(res, text_headers_);
                break;
            case Route::kRerank:
                set_model_headers(res, rerank_headers_);
                break;
            case Route::kClassify:
                set_model_headers(res, classify_headers_);
                break;
            case Route::kAudioSpeech:
                set_model_headers(res, audio_headers_);
                break;
            case Route::kVideos:
            case Route::kVideoById:
            case Route::kVideoContent:
                set_model_headers(res, video_headers_);
                break;
            default:
                break;
        }
        switch (route_of(req.method, req.path)) {
            case Route::kHealth:      handle_health(req, res); break;
            case Route::kModels:      handle_models(req, res); break;
            case Route::kModelById:   handle_model_by_id(req, res); break;
            case Route::kMetrics:     handle_metrics(req, res); break;
            case Route::kGpuProfile:  handle_gpu_profile(req, res); break;
            case Route::kCompletions: handle(req, res, ctx, false); break;
            case Route::kChat:        handle(req, res, ctx, true); break;
            case Route::kMessages:    handle_messages(req, res, ctx); break;
            case Route::kResponses:   handle_responses(req, res, ctx); break;
            case Route::kGuard:       handle_guard(req, res, ctx); break;
            case Route::kEmbeddings:  handle_embeddings(req, res, ctx); break;
            case Route::kRerank:      handle_rerank(req, res, ctx); break;
            case Route::kClassify:    handle_classify(req, res, ctx); break;
            case Route::kAudioSpeech: handle_audio(req, res, ctx); break;
            // After an image, edit or video request, the per-op Metal
            // scratch over 64 MB is freed (i#1705).
            case Route::kImages:
                handle_images(req, res, ctx);
                backend::metal::trim_scratch();
                break;
            case Route::kImageEdits:
                handle_edits(req, res, ctx);
                backend::metal::trim_scratch();
                break;
            case Route::kVideos:
                handle_videos(req, res, ctx);
                backend::metal::trim_scratch();
                break;
            case Route::kVideoById:   handle_video_by_id(req, res); break;
            case Route::kVideoContent:
                handle_video_content(req, res);
                break;
            case Route::kUnknown:
                res.status = 404;  // an unknown route: 404, empty body
                break;
        }
    };

    // Auth on the HEAD, before the body: /health is open and an unknown
    // path 404s without auth (both preserve the pre-port behaviour); every
    // other route authenticates. On deny authorize() fills the 401 (the
    // byte-identical shape-B body) and we reject; on allow we thread the
    // identity to the handler via ctx and proceed.
    auth_head_ = [this](const http::Request& head, http::ServerResponse& res,
                        http::RequestContext& ctx) -> bool {
        switch (route_of(head.method, head.path)) {
            case Route::kHealth:
            case Route::kUnknown:
                return false;  // proceed without auth
            default: {
                std::string identity;
                if (!authorize(head, res, identity)) {
                    return true;  // reject with the 401 authorize() set
                }
                ctx.identity = std::move(identity);
                return false;  // proceed
            }
        }
    };
}

}  // namespace locus::server
