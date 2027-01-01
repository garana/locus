#include "locus/server/server.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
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
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/image/classifier.hpp"
#include "locus/image/image_input.hpp"
#include "locus/image/janus.hpp"
#include "locus/image/hidream.hpp"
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
#include "locus/image/qwen_edit_pipeline.hpp"
#include "locus/image/qwen_image_pipeline.hpp"
#include "locus/image/vq16.hpp"
#include "locus/model/codec.hpp"
#include "locus/model/gbnf.hpp"
#include "locus/model/json_schema_gbnf.hpp"
#include "locus/model/sampling.hpp"
#include "locus/server/errors.hpp"
#include "locus/server/image_engine.hpp"
#include "locus/server/request_checks.hpp"
#include "locus/server/responses.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/image_lora.hpp"
#include "locus/server/tools.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/helper_spawn.hpp"
#include "locus/tok/utf8_carry.hpp"
#include "locus/video/jobs.hpp"

namespace locus::server {

namespace {

using nlohmann::json;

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

}  // namespace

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

namespace {

/** The CUDA device's ops for the diffusion models: cuda_image_ops
 *  (i#1610), so each model's CUDA path (CudaSeq whole steps, conv2d_cuda,
 *  cuda_linear_tokens) takes over where it tests for this object, and
 *  the rest runs its linears through the CUDA batched matvec. */
const backend::Ops& cuda_diffusion_ops() { return backend::cuda_image_ops(); }

/** What the host offers the image models, probed once. */
const ImageEngineHost& image_engine_host() {
    static const ImageEngineHost host = [] {
        ImageEngineHost h;
        h.unified_vulkan = backend::vulkan_imports_host_memory();
        const backend::Backend* cuda = backend::find_backend("cuda");
        h.cuda_usable = cuda != nullptr && cuda->available;
        h.gemm_takes = &backend::cuda_gemm_takes;
        // Probed only when asked for: a discrete device is never the
        // automatic pick, and the probe builds its kernels.
        const auto wants_vulkan = [](const char* var) {
            return sys::env_str(var) == std::optional<std::string>("vulkan");
        };
        h.vulkan_usable =
            h.unified_vulkan ||
            ((wants_vulkan("LOCUS_IMAGE_ENGINE") ||
              wants_vulkan("LOCUS_IMAGE_VAE_ENGINE")) &&
             backend::vulkan_backend_usable() &&
             backend::vulkan_kernels_build());
        return h;
    }();
    return host;
}

/** @returns The ops and the name of a picked image engine. */
EngineChoice image_engine_choice(const ImageEnginePick& pick) {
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

/** The loaded DiT's main weight type (i#1660), which the server sets
 *  before the first pick; nullopt: unknown. */
std::optional<gguf::TensorType>& image_dit_type() {
    static std::optional<gguf::TensorType> type;
    return type;
}

/** @returns main_weight_type of the DiT GGUF among a pipeline's files
 *  (is_dit_arch), or nullopt when none is one. */
std::optional<gguf::TensorType> dit_weight_type(
    const std::vector<std::string>& paths) {
    for (const std::string& p : paths) {
        const auto g = gguf::GgufFile::open(p);
        if (is_dit_arch(g.get_string("general.architecture").value_or(""))) {
            return main_weight_type(g.tensors());
        }
    }
    return std::nullopt;
}

/** The diffusion models' DiT engine (PixArt, FLUX, Qwen-Image and its
 *  edits, Qwen-Image 2.1, Ideogram 4.6; the VAE stage takes
 *  vae_engine()): pick_image_engine (i#1617), so unified-memory Vulkan,
 *  else CUDA when its GEMM takes the DiT's weights (i#1660), else the
 *  CPU backend, whatever --backend picked for the LLM;
 *  LOCUS_IMAGE_ENGINE=cpu, vulkan or cuda forces one. Picked once; an
 *  engine the host cannot run throws, and the server calls this when it
 *  loads an image model, so that fails at start. */
const ImageEnginePick& diffusion_pick() {
    static const ImageEnginePick pick = [] {
        const auto forced = sys::env_str("LOCUS_IMAGE_ENGINE");
        return pick_image_engine(image_engine_host(),
                                 forced ? forced->c_str() : nullptr,
                                 image_dit_type());
    }();
    return pick;
}

}  // namespace

EngineChoice diffusion_engine() {
    return image_engine_choice(diffusion_pick());
}

/** The diffusion models' VAE stage (i#1661): the VAE, and the text
 *  encoders and vision towers that take ops. pick_image_vae_engine:
 *  LOCUS_IMAGE_VAE_ENGINE=cpu, vulkan or cuda forces one, else
 *  diffusion_engine()'s. Picked once; an engine the host cannot run
 *  throws at start, as diffusion_engine(). */
EngineChoice vae_engine() {
    static const ImageEnginePick pick = [] {
        const auto forced = sys::env_str("LOCUS_IMAGE_VAE_ENGINE");
        return pick_image_vae_engine(image_engine_host(), diffusion_pick(),
                                     forced ? forced->c_str() : nullptr);
    }();
    return image_engine_choice(pick);
}

/** FLUX.1's engine (schnell, dev, Kontext): the Metal image ops where a
 *  Metal device is usable (i#1057): metal::Seq runs a whole DiT step,
 *  and gives the device lock up between batches, so Metal text decode
 *  waits at most one block. M4 Max, Kontext Q8_0 DiT step, Metal
 *  against Vulkan (docs/HOSTS.md, #1044): 512 px 4.30 s against 4.88 s,
 *  1024 px 16.4 s against 17.6 s.
 *  LOCUS_FLUX_METAL=0, a set LOCUS_IMAGE_ENGINE (i#1665), or no Metal
 *  device: diffusion_engine(). */
EngineChoice flux_engine() {
    static const bool on =
        dit_wants_metal(sys::env_flag("LOCUS_FLUX_METAL", true),
                        sys::env_str("LOCUS_IMAGE_ENGINE").has_value());
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

/** PixArt's DiT engine: as flux_engine (i#1057), the Metal image ops
 *  where a Metal device is usable; T5 and the VAE stay on
 *  vae_engine(). LOCUS_PIXART_METAL=0 or a set LOCUS_IMAGE_ENGINE
 *  keeps diffusion_engine() for the DiT too. */
EngineChoice pixart_engine() {
    static const bool on =
        dit_wants_metal(sys::env_flag("LOCUS_PIXART_METAL", true),
                        sys::env_str("LOCUS_IMAGE_ENGINE").has_value());
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

/** Ideogram 4.6's DiT engine (i#1638): as pixart_engine, the Metal image
 *  ops where a Metal device is usable; the VAE stays on
 *  vae_engine() and the text encoder on the CPU. M4 Max, one DiT
 *  step, Metal against Vulkan: Q8_0 512 px 2.54 s against 4.03 s,
 *  1024 px 15.2 s against 16.3 s; the VAE decode at 1024 px is faster
 *  on Vulkan (4.27 s against 5.25 s). LOCUS_IDEOGRAM_METAL=0 or a set
 *  LOCUS_IMAGE_ENGINE keeps diffusion_engine() for the DiT too. */
EngineChoice ideogram_engine() {
    static const bool on =
        dit_wants_metal(sys::env_flag("LOCUS_IDEOGRAM_METAL", true),
                        sys::env_str("LOCUS_IMAGE_ENGINE").has_value());
    if (on && backend::metal::Context::usable()) {
        return {"metal", &backend::metal::image_ops()};
    }
    return diffusion_engine();
}

namespace {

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

}  // namespace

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

namespace {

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

}  // namespace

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
                                          bool* has_tool_history) {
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

namespace {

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

}  // namespace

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
    const json& body, bool* has_tool_history) {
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
            dst = checked_float(body[k].get<double>(), k);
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

namespace {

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

}  // namespace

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

namespace {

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

}  // namespace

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

engine::Engine::Config OpenAiServer::resolve_engine_cfg(
    const Options& o) {
    engine::Engine::Config cfg = o.engine;
    cfg.prefix_cache = cfg.prefix_cache || o.prompt_cache;
    return cfg;
}

namespace {

/** @returns cfg with the tokenizer's EOG set as its stop ids (i#1955). */
engine::Engine::Config with_eog(engine::Engine::Config cfg,
                                const tok::Tokenizer& tok) {
    for (const tok::TokenId t : tok.eog_ids()) {
        cfg.stops.push_back(t);
    }
    return cfg;
}

}  // namespace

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
      loop_(m, tok.eos_id(), with_eog(resolve_engine_cfg(opt_), tok),
            engine_slots(opt_)),
      n_vocab_(m.hparams().n_vocab) {
    if (harmony_chat() && !harmony_) {
        std::fprintf(stderr,
                     "locus-server: warning: the harmony chat template on "
                     "a vocab without its markers as single tokens; "
                     "replies are not split into reasoning and content\n");
    }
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
            std::move(conns), auth_clock_, opt_.auth_cache,
            auth::spawn_hooks(opt_.auth_helper_argv));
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
    // The diffusion models' engines (the DiT's and the VAE stage's),
    // picked here so a LOCUS_IMAGE_ENGINE or LOCUS_IMAGE_VAE_ENGINE the
    // host cannot run fails at start (i#1617, i#1661). FLUX on Metal
    // still runs CLIP, T5 and the VAE on the VAE stage's.
    if (pixart_ || flux_ || flux2_ || ideogram46_ || qwen21_ || qwen_edit_ ||
        qwen_image_) {
        // The DiT's weight type, which the automatic CUDA pick reads
        // (i#1660); one image model per server.
        const std::vector<std::string> paths =
            qwen_edit_    ? qwen_edit_->file_paths()
            : qwen_image_ ? qwen_image_->file_paths()
            : flux_       ? flux_->file_paths()
            : flux2_      ? flux2_->file_paths()
            : ideogram46_ ? ideogram46_->file_paths()
            : qwen21_     ? qwen21_->file_paths()
                          : pixart_->file_paths();
        image_dit_type() = dit_weight_type(paths);
        bool vk = be == "vulkan", cu = be == "cuda";
        for (const std::string_view img :
             {diffusion_engine().name, vae_engine().name}) {
            if (img == "vulkan" && !vk) {
                devices_.push_back({"vulkan", backend::vulkan_device_name()});
                vk = true;
            } else if (img == "cuda" && !cu) {
                devices_.push_back({"cuda", backend::cuda_device_name()});
                cu = true;
            }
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
    // The ids /v1/models lists beside the language model (i#1890): the
    // family names above, so locus-router can pick a server by the
    // model a request names. --image-model-name renames the first
    // image model: the diffusion one, else Janus-Pro, else HiDream.
    media_ids_.clear();
    std::vector<std::string> image_ids;
    if (!image_headers_.model.empty()) image_ids.push_back(image_headers_.model);
    if (janus_ && !janus_headers_.model.empty()) {
        image_ids.push_back(janus_headers_.model);
    }
    if (hidream_ && !hidream_headers_.model.empty()) {
        image_ids.push_back(hidream_headers_.model);
    }
    renamed_family_.clear();
    if (!image_ids.empty() && !opt_.image_model_name.empty()) {
        renamed_family_ = image_ids.front();
        image_ids.front() = opt_.image_model_name;
    }
    media_ids_ = std::move(image_ids);
    if (!video_headers_.model.empty()) {
        media_ids_.push_back(video_headers_.model);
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
    // A DiT's engine, and the VAE stage's (i#1661) when it differs:
    // "<dit>; <rest> on <vae>".
    const auto staged = [](std::string_view dit, std::string_view rest) {
        const std::string_view vae = vae_engine().name;
        std::string s = engine_label(dit);
        if (vae != dit) {
            s += "; " + std::string(rest) + " on " + engine_label(vae);
        }
        return s;
    };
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
        staged(flux_engine().name, "CLIP, T5 and the VAE");
    if (flux_) {
        out.emplace_back("images (FLUX.1)", flux);
    } else if (pixart_) {
        out.emplace_back("images (PixArt)",
                         staged(pixart_engine().name, "T5 and the VAE"));
    }
    if (qwen_image_) {
        out.emplace_back("images (Qwen-Image)",
                         staged(diffusion_engine().name, "the VAE") +
                             "; its language model on the CPU");
    }
    if (ideogram46_) {
        out.emplace_back("images (Ideogram 4.6)",
                         staged(ideogram_engine().name, "the VAE") +
                             "; its text encoder on the CPU");
    }
    if (flux2_) {
        out.emplace_back("images (FLUX.2)",
                         staged(diffusion_engine().name, "the VAE"));
    }
    if (qwen21_) {
        out.emplace_back(
            "images (Qwen-Image 2.1)",
            staged(diffusion_engine().name, "the VAE and the vision tower"));
    }
    if (qwen_edit_) {
        out.emplace_back(
            "image edits (Qwen-Image-Edit)",
            staged(diffusion_engine().name, "the VAE and the vision tower") +
                "; its language model on the CPU");
    } else if (flux_ && flux_->may_edit()) {
        out.emplace_back("image edits (FLUX.1 Kontext)", flux);
    }
    // Why the image models run where they do (i#1617, i#1661), so a
    // wrong pick shows in the start log.
    if (pixart_ || flux_ || flux2_ || ideogram46_ || qwen21_ || qwen_edit_ ||
        qwen_image_) {
        out.emplace_back("image engine pick",
                         std::string(diffusion_engine().why) +
                             "; the VAE: " + std::string(vae_engine().why));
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

/** The request's credential: "Authorization: Bearer <token>" or
 *  "x-api-key: <token>"; empty when it has neither. */
static std::string credential_of(const http::Request& req) {
    if (req.has_header("Authorization")) {
        const std::string h = req.get_header_value("Authorization");
        const std::string kw = "Bearer ";
        return (h.rfind(kw, 0) == 0) ? h.substr(kw.size()) : h;
    }
    if (req.has_header("x-api-key")) {
        return req.get_header_value("x-api-key");
    }
    return {};
}

bool OpenAiServer::authorize(const http::Request& req,
                             http::ServerResponse& res,
                             std::string& identity) {
    if (!auth_) {
        identity.clear();
        return true;  // auth disabled -> open
    }
    const std::string cred = credential_of(req);
    auth::AuthClient::Result r =
        cred.empty() ? auth::AuthClient::Result{}
                     : auth_->resolve(cred);
    if (r.unavailable) {
        // No helper answered: the key may be good (i#1678).
        set_unavailable(res, "the auth helper is not answering; retry later",
                        1);
        return false;
    }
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
    // A trusted caller (a locus-router's key) names the real caller in
    // X-Locus-Caller, base64 of its identity (i#1791). From anyone else
    // the header is ignored. A bad value from a trusted caller is a
    // 400, never a fallback to the router's own identity, which would
    // merge every client into one cache scope without notice. An empty
    // identity (no credential) is never trusted, even if listed.
    if (!identity.empty() && req.has_header("X-Locus-Caller") &&
        std::find(opt_.trust_caller_from.begin(),
                  opt_.trust_caller_from.end(),
                  identity) != opt_.trust_caller_from.end()) {
        constexpr std::size_t kMaxCaller = 256;
        std::string caller;
        try {
            const auto raw = http::base64_decode(
                req.get_header_value("X-Locus-Caller"), kMaxCaller);
            caller.assign(reinterpret_cast<const char*>(raw.data()),
                          raw.size());
        } catch (const std::exception&) {
            caller.clear();
        }
        if (caller.empty()) {
            res.status = 400;
            res.set_content(
                json{{"error",
                      {{"type", "invalid_request_error"},
                       {"message",
                        "X-Locus-Caller must be base64 of 1 to 256 "
                        "bytes"}}}}
                    .dump(-1, ' ', false, kLossy),
                "application/json");
            return false;
        }
        identity = std::move(caller);
    }
    return true;
}

std::uint64_t OpenAiServer::cache_scope(const std::string& identity) const {
    if (!opt_.prefix_cache_per_identity || identity.empty()) {
        return 0;
    }
    // FNV-1a over the identity's bytes; 0 is the shared scope, so a
    // hash of 0 maps to 1.
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char c : identity) {
        h = (h ^ c) * 0x100000001b3ull;
    }
    return h != 0 ? h : 1;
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

std::vector<tok::TokenId> OpenAiServer::embed_tokens(
    const std::string& text) {
    auto ids = tok_.encode(text, true);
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
    return ids;
}

std::vector<float> OpenAiServer::embed_text(
    const std::vector<tok::TokenId>& ids,
    const std::function<bool()>& alive) {
    std::call_once(embed_once_, [this] {
        auto cache = std::make_unique<kv::PagedKvCache>(
            model_.make_cache(opt_.embed_cache_blocks));
        std::lock_guard<std::mutex> lk(embed_mu_);
        embed_cache_ = std::move(cache);
        embed_ws_ = model_.make_workspace();
    });
    const auto n = ids.size();
    std::vector<float> emb(model_.hparams().n_embd);
    {
        std::lock_guard<std::mutex> lk(embed_mu_);
        kv::PagedKvCache::Seq seq;
        // The guard is the fix (a forward can throw on a backend fault);
        // the up-front reserve only turns a long input into a clear 400
        // that takes no block (ensure_capacity is all or nothing). With
        // the whole input reserved, embed's per-chunk ensure_capacity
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
        if (!model_.embed(ids, *embed_cache_, seq, embed_ws_, emb,
                          alive)) {
            return {};  // the client left (i#1746)
        }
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
            if (tok_.is_eog(t) || (im_end.size() == 1 && t == im_end[0])) {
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
            if (tok_.is_eog(t)) {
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
        std::move(g.g), token_trie(), tok_.eos_id(), g.json, tok_.eog_ids());
}

OpenAiServer::~OpenAiServer() { stop(); }

std::optional<std::pair<std::string, GuardVerdict>>
OpenAiServer::guard_flags(std::span<const chat::Message> turns,
                          std::uint64_t scope) {
    const Guard::Runner run = [this](std::function<void()> f) {
        loop_.run_on_worker(std::move(f));
    };
    for (const auto& slot : guards_) {
        Guard& g = *slot->guard;
        const auto t0 = std::chrono::steady_clock::now();
        const GuardVerdict v = slot->batcher->check(turns, run, scope);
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
    // /health takes it; /metrics may call the auth helper, which would
    // stall every connection's I/O, so it runs on the job pool.
    cfg.fast_path = [mp = opt_.metrics_path, loop = opt_.event_loop](
                        std::string_view method, std::string_view target) {
        return method == "GET" &&
               (target == "/health" || (!loop && target == mp));
    };
    // On http::Server the acceptor serves /metrics inline only when its
    // head stage does no I/O (i#1679): auth off, or a credential the
    // auth cache answers (a scraper's token after its first scrape). A
    // miss goes to the worker pool, so a stream of new tokens cannot
    // hold the acceptor in helper calls; it then needs a free worker.
    // An entry that expires between this check and the head stage's
    // resolve (microseconds apart) costs that one request a helper call
    // on the acceptor; the window is that short, so it stays open.
    cfg.serve_inline = [this](const http::Request& req) {
        if (!auth_ || route_of(req.method, req.path) == Route::kHealth) {
            return true;
        }
        const std::string cred = credential_of(req);
        return cred.empty() || auth_->cached(cred);  // empty: a 401, no I/O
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
    // One dispatch handler over all routes (route_of is the single home
    // for routing, shared with the auth head stage below).
    route_handler_ = [this](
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
            case Route::kCompletions:
                handle_completions(req, res, ctx, false);
                break;
            case Route::kChat:
                handle_completions(req, res, ctx, true);
                break;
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
