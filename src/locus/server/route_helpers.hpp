#pragma once

// The helpers the route handlers share (i#1761): server.cpp and the
// routes_*.cpp files include this header; nothing outside src/locus/
// server does.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/chat/template.hpp"
#include "locus/http/server.hpp"
#include "locus/image/janus_chat.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/sampling.hpp"
#include "locus/server/model_gate.hpp"

namespace locus::backend {
struct Ops;
}  // namespace locus::backend
namespace locus::engine {
struct LogprobsOpt;
}  // namespace locus::engine
namespace locus::server {
struct GuardVerdict;
struct OutputGrammar;
}  // namespace locus::server

namespace locus::server {

/** dump()'s error handler for every response body: invalid UTF-8 (a
 * parse error quoting the request, text cut mid-character) becomes
 * U+FFFD instead of throwing type_error.316 out of a handler (i#243). */
inline constexpr auto kLossy = nlohmann::json::error_handler_t::replace;

/** Fills res for an exception a handler caught: 400 with
 * invalid_request_error for a client error, else 500 with server_error
 * (see http_status_for). */
void set_error(http::ServerResponse& res, const std::exception& e);

/**
 * Fills res with a 503: the feature is off, or busy. The type is
 * server_error, so a client that branches on it does not take the
 * server's state for its own bad request; a busy server also sends
 * Retry-After (in seconds).
 */
void set_unavailable(http::ServerResponse& res, const std::string& message,
                     int retry_after_s = 0);

/**
 * A client number as a float (i#1758): a double past the float range
 * makes the conversion undefined, so it is refused first. 3.4028235e38,
 * which a float would round to FLT_MAX, is past it and refused too.
 * @param d The value, read as a double.
 * @param key The field name, for the message.
 * @returns d as a float.
 * @throws std::invalid_argument (a 400) when d is not finite or its
 *     magnitude is over FLT_MAX.
 */
float checked_float(double d, const char* key);

/**
 * The sampling seed of a generation body: its seed, or a random one when
 * the body sets none.
 *
 * @throws std::invalid_argument when seed is not an integer.
 */
std::uint64_t read_seed(const nlohmann::json& body);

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

/** Each API's own error envelope for an image chat. */
void vision_fail(http::ServerResponse& res, bool anthropic, int status,
                 const std::string& msg);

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
                            bool anthropic = false);

/** @returns The OpenAI flat error envelope. @param type
 *  invalid_request_error for a request the client got wrong; api_error
 *  for a condition that is not the request's fault (a cancellation). */
nlohmann::json make_error(const std::string& message,
                          const char* type = "invalid_request_error");

/**
 * Checks an OpenAI image_url: a base64 data: URL only.
 * @returns The URL's base64 text (a view into image_url).
 */
std::string_view data_url_base64(const nlohmann::json& image_url);

/** The bytes of an OpenAI image_url: a base64 data: URL only. */
std::vector<std::byte> data_url_bytes(const nlohmann::json& image_url,
                                      std::size_t max_bytes);

/** @returns The bytes of an image given as a data: URL or as bare
 *  base64 (/v1/classify, image inputs to /v1/embeddings). */
std::vector<std::byte> image_input_bytes(const nlohmann::json& v,
                                         std::size_t max_bytes);

/** @returns whether the classifier's convolutions run on Vulkan (they
 *  do not run on CUDA). */
bool classify_on_gpu();

/** @returns The embedding and rerank models' ops (encoder_engine), or
 *  nullptr for the CPU; defined in server.cpp beside the other engine
 *  picks. */
const backend::Ops* encoder_gpu_ops();

/** One route's engine: the backend's name (for the startup log) and
 *  the ops the route runs with. Each route takes its ops from one of
 *  the *_engine() functions in server.cpp, and OpenAiServer::engines()
 *  its names, so the log cannot drift from what runs. */
struct EngineChoice {
    std::string_view name;
    const backend::Ops* ops;  // null: encoder_engine()'s CPU
    std::string_view why = {};  // diffusion_engine(): the pick's reason
};

/** The image and video routes' engines, defined in server.cpp with the
 *  other engine picks; each comment there says what it picks. */
EngineChoice video_engine();
EngineChoice diffusion_engine();
EngineChoice vae_engine();
EngineChoice flux_engine();
EngineChoice pixart_engine();
EngineChoice ideogram_engine();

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

/** What parse_vision_chat does with a request's image parts (i#1755). */
enum class ImageParts {
    kDecode,     ///< decode each (a vision model is loaded)
    kRefuse,     ///< a 400 before any decode (no vision model)
    kCheckOnly,  ///< every check, no decode (the guard reads text only)
};

// The request parsing the chat routes share with the rest of
// server.cpp; their bodies and doc comments are there.
void set_guard_error(http::ServerResponse& res, const std::string& guard,
                     const GuardVerdict& v, bool anthropic);
std::vector<chat::Message> parse_messages(const nlohmann::json& messages,
                                          bool* has_tool_history = nullptr);
std::vector<chat::Message> parse_anthropic_messages(
    const nlohmann::json& body, bool* has_tool_history = nullptr);
std::pair<model::SamplingParams, std::uint64_t> parse_sampling(
    const nlohmann::json& body);
OutputGrammar output_grammar(const nlohmann::json& body,
                             std::string_view raw);
std::vector<chat::Message> vision_turns(const VisionChat& v);
std::uint32_t read_max_tokens(const nlohmann::json& body, std::uint32_t cap,
                              std::uint32_t dflt);
engine::LogprobsOpt read_logprobs(const nlohmann::json& body, bool chat);
std::optional<VisionChat> parse_vision_chat(const nlohmann::json& body,
                                            std::string_view raw,
                                            bool anthropic,
                                            std::uint32_t max_tokens_cap,
                                            std::size_t max_bytes,
                                            std::string_view sep,
                                            ImageParts images);

}  // namespace locus::server
