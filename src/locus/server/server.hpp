#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/auth/auth_client.hpp"
#include "locus/chat/harmony.hpp"
#include "locus/chat/template.hpp"
#include "locus/embed/embedding_model.hpp"
#include "locus/engine/engine.hpp"
#include "locus/http/server.hpp"
#include "locus/model/grammar_constraint.hpp"
#include "locus/model/transformer.hpp"
#include "locus/server/engine_group.hpp"
#include "locus/server/engine_loop.hpp"
#include "locus/server/gen_reply.hpp"
#include "locus/server/guard.hpp"
#include "locus/server/model_gate.hpp"
#include "locus/server/model_headers.hpp"
#include "locus/tok/tokenizer.hpp"
#include "locus/video/ffmpeg.hpp"

namespace locus::audio {
class SnacDecoder;
}
namespace locus::image {
class ImageClassifier;
class HiDreamO1;
class Qwen3Vision;
class JanusImageGen;
class JanusVision;
class QwenVision;
class PixArtPipeline;
class FluxPipeline;
class Flux2Pipeline;
class Ideogram46Pipeline;
class QwenImage21Pipeline;
class QwenEditPipeline;
class QwenImagePipeline;
class LoraLibrary;
class LtxvPipeline;
class Vq16Decoder;
}
namespace locus::video {
class VideoJobs;
}
namespace locus::server {
struct VisionChat;
}

namespace locus::server {

/** A request's output format as a grammar (i#402): none for free text. */
struct OutputGrammar {
    std::shared_ptr<const model::Gbnf> g;
    /** From json_object or json_schema: the reply stops at its last
     * brace instead of the optional trailing whitespace. */
    bool json = false;
    explicit operator bool() const { return g != nullptr; }
};

/**
 * OpenAI- and Anthropic-compatible HTTP front end (DESIGN.md 4.5):
 *
 *   POST /v1/completions        {prompt, max_tokens, stream}
 *   POST /v1/chat/completions   {messages, max_tokens, stream}
 *   POST /v1/messages           Anthropic Messages API
 *   GET  /health
 *
 * The OpenAI endpoints stream as text/event-stream with OpenAI-style
 * `data: {...}` chunks and a final `data: [DONE]`. /v1/messages
 * speaks the Anthropic shape -- {system, messages, max_tokens,
 * stream}, a {type:"message", content:[{type:"text"}]} response, and
 * the message_start / content_block_delta / message_stop SSE event
 * sequence -- so Claude Code (ANTHROPIC_BASE_URL) and the Anthropic
 * SDK can target locus directly. Chat prompts are built via the
 * configured chat template.
 *
 * Tool-calling output: /v1/chat/completions and /v1/messages accept
 * a `tools` list (OpenAI or Anthropic shape). It is rendered into a
 * system instruction, and if the (non-streaming) completion parses
 * as a tool call the response carries OpenAI `tool_calls` /
 * finish_reason "tool_calls", or Anthropic `tool_use` /
 * stop_reason "tool_use". locus only expresses the call -- it never
 * runs the tool (execution is the client's job). See server/tools.
 * Incoming image/tool_result content blocks are still ignored.
 */
class OpenAiServer {
  public:
    struct Options {
        /** Reported in responses' "model" field. */
        std::string model_name = "locus";
        /** The GGUF's general.architecture, for the /metrics
         * locus_info series (empty when unknown). */
        std::string model_arch;
        engine::Engine::Config engine;
        /** Engines serving the language model (i#929), each with its
         *  own KV pool of `engine.n_blocks`; a request stays on one. */
        std::uint32_t engines = 1;
        /** One Vulkan device per engine, or empty: then the engines
         *  share the CPU cores (or one engine runs on the process's
         *  device). */
        std::vector<int> engine_devices;
        /** Hard cap applied to requested max_tokens. */
        std::uint32_t max_tokens_cap = 1024;
        /** Max HTTP request body accepted before the handler runs;
         * the server buffers the whole body into memory, so an
         * unbounded Content-Length is an unauthenticated OOM. Bodies
         * over this get 413. Default 16 MiB. */
        std::size_t max_body_bytes = 16u * 1024 * 1024;
        /** Max number of inputs one /v1/embeddings call may batch;
         * each runs a serialized model forward, so an unbounded array
         * is a CPU-exhaustion vector. Over this gets 400. */
        std::size_t max_embeddings_inputs = 256;
        /** Max tokens over all inputs of one chat-model /v1/embeddings
         * call (--max-embedding-tokens; 0 = no cap): the 16 MiB body
         * holds millions of tokens. Checked after tokenizing, before
         * any forward; over this gets 400 (i#1746). */
        std::uint32_t max_embedding_tokens = 65536;
        /** KV blocks of the chat model's private embedding cache; 0 =
         * the model default, min(n_ctx, 4096) tokens. A longer input
         * gets 400. */
        std::uint32_t embed_cache_blocks = 0;
        /** Path to a dedicated embedding model GGUF (arch "bert",
         * --embedding-model). /v1/models lists it by its file name,
         * and /v1/embeddings uses it unless the
         * request's model names the chat model. Empty = off. */
        std::string embedding_model_path;
        /** Path to a reranker GGUF (arch "bert", pooling rank,
         * --rerank-model) that enables POST /v1/rerank; /v1/models lists
         * it by its file name. Empty = the endpoint answers 503. */
        std::string rerank_model_path;
        /** Path to a guard model GGUF (Llama Guard 3, --guard-model,
         * i#1106): every chat and completion request is checked first,
         * and a flagged one never reaches the chat model. Empty = off. */
        std::string guard_model_path;
        /** The guard categories that reject (--guard-categories S1,S9);
         * empty = all of them. */
        std::vector<std::string> guard_categories;
        /** Guards from --guard (i#1156), run in order after the
         * --guard-model one. */
        std::vector<GuardSpec> guards;
        /** Tests: a stand-in for the guard model's reply; set, it is
         * the first guard and guard_model_path is not read. */
        LlamaGuard::Classifier guard_classifier;
        /** Tests: guards already built, run after the others. */
        std::vector<std::shared_ptr<Guard>> extra_guards;
        /** Path to a CNN image classifier GGUF (scripts/image/convert-cnn.py,
         * --image-classifier) that enables POST /v1/classify and image
         * inputs to /v1/embeddings under its name. Empty = 503. */
        std::string image_classifier_path;
        /** Path to a Qwen2.5-VL vision tower GGUF (llama.cpp's mmproj,
         * --mmproj) for image input in chat with a qwen2vl model
         * (i#1092). Empty = none. */
        std::string mmproj_path;
        /** Max documents one /v1/rerank call may score; over this gets
         * 400. */
        std::size_t max_rerank_documents = 1000;
        /** Path the Prometheus metrics endpoint is served at
         * (--metrics-path); default /metrics. */
        std::string metrics_path = "/metrics";
        /** A streamed reply that has sent nothing for this long sends
         * an SSE comment (": keepalive"), so clients and proxies see a
         * live stream through a long prefill or a buffered tool reply
         * (i#619; --sse-keepalive). 0 = off. */
        std::uint32_t sse_keepalive_ms = 15000;
        /** Path to the neural-codec decoder GGUF (arch "snac") that
         * enables POST /v1/audio/speech (--audio-decoder). Empty =
         * the endpoint is off and returns 503. Loaded at construction;
         * the loaded model must be an Orpheus-TTS checkpoint for the
         * endpoint to produce audio. */
        std::string audio_decoder_path;
        /** Per-request cap on generated audio tokens for
         * /v1/audio/speech (--audio-max-tokens); a request's own
         * max_tokens is clamped to it. 7 tokens = one 85 ms frame. */
        std::uint32_t audio_max_tokens = 1024;
        /** Path to the VQ-16 image decoder GGUF (arch "vq16") that
         * enables POST /v1/images/generations (--image-decoder). Empty
         * = the endpoint is off and returns 503. The loaded model must
         * be a Janus-Pro checkpoint, whose janus.* tensors are read
         * from model_path. */
        std::string image_decoder_path;
        /** Directory of an image pipeline (--image-model): PixArt-alpha
         * (the t5encoder, pixart and autoencoder_kl GGUFs), or FLUX.1
         * when it holds a flux GGUF (with t5encoder, clip_text and
         * autoencoder_kl). It also enables POST /v1/images/generations,
         * for requests whose model starts with "pixart" or "flux" (or
         * every request when no Janus model is loaded). Empty = off. */
        std::string image_model_dir;
        /** The id /v1/models lists for the image model
         * (--image-model-name, i#1890); empty = its family name, the
         * X-Model token ("pixart", "flux2-klein", "janus-pro", ...).
         * locus-router picks an instance by this id. */
        std::string image_model_name;
        /** FLUX.2's text encoder on a locus-text-encoder
         * (--text-encoder HOST:PORT, i#1621), with the shared key in
         * text_encoder_key_file (empty: no handshake). The text GGUF in
         * image_model_dir is then left unmapped. Empty = local. */
        std::string text_encoder, text_encoder_key_file;
        /** Directory of FLUX.1 LoRAs (--lora-dir): flux_lora GGUFs from
         * scripts/image/convert-lora.py, each named by its file name without
         * ".gguf", for the "lora" field of the FLUX image requests.
         * Needs a FLUX.1 image_model_dir; every LoRA is checked against
         * its DiT at startup. Empty = no LoRAs. */
        std::string lora_dir;
        /** Directory of the LTX-Video pipeline (--video-model: the
         * t5encoder, ltxv and ltxv_vae GGUFs; image to video needs the
         * VAE with its encoder). It enables POST /v1/videos and GET
         * /v1/videos/{id}[/content]. Empty = off. */
        std::string video_model_dir;
        /** The ffmpeg that encodes the MP4 (--ffmpeg; a bare name is
         * looked up on PATH). Without a usable one the video routes
         * answer 501. */
        std::string ffmpeg_path = "ffmpeg";
        /** Path of the loaded model's GGUF; the image endpoint reads
         * the janus.* tensors from it. */
        std::string model_path;
        /** Formats /v1/chat/completions prompts (default plain).
         * Use chat::ChatTemplate::from_gguf for real chat
         * models. */
        chat::ChatTemplate chat_template;
        /** Optional auth (DESIGN R15): when auth_helper_argv is
         * non-empty, a request to a protected route must carry a
         * credential (Authorization: Bearer <t>, or x-api-key: <t>)
         * that a helper resolves; the same sockets also receive
         * request-lifecycle event pushes. Empty = auth OFF (open,
         * the default). auth_helpers helper processes are spawned. */
        std::vector<std::string> auth_helper_argv;
        std::size_t auth_helpers = 1;
        /** Open connections one client address may hold (i#625 F21;
         *  http::ServerConfig::max_conns_per_ip). 0 = no cap. */
        std::size_t max_conns_per_ip = 0;
        /** TCP keepalive on client sockets (i#994; http::ServerConfig's
         *  keepalive fields): idle seconds (0 = off), interval, count. */
        int keepalive_idle_s = 30;
        int keepalive_intvl_s = 10;
        int keepalive_count = 3;
        /** Serve on the event loop (http::LoopServer, i#931): one I/O
         *  thread for every connection, handlers on a job pool; false:
         *  http::Server's thread a connection. Generations then wait on
         *  the engine without a job thread (i#932). */
        bool event_loop = false;
        /** The HTTP server's threads (http::ServerConfig::worker_threads:
         *  connections, or the event loop's job pool); 0 = its default. */
        int http_threads = 0;
        /** Requests that may wait for a busy embedding, rerank or image
         *  classifier model (--model-queue); more get a 503 with
         *  Retry-After. Speech and image chat never wait (i#1745). */
        std::size_t model_queue = 2;
        auth::AuthConfig auth_cache;
        /** Prompt caching (KV prefix reuse) -- on by default. A
         * request sharing a block-aligned prompt prefix with a recent
         * finished request adopts its pinned KV and skips reprefill;
         * byte-exact, reported via the API usage cache fields. Enables
         * engine.prefix_cache. */
        bool prompt_cache = true;
        /** Scope cached prefixes by the caller's auth identity
         *  (i#1748, --prefix-cache-scope identity, the default): a
         *  client reuses, and so learns about, only its own recent
         *  prompts. false (global) shares one cache across callers.
         *  With auth off every caller has the identity "", so the
         *  cache is shared either way. */
        bool prefix_cache_per_identity = true;
        /** The identities whose requests may name their caller in
         *  X-Locus-Caller (base64 of the caller's identity), as
         *  locus-router sends it in --upstream-auth key mode
         *  (--trust-caller-from, i#1791). From such a caller the
         *  header's identity replaces its own (a bad header is a
         *  400); from any other caller the header is ignored. */
        std::vector<std::string> trust_caller_from;
    };

    OpenAiServer(const model::TransformerModel& m,
                 const tok::Tokenizer& tok, Options opt);
    ~OpenAiServer();

    /**
     * The host that binds every interface, IPv6 and IPv4 on one socket
     * (pipeline::listen_on). "0.0.0.0" binds IPv4 only (i#139).
     */
    static constexpr const char* kAnyHost = "";

    /** Serves forever on host:port. @returns false on bind error. */
    bool listen(const std::string& host, int port);

    /**
     * Binds to an OS-assigned port (for tests).
     *
     * @returns The port, or -1 on failure. Serve with
     *     listen_after_bind() from another thread.
     */
    int bind_any_port(const std::string& host);

    /** Blocking companion to bind_any_port(). */
    bool listen_after_bind();

    /** Stops a running listen loop (thread-safe). */
    void stop();

    /**
     * Free and total blocks of the chat model's embedding cache (for
     * tests: a failed embedding must give its blocks back).
     *
     * @returns {free, total}, or {0, 0} before the first embedding.
     */
    std::pair<std::uint32_t, std::uint32_t> embed_cache_usage();

    /**
     * Holds one model's gate, as a running request would (for tests).
     * @param name "embed" (the chat model's embeddings), "bert",
     *     "rerank", "classifier", "audio" or "vision".
     * @returns The lease; the gate is free again when it goes away.
     */
    ModelGate::Lease test_hold_model_lock(const std::string& name);

    /** @returns The requests waiting on that gate now (for tests). */
    std::size_t test_model_waiters(const std::string& name);

    /**
     * The engine each loaded kind of request runs on, by the same rules
     * the routes use: the text model on its backend, the image and
     * video models on the GPU where it maps host memory whatever
     * --backend says, and so on. For the startup log.
     * @returns (kind of request, engine) pairs, text first; an engine
     *     reads "neon (CPU)" or "vulkan (GPU: <device>)".
     */
    std::vector<std::pair<std::string, std::string>> engines() const;
    /**
     * The ids /v1/models lists for the image and video models besides
     * the language model (i#1890): each one's family name, the image
     * one replaced by Options::image_model_name when set. For the
     * startup log, and the ids a request's "model" names behind
     * locus-router.
     * @returns The ids, image ones first; empty when none is loaded.
     */
    const std::vector<std::string>& media_model_ids() const {
        return media_ids_;
    }

    /**
     * For tests (i#1730): holds the image lock as a running image or
     * video generation does, so a route can be checked for its 503.
     * @returns The held lock; the lock is released when it goes away.
     */
    std::unique_lock<std::mutex> test_hold_image_lock() {
        return std::unique_lock<std::mutex>(image_mu_);
    }

    /**
     * For tests (i#1730): how many edit requests have started to decode
     * their images (counted before any base64 work).
     */
    std::uint64_t test_image_decodes() const {
        return image_decodes_.load(std::memory_order_relaxed);
    }

  private:
    /** Engine config with prompt caching resolved from Options:
     * prefix_cache = engine.prefix_cache || prompt_cache. */
    static engine::Engine::Config resolve_engine_cfg(const Options& o);
    /** The engines' slots from o.engines and o.engine_devices.
     *  @throws std::invalid_argument for a combination that cannot
     *      run (several engines with a disk prefix cache, a device
     *      count other than the engine count). */
    static std::vector<EngineGroup::Slot> engine_slots(const Options& o);
    /** Which endpoint a (method, path) hits. One home for routing, used
     * by both the dispatch handler and the auth head stage. */
    enum class Route {
        kHealth, kModels, kModelById, kMetrics,
        /** GET /debug/pprof/gpu: GPU time as a pprof profile (i#1395). */
        kGpuProfile,
        kCompletions, kChat, kMessages, kResponses, kEmbeddings,
        kRerank, kClassify, kAudioSpeech,
        kImages, kImageEdits,
        kVideos, kVideoById, kVideoContent,
        /** POST /v1/guard/{api}: this instance's guards' verdict on
         *  that API's request body (locus-router, i#1161). */
        kGuard,
        kUnknown
    };
    /** Classifies a request. GET and HEAD both match the GET routes;
     * /v1/models/{id} matches by prefix (the regex route retired). */
    Route route_of(const std::string& method,
                   const std::string& path) const;
    /** Builds the dispatch + auth-head handlers into route_handler_ /
     * auth_head_ (called once, from the ctor). */
    void install_routes();
    /** POST /v1/audio/speech (routes_audio.cpp). */
    void handle_audio(const http::Request& req, http::ServerResponse& res,
                      const http::RequestContext& ctx);
    /** POST /v1/embeddings, /v1/classify, /v1/rerank (routes_embed.cpp). */
    void handle_embeddings(const http::Request& req,
                           http::ServerResponse& res,
                           const http::RequestContext& ctx);
    void handle_classify(const http::Request& req, http::ServerResponse& res,
                         const http::RequestContext& ctx);
    void handle_rerank(const http::Request& req, http::ServerResponse& res,
                       const http::RequestContext& ctx);
    /** POST /v1/chat/completions (`chat`) and /v1/completions, POST
     * /v1/messages, POST /v1/responses (routes_chat.cpp). */
    void handle_completions(const http::Request& req,
                            http::ServerResponse& res,
                            const http::RequestContext& ctx, bool chat);
    void handle_messages(const http::Request& req, http::ServerResponse& res,
                         const http::RequestContext& ctx);
    void handle_responses(const http::Request& req, http::ServerResponse& res,
                          const http::RequestContext& ctx);
    /** POST /v1/guard/{api} (routes_chat.cpp). */
    void handle_guard(const http::Request& req, http::ServerResponse& res,
                      const http::RequestContext& ctx);
    /** GET /health, /v1/models, /v1/models/{id}, /metrics and the GPU
     * profile route (routes_metrics.cpp). */
    void handle_health(const http::Request& req, http::ServerResponse& res);
    void handle_models(const http::Request& req, http::ServerResponse& res);
    void handle_model_by_id(const http::Request& req,
                            http::ServerResponse& res);
    void handle_metrics(const http::Request& req, http::ServerResponse& res);
    void handle_gpu_profile(const http::Request& req,
                            http::ServerResponse& res);
    /** POST /v1/images/generations and /v1/images/edits, which pass the
     * body to the loaded model's handler below (routes_images.cpp). */
    void handle_images(const http::Request& req, http::ServerResponse& res,
                       const http::RequestContext& ctx);
    void handle_edits(const http::Request& req, http::ServerResponse& res,
                      const http::RequestContext& ctx);
    void handle_pixart(const nlohmann::json& body, http::ServerResponse& res,
                       const http::RequestContext& ctx);
    /** FLUX.1 generations, and Kontext edits when `edit`. */
    void handle_flux(const nlohmann::json& body, http::ServerResponse& res,
                     const http::RequestContext& ctx, bool edit);
    void handle_qwen_image(const nlohmann::json& body,
                           http::ServerResponse& res,
                           const http::RequestContext& ctx);
    void handle_hidream(const nlohmann::json& body, http::ServerResponse& res,
                        const http::RequestContext& ctx);
    void handle_ideogram46(const nlohmann::json& body,
                           http::ServerResponse& res,
                           const http::RequestContext& ctx);
    void handle_flux2(const nlohmann::json& body, http::ServerResponse& res,
                      const http::RequestContext& ctx);
    void handle_hidream_edit(const nlohmann::json& body,
                             http::ServerResponse& res,
                             const http::RequestContext& ctx);
    void handle_qwen21(const nlohmann::json& body, http::ServerResponse& res,
                       const http::RequestContext& ctx);
    void handle_qwen_edit(const nlohmann::json& body,
                          http::ServerResponse& res,
                          const http::RequestContext& ctx);
    void handle_qwen21_edit(const nlohmann::json& body,
                            http::ServerResponse& res,
                            const http::RequestContext& ctx);
    void handle_flux2_edit(const nlohmann::json& body,
                           http::ServerResponse& res,
                           const http::RequestContext& ctx);
    void handle_ideogram46_edit(const nlohmann::json& body,
                                http::ServerResponse& res,
                                const http::RequestContext& ctx);
    /** Every image route's reply (routes_images.cpp). */
    static void reply_image(http::ServerResponse& res,
                            std::span<const std::uint8_t> rgb,
                            std::uint32_t w, std::uint32_t h,
                            std::uint64_t seed, const ModelHeaders& headers,
                            const std::string& timing);
    /** POST /v1/videos, GET /v1/videos/{id} and /v1/videos/{id}/content
     * (routes_images.cpp). videos_on: whether video generation can run;
     * else res holds the 503 or 501. */
    bool videos_on(http::ServerResponse& res);
    void handle_videos(const http::Request& req, http::ServerResponse& res,
                       const http::RequestContext& ctx);
    void handle_video_by_id(const http::Request& req,
                            http::ServerResponse& res);
    void handle_video_content(const http::Request& req,
                              http::ServerResponse& res);
    /** Fills the *_headers_ below from the loaded models' GGUFs (called
     * once, from the ctor, after every model is loaded). */
    void build_model_headers();
    /** Sets X-Model and X-Model-Files from h; nothing when h is empty. */
    static void set_model_headers(http::ServerResponse& res,
                                  const ModelHeaders& h);
    /** Constructs http_ bound to host:port and starts it; @returns the
     * bound port (>0) or -1. */
    int build_and_start(const std::string& host, int port);
    /** Lazily builds (once) and returns the trie of every token's
     * decoded bytes, used by constrained decoding. */
    std::shared_ptr<const model::TokenTrie> token_trie();
    /**
     * @returns A constraint that keeps the output a string of the
     *     grammar `g` holds (i#402), or nullptr when it holds none. A
     *     JSON format's reply also ends at its last brace.
     */
    std::unique_ptr<model::TokenConstraint> output_constraint(
        OutputGrammar g);
    /**
     * @returns `text`'s token ids for embed_text.
     * @throws std::invalid_argument when empty or over n_ctx.
     */
    std::vector<tok::TokenId> embed_tokens(const std::string& text);
    /**
     * L2-normalized last-token embedding of `ids` (serialized).
     * @param alive Empty, or polled between chunks (i#1746).
     * @returns Empty when alive stopped the run.
     */
    std::vector<float> embed_text(const std::vector<tok::TokenId>& ids,
                                  const std::function<bool()>& alive);
    /**
     * Authorizes a request. When auth is off, allows (identity "").
     * Otherwise reads the bearer/x-api-key credential and resolves
     * it; on deny sets a 401 response and returns false.
     */
    bool authorize(const http::Request& req,
                   http::ServerResponse& res, std::string& identity);
    /** Fire-and-forget request-lifecycle event to the auth helper
     * (no-op when auth is off). */
    void auth_event(const char* event, const std::string& kind,
                    const std::string& identity);
    /**
     * @returns the prefix-cache scope for a caller (i#1748): 0 (shared)
     *     for an empty identity or with prefix_cache_per_identity off,
     *     else a nonzero 64-bit hash of the identity.
     */
    std::uint64_t cache_scope(const std::string& identity) const;
    /**
     * Answers a chat (OpenAI) or messages (Anthropic) request whose
     * messages carry images (i#241): the Janus vision encoder (or
     * Qwen2.5-VL's, i#1092) turns each image into its placeholder
     * embeddings, then the reply is decoded on a dedicated cache,
     * one request at a time under vision_gate_ (a busy one is a 503).
     * Non-streaming.
     *
     * @param anthropic Answer in the /v1/messages shape.
     * @param chat The parsed request (turns, images, max_tokens,
     *     sampling).
     */
    void vision_chat(bool anthropic, const VisionChat& chat,
                     http::ServerResponse& res,
                     const http::RequestContext& ctx);
    /** vision_chat on Qwen2.5-VL (i#1092): the processor's images, the
     *  chat template, the prefill and each decode step with M-RoPE
     *  positions (image/qwen_vl_chat). */
    void qwen_vision_chat(bool anthropic, const VisionChat& chat,
                          http::ServerResponse& res,
                          const http::RequestContext& ctx);
    /**
     * Answers generation `id` (i#932): through pump_ when the event-loop
     * server lets the handler defer, else on the calling job thread
     * (serve_generation). res carries the status and headers so far.
     */
    void answer(std::uint64_t id, GenReply gr, http::ServerResponse& res,
                const http::RequestContext& ctx);

    /**
     * Runs each guard, in order, over a request's turns on the chat
     * engine's worker thread, and counts the results; it stops at the
     * first guard that rejects (a failed guard rejects).
     *
     * @param turns The request's messages; a completion's prompt is
     *     one user turn.
     * @param scope The caller's prefix-cache scope (cache_scope), so a
     *     guard's own prompt cache is per caller too (i#1748).
     * @returns The rejecting guard's name and verdict, or nullopt (no
     *     guard, or every guard let it through).
     */
    std::optional<std::pair<std::string, GuardVerdict>> guard_flags(
        std::span<const chat::Message> turns, std::uint64_t scope);
    /**
     * The template options of a chat request: for harmony, the OpenAI
     * `reasoning_effort` (Responses: `reasoning.effort`): "low",
     * "medium" or "high"; medium when absent. Other families ignore
     * the field.
     *
     * @throws std::invalid_argument on another effort value.
     */
    chat::RenderOptions harmony_render_options(
        const nlohmann::json& body) const;
    /**
     * The text of a chat reply. For harmony, only its final channel;
     * the other channels go to `reasoning` when given.
     *
     * @param ids The generated tokens.
     * @param reasoning Out (optional): the reasoning text.
     */
    std::string reply_text(std::span<const tok::TokenId> ids,
                           std::string* reasoning = nullptr) const;
    /**
     * Refuses an output grammar under the harmony template: the mask
     * would block harmony's control tokens, so the reply could never
     * open its final channel.
     *
     * @throws std::invalid_argument when chats are harmony and g is set.
     */
    void refuse_harmony_grammar(const OutputGrammar& g) const;
    /** @returns Whether chats render with the harmony template. */
    bool harmony_chat() const {
        return opt_.chat_template.family() ==
               chat::ChatTemplate::Family::kHarmony;
    }
    /** The gate test_hold_model_lock names; throws on an unknown name. */
    ModelGate& gate_named(const std::string& name);

    const model::TransformerModel& model_;
    const tok::Tokenizer& tok_;
    Options opt_;
    /** The reply splitter each request copies, for a harmony chat
     *  template (gpt-oss); empty for every other family. */
    std::optional<chat::HarmonyReply> harmony_ =
        opt_.chat_template.family() == chat::ChatTemplate::Family::kHarmony
            ? chat::HarmonyReply::from(tok_)
            : std::nullopt;
    /**
     * The model routes' gates (i#1745), one budget for all: every
     * holder or waiter takes one HTTP worker from it, and it leaves two
     * workers for the other routes. Speech and image chat never wait;
     * the shorter jobs let opt_.model_queue requests wait.
     */
    GateBudget gate_budget_{GateBudget::for_workers(
        http::ServerConfig::resolve_workers(opt_.http_threads))};
    ModelGate embed_gate_{opt_.model_queue, gate_budget_};
    ModelGate bert_gate_{opt_.model_queue, gate_budget_};
    ModelGate rerank_gate_{opt_.model_queue, gate_budget_};
    ModelGate classifier_gate_{opt_.model_queue, gate_budget_};
    ModelGate audio_gate_{0, gate_budget_};
    ModelGate vision_gate_{0, gate_budget_};
    EngineGroup loop_;
    http::Handler route_handler_;    /**< dispatch (built in ctor). */
    http::HeadHandler auth_head_;    /**< auth head stage (built in ctor). */
    std::unique_ptr<http::Service> http_;
    /** Per-route request metrics (i#285), shared with http_. */
    std::shared_ptr<http::HttpMetrics> http_metrics_;
    /** Drives generations under --event-loop (null otherwise). stop()
     *  stops it before http_; declared after http_, so it is destroyed
     *  first too and its records reach a live server. */
    std::unique_ptr<GenPump> pump_;
    std::uint32_t n_vocab_ = 0;

    // Cumulative counters exposed at GET /metrics (Prometheus text).
    std::atomic<std::uint64_t> requests_total_{0};
    /** The CPU's model name and the GPUs this server uses (kind, name),
     * for /metrics' hardware labels; set once in the constructor. */
    std::string cpu_name_;
    std::vector<std::pair<std::string, std::string>> devices_;
    std::atomic<std::uint64_t> prompt_tokens_total_{0};
    std::atomic<std::uint64_t> completion_tokens_total_{0};
    // Generations that ended kFailed, streamed or not (i#1753).
    std::atomic<std::uint64_t> generations_failed_total_{0};

    // Optional auth (built from Options.auth_helper_argv; null=off).
    auth::WallClock auth_clock_;
    std::unique_ptr<auth::AuthClient> auth_;

    std::once_flag trie_once_;
    std::shared_ptr<const model::TokenTrie> trie_;

    // Embeddings run on a dedicated cache/workspace, one request at a
    // time under embed_gate_; embed_mu_ guards the cache itself
    // (embed_cache_usage reads it).
    std::mutex embed_mu_;
    std::once_flag embed_once_;
    std::unique_ptr<kv::PagedKvCache> embed_cache_;
    model::TransformerModel::Workspace embed_ws_;
    // The dedicated embedding model (--embedding-model; null when not
    // given), one request at a time under bert_gate_.
    std::unique_ptr<embed::EmbeddingModel> bert_;
    /** One guard and its /metrics counters. */
    struct GuardSlot {
        std::shared_ptr<Guard> guard;
        /** Joins concurrent checks into one batch (i#1156). */
        std::unique_ptr<GuardBatcher> batcher;
        std::atomic<std::uint64_t> checks{0};
        std::atomic<std::uint64_t> failures{0};
        std::atomic<std::uint64_t> check_ns{0};
        std::mutex mu;
        /** Rejected requests by label (under mu). */
        std::map<std::string, std::uint64_t> flagged;
    };
    /** The guards, in the order they run (empty: no guard). */
    std::vector<std::unique_ptr<GuardSlot>> guards_;
    // The reranker (--rerank-model; null when not given), one request
    // at a time under rerank_gate_.
    std::unique_ptr<embed::EmbeddingModel> rerank_;
    // The CNN image classifier (--image-classifier; null when not
    // given), one request at a time under classifier_gate_.
    std::unique_ptr<image::ImageClassifier> classifier_;

    // /v1/audio/speech: the SNAC decoder (null when --audio-decoder was
    // not given) and the Orpheus audio band base resolved from the
    // vocab (-1 when the loaded model is not a TTS checkpoint). The
    // decode runs on a dedicated cache under audio_gate_.
    std::unique_ptr<audio::SnacDecoder> snac_;
    tok::TokenId audio_band_base_ = -1;
    /** Head rows speech samples from (Orpheus's own tokens); all rows
     * when the vocab is not laid out as expected. */
    model::LogitRows audio_rows_;
    std::unique_ptr<kv::PagedKvCache> audio_cache_;
    model::TransformerModel::Workspace audio_ws_;

    // /v1/images/generations: the VQ-16 decoder (null when
    // --image-decoder was not given) and the Janus image heads (null
    // when the model has no janus.* tensors). One image at a time, under
    // image_mu_: a generation holds its own KV cache for two sequences.
    // The heads point into janus_gguf_'s mapping (declared first, so it
    // is destroyed last).
    std::unique_ptr<image::Vq16Decoder> vq16_;
    std::unique_ptr<gguf::GgufFile> janus_gguf_;
    std::unique_ptr<image::JanusImageGen> janus_;
    // The PixArt pipeline (--image-model; null when not given). It owns
    // its GGUF mappings and shares image_mu_ with Janus.
    std::unique_ptr<image::PixArtPipeline> pixart_;
    std::unique_ptr<image::FluxPipeline> flux_;
    // FLUX.2 klein (--image-model with a flux2 GGUF, i#1506).
    std::unique_ptr<image::Flux2Pipeline> flux2_;
    // Ideogram 4.6 dev (--image-model with an ideogram46 GGUF, i#1546).
    std::unique_ptr<image::Ideogram46Pipeline> ideogram46_;
    // Qwen-Image 2.1 (--image-model with a qwen_image_21 GGUF, i#1526).
    std::unique_ptr<image::QwenImage21Pipeline> qwen21_;
    // Qwen-Image-Edit (--image-model with a qwen_image GGUF and the
    // vision tower), for /v1/images/edits.
    std::unique_ptr<image::QwenEditPipeline> qwen_edit_;
    // Qwen-Image text to image (a qwen_image GGUF without the vision
    // tower, i#1091), for /v1/images/generations.
    std::unique_ptr<image::QwenImagePipeline> qwen_image_;
    // HiDream-O1-Image (i#1489): the --model GGUF holds hidream.*, so the
    // chat model is its denoiser; its image path points into
    // hidream_gguf_'s mapping (declared first, destroyed last).
    std::unique_ptr<gguf::GgufFile> hidream_gguf_;
    std::unique_ptr<image::HiDreamO1> hidream_;
    // Its vision tower, for edits (i#1513); null in an older GGUF.
    std::unique_ptr<image::Qwen3Vision> hidream_vision_;
    // The FLUX LoRAs (--lora-dir; null when not given).
    std::unique_ptr<image::LoraLibrary> loras_;
    std::mutex image_mu_;
    // Edit requests that reached decode_request_images (for tests).
    std::atomic<std::uint64_t> image_decodes_{0};

    // /v1/videos (--video-model): the LTX-Video pipeline, the ffmpeg
    // that encodes its MP4s (empty when none runs), and the jobs. A job
    // holds image_mu_ while it runs, so a clip and an image never run
    // together. video_jobs_ is declared last of the three, so it is
    // destroyed (and its worker stopped) first.
    std::unique_ptr<image::LtxvPipeline> ltxv_;
    std::optional<video::Ffmpeg> ffmpeg_;
    std::unique_ptr<video::VideoJobs> video_jobs_;

    // Image input (i#241): the Janus vision encoder, loaded when the
    // model's GGUF has vit.* tensors (null otherwise: a request with an
    // image then gets a 400). Its matrices point into vision_gguf_'s
    // mapping. Replies run one at a time on a dedicated cache.
    std::unique_ptr<gguf::GgufFile> vision_gguf_;
    std::unique_ptr<image::JanusVision> vision_;
    // Or Qwen2.5-VL's vision tower (--mmproj with a qwen2vl model,
    // i#1092), its matrices in qwen_vision_gguf_'s mapping; the same
    // gate (vision_gate_), cache and workspace.
    std::unique_ptr<gguf::GgufFile> qwen_vision_gguf_;
    std::unique_ptr<image::QwenVision> qwen_vision_;

    // X-Model and X-Model-Files (i#1107) for each kind of reply: the
    // chat model (with the mmproj), embeddings, rerank, classify,
    // speech, Janus images, the --image-model pipeline and video.
    ModelHeaders text_headers_, embed_headers_, rerank_headers_,
        classify_headers_, audio_headers_, janus_headers_, image_headers_,
        video_headers_, hidream_headers_;
    /** media_model_ids(): set by build_model_headers. */
    std::vector<std::string> media_ids_;
    /** The family id --image-model-name replaced (empty without it):
     *  a request naming the new id picks as if it named this one. */
    std::string renamed_family_;
    std::unique_ptr<kv::PagedKvCache> vision_cache_;
    model::TransformerModel::Workspace vision_ws_;
};

}  // namespace locus::server
