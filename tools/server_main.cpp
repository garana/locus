#include <pthread.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "backend_cli.hpp"
#include "cli_spec.hpp"
#include "stage_config.hpp"
#include "locus/chat/template.hpp"
#include "locus/engine/disk_prefix_key.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/stream_guard.hpp"
#include "locus/model/transformer.hpp"
#include "locus/server/server.hpp"
#include "locus/sys/features.hpp"
#include "locus/sys/meminfo.hpp"
#include "locus/tok/tokenizer.hpp"
#include "router_cli.hpp"

/**
 * OpenAI-compatible inference server (M4):
 *   locus-server [--backend NAME] <model.gguf> [port]
 *   locus-server --backends
 *   locus-server --router [--listen HOST:PORT] INSTANCE...
 */
namespace {

/**
 * Turns SIGINT / SIGTERM into OpenAiServer::stop(), so main returns and
 * the destructors run: the engine then writes its RAM prefix cache to
 * --prefix-cache-dir (i#416). The signals are blocked in the
 * constructor, which must run before any other thread starts (threads
 * inherit the mask), and only this object's thread takes them, through
 * sigwait. Before a server is attached (the model load) a signal exits
 * at once, as the default action would.
 */
class SignalStopper {
  public:
    SignalStopper() {
        sigemptyset(&set_);
        sigaddset(&set_, SIGINT);
        sigaddset(&set_, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &set_, nullptr);
        thread_ = std::thread([this] { run(); });
    }
    ~SignalStopper() {
        done_.store(true);
        pthread_kill(thread_.native_handle(), SIGTERM);  // wake sigwait
        thread_.join();
    }
    SignalStopper(const SignalStopper&) = delete;
    SignalStopper& operator=(const SignalStopper&) = delete;

    /** Sets the server a signal stops (nullptr: none any more). */
    void attach(locus::server::OpenAiServer* s) {
        std::lock_guard lk(mu_);
        server_ = s;
    }

  private:
    /** The first signal stops the server; a second one (or one before
     *  a server is attached) exits at once. */
    void run() {
        bool stopping = false;
        for (;;) {
            int sig = 0;
            sigwait(&set_, &sig);
            if (done_.load()) {
                return;
            }
            std::lock_guard lk(mu_);
            if (server_ == nullptr || stopping) {
                std::_Exit(128 + sig);
            }
            std::fprintf(stderr,
                         "locus-server: signal %d, stopping (again to "
                         "exit at once)\n",
                         sig);
            server_->stop();
            stopping = true;
        }
    }

    sigset_t set_;
    std::mutex mu_;
    locus::server::OpenAiServer* server_ = nullptr;
    std::atomic<bool> done_{false};
    std::thread thread_;
};

}  // namespace

int main(int argc, char** argv) {
    // locus-server --router ...: run locus-router instead (no model).
    if (argc > 1 && std::string(argv[1]) == "--router") {
        return locus_tools::run_router(argc, argv, 2);
    }
    auto args = locus_tools::parse_backend_args(argc, argv);
    // A refused flag or an extra argument stops the start (i#1694): a
    // dropped --auth-helper would serve with no key check.
    if (std::string e = !args.error.empty()
                            ? args.error
                            : locus_tools::positional_error(args, 2);
        !e.empty()) {
        std::fprintf(stderr, "%s: %s\nsee %s --help\n", argv[0], e.c_str(),
                     argv[0]);
        return 2;
    }
    if (args.list) {
        locus_tools::print_backends();
        return 0;
    }
    if (args.list_archs) {
        locus_tools::print_archs();
        return 0;
    }
    if (args.list_quants) {
        locus_tools::print_quants();
        return 0;
    }
    if (args.list_tokenizers) {
        locus_tools::print_tokenizers();
        return 0;
    }
    if (args.list_capabilities) {
        locus_tools::print_capabilities();
        return 0;
    }
    if (args.help) {
        std::printf(R"(usage: %s [options] <model.gguf> [port]

OpenAI + Anthropic compatible inference server (default port 8080):
  POST /v1/completions
  POST /v1/chat/completions
  POST /v1/messages            (Anthropic)
  POST /v1/embeddings          (CPU and CUDA backends, or
                               --embedding-model)
  POST /v1/rerank              (needs --rerank-model)
  POST /v1/classify            (needs --image-classifier)
  GET  /v1/models
  GET  /v1/models/{id}
  POST /v1/audio/speech        (needs --audio-decoder)
  POST /v1/images/generations  (needs --image-decoder or --image-model)
  POST /v1/images/edits        (needs --image-model with Qwen-Image-Edit
                                or FLUX.1 Kontext)
  POST /v1/videos              (needs --video-model and ffmpeg)
  GET  /v1/videos/{id}[/content]
  GET  /health
  GET  /metrics                (path set by --metrics-path)

%s)",
                    argv[0], locus_tools::kCommonHelp);
        return 0;
    }
    if (!args.kv_type_ok) {
        std::fprintf(stderr,
                     "%s: unknown --kv-type '%s' (f32, f16, q8, q4)\n",
                     argv[0], args.kv_type_name.c_str());
        return 2;
    }
    if (!args.bad_number_flag.empty()) {
        std::fprintf(stderr,
                     "%s: %s needs a non-negative integer, got '%s'\n",
                     argv[0], args.bad_number_flag.c_str(),
                     args.bad_number_value.c_str());
        return 2;
    }
    if (const std::string e = prefix_cache_error(args); !e.empty()) {
        std::fprintf(stderr, "%s: %s\n", argv[0], e.c_str());
        return 2;
    }
    if (args.auth_helper.empty() && !args.auth_helper_args.empty()) {
        std::fprintf(stderr, "%s: --auth-helper-arg needs --auth-helper\n",
                     argv[0]);
        return 2;
    }
    // A named template replaces the GGUF's (i#1152); checked before the
    // model loads.
    std::optional<locus::chat::ChatTemplate> named_template;
    if (!args.chat_template.empty()) {
        named_template =
            locus::chat::ChatTemplate::from_name(args.chat_template);
        if (!named_template) {
            std::fprintf(stderr,
                         "%s: --chat-template %s: unknown (one of: %s)\n",
                         argv[0], args.chat_template.c_str(),
                         std::string(locus::chat::ChatTemplate::names())
                             .c_str());
            return 2;
        }
    }
    if (args.positional.empty()) {
        std::fprintf(stderr,
                     "usage: %s [--backend NAME] <model.gguf> "
                     "[port]\nsee %s --help\n",
                     argv[0], argv[0]);
        return 2;
    }
    const std::string model_path = args.positional[0];
    // Guarded parse: atoi read "808O" or "abc" as 0, which binds an
    // OS-assigned port, and let values above 65535 through (i#198).
    int port = 8080;
    if (args.positional.size() > 1 &&
        (!locus_tools::parse_nonneg_int(args.positional[1], port) ||
         port < 1 || port > 65535)) {
        std::fprintf(stderr, "%s: port must be 1..65535, got '%s'\n",
                     argv[0], args.positional[1].c_str());
        return 2;
    }
    // --register (i#388): checked before the model loads, so a typo
    // does not cost the load.
    locus::router::Registrar::Config reg;
    if (!args.register_url.empty() || !args.register_as.empty() ||
        !args.register_key_file.empty()) {
        std::string host;
        int rport = 0;
        if (!locus::router::parse_router_url(args.register_url, reg.router_host,
                                             reg.router_port) ||
            !locus::pipeline::parse_hostport(args.register_as, host, rport) ||
            host.empty() || rport <= 0 || args.register_key_file.empty()) {
            std::fprintf(stderr,
                         "%s: --register http://HOST:PORT needs --register-as "
                         "HOST:PORT and --register-key-file F\n",
                         argv[0]);
            return 2;
        }
        std::ifstream f(args.register_key_file);
        std::stringstream ss;
        ss << f.rdbuf();
        const auto keys = locus::router::parse_register_keys(ss.str());
        if (!f || keys.empty()) {
            std::fprintf(stderr, "%s: no key in --register-key-file %s\n",
                         argv[0], args.register_key_file.c_str());
            return 2;
        }
        reg.address = args.register_as;
        reg.key = keys.front();
    }

    SignalStopper stopper;  // before any other thread starts
    try {
        if (const std::string err = locus_tools::apply_device(args);
            !err.empty()) {
            std::fprintf(stderr, "%s: %s\n", argv[0], err.c_str());
            return 2;
        }
        auto g = locus::gguf::GgufFile::open(model_path);
        locus::model::refuse_stream_guard(g, "locus-server");
        auto model = locus::model::TransformerModel::load(g);
        // On Apple the default follows the model (i#867).
        std::string why;
        const auto& backend =
            model.use_backend_for(args.choice, args.kv_type, &why);
        if (!args.kv_type_set) {
            args.kv_type = locus_tools::default_kv_type(backend.name, model);
        }
        // Which backend and why (i#867): the default's reason too.
        std::fprintf(stderr, "locus-server: backend: %s (%s)\n",
                     std::string(backend.name).c_str(), why.c_str());
        const std::string gpu_warn = locus::backend::gpu_idle_warning(
            locus::backend::backend_defaulted(args.choice), backend);
        locus::backend::vulkan_set_prefill_f16(args.prefill_f16);
        auto tok_ptr = locus::tok::tokenizer_from_gguf(g);
        auto& tok = *tok_ptr;

        locus::server::OpenAiServer::Options opt;
        // Advertise the basename, not the absolute path: /v1/models
        // and /metrics echo model_name to unauthenticated clients.
        opt.model_name = locus_tools::public_model_id(model_path);
        if (const auto a = g.get_string("general.architecture")) {
            opt.model_arch = std::string(*a);
        }
        if (args.ctx > 0) {
            opt.engine.n_blocks = (args.ctx + 15) / 16;
        }
        opt.engine.speculative = args.speculative;
        opt.prompt_cache = !args.no_prompt_cache;
        opt.prefix_cache_per_identity =
            args.prefix_cache_scope == "identity";
        opt.trust_caller_from = args.trust_caller_from;
        if (args.spec_draft > 0) {
            opt.engine.spec_draft = args.spec_draft;
        }
        opt.engine.spec_adaptive = !args.spec_fixed;
        opt.engine.kv_type = args.kv_type;
        // Several engines (i#929): N shares of the CPU cores, or one
        // Vulkan device each (several --device give one engine each).
        std::uint32_t n_eng = args.engines;
        if (args.devices.size() > 1 && n_eng == 0) {
            n_eng = static_cast<std::uint32_t>(args.devices.size());
        }
        n_eng = std::max<std::uint32_t>(1, n_eng);
        if (n_eng > 1) {
            const std::string_view be = backend.name;
            if (be == "vulkan" && args.devices.size() != n_eng) {
                std::fprintf(stderr,
                             "%s: --engines %u on Vulkan needs %u --device "
                             "entries, one per engine\n",
                             argv[0], n_eng, n_eng);
                return 2;
            }
            if (be == "cuda" || be == "metal") {
                std::fprintf(stderr,
                             "%s: several engines need a CPU backend, or "
                             "Vulkan with one --device each\n",
                             argv[0]);
                return 2;
            }
            if (be == "vulkan") {
                opt.engine_devices.assign(args.devices.begin(),
                                          args.devices.end());
            }
            // Each engine commits its own pool: refuse what would not
            // fit in RAM, rather than an OOM kill once pages are touched.
            if (const std::string err = locus_tools::check_kv_memory(
                    model.kv_pool_bytes(opt.engine.n_blocks,
                                        opt.engine.kv_type),
                    static_cast<int>(n_eng), locus::sys::total_ram_bytes());
                !err.empty()) {
                std::fprintf(stderr, "%s: %s\n", argv[0], err.c_str());
                return 2;
            }
        }
        opt.engines = n_eng;
        if (!args.prefix_cache_dir.empty()) {
            opt.engine.disk_prefix = locus::engine::open_disk_prefix(
                args.prefix_cache_dir,
                std::uint64_t{args.prefix_cache_disk_mib} << 20, g,
                model_path, model, args.kv_type);
        } else if (!args.prefix_cache_helper.empty()) {
            opt.engine.disk_prefix = locus::engine::open_helper_prefix(
                args.prefix_cache_helper,
                std::uint64_t{args.prefix_cache_disk_mib} << 20, g,
                model_path, model, args.kv_type);
        }
        if (opt.engine.disk_prefix && !args.prefix_cache_key_file.empty()) {
            opt.engine.disk_prefix->set_mac_key(
                locus::pipeline::read_key_file(args.prefix_cache_key_file));
        }
        opt.chat_template = named_template
                                ? *named_template
                                : locus::chat::ChatTemplate::from_gguf(g);
        if (!args.metrics_path.empty()) {
            opt.metrics_path = args.metrics_path;
        }
        opt.auth_helper_argv = args.auth_helper;
        opt.max_conns_per_ip = args.max_conns_per_ip;
        opt.keepalive_idle_s = args.tcp_keepalive_idle;
        opt.keepalive_intvl_s = args.tcp_keepalive_intvl;
        opt.keepalive_count = args.tcp_keepalive_count;
        opt.event_loop = args.event_loop;
        opt.model_queue = args.model_queue;
        // Capped at a day, so the milliseconds fit in 32 bits.
        opt.sse_keepalive_ms =
            std::min<std::uint32_t>(args.sse_keepalive, 86400) * 1000;
        opt.audio_decoder_path = args.audio_decoder;
        opt.embedding_model_path = args.embedding_model;
        opt.rerank_model_path = args.rerank_model;
        opt.guard_model_path = args.guard_model;
        opt.guard_categories = args.guard_categories;
        for (const std::string& g : args.guards) {
            try {
                opt.guards.push_back(locus::server::parse_guard_spec(g));
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "%s: %s\n", argv[0], e.what());
                return 2;
            }
        }
        opt.image_classifier_path = args.image_classifier;
        opt.mmproj_path = args.mmproj;
        if (args.max_tokens > 0) {
            opt.max_tokens_cap = args.max_tokens;
        }
        if (args.audio_max_tokens > 0) {
            opt.audio_max_tokens = args.audio_max_tokens;
        }
        if (args.max_embedding_tokens != UINT32_MAX) {
            opt.max_embedding_tokens = args.max_embedding_tokens;
        }
        opt.image_decoder_path = args.image_decoder;
        opt.image_model_dir = args.image_model;
        opt.image_model_name = args.image_model_name;
        opt.text_encoder = args.text_encoder;
        opt.text_encoder_key_file = args.text_encoder_key_file;
        opt.lora_dir = args.lora_dir;
        opt.video_model_dir = args.video_model;
        opt.ffmpeg_path = args.ffmpeg;
        opt.model_path = model_path;
        locus::server::OpenAiServer server(model, tok, opt);
        std::fprintf(stderr, "%s\nchat template: %s\n",
                     locus::sys::to_string(locus::sys::detect()).c_str(),
                     std::string(opt.chat_template.name()).c_str());
        // Each kind of request names its engine: the image and video
        // models pick theirs apart from the text model's --backend.
        for (const auto& [kind, engine] : server.engines()) {
            std::fprintf(stderr, "engine: %-30s %s\n", (kind + ":").c_str(),
                         engine.c_str());
        }
        // The ids /v1/models lists for the image and video models,
        // which locus-router picks by (i#1890).
        for (const std::string& id : server.media_model_ids()) {
            std::fprintf(stderr,
                         "model id: %s (a request's \"model\"; "
                         "--image-model-name renames the image one)\n",
                         id.c_str());
        }
        if (!gpu_warn.empty()) {
            std::fprintf(stderr, "%s\n", gpu_warn.c_str());
        }
        if (opt.engine.disk_prefix) {
            // After the engine set the route and attention parts of the
            // key: the hash locus-prefix-clean --keep takes (i#1180).
            std::fprintf(stderr, "locus-server: prefix cache key %016llx\n",
                         static_cast<unsigned long long>(
                             opt.engine.disk_prefix->key_hash()));
        }
        // An IPv6 address in brackets, so "[::1]:8080" reads unambiguously.
        const bool v6 = args.host.find(':') != std::string::npos;
        if (args.host.empty()) {
            std::fprintf(stderr,
                         "locus-server listening on every interface, port "
                         "%d\n",
                         port);
        } else {
            std::fprintf(stderr, "locus-server listening on %s%s%s:%d\n",
                         v6 ? "[" : "", args.host.c_str(), v6 ? "]" : "",
                         port);
        }
        for (const auto& w : locus_tools::listen_warnings(
                 args.host, !opt.auth_helper_argv.empty(),
                 !reg.router_host.empty())) {
            std::fprintf(stderr, "%s\n", w.c_str());
        }
        // Registers a moment after this, once listen has bound, and
        // deregisters when the server stops (a kill leaves it to run
        // out at the router).
        std::unique_ptr<locus::router::Registrar> registrar;
        if (!reg.router_host.empty()) {
            registrar = std::make_unique<locus::router::Registrar>(reg);
            registrar->start();
            std::fprintf(stderr, "registering as %s with %s:%d\n",
                         reg.address.c_str(), reg.router_host.c_str(),
                         reg.router_port);
        }
        stopper.attach(&server);
        // An empty host is OpenAiServer::kAnyHost: every interface.
        const bool bound = server.listen(args.host, port);
        stopper.attach(nullptr);
        if (!bound) {
            std::fprintf(stderr, "error: cannot bind port %d\n",
                         port);
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
