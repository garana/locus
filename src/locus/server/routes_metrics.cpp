// The status routes of OpenAiServer (i#1761): GET /health, /v1/models,
// /v1/models/{id}, /metrics and the GPU profile.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/backend/fallbacks.hpp"
#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/gpu_profile.hpp"
#include "locus/http/metrics_text.hpp"
#include "locus/image/classifier.hpp"
#include "locus/image/flux2_pipeline.hpp"
#include "locus/image/flux_pipeline.hpp"
#include "locus/image/ideogram46_pipeline.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "locus/metrics/expert_metrics.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/server.hpp"
#include "locus/sys/meminfo.hpp"
#include "locus/sys/perf_counters.hpp"

namespace locus::server {

using http::MetricsText;
using nlohmann::json;

namespace {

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
void render_stage_metrics(MetricsText& mt, const metrics::StageMetrics& sm) {
    using metrics::Stage;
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
                 MetricsText::label("stage", metrics::stage_name(s)),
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
                                                     metrics::stage_name(s));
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
                                     metrics::run_phase_name(
                                         static_cast<metrics::RunPhase>(p))) +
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
                             "phase",
                             metrics::run_phase_name(
                                 static_cast<metrics::RunPhase>(p))),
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
        for (int i = 0; i < static_cast<int>(metrics::Stage::kCount); ++i) {
            const std::uint64_t ns = gm.stage_ns[i].load(kRelaxed);
            if (ns == 0) continue;
            mt.value("locus_gpu_device_stage_seconds_total",
                     api(a) + "," +
                         MetricsText::label(
                             "stage",
                             metrics::stage_name(
                                 static_cast<metrics::Stage>(i))),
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
    const auto calls = metrics::ExpertCalls::snapshot();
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
    const auto runs = metrics::ExpertCalls::run_snapshot();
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
    const auto disk = metrics::ExpertCalls::disk_snapshot();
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
    const auto tokens = metrics::ExpertCalls::run_tokens();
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
                                       metrics::run_phase_name(t.phase)),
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

}  // namespace

void OpenAiServer::handle_health(const http::Request&,
                                 http::ServerResponse& res) {
    res.set_content(json{{"status", "ok"}}.dump(-1, ' ', false, kLossy),
                    "application/json");
}

// OpenAI model listing: the chat model, then the embedding model
// when one is loaded, then the image and video models under their
// family names (i#1890). Auth (when on) is enforced by the head stage
// before this runs. `locus_kinds` (an extension OpenAI clients
// ignore) lists the request kinds this instance serves, for
// locus-router (#388), which routes by these ids.
void OpenAiServer::handle_models(const http::Request&,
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
    // The image and video models under their own ids (i#1890), which a
    // request's "model" names; an id already listed is not repeated.
    for (const std::string& id : media_ids_) {
        const bool listed = std::any_of(
            data.begin(), data.end(),
            [&](const json& m) { return m["id"] == id; });
        if (listed) continue;
        data.push_back({{"id", id},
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
}

// Retrieve a single model by id (OpenAI GET /v1/models/{id}). The id
// is the path suffix after "/v1/models/" (prefix match; the regex
// route retired). Auth enforced by the head stage.
void OpenAiServer::handle_model_by_id(const http::Request& req,
                                      http::ServerResponse& res) {
    const std::string model_id =
        req.path.substr(std::string("/v1/models/").size());
    if (model_id != opt_.model_name &&
        !(bert_ && model_id == bert_->name()) &&
        !(rerank_ && model_id == rerank_->name()) &&
        !(classifier_ && model_id == classifier_->name()) &&
        std::find(media_ids_.begin(), media_ids_.end(), model_id) ==
            media_ids_.end()) {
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
}

// Prometheus text-format metrics: request/token counters plus
// engine gauges (KV pool, prefix reuse, speculative accepts). Auth
// (when on) is enforced by the head stage before this runs.
void OpenAiServer::handle_metrics(const http::Request&,
                                  http::ServerResponse& res) {
    // The last published gauges: never waits for a step, as this
    // may run on the acceptor (i#1679).
    const auto s = loop_.stats_snapshot();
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
    if (const metrics::StageMetrics* sm = model_.stage_metrics()) {
        render_stage_metrics(mt, *sm);
    }
    render_gpu_metrics(mt);
    render_fallbacks(mt);
    render_expert_calls(mt);
    res.set_content(mt.text(), "text/plain; version=0.0.4");
}

// GPU time by phase, layer and kernel, as a pprof profile of the
// last ?seconds=N seconds (default 15), for Alloy's pyroscope.scrape
// (i#1395). Empty unless LOCUS_GPU_PROFILE=1. Auth as /metrics.
void OpenAiServer::handle_gpu_profile(const http::Request& req,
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
}

}  // namespace locus::server
