// The audio routes of OpenAiServer (i#1761): POST /v1/audio/speech.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"
#include "locus/audio/snac.hpp"
#include "locus/audio/wav.hpp"
#include "locus/http/json_body.hpp"
#include "locus/model/codec.hpp"
#include "locus/model/sampling.hpp"
#include "locus/server/request_checks.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/server.hpp"

namespace locus::server {

using nlohmann::json;

// POST /v1/audio/speech (OpenAI shape): text -> Orpheus tokens ->
// SNAC waveform. 503 unless --audio-decoder loaded a decoder AND the
// model is an Orpheus-TTS checkpoint (audio_band_base_ >= 0). The
// decode is serialized on a dedicated cache, like embeddings.
void OpenAiServer::handle_audio(const http::Request& req,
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
        sp.temperature =
            checked_float(num("temperature", 0.6), "temperature");
        sp.top_p = checked_float(num("top_p", 0.8), "top_p");
        sp.repeat_penalty = checked_float(
            num("repetition_penalty", 1.3), "repetition_penalty");
        // Penalize over the whole history (prompt + generated),
        // as HF/vLLM repetition_penalty does, not a 64 window.
        sp.repeat_last_n = UINT32_MAX;
        if (sp.temperature < 0.0f || sp.top_p <= 0.0f ||
            sp.top_p > 1.0f || sp.repeat_penalty <= 0.0f) {
            throw std::invalid_argument(
                "need temperature >= 0, 0 < top_p <= 1, "
                "repetition_penalty > 0");
        }
        // The prompt and one frame (7 audio tokens) must fit the
        // audio cache, checked before the stream header or any
        // prefill (i#1754: a prompt that did not fit was a 200
        // with no audio, after prefilling a whole context). The
        // audio budget is clamped to the room left, in whole
        // frames, so a long max_tokens ends at a frame edge.
        constexpr std::uint32_t kFrame = 7;
        const std::uint32_t room = model_.cache_tokens();
        if (ids.size() + kFrame > room) {
            throw std::invalid_argument(
                "speech input is " + std::to_string(ids.size()) +
                " tokens; the audio cache holds " +
                std::to_string(room) +
                " with room for one frame of audio");
        }
        const auto room_frames = static_cast<std::uint32_t>(
            (room - ids.size()) / kFrame * kFrame);
        const std::uint32_t cap = std::min(
            read_count(body, "max_tokens", opt_.audio_max_tokens,
                       opt_.audio_max_tokens),
            room_frames);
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
            /** false when the prompt did not fit the cache
             *  (only the prefill sets it; a cache that fills
             *  during generation ends the audio as a length
             *  stop, i#1754). */
            bool ok = true;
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
            r.ok = ok;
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
                        const Run sr = run(
                            rng, sampler,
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
                        if (!sr.ok) {
                            // The head is out: end the transfer
                            // truncated, logged (i#1754, i#980).
                            throw std::runtime_error(
                                "speech prompt did not fit the "
                                "audio cache");
                        }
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
        if (!r.ok) {
            // The pre-check makes this rare; still never a 200
            // with no audio (i#1754).
            throw std::runtime_error(
                "speech prompt did not fit the audio cache");
        }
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
}

}  // namespace locus::server
