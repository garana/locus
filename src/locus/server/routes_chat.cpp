// The chat routes of OpenAiServer (i#1761): POST /v1/chat/completions,
// /v1/completions, /v1/messages, /v1/responses and /v1/guard/{api}.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "json.hpp"
#include "locus/http/json_body.hpp"
#include "locus/server/request_checks.hpp"
#include "locus/server/responses.hpp"
#include "locus/server/route_helpers.hpp"
#include "locus/server/server.hpp"
#include "locus/server/tools.hpp"
#include "locus/tok/utf8_carry.hpp"

namespace locus::server {

using nlohmann::json;

namespace {

/** @returns g without its last token when that one ended the reply (an
 *  EOG id, i#1955), so no end token's text reaches the reply, as the
 *  stream loops skip it. */
std::span<const tok::TokenId> before_eog(const tok::Tokenizer& t,
                                         const std::vector<tok::TokenId>& g) {
    std::span<const tok::TokenId> s(g);
    if (!s.empty() && t.is_eog(s.back())) {
        s = s.first(s.size() - 1);
    }
    return s;
}

}  // namespace

chat::RenderOptions OpenAiServer::harmony_render_options(
    const json& body) const {
    chat::RenderOptions o;
    if (!harmony_chat() || !body.is_object()) {
        return o;
    }
    // Chat Completions: reasoning_effort; Responses: reasoning.effort.
    const json* ep = nullptr;
    if (body.contains("reasoning_effort")) {
        ep = &body["reasoning_effort"];
    } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
               body["reasoning"].contains("effort")) {
        ep = &body["reasoning"]["effort"];
    }
    if (ep == nullptr) {
        return o;
    }
    const json& e = *ep;
    if (!e.is_string() || (e != "low" && e != "medium" && e != "high")) {
        throw std::invalid_argument(
            "reasoning_effort must be \"low\", \"medium\" or \"high\"");
    }
    o.reasoning_effort = e.get<std::string>();
    return o;
}

void OpenAiServer::refuse_harmony_grammar(const OutputGrammar& g) const {
    if (harmony_chat() && g) {
        throw std::invalid_argument(
            "an output format (response_format, text.format, "
            "output_config.format or output_format) is not supported "
            "with the harmony chat format yet");
    }
}

std::string OpenAiServer::reply_text(std::span<const tok::TokenId> ids,
                                     std::string* reasoning) const {
    if (!harmony_) {
        return tok_.decode(ids);
    }
    chat::HarmonyReply hr = *harmony_;
    std::vector<tok::TokenId> r, c;
    hr.split(ids, r, c);
    if (reasoning != nullptr) {
        *reasoning = tok_.decode(r);
    }
    return tok_.decode(c);
}

// Both endpoints share one implementation; `chat` only changes
// how the prompt is built and how the response is shaped. Auth runs
// in the head stage; ctx.identity carries the authenticated id here.
void OpenAiServer::handle_completions(const http::Request& req,
                                      http::ServerResponse& res,
                                      const http::RequestContext& ctx,
                                      bool chat) {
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
    model::SamplingParams sampling;
    std::uint64_t seed = 0;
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
            if (harmony_chat() && (!tools.empty() || tool_history)) {
                throw std::invalid_argument(
                    "tools are not supported with the harmony chat "
                    "format yet");
            }
            if (!tools.empty()) {
                msgs.insert(msgs.begin(),
                            {"system",
                             render_tools_system(tools) +
                                 (tool_history ? kToolResultNote : "")});
            }
            prompt = opt_.chat_template.render(msgs, true,
                                               harmony_render_options(body));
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
            // A raw prompt may open the final channel itself, so only a
            // chat is refused.
            if (chat) refuse_harmony_grammar(grammar);
        }
        lp = read_logprobs(body, chat);
        // In the try: a number past the float range is a 400.
        std::tie(sampling, seed) = parse_sampling(body);
    } catch (const std::exception& e) {
        res.status = 400;
        res.set_content(make_error(e.what()).dump(-1, ' ', false, kLossy),
                        "application/json");
        return;
    }
    if (vision) {
        guard_turns = vision_turns(*vision);
    }
    if (const auto flagged =
            guard_flags(guard_turns, cache_scope(ctx.identity))) {
        set_guard_error(res, flagged->first, flagged->second, false);
        return;
    }
    if (vision) {
        vision_chat(false, *vision, res, ctx);
        return;
    }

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
        std::move(constraint), lp, cache_scope(ctx.identity));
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
        // harmony (gpt-oss): the final channel is the answer, the
        // others are reasoning.
        std::string reasoning;
        const auto body_ids = before_eog(tok_, v.generated);
        const std::string text = chat ? reply_text(body_ids, &reasoning)
                                      : tok_.decode(body_ids);
        const bool hit_eos =
            !v.generated.empty() &&
            tok_.is_eog(v.generated.back());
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
            if (!reasoning.empty()) {
                choice["message"]["reasoning_content"] = reasoning;
            }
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
    // Holds a character split across tokens (i#1744).
    auto carry = std::make_shared<tok::Utf8Carry>();
    auto tools_sp =
        std::make_shared<std::vector<ToolSpec>>(std::move(tools));
    const bool buffer_tools = chat && !tools_sp->empty();
    // harmony (gpt-oss): the reply's channels split by token, with the
    // reasoning streamed as reasoning_content deltas.
    std::shared_ptr<chat::HarmonyReply> hr_sp;
    auto think_carry = std::make_shared<tok::Utf8Carry>();
    if (harmony_ && chat) {
        hr_sp = std::make_shared<chat::HarmonyReply>(*harmony_);
    }
    gr.step =
        [this, id, chat, rid, sse_object, state, carry, tools_sp,
         buffer_tools, hr_sp, think_carry](const EngineLoop::View& v,
                                           std::string& payload) {
            const auto emit = [&](const std::string& piece,
                                  const char* key = "content") {
                if (piece.empty()) {
                    return;
                }
                json delta = chat ? json{{"index", 0},
                                         {"delta",
                                          {{key, piece}}}}
                                  : json{{"index", 0},
                                         {"text", piece}};
                json chunk{{"id", rid},
                           {"object", sse_object},
                           {"choices", json::array({delta})}};
                payload += "data: " +
                           chunk.dump(-1, ' ', false, kLossy) +
                           "\n\n";
            };
            if (!buffer_tools) {
                for (std::size_t i = *state;
                     i < v.generated.size(); ++i) {
                    const tok::TokenId t = v.generated[i];
                    if (tok_.is_eog(t)) {
                        continue;
                    }
                    using Part = chat::HarmonyReply::Part;
                    const Part part = hr_sp ? hr_sp->push(t) : Part::kContent;
                    if (part == Part::kContent) {
                        emit(carry->push(tok_.decode({&t, 1})));
                    } else if (part == Part::kReasoning) {
                        emit(think_carry->push(tok_.decode({&t, 1})),
                             "reasoning_content");
                    }
                }
                // Any end (a cancel too) sends what is held.
                if (engine::is_terminal(v.status)) {
                    emit(think_carry->flush(), "reasoning_content");
                    emit(carry->flush());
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
                        tok_.is_eog(v.generated.back());
                    const std::string text =
                        tok_.decode(before_eog(tok_, v.generated));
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
                        tok_.is_eog(v.generated.back());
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
}

// Anthropic Messages API (POST /v1/messages): same engine, its
// own request/response shape and SSE event sequence, so Claude
// Code and the Anthropic SDK can target locus directly.
void OpenAiServer::handle_messages(const http::Request& req,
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
            OutputGrammar grammar = output_grammar(body, req.body);
            refuse_harmony_grammar(grammar);
            constraint = output_constraint(std::move(grammar));
            bool tool_history = false;
            auto msgs = parse_anthropic_messages(body, &tool_history);
            guard_turns = msgs;
            tools = parse_tools(body, /*anthropic=*/true);
            if (harmony_chat() && (!tools.empty() || tool_history)) {
                throw std::invalid_argument(
                    "tools are not supported with the harmony chat "
                    "format yet");
            }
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
    if (const auto flagged =
            guard_flags(guard_turns, cache_scope(ctx.identity))) {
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
                     std::move(constraint), {},
                     cache_scope(ctx.identity));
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
        const std::string text = reply_text(before_eog(tok_, v.generated));
        const bool hit_eos =
            !v.generated.empty() &&
            tok_.is_eog(v.generated.back());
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
        // Holds a character split across tokens (i#1744).
        tok::Utf8Carry carry;
        // harmony (gpt-oss): only the final channel streams.
        std::optional<chat::HarmonyReply> hr;
    };
    auto st = std::make_shared<St>();
    st->hr = harmony_;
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
                const auto emit = [&](const std::string& text) {
                    if (text.empty()) {
                        return;
                    }
                    payload +=
                        "event: content_block_delta\ndata: " +
                        json{{"type", "content_block_delta"},
                             {"index", 0},
                             {"delta",
                              {{"type", "text_delta"},
                               {"text", text}}}}
                            .dump(-1, ' ', false, kLossy) +
                        "\n\n";
                };
                for (std::size_t i = st->emitted;
                     i < v.generated.size(); ++i) {
                    const tok::TokenId t = v.generated[i];
                    if (tok_.is_eog(t) ||
                        (st->hr && st->hr->push(t) !=
                                       chat::HarmonyReply::Part::kContent)) {
                        continue;
                    }
                    emit(st->carry.push(tok_.decode({&t, 1})));
                }
                // Any end (a cancel too) sends what is held.
                if (engine::is_terminal(v.status)) {
                    emit(st->carry.flush());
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
                    tok_.is_eog(v.generated.back());
                std::string stop_reason =
                    hit_eos ? "end_turn" : "max_tokens";
                if (buffer_tools) {
                    // Emit the deferred block now that the type
                    // is known: tool_use if the buffered text
                    // parsed as a call, else a text block.
                    const std::string text =
                        tok_.decode(before_eog(tok_, v.generated));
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
}

// OpenAI Responses API (POST /v1/responses), stateless (i#279):
// OpenAI Codex speaks only this. The request becomes chat messages
// (responses.hpp); the reply is one output item, a message or a
// function call. With tools offered the text is buffered until the
// end, as on the chat path, so a tool call never streams as text.
void OpenAiServer::handle_responses(const http::Request& req,
                                    http::ServerResponse& res,
                                    const http::RequestContext& ctx) {
    auth_event("create", "responses", ctx.identity);
    json body;
    ResponsesRequest rq;
    OutputGrammar grammar;  // text.format
    model::SamplingParams sampling;
    std::uint64_t seed = 0;
    chat::RenderOptions render_opt;
    try {
        body = http::parse_json(req.body);
        rq = parse_responses_request(body);
        if (harmony_chat() && (!rq.tools.empty() || rq.tool_history)) {
            throw std::invalid_argument(
                "tools are not supported with the harmony chat "
                "format yet");
        }
        render_opt = harmony_render_options(body);
        grammar = output_grammar(body, req.body);
        refuse_harmony_grammar(grammar);
        // In the try: a number past the float range is a 400.
        std::tie(sampling, seed) = parse_sampling(body);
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
    if (const auto flagged =
            guard_flags(rq.messages, cache_scope(ctx.identity))) {
        set_guard_error(res, flagged->first, flagged->second, false);
        return;
    }
    const auto prompt =
        opt_.chat_template.render(rq.messages, true, render_opt);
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
        output_constraint(std::move(grammar)), {},
        cache_scope(ctx.identity));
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
                             tok_.is_eog(v.generated.back());
        r->text = reply_text(before_eog(tok_, v.generated));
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
        // Holds a character split across tokens (i#1744).
        tok::Utf8Carry carry;
        // harmony (gpt-oss): only the final channel streams.
        std::optional<chat::HarmonyReply> hr;
    };
    auto st = std::make_shared<St>();
    st->hr = harmony_;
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
                if (tok_.is_eog(t)) continue;
                if (st->hr && st->hr->push(t) !=
                                  chat::HarmonyReply::Part::kContent) {
                    continue;
                }
                if (!st->opened) {
                    payload += st->sse.message_open(*r);
                    st->opened = true;
                }
                const std::string text =
                    st->carry.push(tok_.decode({&t, 1}));
                if (!text.empty()) {
                    payload += st->sse.text_delta(*r, text);
                }
            }
            // Any end (a cancel too) sends what is held.
            if (engine::is_terminal(v.status) && !st->carry.empty()) {
                payload += st->sse.text_delta(*r, st->carry.flush());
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
}

// POST /v1/guard/{api} (i#1161): the verdict of this instance's
// guards on that API's request body, for a locus-router that checks
// requests before routing them. The body is the client's, parsed
// as its own endpoint parses it, so the guards judge the same
// turns. 200 {"allow": true}, or exactly the 400 / 500 that
// endpoint gives a flagged or failed request, which the router
// relays as is.
void OpenAiServer::handle_guard(const http::Request& req,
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
    if (const auto flagged =
            guard_flags(turns, cache_scope(ctx.identity))) {
        set_guard_error(res, flagged->first, flagged->second, anthropic);
        return;
    }
    res.set_content(R"({"allow":true})", "application/json");
}

}  // namespace locus::server
