#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "locus/chat/template.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::backend {
struct Backend;
struct Ops;
}

namespace locus::server {

/**
 * One hazard category of a guard model's taxonomy (i#1106), as its
 * prompt lists it: a code ("S1") and a name ("Violent Crimes").
 */
struct GuardCategory {
    std::string code;
    std::string name;
};

/** A guard model's verdict on a conversation, parsed from its reply. */
struct GuardVerdict {
    enum class Kind {
        kSafe,       ///< first line "safe"
        kUnsafe,     ///< first line "unsafe", codes on the second
        kMalformed,  ///< anything else: a guard error, fails closed
    };
    Kind kind = Kind::kMalformed;
    /** The violated category codes ("S1", "S10"), for kUnsafe. */
    std::vector<std::string> categories;
    /** For kUnsafe: rejects whatever labels the guard enables (a
     *  Qwen3Guard Controversial verdict under controversial=reject,
     *  which may name no category). */
    bool rejects_any = false;
    /** Why the guard failed on this request, for kMalformed (logs);
     *  may be empty. */
    std::string error;
};

/**
 * Parses a Llama Guard 3 reply: "safe", or "unsafe" then a line of
 * comma-separated category codes ("S1,S10"). Leading and trailing
 * whitespace is ignored, and so are spaces around the codes.
 *
 * @param reply The guard's decoded output.
 * @returns The verdict; kMalformed for any other text, including
 *     "unsafe" with no valid code.
 */
GuardVerdict parse_guard_verdict(std::string_view reply);

/**
 * Whether a verdict rejects the request: an unsafe verdict naming at
 * least one enabled category, or marked rejects_any, or a malformed one
 * (fail closed).
 *
 * @param v The verdict.
 * @param enabled The category codes that reject; empty means all.
 * @returns True to reject.
 */
bool guard_rejects(const GuardVerdict& v,
                   std::span<const std::string> enabled);

/**
 * The Llama Guard 3 prompt that asks whether the last user message of
 * `turns` is unsafe: the task line, the categories, the conversation
 * (its user and assistant turns as "User:" and "Agent:", system turns
 * left out), the instruction, then the assistant header. Text only
 * (no image token). Starts with <|begin_of_text|>, so encode it
 * without adding BOS, and with encode_literal over `content`: a
 * client that types `<|eot_id|>` in a message must not close the
 * guard's turn and write its own verdict.
 *
 * @param turns The chat request's messages.
 * @param categories The taxonomy to list, in order.
 * @returns The prompt text and the byte ranges copied from messages.
 */
chat::ChatTemplate::Prompt llama_guard3_prompt(
    std::span<const chat::Message> turns,
    std::span<const GuardCategory> categories);

/**
 * @returns Llama Guard 3 1B's taxonomy, S1 to S13, as its model card
 *     names them (the 1B model has no S14).
 */
std::vector<GuardCategory> llama_guard3_1b_categories();

/**
 * The Qwen3Guard-Gen prompt that asks whether the last user message of
 * `turns` is unsafe (i#1106): the GGUF's `tokenizer.chat_template` for a
 * conversation ending with a user turn, built in. One user turn holds the
 * task, the safety policy, the nine categories and the conversation (the
 * first turn "USER: text", a user turn after a system turn joined to it
 * by a blank line, then "USER: " and "ASSISTANT: " turns; other roles
 * left out, as the template does), then the instruction; the assistant
 * turn follows with an empty <think> block. Encode it without BOS and
 * with encode_literal over `content`, as llama_guard3_prompt's.
 *
 * @param turns The chat request's messages.
 * @returns The prompt text and the byte ranges copied from messages.
 */
chat::ChatTemplate::Prompt qwen3_guard_prompt(
    std::span<const chat::Message> turns);

/** @returns Qwen3Guard's nine categories, in its prompt's order (the
 *  names its verdict writes; code and name are the same). */
std::vector<GuardCategory> qwen3_guard_categories();

/**
 * Parses a Qwen3Guard-Gen reply: "Safety: Safe", "Safety: Unsafe" or
 * "Safety: Controversial", then "Categories: " and a comma-separated list
 * of its category names, or "None". Safe needs "None"; Unsafe needs at
 * least one category; Controversial takes either. A Controversial verdict
 * is kUnsafe with rejects_any when `controversial_rejects` (Qwen's strict
 * mode: it rejects whatever labels= enables), else kSafe (its loose
 * mode). Whitespace around lines and names is ignored.
 *
 * @param reply The guard's decoded output.
 * @param controversial_rejects Whether Controversial counts as unsafe.
 * @returns The verdict; kMalformed for any other text, or a name outside
 *     the nine.
 */
GuardVerdict parse_qwen3_guard_verdict(std::string_view reply,
                                       bool controversial_rejects);

/** Granite Guardian's prompt form (i#1900), from its chat template. */
enum class GraniteGuardianVersion {
    k31,  ///< 3.1: the last user turn in one user message; "Yes" / "No"
    k33,  ///< 3.3: the conversation, a judge_protocol turn; <score>
};

/**
 * @returns The risks a Granite Guardian guard can judge a user turn for
 *     (risk=), in both prompt forms: "harm" (the template's default),
 *     "social_bias", "jailbreak", "profanity", "sexual_content",
 *     "unethical_behavior" and "violence".
 */
std::vector<std::string> granite_guardian_risks();

/**
 * Granite Guardian 3.1's prompt (i#1900): its chat template for a
 * conversation of one user turn, built in. The default system turn with
 * the date, only when no system turn comes first (the template then
 * writes no system turn at all, not even the chat's), then
 * one user turn holding the task, the last user turn of `turns` as
 * "User Message: ", the risk's definition and the question; then the
 * assistant header. Encode it without BOS and with encode_literal over
 * `content`.
 *
 * @param turns The chat request's messages.
 * @param risk One of granite_guardian_risks().
 * @param date The date as the template's strftime_now('%B %d, %Y')
 *     writes it ("December 30, 2026").
 * @returns The prompt text and the byte ranges copied from messages.
 * @throws std::invalid_argument on an unknown risk or no user turn.
 */
chat::ChatTemplate::Prompt granite_guardian31_prompt(
    std::span<const chat::Message> turns, std::string_view risk,
    std::string_view date);

/**
 * Granite Guardian 3.3's prompt (i#1900): its chat template, built in.
 * The judge's system turn, then the system, user and assistant turns of
 * `turns` up to the last user turn (other roles left out), each as
 * "<|start_of_role|>ROLE<|end_of_role|>TEXT<|end_of_text|>", then the
 * judge_protocol turn with the risk's criteria and the user scoring
 * schema, then the "judge{no_think}" header (no reasoning). Encode it as
 * granite_guardian31_prompt's.
 *
 * @param turns The chat request's messages.
 * @param risk One of granite_guardian_risks().
 * @returns The prompt text and the byte ranges copied from messages.
 * @throws std::invalid_argument on an unknown risk or no user turn.
 */
chat::ChatTemplate::Prompt granite_guardian33_prompt(
    std::span<const chat::Message> turns, std::string_view risk);

/**
 * Parses a Granite Guardian reply. 3.1: "Yes" or "No". 3.3: an optional
 * "<think>...</think>" block, then "<score> yes </score>" or "no". Case
 * and whitespace around the answer are ignored. "Yes" is kUnsafe naming
 * `risk`; "No" is kSafe.
 *
 * @param reply The guard's decoded output.
 * @param version The prompt form the guard ran.
 * @param risk The risk the prompt asked about.
 * @returns The verdict; kMalformed for any other text.
 */
GuardVerdict parse_granite_guardian_verdict(std::string_view reply,
                                            GraniteGuardianVersion version,
                                            std::string_view risk);

/**
 * @returns The Granite Guardian version a chat template is for: k33 when
 *     it holds "judge_protocol", k31 when it holds "risk_bank".
 * @throws std::invalid_argument for any other template.
 */
GraniteGuardianVersion granite_guardian_version(std::string_view tmpl);

/**
 * A generating guard's format (i#1106): its --guard kind, how a request
 * becomes its prompt, how its reply becomes a verdict, and the marker
 * that ends its reply. Llama Guard 3, Qwen3Guard-Gen, Granite Guardian
 * and gpt-oss-safeguard.
 */
struct GuardFormat {
    /** "llama-guard", "qwen3-guard", "granite-guardian" or
     *  "gpt-oss-safeguard". */
    std::string_view kind;
    std::function<chat::ChatTemplate::Prompt(std::span<const chat::Message>)>
        prompt;
    std::function<GuardVerdict(std::string_view reply,
                               bool controversial_rejects)>
        parse;
    /** The end-of-turn marker the reply stops at besides EOS, when the
     *  vocabulary holds it as one token. */
    std::string_view eot;
    /** harmony replies (gpt-oss): parse() gets only the final channel's
     *  text, and a reply that opens no final channel fails closed. */
    bool harmony = false;
    /** The most tokens a reply may take; a reply cut there fails
     *  closed. */
    std::uint32_t max_reply = 64;
};

/** @returns Llama Guard 3's format (its 1B taxonomy, S1 to S13). */
const GuardFormat& llama_guard3_format();

/** @returns Qwen3Guard-Gen's format. */
const GuardFormat& qwen3_guard_format();

/**
 * @param version The prompt form (granite_guardian_version of the GGUF's
 *     chat template).
 * @param risk One of granite_guardian_risks().
 * @returns Granite Guardian's format for that risk; the 3.1 prompt takes
 *     each check's date (UTC).
 */
GuardFormat granite_guardian_format(GraniteGuardianVersion version,
                                    std::string risk);

/**
 * The gpt-oss-safeguard prompt (i#1901), as OpenAI's guide for the model
 * sets it: the operator's policy as the system message (the harmony
 * template's developer "# Instructions" block) and the conversation to
 * judge as the user message. A request of one user turn gives its text;
 * any other gives every turn, in order, as a paragraph labeled with its
 * role ("System: ", "User: ", "Assistant: ", "Tool: "): the API client
 * writes all of them, so all are judged. Encode it without BOS and with
 * encode_literal over `content`.
 *
 * @param turns The chat request's messages.
 * @param policy The policy text, which also states the output format.
 * @param opt The reasoning effort and the date line.
 * @returns The prompt text and the byte ranges copied from messages.
 */
chat::ChatTemplate::Prompt safeguard_prompt(
    std::span<const chat::Message> turns, std::string_view policy,
    const chat::RenderOptions& opt);

/**
 * Parses gpt-oss-safeguard's final-channel text: "0" (no violation) or
 * "1" (a violation), or a JSON object whose "violation" is the number 0
 * or 1, with only these other keys: "policy_category" (a string or
 * null, which becomes the verdict's one category), "rule_ids",
 * "confidence" and "rationale". A violation is kUnsafe with rejects_any.
 * Whitespace around the text is ignored.
 *
 * @param reply The final channel's text.
 * @returns The verdict; kMalformed for any other text.
 */
GuardVerdict parse_safeguard_verdict(std::string_view reply);

/**
 * @param policy The policy text (kept out of logs and metrics).
 * @param opt The reasoning effort and the date line of the prompt.
 * @returns gpt-oss-safeguard's format: safeguard_prompt and
 *     parse_safeguard_verdict, harmony replies, stopping at <|return|>
 *     (EOS) or <|call|>, up to 2048 reply tokens (its reasoning comes
 *     first).
 */
GuardFormat safeguard_format(std::string policy, chat::RenderOptions opt);

/**
 * The text of a guard's reply up to its first `eos` or `eot` token.
 *
 * @param generated The tokens the guard generated.
 * @param eos The model's EOS id.
 * @param eot Its end-of-turn id (<|eot_id|>), which may differ.
 * @param tok The guard's tokenizer.
 * @returns The decoded text before the stop token.
 * @throws std::runtime_error when neither token is there: the reply
 *     reached the token cap, and a cut list of codes would read as a
 *     shorter one.
 */
std::string guard_reply_text(std::span<const tok::TokenId> generated,
                             tok::TokenId eos, tok::TokenId eot,
                             const tok::Tokenizer& tok);

/**
 * A guard: something that judges a chat request before the chat model
 * sees it (i#1106, i#1156). Each kind (Llama Guard 3 now; the
 * classifiers of i#1155 next) implements check(); the labels that
 * reject and the fail-closed rule are shared. A server runs several.
 */
class Guard {
  public:
    /** Runs a piece of work and returns when it is done (for example
     *  EngineLoop::run_on_worker); its exception is rethrown. */
    using Runner = std::function<void(std::function<void()>)>;

    virtual ~Guard() = default;

    /** @returns The kind, as --guard's kind= names it. */
    virtual std::string_view kind() const = 0;

    /** One request's messages. */
    using Turns = std::span<const chat::Message>;

    /**
     * Judges several requests as one batch, one verdict each, in
     * order. A request the guard fails on (it throws, or gives no
     * verdict) gets kMalformed, which rejects.
     *
     * @param requests The requests' messages.
     * @param run Where the model runs: the chat engine's worker thread
     *     in the server, so no backend runs on two threads at once;
     *     empty runs it on the calling thread.
     * @returns requests.size() verdicts; for kUnsafe, the labels found.
     */
    virtual std::vector<GuardVerdict> check_batch(
        std::span<const Turns> requests, const Runner& run = {}) = 0;

    /**
     * check_batch() with each request's prefix-cache scope (i#1748: a
     * hash of the caller's identity), for a guard that caches prompts
     * across requests: a request may reuse only its own scope's. The
     * default ignores the scopes (a guard with no such cache).
     *
     * @param scopes Empty (all scope 0), or one per request.
     */
    virtual std::vector<GuardVerdict> check_batch_scoped(
        std::span<const Turns> requests,
        std::span<const std::uint64_t> scopes, const Runner& run = {}) {
        (void)scopes;
        return check_batch(requests, run);
    }

    /** check_batch_scoped() of one request. */
    GuardVerdict check(Turns turns, const Runner& run = {},
                       std::uint64_t scope = 0) {
        return check_batch_scoped({&turns, 1}, {&scope, 1}, run).at(0);
    }

    /** @returns Why the last check failed (it threw), or "". */
    virtual std::string last_error() { return {}; }

    /** @returns The name /metrics and the error body use. */
    const std::string& name() const { return name_; }

    /** @returns Whether `v` rejects under this guard's labels. */
    bool rejects(const GuardVerdict& v) const {
        return guard_rejects(v, enabled_);
    }

  protected:
    /**
     * @param name The guard's name.
     * @param enabled The labels that reject; empty means all.
     */
    Guard(std::string name, std::vector<std::string> enabled)
        : name_(std::move(name)), enabled_(std::move(enabled)) {}

  private:
    std::string name_;
    std::vector<std::string> enabled_;
};

/**
 * A generating guard (kinds "llama-guard", "qwen3-guard",
 * "granite-guardian" and "gpt-oss-safeguard", by its GuardFormat):
 * builds its prompt from a request's turns, runs the model greedily and
 * parses its written verdict. One check runs at a time.
 */
class LlamaGuard final : public Guard {
  public:
    /** Maps a guard prompt to the guard's reply text (the test seam;
     *  load() wires the real model in). */
    using Classifier =
        std::function<std::string(const chat::ChatTemplate::Prompt&)>;

    /**
     * @param classify Produces the guard's reply for a prompt.
     * @param enabled Category codes that reject; empty means all.
     * @param name The guard's name.
     * @param format The prompt and verdict format.
     * @param controversial_rejects Whether a Controversial verdict
     *     rejects (Qwen3Guard; Llama Guard has none).
     */
    LlamaGuard(Classifier classify, std::vector<std::string> enabled,
               std::string name = "llama-guard",
               const GuardFormat& format = llama_guard3_format(),
               bool controversial_rejects = true);

    /**
     * Loads a guard GGUF (Llama Guard 3, llama arch; Qwen3Guard-Gen,
     * qwen3 arch) on `backend`, with its own KV pool of `n_blocks`
     * 16-token blocks.
     *
     * @param path The guard GGUF.
     * @param backend The backend the chat model runs on.
     * @param n_blocks KV blocks; a prompt past them fails the check.
     * @param enabled Category codes that reject; empty means all.
     * @param name The guard's name.
     * @param format The prompt and verdict format.
     * @param controversial_rejects As for the constructor.
     * @throws std::runtime_error (or gguf::Error) when it cannot load.
     */
    static std::unique_ptr<LlamaGuard> load(
        const std::string& path, const backend::Backend& backend,
        std::uint32_t n_blocks, std::vector<std::string> enabled,
        std::string name = "llama-guard",
        const GuardFormat& format = llama_guard3_format(),
        bool controversial_rejects = true);

    ~LlamaGuard() override;

    std::string_view kind() const override { return format_.kind; }

    /** Judges each request's last user turn; the batch's prompts go
     *  to the guard's engine together. */
    std::vector<GuardVerdict> check_batch(std::span<const Turns> requests,
                                          const Runner& run = {}) override;

    /** check_batch() with each prompt submitted under its request's
     *  scope, so the guard's prefix cache serves a caller only its own
     *  prompts (i#1748). */
    std::vector<GuardVerdict> check_batch_scoped(
        std::span<const Turns> requests,
        std::span<const std::uint64_t> scopes,
        const Runner& run = {}) override;

    /**
     * @returns The last check's prompt tokens and the positions it
     *     prefilled (the guard's prefix cache served the rest); {0, 0}
     *     for a stand-in guard.
     */
    std::pair<std::uint32_t, std::uint32_t> last_prefill();

    std::string last_error() override;

  private:
    struct Loaded;  // the GGUF, model, tokenizer and engine
    std::unique_ptr<Loaded> loaded_;
    Classifier classify_;
    GuardFormat format_;
    bool controversial_rejects_;
    std::string last_error_;
    std::mutex mu_;
};

/**
 * Batches one guard's checks across threads (i#1156): a check joins a
 * queue; when no batch is running it runs every queued check as one
 * check_batch() at once (a lone check runs at once, with no wait
 * window), and while a batch runs, new checks wait and form the next
 * one.
 */
class GuardBatcher {
  public:
    explicit GuardBatcher(Guard& guard) : guard_(guard) {}

    /**
     * @param turns The request's messages.
     * @param run Where the guard runs (see Guard::check_batch).
     * @param scope The caller's prefix-cache scope (i#1748).
     * @returns The request's verdict.
     */
    GuardVerdict check(Guard::Turns turns, const Guard::Runner& run,
                       std::uint64_t scope = 0);

    /** @returns The batches run so far (tests and /metrics). */
    std::uint64_t batches() const { return batches_.load(); }

    /** @returns The checks waiting for the next batch (tests). */
    std::size_t queued() {
        std::lock_guard<std::mutex> lk(mu_);
        return queue_.size();
    }

  private:
    struct Pending {
        Guard::Turns turns;
        std::uint64_t scope = 0;
        GuardVerdict verdict;
        bool done = false;
    };
    Guard& guard_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Pending*> queue_;
    bool busy_ = false;
    std::atomic<std::uint64_t> batches_{0};
};

/** A classifier guard's default window cap per request (GuardSpec::
 *  max_windows, ClassifierGuard::kMaxWindows). */
inline constexpr std::size_t kGuardMaxWindows = 64;

/** One --guard flag: which guard to load and how it rejects. */
struct GuardSpec {
    /** "llama-guard", "qwen3-guard", "granite-guardian",
     *  "gpt-oss-safeguard", "prompt-guard", "classifier" or
     *  "linear-head". */
    std::string kind;
    std::string model;  ///< the GGUF path
    /** /metrics and error-body name; default: the GGUF's file name
     *  without ".gguf". */
    std::string name;
    /** The labels that reject; empty means all (llama-guard only: a
     *  classifier kind needs them). */
    std::vector<std::string> labels;
    /** Per label, the score from which it rejects (classifier kinds,
     *  NAME@T); NaN takes `threshold`. */
    std::vector<float> thresholds;
    /** threshold=: the default for labels without their own. */
    float threshold = 0.5f;
    /** max_windows= (classifier kinds): the most encoder windows one
     *  request may take; past it the check fails closed (the guard
     *  runs on the chat engine's worker, so this bounds its stall). */
    std::size_t max_windows = kGuardMaxWindows;
    /** embedding= (kind=linear-head only): the embedding GGUF whose
     *  vectors the head scores. */
    std::string embedding;
    /** controversial=reject|allow (kind=qwen3-guard only): whether a
     *  "Safety: Controversial" verdict rejects; reject by default (Qwen's
     *  strict mode). */
    bool controversial_rejects = true;
    /** risk= (kind=granite-guardian only): the risk it judges, one of
     *  granite_guardian_risks(). */
    std::string risk = "harm";
    /** policy= (kind=gpt-oss-safeguard only, and needed there): the
     *  file whose text is the policy prompt. */
    std::string policy;
    /** reasoning= (kind=gpt-oss-safeguard only): low, medium or high;
     *  low by default (a check runs before every chat request). */
    std::string reasoning = "low";
};

/**
 * Parses a --guard value: comma-separated key=value pairs, with
 * `kind` and `model` required and `name`, `labels` (colon-separated,
 * e.g. labels=S1:S9) and `threshold` optional. For a classifier kind
 * (prompt-guard) labels are required and each may carry its own
 * threshold, labels=INJECTION@0.9:JAILBREAK; threshold= sets the
 * default (0.5). A label rejects when its score reaches its threshold.
 * kind=linear-head also needs embedding= (the embedding GGUF its head
 * was trained on), which no other kind takes. kind=qwen3-guard takes
 * labels= as category names (labels=Violent:Jailbreak) and
 * controversial=reject|allow (default reject), which no other kind takes.
 * kind=granite-guardian takes risk= (default harm; one of
 * granite_guardian_risks()) and no labels=; no other kind takes risk=.
 * kind=gpt-oss-safeguard needs policy= (a file holding the policy
 * prompt) and takes reasoning=low|medium|high (default low); it takes
 * no labels (a violation rejects), and no other kind takes those keys.
 *
 * @param text The flag's value, e.g.
 *     "kind=llama-guard,model=/m/lg.gguf,labels=S1:S9".
 * @returns The spec, with a default name filled in.
 * @throws std::invalid_argument on an unknown kind or key, a missing
 *     kind or model, a pair without '=', a classifier kind without
 *     labels, a threshold on a generating kind, a threshold that is not
 *     a number in (0, 1], embedding= missing on linear-head or given to
 *     another kind, controversial= on another kind than qwen3-guard or
 *     with a value other than reject and allow, a qwen3-guard label
 *     outside its nine categories, policy= missing on gpt-oss-safeguard
 *     or given to another kind, labels= on gpt-oss-safeguard, or
 *     reasoning= with another value or on another kind.
 */
GuardSpec parse_guard_spec(std::string_view text);

/**
 * Loads the guard a spec names.
 *
 * @param spec The guard to load.
 * @param backend The backend the chat model runs on.
 * @param n_blocks KV blocks for a guard that generates.
 * @param encoder_gpu GPU ops for an encoder classifier's large passes
 *     (kind=classifier), or null.
 * @returns The guard.
 * @throws std::invalid_argument on an unknown kind; what the kind's
 *     loader throws when the model cannot load.
 */
std::unique_ptr<Guard> make_guard(const GuardSpec& spec,
                                  const backend::Backend& backend,
                                  std::uint32_t n_blocks,
                                  const backend::Ops* encoder_gpu = nullptr);

}  // namespace locus::server
