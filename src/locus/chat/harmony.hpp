#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "locus/tok/tokenizer.hpp"

namespace locus::chat {

/**
 * Splits a harmony reply (gpt-oss) into its parts, one generated token
 * at a time. A reply is a run of messages: a header (role and
 * "<|channel|>name", any order of tokens up to "<|message|>"), then
 * the message text up to "<|end|>" (another message follows after
 * "<|start|>") or "<|return|>" / "<|call|>" (the reply ends). The
 * prompt ends with "<|start|>assistant", so the reply opens inside a
 * header. Text of the "final" channel is the answer; text of the
 * other channels ("analysis", "commentary") is reasoning. The marker
 * tokens are control tokens, which decode to nothing, so the split has
 * to work on token ids.
 */
class HarmonyReply {
  public:
    /** Which part of the reply a token is. */
    enum class Part {
        kNone,       ///< a marker or header token
        kReasoning,  ///< text of an analysis or commentary message
        kContent,    ///< text of a final message
    };

    /**
     * @param t The model's tokenizer.
     * @returns A splitter, or nullopt when the vocab lacks one of the
     *     harmony markers as a single token.
     */
    static std::optional<HarmonyReply> from(const tok::Tokenizer& t);

    /**
     * Takes the next generated token.
     *
     * @param id The token.
     * @returns The part it belongs to.
     */
    Part push(tok::TokenId id);

    /** @returns Whether a "<|return|>" or "<|call|>" ended the reply. */
    bool done() const { return done_; }

    /** @returns Whether the reply opened a final message. */
    bool saw_final() const { return saw_final_; }

    /**
     * Splits a whole reply.
     *
     * @param ids The generated tokens.
     * @param reasoning Out: the reasoning tokens.
     * @param content Out: the answer tokens.
     */
    void split(std::span<const tok::TokenId> ids,
               std::vector<tok::TokenId>& reasoning,
               std::vector<tok::TokenId>& content);

  private:
    HarmonyReply(const tok::Tokenizer& t) : tok_(&t) {}

    const tok::Tokenizer* tok_;
    tok::TokenId start_ = 0, channel_ = 0, message_ = 0, end_ = 0,
                 return_ = 0, call_ = 0;
    /** Inside a header: the tokens after <|channel|> name it. */
    bool in_header_ = true, in_channel_ = false;
    std::vector<tok::TokenId> channel_ids_;
    Part body_ = Part::kNone;
    bool done_ = false, saw_final_ = false;
};

}  // namespace locus::chat
