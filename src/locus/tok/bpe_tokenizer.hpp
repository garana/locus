#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::tok {

/**
 * Byte-level BPE tokenizer (GPT-2 family), as used by Llama-3,
 * DeepSeek, Qwen, and most non-SPM GGUF models
 * (`tokenizer.ggml.model` "gpt2", "whitespace" or "gemma4").
 *
 * Pipeline: special-token split -> pretokenize (a hand-rolled
 * scanner equivalent to the model's split regex) -> GPT-2
 * byte-to-unicode mapping -> lowest-rank-first pair merging over
 * `tokenizer.ggml.merges` -> vocab lookup.
 *
 * Letters, numbers, spaces and case come from llama.cpp's Unicode
 * table (third_party/llama/unicode-data.cpp), as llama.cpp's splits
 * use them. Golden-tested against the HF tokenizer and llama.cpp (see
 * tests).
 *
 * A few pre names (gemma4, mmbert, soprano, whitespace, ...) have no
 * byte map: their merges run on the raw UTF-8 codepoints, and a
 * symbol that is not in the vocab becomes "<0xXX>" byte tokens.
 */
class BpeTokenizer final : public Tokenizer {
  public:
    /** When a U+2581 goes before a word (SPM-style BPE, metaspace). */
    enum class Prepend { kNever, kFirst, kAlways };

    /** Vocabulary, merge rules, and special-token config. */
    struct Config {
        std::vector<std::string> tokens;
        /** TokenType per token; same length as tokens. */
        std::vector<std::int32_t> types;
        /** Merge rules "left right", rank = index. */
        std::vector<std::string> merges;
        /** Pretokenizer id from tokenizer.ggml.pre. */
        std::string pre = "gpt-2";
        TokenId bos = 0;
        TokenId eos = 0;
        bool add_bos = true;
        /** GPT-2 byte map; false: merges on raw UTF-8 codepoints. */
        bool byte_level = true;
        /** ' ' becomes U+2581 before the split, and back on decode. */
        bool escape_ws = false;
        /** kFirst: a U+2581 before the text; kAlways: before each word,
         *  and each U+2581 starts a word. */
        Prepend prepend = Prepend::kNever;
        /** tokenizer.ggml.model "whitespace": whitespace is dropped
         *  and cuts the text into segments. */
        bool ws_model = false;
        /** ws_model only: lowercase each codepoint. */
        bool lowercase = false;
        /** Raw mode: a symbol not in the vocab becomes this token
         *  (soprano); -1 gives the "<0xXX>" byte tokens. */
        TokenId unk = -1;
    };

    /** @throws std::invalid_argument on inconsistent config. */
    explicit BpeTokenizer(Config config);

    /** @throws gguf::Error if required metadata is missing. */
    static BpeTokenizer from_gguf(const gguf::GgufFile& g);

    std::vector<TokenId> encode(std::string_view text,
                                bool add_bos) const override;
    std::vector<TokenId> encode_literal(
        std::string_view text, bool add_bos,
        std::span<const TextRange> literal,
        bool user_defined = false) const override;
    std::string decode(std::span<const TokenId> ids) const override;
    std::string_view piece(TokenId id) const override;

    std::size_t vocab_size() const override {
        return cfg_.tokens.size();
    }
    TokenId bos_id() const override { return cfg_.bos; }
    TokenId eos_id() const override { return cfg_.eos; }

  private:
    /** The merges on one word: GPT-2 byte symbols, or in raw mode
     *  one symbol per UTF-8 codepoint. */
    void bpe_word(std::string_view word,
                  std::vector<TokenId>& out) const;
    /**
     * One text segment between specials: escape, prepend, the
     * whitespace model's cut, the split, then bpe_word.
     * @param first The segment starts the text (no special before).
     */
    void encode_segment(std::string_view seg, bool first,
                        std::vector<TokenId>& out) const;

    TokenType type_of(TokenId id) const {
        return static_cast<TokenType>(
            cfg_.types[static_cast<std::size_t>(id)]);
    }

    Config cfg_;
    /** Set from cfg_.pre: take a whole-token piece with no merges. */
    bool ignore_merges_ = false;
    /** Raw gemma4 and mmbert: a newline-only word that is a token is
     *  that token. */
    bool newline_token_ = false;
    std::unordered_map<std::string_view, TokenId> token_to_id_;
    /** "left\x01right" -> rank. */
    std::unordered_map<std::string, std::uint32_t> merge_rank_;
    /** Special (control/user-defined) pieces, longest first. */
    std::vector<std::pair<std::string_view, TokenId>> specials_;
};

}  // namespace locus::tok
