#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "json.hpp"
#include "gguf_builder.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/tok/bpe_tokenizer.hpp"
#include "locus/tok/tokenizer.hpp"
#include "locus/tok/unicode.hpp"

using locus::tok::BpeTokenizer;
using locus::tok::TokenId;

namespace {

/** a/b/c with merges a+b -> ab, ab+c -> abc, plus specials. */
BpeTokenizer::Config tiny_vocab() {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"<s>", "</s>", "<|x|>", "a", "b", "c", "ab",
                  "abc"};
    cfg.types = {3, 3, 3, 1, 1, 1, 1, 1};
    cfg.merges = {"a b", "ab c"};
    cfg.bos = 0;
    cfg.eos = 1;
    return cfg;
}

/** GPT-2's byte to alphabet map, as UTF-8. */
std::string byte_map(std::string_view raw) {
    std::string out;
    for (char ch : raw) {
        const auto b = static_cast<unsigned char>(ch);
        std::uint32_t cp = b;
        if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
              b >= 174)) {
            // The other bytes take 256, 257, ... in byte order.
            std::uint32_t k = 0;
            for (unsigned x = 0; x < b; ++x) {
                if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) ||
                      x >= 174)) {
                    ++k;
                }
            }
            cp = 256 + k;
        }
        locus::tok::append_utf8(out, cp);
    }
    return out;
}

/**
 * The pieces that `pre` splits `text` into: a vocab where each
 * expected piece is a token that merges build one char at a time, so a
 * piece comes out whole only when the split keeps it whole. A last
 * merge joins each two neighbour pieces, so two pieces that the split
 * keeps in one come out as one token. A piece must not repeat its first
 * two bytes later on ("    ", two Katakana chars): the first merge then
 * applies twice, and the chain breaks, unless `extra` adds the merge
 * that joins the two halves ({"IMG", "IMG"}, in raw text).
 */
std::vector<std::string> split_pieces(
    const char* pre, std::string_view text,
    const std::vector<std::string>& want,
    const std::vector<std::pair<std::string, std::string>>& extra = {}) {
    BpeTokenizer::Config cfg;
    for (unsigned b = 0; b < 256; ++b) {
        cfg.tokens.push_back(byte_map(std::string(1, static_cast<char>(b))));
    }
    for (const std::string& p : want) {
        std::string left = byte_map(p.substr(0, 1));
        for (std::size_t i = 1; i < p.size(); ++i) {
            const std::string c = byte_map(p.substr(i, 1));
            cfg.merges.push_back(left + " " + c);
            left += c;
            cfg.tokens.push_back(left);
        }
    }
    for (std::size_t k = 0; k + 1 < want.size(); ++k) {
        const std::string a = byte_map(want[k]);
        const std::string b = byte_map(want[k + 1]);
        cfg.merges.push_back(a + " " + b);
        cfg.tokens.push_back(a + b);
    }
    for (const auto& [l, r] : extra) {
        cfg.merges.push_back(byte_map(l) + " " + byte_map(r));
    }
    cfg.pre = pre;
    const BpeTokenizer tok(std::move(cfg));
    std::vector<std::string> out;
    for (TokenId id : tok.encode(text, false)) {
        const TokenId one[] = {id};
        out.push_back(tok.decode(one));
    }
    return out;
}

std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) +
           "/tests/models/llama-3.2-1b-q8_0.gguf";
}

}  // namespace

TEST_CASE("bpe merges by rank", "[tok]") {
    BpeTokenizer tok(tiny_vocab());

    REQUIRE(tok.encode("abc", false) ==
            std::vector<TokenId>{7});
    REQUIRE(tok.encode("abcb", false) ==
            std::vector<TokenId>{7, 4});
    REQUIRE(tok.encode("ba", false) ==
            std::vector<TokenId>{4, 3});  // no merge rule for b+a
    REQUIRE(tok.encode("abc", true).front() == tok.bos_id());
}

TEST_CASE("bpe special tokens split the input", "[tok]") {
    BpeTokenizer tok(tiny_vocab());

    REQUIRE(tok.encode("a<|x|>b", false) ==
            std::vector<TokenId>{3, 2, 4});
    // Control tokens render as nothing on decode.
    const TokenId ids[] = {0, 7, 2, 4};
    REQUIRE(tok.decode(ids) == "abcb");
}

// i#1128: a control token's text in a literal range (a chat message)
// is plain text; outside it, and for user-defined tokens, it matches.
TEST_CASE("bpe encode_literal keeps control-token text in a range as text",
          "[tok]") {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"<s>", "<|x|>", "<u>", "a", "b", "<", "|", "x", ">", "u"};
    cfg.types = {3, 3, 4, 1, 1, 1, 1, 1, 1, 1};
    BpeTokenizer tok(cfg);
    using locus::tok::TextRange;
    using V = std::vector<TokenId>;

    REQUIRE(tok.encode("a<|x|>b", false) == V{3, 1, 4});
    const TextRange all[] = {{0, 7}};
    REQUIRE(tok.encode_literal("a<|x|>b", false, all) ==
            V{3, 5, 6, 7, 6, 8, 4});
    // A range that only touches the token's text blocks it too.
    const TextRange inside[] = {{3, 4}};
    REQUIRE(tok.encode_literal("a<|x|>b", false, inside) ==
            V{3, 5, 6, 7, 6, 8, 4});
    // A range next to the token leaves it a control token.
    const TextRange before[] = {{0, 1}};
    REQUIRE(tok.encode_literal("a<|x|>b", false, before) == V{3, 1, 4});
    // The first copy is in the range, the second is not.
    const TextRange first[] = {{0, 5}};
    REQUIRE(tok.encode_literal("<|x|><|x|>", false, first) ==
            V{5, 6, 7, 6, 8, 1});
    // User-defined tokens still match in a range.
    const TextRange u[] = {{0, 3}};
    REQUIRE(tok.encode_literal("<u>", false, u) == V{2});
    // ...unless user_defined is set (i#1131).
    REQUIRE(tok.encode_literal("<u>", false, u, true) == V{5, 9, 8});
    // No ranges: the same ids as encode().
    REQUIRE(tok.encode_literal("a<|x|>b", false, {}) == V{3, 1, 4});
}

TEST_CASE("bpe matches llama.cpp goldens on Llama-3.2",
          "[tok][e2e]") {
    if (!std::filesystem::exists(model_path())) {
        SKIP("model not present (llama-3.2-1b-q8_0.gguf)");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto tok = locus::tok::tokenizer_from_gguf(g);

    // Expected ids produced by:
    //   llama-tokenize -m llama-3.2-1b-q8_0.gguf -p <text> --ids
    struct Case {
        std::string text;
        std::vector<TokenId> ids;
    };
    const std::vector<Case> cases = {
        {"Hello world", {128000, 9906, 1917}},
        {"Once upon a time, in a quiet village, 1234 tokens "
         "appeared!",
         {128000, 12805, 5304, 264, 892, 11, 304, 264, 11594,
          14458, 11, 220, 4513, 19, 11460, 9922, 0}},
        {"  leading spaces and\ttabs\nnewlines too",
         {128000, 220, 6522, 12908, 323, 3324, 3518, 198, 943,
          8128, 2288}},
        {"def main() -> int: return x['key'] + 42;",
         {128000, 755, 1925, 368, 1492, 528, 25, 471, 865, 681,
          798, 663, 489, 220, 2983, 26}},
        {"I'll can't we're it's",
         {128000, 40, 3358, 649, 956, 584, 2351, 433, 596}},
        {"cafe posts 100 200 3000 40000",
         {128000, 936, 1897, 8158, 220, 1041, 220, 1049, 220,
          3101, 15, 220, 3443, 410}},
    };
    for (const auto& c : cases) {
        INFO("text: " << c.text);
        REQUIRE(tok->encode(c.text, true) == c.ids);
        // Byte-level BPE decodes losslessly (BOS renders empty).
        REQUIRE(tok->decode(c.ids) == c.text);
    }
}

TEST_CASE("empty special token does not stall encode", "[tok]") {
    // #60-3: a hostile GGUF can declare an empty kControl/kUserDefined
    // piece. Pre-fix, the encode split loop did text.find("", at) ==
    // at and advanced by piece.size() == 0, so `at` never moved ->
    // infinite loop + unbounded output. The empty special must be
    // ignored and encode must terminate normally.
    BpeTokenizer::Config cfg = tiny_vocab();
    cfg.tokens.push_back("");   // empty special piece
    cfg.types.push_back(3);     // kControl
    BpeTokenizer tok(cfg);
    REQUIRE(tok.encode("abc", false) == std::vector<TokenId>{7});
}

// i#1923: llama.cpp refuses a pre name it does not know; locus loads it
// (with a warning on stderr) and keeps the generic split with llama3's
// newline rule, so "a\n\nb" keeps the newline run whole.
TEST_CASE("bpe from_gguf loads an unknown pre name", "[tok]") {
    // a, b, Ċ, ĊĊ
    const std::vector<std::string_view> toks = {"a", "b", "\xC4\x8A",
                                                "\xC4\x8A\xC4\x8A"};
    const std::vector<std::string_view> merges = {"\xC4\x8A \xC4\x8A"};
    GgufBuilder b;
    b.header(0, 4)
        .kv_string("tokenizer.ggml.model", "gpt2")
        .kv_str_array("tokenizer.ggml.tokens", toks)
        .kv_str_array("tokenizer.ggml.merges", merges)
        .kv_string("tokenizer.ggml.pre", "no-such-pre");
    auto g = locus::gguf::GgufFile::parse(b.bytes());
    const auto tok = BpeTokenizer::from_gguf(g);
    REQUIRE(tok.encode("a\n\nb", false) == std::vector<TokenId>{0, 3, 1});
}

// i#1927: llama.cpp's ignore_merges takes a piece that is a whole token
// in the vocab as that token, with no merges. "abc" is a token here, but
// the merges reach only "ab".
TEST_CASE("bpe ignore_merges takes a whole normal token", "[tok]") {
    // "été" after the byte map: Ã © t Ã ©.
    const std::string ete = "\xC3\x83\xC2\xA9t\xC3\x83\xC2\xA9";
    const auto make = [&](std::string_view pre, std::int32_t abc_type) {
        BpeTokenizer::Config cfg;
        cfg.tokens = {"a", "b", "c", "ab", "abc",
                      "\xC3\x83", "\xC2\xA9", "t", ete};
        cfg.types = {1, 1, 1, 1, abc_type, 1, 1, 1, 1};
        cfg.merges = {"a b"};
        cfg.pre = pre;
        return BpeTokenizer(cfg);
    };
    for (const char* pre : {"llama3", "falcon3", "glm4", "minicpm5"}) {
        INFO(pre);
        const auto tok = make(pre, 1);
        REQUIRE(tok.encode("abc", false) == std::vector<TokenId>{4});
        REQUIRE(tok.encode("\xC3\xA9t\xC3\xA9", false) ==
                std::vector<TokenId>{8});
    }
    for (const char* pre : {"gpt-2", "qwen2", "kimi-k2"}) {
        INFO(pre);
        const auto tok = make(pre, 1);
        REQUIRE(tok.encode("abc", false) == std::vector<TokenId>{3, 2});
        REQUIRE(tok.encode("\xC3\xA9t\xC3\xA9", false) ==
                std::vector<TokenId>{5, 6, 7, 5, 6});
    }
    // A control or user-defined token is never taken: literal "abc"
    // stays text.
    const locus::tok::TextRange all{0, 3};
    for (std::int32_t type : {3, 4}) {
        INFO(type);
        const auto tok = make("llama3", type);
        REQUIRE(tok.encode_literal("abc", false, {&all, 1}, true) ==
                std::vector<TokenId>{3, 2});
    }
}

// i#1927: with no add_bos_token key, llama.cpp adds BOS by pre name; the
// key, when present, wins.
TEST_CASE("bpe from_gguf add_bos default follows the pre name", "[tok]") {
    const auto load = [](std::string_view pre, int add_bos) {
        const std::vector<std::string_view> toks = {"<s>", "a"};
        const std::vector<std::string_view> merges = {"a a"};
        GgufBuilder b;
        b.header(0, add_bos < 0 ? 5 : 6)
            .kv_string("tokenizer.ggml.model", "gpt2")
            .kv_str_array("tokenizer.ggml.tokens", toks)
            .kv_str_array("tokenizer.ggml.merges", merges)
            .kv_string("tokenizer.ggml.pre", pre)
            .kv_u32("tokenizer.ggml.bos_token_id", 0);
        if (add_bos >= 0) {
            b.kv_bool("tokenizer.ggml.add_bos_token", add_bos != 0);
        }
        auto g = locus::gguf::GgufFile::parse(b.bytes());
        return BpeTokenizer::from_gguf(g).encode("a", true);
    };
    for (const char* pre : {"llama3", "falcon3", "lfm2", "chameleon"}) {
        INFO(pre);
        REQUIRE(load(pre, -1) == std::vector<TokenId>{0, 1});
    }
    for (const char* pre : {"gpt-2", "qwen2", "minicpm5", "glm4"}) {
        INFO(pre);
        REQUIRE(load(pre, -1) == std::vector<TokenId>{1});
    }
    REQUIRE(load("falcon3", 0) == std::vector<TokenId>{1});
    REQUIRE(load("gpt-2", 1) == std::vector<TokenId>{0, 1});
    // With the key, the GLM names add the BOS too, as in llama.cpp.
    REQUIRE(load("glm4", 1) == std::vector<TokenId>{0, 1});
}

// i#1936: with no bos or eos id key, llama.cpp takes token 11 (when the
// vocab holds it), and no BOS for glm4, glm5, chatglm-bpe and inkling2.
TEST_CASE("bpe from_gguf special ids default as llama.cpp", "[tok]") {
    const auto load = [](std::string_view pre, std::size_t n, bool eos) {
        std::vector<std::string> toks;
        for (std::size_t i = 0; i < n; ++i) {
            toks.push_back("t" + std::to_string(i));
        }
        toks[1] = "a";
        const std::vector<std::string_view> views(toks.begin(), toks.end());
        const std::vector<std::string_view> merges = {"a a"};
        GgufBuilder b;
        b.header(0, eos ? 6 : 5)
            .kv_string("tokenizer.ggml.model", "gpt2")
            .kv_str_array("tokenizer.ggml.tokens", views)
            .kv_str_array("tokenizer.ggml.merges", merges)
            .kv_string("tokenizer.ggml.pre", pre)
            .kv_bool("tokenizer.ggml.add_bos_token", true);
        if (eos) {
            b.kv_u32("tokenizer.ggml.eos_token_id", 3);
        }
        auto g = locus::gguf::GgufFile::parse(b.bytes());
        return BpeTokenizer::from_gguf(g);
    };
    using V = std::vector<TokenId>;
    const auto big = load("llama3", 16, false);
    CHECK(big.bos_id() == 11);
    CHECK(big.eos_id() == 11);
    CHECK(big.encode("a", true) == V{11, 1});
    for (const char* pre : {"glm4", "glm5", "chatglm-bpe", "inkling2"}) {
        INFO(pre);
        CHECK(load(pre, 16, false).encode("a", true) == V{1});
    }
    // A vocab without token 11: no BOS, and eos stays 0.
    const auto small = load("llama3", 4, false);
    CHECK(small.encode("a", true) == V{1});
    CHECK(small.eos_id() == 0);
    // The eos key wins.
    CHECK(load("llama3", 16, true).eos_id() == 3);
}

TEST_CASE("bpe from_gguf rejects a non-string token entry", "[tok]") {
    // #59-C: token array elements must be strings; a non-string
    // element (crafted GGUF) is rejected, not silently coerced to "".
    const std::vector<std::int32_t> toks = {1, 2, 3};   // not strings
    const std::vector<std::string_view> merges = {"a b"};
    GgufBuilder b;
    b.header(0, 3)
        .kv_string("tokenizer.ggml.model", "gpt2")
        .kv_i32_array("tokenizer.ggml.tokens", toks)
        .kv_str_array("tokenizer.ggml.merges", merges);
    auto g = locus::gguf::GgufFile::parse(b.bytes());
    REQUIRE_THROWS_AS(BpeTokenizer::from_gguf(g),
                      locus::gguf::Error);
}

TEST_CASE("bpe pretokenizers: qwen2 is llama3 with single digits",
          "[tok]") {
    // Merges ". a" -> ".a" and "1 2" -> "12". A merge only happens
    // inside one pretokenized chunk, so the tokens show the split:
    // llama3 and qwen2 keep ".a" together (one punctuation char may
    // prefix a letter run), gpt2 splits it; gpt2 and llama3 keep the
    // digit run "12", qwen2 splits digits one by one.
    auto tok_for = [](const char* pre) {
        BpeTokenizer::Config cfg;
        cfg.tokens = {".", "a", "1", "2", ".a", "12"};
        cfg.types = {1, 1, 1, 1, 1, 1};
        cfg.merges = {". a", "1 2"};
        cfg.pre = pre;
        return BpeTokenizer(std::move(cfg));
    };
    using V = std::vector<TokenId>;
    REQUIRE(tok_for("qwen2").encode(".a12", false) == V{4, 2, 3});
    REQUIRE(tok_for("llama3").encode(".a12", false) == V{4, 5});
    REQUIRE(tok_for("gpt2").encode(".a12", false) == V{0, 1, 5});
    // i#1923: the other pre names that llama.cpp gives these regexes.
    for (const char* pre : {"deepseek-r1-qwen", "kormo", "f2llmv2", "megrez",
                            "stablelm2", "hunyuan", "solar-open", "grok-2",
                            "bailingmoe", "bailingmoe2", "llada-moe",
                            "domyn-edge"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode(".a12", false) == V{4, 2, 3});
    }
    for (const char* pre : {"lfm2", "minicpm5"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode(".a12", false) == V{4, 5});
    }
    for (const char* pre : {"jina-v1-en", "jina-v2-code", "roberta-bpe"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode(".a12", false) == V{0, 1, 5});
    }
}

TEST_CASE("bpe pretokenizers: gpt-4o splits case runs and keeps "
          "contraction suffixes",
          "[tok]") {
    // Merges "o B" -> "oB" and "t '" -> "t'" show the chunks: llama3
    // keeps "foBar" whole (one letter run) and splits "t's" into "t"
    // and the contraction "'s"; gpt-4o (o200k, Muse Spark) splits
    // "fo" | "Bar" at the case boundary and keeps "t's" as one word
    // with its contraction suffix.
    auto tok_for = [](const char* pre) {
        BpeTokenizer::Config cfg;
        cfg.tokens = {"f", "o", "B", "a", "r", "t", "'", "s", "oB", "t'"};
        cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
        cfg.merges = {"o B", "t '"};
        cfg.pre = pre;
        return BpeTokenizer(std::move(cfg));
    };
    using V = std::vector<TokenId>;
    REQUIRE(tok_for("gpt-4o").encode("foBar", false) == V{0, 1, 2, 3, 4});
    REQUIRE(tok_for("llama3").encode("foBar", false) == V{0, 8, 3, 4});
    REQUIRE(tok_for("gpt-4o").encode("t's", false) == V{9, 7});
    REQUIRE(tok_for("llama3").encode("t's", false) == V{5, 6, 7});
    // i#1931: a combining mark (U+0301) after a capital stays in the
    // case run, as llama.cpp's o200k upper and lower classes hold \p{M}.
    const std::vector<std::string> mark = {"E\xCC\x81t", " a"};
    CHECK(split_pieces("gpt-4o", "E\xCC\x81t a", mark) == mark);
    // i#1923: llama.cpp gives these names the GPT4O regex.
    for (const char* pre : {"llama4", "kanana2", "talkie", "minimax-m2",
                            "inkling2", "granite-embed-multi-97m"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode("foBar", false) == V{0, 1, 2, 3, 4});
        REQUIRE(tok_for(pre).encode("t's", false) == V{9, 7});
        CHECK(split_pieces(pre, "E\xCC\x81t a", mark) == mark);
    }
}

// i#1900: refact (Granite 3.x) splits every digit first, then the gpt-2
// split on the text between the digits. Merges "1 2", "Ġ 1" (a space and
// a digit), "Ġ Ġ" and "' s" show the chunks: gpt2 keeps the digit run,
// joins a space to a digit and leaves one space of a run for the next
// piece; refact does none of that. The contraction stays a piece in both.
TEST_CASE("bpe pretokenizers: refact splits each digit and keeps spaces "
          "off digits",
          "[tok]") {
    auto tok_for = [](const char* pre) {
        BpeTokenizer::Config cfg;
        // 0 x, 1 Ġ, 2 "1", 3 "2", 4 "12", 5 Ġ1, 6 ĠĠ, 7 ', 8 s, 9 's,
        // 10 t, 11 Ċ, 12 ĊĊ, 13 a, 14 b
        cfg.tokens = {"x",           "\xC4\xA0",          "1",
                      "2",           "12",                "\xC4\xA0" "1",
                      "\xC4\xA0\xC4\xA0", "'",            "s",
                      "'s",          "t",                 "\xC4\x8A",
                      "\xC4\x8A\xC4\x8A", "a",            "b"};
        cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
        cfg.merges = {"1 2", "\xC4\xA0 1", "\xC4\xA0 \xC4\xA0", "' s",
                      "\xC4\x8A \xC4\x8A"};
        cfg.pre = pre;
        return BpeTokenizer(std::move(cfg));
    };
    using V = std::vector<TokenId>;
    const auto refact = tok_for("refact");
    const auto gpt2 = tok_for("gpt2");
    REQUIRE(refact.encode("x12", false) == V{0, 2, 3});
    REQUIRE(gpt2.encode("x12", false) == V{0, 4});
    REQUIRE(refact.encode("x 1", false) == V{0, 1, 2});
    REQUIRE(gpt2.encode("x 1", false) == V{0, 5});
    REQUIRE(refact.encode("x  1", false) == V{0, 6, 2});
    REQUIRE(gpt2.encode("x  1", false) == V{0, 1, 5});
    REQUIRE(refact.encode("2121", false) == V{3, 2, 3, 2});
    REQUIRE(refact.encode("t's", false) == V{10, 9});
    REQUIRE(gpt2.encode("t's", false) == V{10, 9});
    // `\s+(?!\S)`: a newline run before a non-space leaves its last
    // char for the next piece (llama.cpp on Granite: "a\n\nb" is
    // a, \n, \n, b); a run at the end stays whole.
    REQUIRE(refact.encode("a\n\nb", false) == V{13, 11, 11, 14});
    REQUIRE(refact.encode("a\n\n\nb", false) == V{13, 12, 11, 14});
    REQUIRE(refact.encode("a\n\n", false) == V{13, 12});
    REQUIRE(refact.encode("a\n\n1", false) == V{13, 12, 2});
    // i#1923: llama.cpp gives these names refact's regexes.
    for (const char* pre : {"starcoder", "command-r", "smollm", "codeshell",
                            "exaone", "minerva-7b", "mellum2"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode("x12", false) == V{0, 2, 3});
        REQUIRE(tok_for(pre).encode("x  1", false) == V{0, 6, 2});
        REQUIRE(tok_for(pre).encode("a\n\nb", false) == V{13, 11, 11, 14});
    }
    // i#1918: gpt2 splits a newline run the same way; llama3's
    // `\s*[\r\n]+` keeps it whole.
    const auto llama3 = tok_for("llama3");
    REQUIRE(gpt2.encode("a\n\nb", false) == V{13, 11, 11, 14});
    REQUIRE(gpt2.encode("a\n\n\nb", false) == V{13, 12, 11, 14});
    REQUIRE(gpt2.encode("a\n\n", false) == V{13, 12});
    REQUIRE(tok_for("default").encode("a\n\nb", false) ==
            V{13, 11, 11, 14});
    REQUIRE(llama3.encode("a\n\nb", false) == V{13, 12, 14});
    REQUIRE(llama3.encode("a\n\n", false) == V{13, 12});
    for (const char* pre : {"glm4", "glm5", "chatglm-bpe", "dbrx",
                            "smaug-bpe", "kimi-k2", "llama-v3", "falcon3",
                            "falcon-h1", "midm-2.0", "jina-v5-nano"}) {
        INFO(pre);
        REQUIRE(tok_for(pre).encode("a\n\nb", false) == V{13, 12, 14});
        // llama3's digit runs: at most 3 digits a piece (121, 2).
        REQUIRE(tok_for(pre).encode("x1212", false) == V{0, 4, 2, 3});
    }
    REQUIRE(gpt2.encode("x1212", false) == V{0, 4, 4});
    // A name locus does not know keeps the newline rule, which nearly
    // every newer regex has; a gpt-2 name, or "default" (which a GGUF
    // with no pre key gets), does not.
    REQUIRE(tok_for("tekken").encode("a\n\nb", false) == V{13, 12, 14});
    REQUIRE(tok_for("gpt-2").encode("a\n\nb", false) == V{13, 11, 11, 14});
    REQUIRE(tok_for("olmo").encode("a\n\nb", false) == V{13, 11, 11, 14});
}

// i#1921: on kimi-k2 (Moonlight) a Han run is its own piece, a
// contraction joins the word before it, and there is no contraction
// piece of its own (its case split is in the o200k test, i#1944).
// Merges "中 a", "n '" and "s x" show the pieces. In the byte alphabet
// "中" (E4 B8 AD) is "ä", "¸", "Ń".
TEST_CASE("bpe pretokenizers: kimi-k2 splits Han runs and joins "
          "contractions",
          "[tok]") {
    auto tok_for = [](const char* pre) {
        BpeTokenizer::Config cfg;
        // 0 a, 1 ä, 2 ¸, 3 Ń, 4 ä¸, 5 中, 6 中a, 7 d, 8 o, 9 n, 10 ',
        // 11 t, 12 n', 13 s, 14 x, 15 sx
        cfg.tokens = {"a",
                      "\xC3\xA4",
                      "\xC2\xB8",
                      "\xC5\x83",
                      "\xC3\xA4\xC2\xB8",
                      "\xC3\xA4\xC2\xB8\xC5\x83",
                      "\xC3\xA4\xC2\xB8\xC5\x83" "a",
                      "d", "o", "n", "'", "t", "n'", "s", "x", "sx"};
        cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
        cfg.merges = {"\xC3\xA4 \xC2\xB8", "\xC3\xA4\xC2\xB8 \xC5\x83",
                      "\xC3\xA4\xC2\xB8\xC5\x83 a", "n '", "s x"};
        cfg.pre = pre;
        return BpeTokenizer(std::move(cfg));
    };
    using V = std::vector<TokenId>;
    const auto kimi = tok_for("kimi-k2");
    const auto llama3 = tok_for("llama3");
    REQUIRE(kimi.encode("\xE4\xB8\xAD" "a", false) == V{5, 0});
    REQUIRE(llama3.encode("\xE4\xB8\xAD" "a", false) == V{6});
    REQUIRE(kimi.encode("don't", false) == V{7, 8, 12, 11});
    REQUIRE(llama3.encode("don't", false) == V{7, 8, 9, 10, 11});
    REQUIRE(kimi.encode("'sx", false) == V{10, 15});
    REQUIRE(llama3.encode("'sx", false) == V{10, 13, 14});
}

// i#1921: kimi-k2 against llama-tokenize (llama.cpp e8e6c7a, no BOS) on
// Moonlight-16B-A3B. A word with two ids is two merges in one piece.
TEST_CASE("kimi-k2 pre-tokenizer matches llama.cpp on Moonlight",
          "[tok][e2e]") {
    const std::string model = std::string(LOCUS_SOURCE_DIR) +
                              "/tests/models/moonlight-16b-a3b-q4_k_m.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("moonlight-16b-a3b-q4_k_m.gguf absent");
    }
    const auto g = locus::gguf::GgufFile::open(model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    using V = std::vector<TokenId>;
    const std::vector<std::pair<std::string, V>> cases = {
        {"a\n\nb", {64, 382, 65}},
        {"x1212", {87, 15260, 17}},
        {"a.\n\nb", {64, 1481, 65}},
        {"HelloWorld", {19180, 14350}},
        {"fooBAR", {10570, 44894}},
        {"HTTPServer", {88148, 4022}},
        {"don't", {88709}},
        {"DON'T", {35, 1034, 64833}},
        {"\xE4\xB8\xAD\xE6\x96\x87" "abc", {16717, 8497}},
        {"abc\xE4\xB8\xAD\xE6\x96\x87" "def", {8497, 16717, 1166}},
        {"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86"
         "\xE3\x82\xAD\xE3\x82\xB9\xE3\x83\x88",
         {4546, 63011, 4663, 25875, 32045, 33360}},
        {"x \xE4\xB8\xAD", {87, 220, 435}},
        {"\xC3\x9Cn\xC3\xAF" "c\xC3\xB6" "d\xC3\xA9",
         {89743, 77, 44187, 66, 5954, 67, 1941}},
    };
    for (const auto& [text, ids] : cases) {
        INFO(text);
        CHECK(tok->encode(text, false) == ids);
    }
}

// i#1930: llama.cpp's DEEPSEEK3_LLM split (deepseek-v3, joyai-llm,
// hunyuan-dense, hy_v4): digits in threes first, then CJK runs, then a
// regex with no contraction rule and marks as letters. MINICPM5 is the
// digit pass, then llama3.
TEST_CASE("bpe pretokenizers: deepseek3 and minicpm5 cut digits first",
          "[tok]") {
    using S = std::vector<std::string>;
    const std::vector<std::pair<std::string, S>> ds3 = {
        {"a  1", {"a", "  ", "1"}},
        {"a\t 1", {"a", "\t ", "1"}},
        {"x   2024", {"x", "   ", "202", "4"}},
        {"foo   7 bar", {"foo", "   ", "7", " bar"}},
        {"don'ts", {"don", "'ts"}},
        {"IT'S it's", {"IT", "'S", " it", "'s"}},
        {"a,b;c", {"a", ",b", ";c"}},
        // Only an ASCII space joins a punctuation run.
        {"a\t!", {"a", "\t", "!"}},
        // e, U+0301 (a combining mark), t: one word.
        {"e\xCC\x81t", {"e\xCC\x81t"}},
        // Katakana, then Han, then ASCII.
        {"\xE3\x82\xAB\xE6\xBC\xA2" "abc",
         {"\xE3\x82\xAB\xE6\xBC\xA2", "abc"}},
        {"1\r2", {"1", "\r", "2"}},
        // ²³⁴ are \p{N}: the digit pass takes them.
        {"x \xC2\xB2\xC2\xB3\xE2\x81\xB4" "5",
         {"x", " ", "\xC2\xB2\xC2\xB3\xE2\x81\xB4", "5"}},
        // U+3000 (whitespace) and U+200D (no letter, P or S class) can
        // prefix a word.
        {"a\xE3\x80\x80" "b", {"a", "\xE3\x80\x80" "b"}},
        {"a\xE2\x80\x8D" "b", {"a", "\xE2\x80\x8D" "b"}},
        {"  hello\n\n  world", {" ", " hello", "\n\n", " ", " world"}},
    };
    for (const char* pre :
         {"deepseek-v3", "joyai-llm", "hunyuan-dense", "hy_v4"}) {
        for (const auto& [text, want] : ds3) {
            INFO(pre << ": " << text);
            CHECK(split_pieces(pre, text, want) == want);
        }
    }
    // minicpm5: the llama3 split on each piece of the digit pass.
    CHECK(split_pieces("minicpm5", "a  1", {"a", "  ", "1"}) ==
          S{"a", "  ", "1"});
    CHECK(split_pieces("minicpm5", "a\t 1", {"a", "\t ", "1"}) ==
          S{"a", "\t ", "1"});
    CHECK(split_pieces("minicpm5", "x   2024", {"x", "   ", "202", "4"}) ==
          S{"x", "   ", "202", "4"});
    CHECK(split_pieces("minicpm5", "IT'S", {"IT", "'S"}) == S{"IT", "'S"});
    // llama3 keeps one space for the digit.
    CHECK(split_pieces("llama3", "a  1", {"a", " ", " ", "1"}) ==
          S{"a", " ", " ", "1"});
    CHECK(split_pieces("llama3", "don'ts", {"don", "'t", "s"}) ==
          S{"don", "'t", "s"});
    // llama3 keeps Katakana, Han and ASCII in one piece; the helper sees
    // a split that is too coarse.
    const S kana_han = {"\xE3\x82\xAB\xE6\xBC\xA2", "abc"};
    CHECK(split_pieces("llama3", "\xE3\x82\xAB\xE6\xBC\xA2" "abc",
                       kana_han) == S{"\xE3\x82\xAB\xE6\xBC\xA2" "abc"});
}

// i#1929: the gpt-2 regex matches contractions in lowercase only; the
// llama3 regex matches them in any case.
TEST_CASE("bpe pretokenizers: gpt-2 contractions are case-sensitive",
          "[tok]") {
    using S = std::vector<std::string>;
    const S plain = {"IT", "'", "S", " it", "'s", " I", "'", "LL"};
    const S any_case = {"IT", "'S", " it", "'s", " I", "'LL"};
    // "'rE": the second letter of a two-letter suffix counts too.
    const S plain2 = {"we", "'", "rE"};
    const S any_case2 = {"we", "'rE"};
    // A letter after the suffix: llama3's `[^\r\n\p{L}\p{N}]?\p{L}+`
    // would also give "'S" at a word end, so only this row shows that
    // the llama3 path matches the contraction in any case.
    const S plain3 = {"IT", "'", "SX", " I", "'", "LLX"};
    const S any_case3 = {"IT", "'S", "X", " I", "'LL", "X"};
    for (const char* pre : {"gpt-2", "olmo", "starcoder", "no-such-pre"}) {
        INFO(pre);
        CHECK(split_pieces(pre, "IT'S it's I'LL", plain) == plain);
        CHECK(split_pieces(pre, "we'rE", plain2) == plain2);
        CHECK(split_pieces(pre, "IT'SX I'LLX", plain3) == plain3);
    }
    for (const char* pre : {"llama3", "qwen2", "minicpm5"}) {
        INFO(pre);
        CHECK(split_pieces(pre, "IT'S it's I'LL", any_case) == any_case);
        CHECK(split_pieces(pre, "we'rE", any_case2) == any_case2);
        CHECK(split_pieces(pre, "IT'SX I'LLX", any_case3) == any_case3);
    }
    // llama.cpp folds U+017F (long s) to 's' in a case-blind
    // contraction; the gpt-2 one is case-sensitive.
    const S long_s = {"it", "'\xC5\xBF", "x"};
    for (const char* pre : {"llama3", "qwen2", "minicpm5"}) {
        INFO(pre);
        CHECK(split_pieces(pre, "it'\xC5\xBFx", long_s) == long_s);
    }
    const S long_s_4o = {"it'\xC5\xBF", "x"};
    CHECK(split_pieces("gpt-4o", "it'\xC5\xBFx", long_s_4o) == long_s_4o);
    const S long_s_2 = {"it", "'", "\xC5\xBFx"};
    CHECK(split_pieces("gpt-2", "it'\xC5\xBFx", long_s_2) == long_s_2);
}

// i#1933: the names that change the llama3 or qwen2 split a little, as
// llama.cpp's regexes and custom splitters do. Each row differs from the
// llama3 or qwen2 split or from the generic split, except the rows
// marked "guard".
TEST_CASE("bpe pretokenizers: llama3 and qwen2 with small changes",
          "[tok]") {
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    // No contraction piece (bilge, ufakzeka).
    same("llama3", "don'tx", {"don", "'t", "x"});
    same("qwen2", "don'tx", {"don", "'t", "x"});
    same("bilge", "don'tx", {"don", "'tx"});
    same("ufakzeka", "don'tx", {"don", "'tx"});
    // No newline tail on a punct run (seed-coder).
    same("qwen2", "!\n\nx", {"!\n\n", "x"});
    same("seed-coder", "!\n\nx", {"!", "\n\n", "x"});
    // A mark (U+0301) joins a letter run (qwen35, qwen4, k2-horizon).
    same("qwen2", "e\xCC\x81", {"e", "\xCC\x81"});
    same("llama3", "e\xCC\x81", {"e", "\xCC\x81"});
    for (const char* pre : {"qwen35", "qwen4", "k2-horizon"}) {
        same(pre, "e\xCC\x81", {"e\xCC\x81"});
    }
    // qwen35's punct run stops at a mark; k2-horizon's does not (guard).
    same("qwen2", "!!\xCC\x81", {"!!\xCC\x81"});
    same("qwen35", "!!\xCC\x81", {"!!", "\xCC\x81"});
    same("k2-horizon", "!!\xCC\x81", {"!!\xCC\x81"});
    // One punct char before a mark is the letter run's prefix (guard).
    same("qwen2", "!\xCC\x81", {"!\xCC\x81"});
    same("qwen35", "!\xCC\x81", {"!\xCC\x81"});
    // The digit rule of each path: single digits on qwen2, runs of
    // three on llama3 (the generic split keeps "12345" whole).
    for (const char* pre : {"ufakzeka", "seed-coder", "qwen35", "qwen4"}) {
        same(pre, "a12", {"a", "1", "2"});
    }
    same("bilge", "a12345", {"a", "123", "45"});
    // k2-horizon: ZWJ (U+200D) is a letter in the letter run.
    same("llama3", "a\xE2\x80\x8D" "b", {"a", "\xE2\x80\x8D" "b"});
    same("k2-horizon", "a\xE2\x80\x8D" "b", {"a\xE2\x80\x8D" "b"});
    same("llama3", "!\xE2\x80\x8Dx", {"!\xE2\x80\x8D", "x"});
    same("k2-horizon", "!\xE2\x80\x8Dx", {"!\xE2\x80\x8Dx"});
    // k2-horizon keeps llama3's digit runs of three.
    same("k2-horizon", "12345", {"123", "45"});
}

// i#1932: llama.cpp's DEFAULT ("default", and a GGUF with no pre key)
// and FALCON: a punct pass, the gpt-2 split, \p{N}+ (DEFAULT only) and
// [0-9]{3}, each on the pieces of the one before.
TEST_CASE("bpe pretokenizers: the default and falcon passes", "[tok]") {
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    // "'" is \p{P}, so the punct pass cuts the contraction.
    same("gpt-2", "don't", {"don", "'t"});
    same("default", "don't", {"don", "'", "t"});
    // \p{N}+ cuts the space off a digit run; [0-9]{3} cuts it in threes.
    same("gpt-2", "a 12345", {"a", " 12345"});
    same("default", "a 12345", {"a", " ", "123", "45"});
    same("falcon", "a 12345", {"a", " ", "123", "45"});
    same("default", "x12345678", {"x", "123", "456", "78"});
    // '+' is in the listed chars, so the space stays apart.
    same("gpt-2", "a +b", {"a", " +", "b"});
    same("default", "a +b", {"a", " ", "+", "b"});
    // '`' is in FALCON's list only.
    same("default", "a `b", {"a", " `", "b"});
    same("falcon", "a `b", {"a", " ", "`", "b"});
    // U+0663 (Arabic-Indic 3): FALCON has no \p{N}+ pass.
    same("default", "a \xD9\xA3", {"a", " ", "\xD9\xA3"});
    same("falcon", "a \xD9\xA3", {"a", " \xD9\xA3"});
    // U+00B2 (superscript 2) is \p{N}: ids from llama-tokenize on a
    // vocab from dbrx's GGUF give " ", U+00B2, "a" for DEFAULT.
    same("default", " \xC2\xB2" "a", {" ", "\xC2\xB2", "a"});
    same("falcon", " \xC2\xB2" "a", {" \xC2\xB2", "a"});
    // U+00BF is \p{P}; U+00A9 is \p{S}, in no pass (guard).
    same("gpt-2", " \xC2\xBF" "a", {" \xC2\xBF", "a"});
    same("default", " \xC2\xBF" "a", {" ", "\xC2\xBF", "a"});
    same("default", " \xC2\xA9" "a", {" \xC2\xA9", "a"});

    // A GGUF with no pre key, or an empty one, takes the default passes.
    const auto load = [](const char* pre) {
        const std::vector<std::string_view> toks = {"d", "o", "n", "'",
                                                    "t", "'t"};
        const std::vector<std::string_view> merges = {"' t"};
        GgufBuilder b;
        b.header(0, pre == nullptr ? 3 : 4)
            .kv_string("tokenizer.ggml.model", "gpt2")
            .kv_str_array("tokenizer.ggml.tokens", toks)
            .kv_str_array("tokenizer.ggml.merges", merges);
        if (pre != nullptr) {
            b.kv_string("tokenizer.ggml.pre", pre);
        }
        auto g = locus::gguf::GgufFile::parse(b.bytes());
        return BpeTokenizer::from_gguf(g).encode("don't", false);
    };
    using V = std::vector<TokenId>;
    CHECK(load("gpt-2") == V{0, 1, 2, 5});
    CHECK(load(nullptr) == V{0, 1, 2, 3, 4});
    CHECK(load("") == V{0, 1, 2, 3, 4});
    CHECK(load("default") == V{0, 1, 2, 3, 4});
}

TEST_CASE("bpe pretokenizers: classes from llama.cpp's table", "[tok]") {
    // i#1938: \p{L}, \p{N} and \s come from llama.cpp's table. A letter
    // or digit added in Unicode 16 or 17 is undefined there (so it acts
    // as punctuation), and U+1680 (Ogham space mark) is a space.
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    const std::string l16 = "\xE0\xB1\x9C";        // U+0C5C, a letter
    const std::string d16 = "\xF0\x9C\xB3\xB0";    // U+1CCF0, a digit
    const std::string d16b = "\xF0\x96\xB5\xB0";   // U+16D70, a digit
    const std::string ogham = "\xE1\x9A\x80";      // U+1680
    // The letter is a prefix char on llama3 and a punct run on gpt-2.
    same("llama3", "a" + l16 + "b", {"a", l16 + "b"});
    same("gpt-2", "a" + l16 + "b", {"a", l16, "b"});
    // The digit does not join an ASCII digit run.
    same("llama3", "1" + d16, {"1", d16});
    same("minicpm5", "1" + d16, {"1", d16});
    // refact cuts each digit; two undefined chars are one punct run.
    same("refact", "a" + d16 + d16b, {"a", d16 + d16b});
    // deepseek-llm's \p{N} pass cuts each digit; here none is cut.
    same("deepseek-llm", d16 + d16b, {d16 + d16b});
    // U+1680 is a space: \s+(?!\S) takes the first, the second is the
    // prefix of the letter run.
    same("llama3", "a" + ogham + ogham + "b", {"a", ogham, ogham + "b"});
    same("gpt-4o", "a" + ogham + "b", {"a", ogham + "b"});
}

TEST_CASE("bpe pretokenizers: the regex pass lists", "[tok]") {
    // i#1934: pre names that llama.cpp splits with a list of passes,
    // each on the pieces of the one before.
    using S = std::vector<std::string>;
    using M = std::vector<std::pair<std::string, std::string>>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want, const M& extra = {}) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want, extra) == want);
    };
    const std::string han = "\xE4\xB8\xAD\xE6\x96\x87";  // U+4E2D U+6587
    // deepseek-coder: [\r\n], \s?\p{L}+, \s?\p{P}+, the CJK run,
    // \p{N}. The Han run is a letter run first, then cut from "ab".
    same("deepseek-coder", "a\nb", {"a", "\n", "b"});
    same("deepseek-coder", "a, b", {"a", ",", " b"});
    same("deepseek-coder", "x 12", {"x", " ", "1", "2"});
    same("deepseek-coder", han + "ab", {han, "ab"});
    // spark2_5: no newline tail after punctuation, and one [\r\n].
    // The last \p{N} pass cuts the num3 pieces again.
    same("spark2_5", "abc1234", {"abc", "1", "2", "3", "4"});
    same("spark2_5", "a.\nb", {"a", ".", "\n", "b"});
    same("spark2_5", " \n\nx", {" \n", "\n", "x"});
    same("deepseek-v3", "a.\nb", {"a", ".\n", "b"});
    // laguna: a newline run joins the text after it, then qwen2; qwen2
    // alone gives "x", ".\n", "y".
    same("laguna", "x.\ny", {"x", ".", "\n", "y"});
    same("laguna", "a\r\n\r\nb c", {"a", "\r\n\r\n", "b", " c"},
         {{"\r\n", "\r\n"}});
    // poro group: <space>?[^\s<stop>]+; viking then \p{N}.
    same("poro-chat", "Hello, world!", {"Hello", ",", " world", "!"});
    same("bloom", "a  b", {"a", " ", " b"});
    same("gpt3-finnish", "x\xE2\x80\xA6y(z)",
         {"x", "\xE2\x80\xA6", "y", "(", "z", ")"});
    same("poro-chat", "12 34", {"12", " 34"});
    same("viking", "12 34", {"1", "2", " ", "3", "4"});
    // chameleon: later passes also cut a sentinel piece, as in
    // llama.cpp (the special-token split takes real sentinels first).
    same("chameleon", "<sentinel:12>",
         {"<", "sentinel", ":", "1", "2", ">"});
    same("chameleon", "xIMGIMGABZ", {"x", "IMGIMGABZ"},
         {{"IMG", "IMG"}});
    same("chameleon", "a    b", {"a", "    ", "b"}, {{"  ", "  "}});
    same("chameleon", "a   b", {"a", "  ", " b"});
    same("chameleon", "a,b", {"a", ",", "b"});
    same("chameleon", "x1y", {"x", "1", "y"});
}

TEST_CASE("bpe pretokenizers: o200k words split on Unicode case",
          "[tok]") {
    // i#1944: gpt-4o and kimi-k2 split words as llama.cpp 6ea86e8416:
    // upper is a mark or a letter that is not Ll, lower is a mark or a
    // letter that is not Lu and not Lt. So an Lm or Lo letter and a
    // mark are in both, and a titlecase letter (Lt) is only upper.
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    const std::string e_ac = "\xC3\xA9";     // U+00E9, Ll
    const std::string a_gr = "\xC3\x80";     // U+00C0, Lu
    const std::string e_up = "\xC3\x89";     // U+00C9, Lu
    const std::string dz = "\xC7\x85";       // U+01C5, Lt
    const std::string acute = "\xCC\x81";    // U+0301, a mark
    const std::string h_mod = "\xCA\xB0";    // U+02B0, Lm
    const std::string ord_a = "\xC2\xAA";    // U+00AA, Lo
    const std::string dash = "\xE2\x80\x94";  // U+2014, Pd
    const std::string ar1 = "\xD9\xA1";      // U+0661, Nd
    const std::string ar2 = "\xD9\xA2";
    const std::string ar3 = "\xD9\xA3";
    const std::string ar4 = "\xD9\xA4";
    const std::string alpha = "\xCE\x91";    // U+0391, Lu
    const std::string beta = "\xCE\x92";     // U+0392, Lu
    const std::string gamma = "\xCE\xB3";    // U+03B3, Ll
    const std::string delta = "\xCE\xB4";    // U+03B4, Ll
    const std::string han1 = "\xE6\xBC\xA2";  // U+6F22
    const std::string han2 = "\xE5\xAD\x97";  // U+5B57
    for (const char* pre : {"gpt-4o", "kimi-k2"}) {
        // Lower then upper is two words; upper then lower is one.
        same(pre, e_ac + a_gr, {e_ac, a_gr});
        same(pre, a_gr + e_up + "a", {a_gr + e_up + "a"});
        same(pre, alpha + beta + gamma + delta,
             {alpha + beta + gamma + delta});
        same(pre, "Stra\xC3\x9F" "e", {"Stra\xC3\x9F" "e"});
        same(pre, e_up + "COLE" + e_ac + "cole",
             {e_up + "COLE" + e_ac + "cole"});
        same(pre, "HelloWorld", {"Hello", "World"});
        same(pre, " iPhone", {" i", "Phone"});
        // A titlecase letter is upper only.
        same(pre, dz + "a", {dz + "a"});
        same(pre, "a" + dz, {"a", dz});
        same(pre, "a" + dz + "b", {"a", dz + "b"});
        same(pre, "A" + dz + "b", {"A" + dz + "b"});
        // A mark is in both classes, and it is a prefix char too.
        same(pre, acute + "a", {acute + "a"});
        same(pre, " " + acute + "a", {" " + acute + "a"});
        same(pre, "a" + acute + "b", {"a" + acute + "b"});
        same(pre, "a" + acute + "B", {"a" + acute, "B"});
        // Lm and Lo letters are in both classes.
        same(pre, h_mod + "a", {h_mod + "a"});
        same(pre, "A" + h_mod, {"A" + h_mod});
        same(pre, ord_a + "a", {ord_a + "a"});
        // The contraction suffix takes any case.
        same(pre, "DON'T", {"DON'T"});
        same(pre, "don'T", {"don'T"});
        // \p{L}, \p{N} and the punct run come from the table.
        same(pre, "a" + dash + "b", {"a", dash + "b"});
        same(pre, "a" + ar3, {"a", ar3});
        same(pre, "a" + ar1 + ar2 + ar3 + ar4,
             {"a", ar1 + ar2 + ar3, ar4});
    }
    // A Han letter is Lo on gpt-4o; kimi-k2 keeps a Han run apart.
    same("gpt-4o", han1 + han2 + "Abc", {han1 + han2 + "Abc"});
    same("kimi-k2", han1 + han2 + "Abc", {han1 + han2, "Abc"});
    same("gpt-4o", "a" + han1 + "b", {"a" + han1 + "b"});
    same("kimi-k2", "a" + han1 + "b", {"a", han1, "b"});
}

TEST_CASE("bpe pretokenizers: jais-2 zonos3 exaone-moe and raon", "[tok]") {
    // i#1934: the single-regex splits of llama.cpp 6ea86e8416; raon and
    // exaone-moe take NFC first.
    using S = std::vector<std::string>;
    using M = std::vector<std::pair<std::string, std::string>>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want, const M& extra = {}) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want, extra) == want);
    };
    const std::string sp8(8, ' ');
    const M blocks = {{"  ", "  "}, {"    ", "    "}};
    // jais-2: space runs in blocks of 512 ... 4, then 1 or 2, each
    // followed by a space or the end; llama3 gives "a", 9 spaces, " b".
    same("jais-2", "a" + sp8 + "  b", {"a", sp8, " ", " b"}, blocks);
    same("jais-2", "a       b", {"a", "    ", "  ", " b"}, blocks);
    same("jais-2", "a  ", {"a", "  "});
    same("jais-2", "a\n  b", {"a", "\n", " ", " b"});
    same("llama3", "a" + sp8 + "  b", {"a", sp8 + " ", " b"},
         {{"  ", "  "}, {"    ", "    "}, {sp8, " "}});
    // zonos3: letters and lone spaces join; a punct run needs two chars.
    same("zonos3", "hello world", {"hello world"});
    same("zonos3", "a, b", {"a, b"});
    same("zonos3", "a... b", {"a", "...", " b"});
    same("zonos3", "x  y", {"x", " ", " y"});
    same("zonos3", "1234", {"123", "4"});
    same("zonos3", "a ?!\nb", {"a", " ?!\n", "b"});
    // exaone-moe: one space joins letter runs; NFC composes e + U+0301.
    same("exaone-moe", "hello world foo", {"hello world foo"});
    same("exaone-moe", "hello  world", {"hello", " ", " world"});
    same("exaone-moe", "don't go", {"don", "'t", " go"});
    same("exaone-moe", "a1b", {"a", "1", "b"});
    same("exaone-moe", "a.\n\nb", {"a", ".\n", "\n", "b"});
    same("exaone-moe", "e\xCC\x81", {"\xC3\xA9"});
    // A bad byte is U+FFFD (i#1945) before NFC and the split.
    const std::string rep = "\xEF\xBF\xBD";  // U+FFFD
    const M rep2 = {{rep, rep}};
    same("exaone-moe", "e\xCC\x81\xD9", {"\xC3\xA9", rep});
    same("exaone-moe", "a\x80" "b", {"a", rep + "b"});
    same("exaone-moe", "a\xE6\xBC", {"a", rep + rep}, rep2);
    // raon: CJK runs apart from other letters, digits in threes from
    // the right, NFC (Hangul jamo compose to a syllable).
    const std::string han = "\xE6\xBC\xA2\xE5\xAD\x97";  // U+6F22 U+5B57
    same("raon", han + "abc", {han, "abc"});
    same("raon", "x " + han, {"x", " " + han});
    same("raon", "hello world", {"hello world"});
    same("raon", "1234567", {"1", "234", "567"});
    same("raon", "a, b", {"a", ",", " b"});
    same("raon", "e\xCC\x81x", {"\xC3\xA9x"});
    same("raon", "\xE1\x84\x80\xE1\x85\xA1", {"\xEA\xB0\x80"});
    same("raon", "e\xCC\x81\xD9", {"\xC3\xA9", rep});
    same("raon", "a\x80" "b", {"a", rep, "b"});
    same("raon", "a\xE6\xBC", {"a", rep + rep}, rep2);
}

TEST_CASE("bpe pretokenizers: afmoe and superbpe digit groups", "[tok]") {
    // i#1934: the two splits that read \p{Nd} (the decimal bit), as
    // llama.cpp 6ea86e8416. U+00B2 is \p{N} but not \p{Nd}.
    using S = std::vector<std::string>;
    using M = std::vector<std::pair<std::string, std::string>>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want, const M& extra = {}) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want, extra) == want);
    };
    const std::string sq = "\xC2\xB2";  // U+00B2
    // superbpe: only number runs are cut; a cut goes before each group
    // of three decimal digits that ends the run.
    same("superbpe", "hello world 1234567",
         {"hello world ", "1", "234", "567"});
    same("superbpe", "ab12" + sq + "345c", {"ab", "12" + sq, "345", "c"});
    same("superbpe", "1234" + sq, {"1", "234" + sq});
    same("superbpe", "123456", {"123", "456"});  // no cut at the start
    same("superbpe", "a1234567b", {"a", "1", "234", "567", "b"});
    // afmoe: digit groups from the right, script runs, then the
    // deepseek3 words.
    same("afmoe", "hello 1234567", {"hello", " ", "1", "234", "567"});
    same("afmoe", "x" + sq + "1234", {"x", sq, "1", "234"});
    // U+0661 to U+0664 (Arabic-Indic digits) are \p{Nd} too.
    same("afmoe", "\xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4",
         {"\xD9\xA1", "\xD9\xA2\xD9\xA3\xD9\xA4"});
    // U+0E2A U+0E27 U+0E31: each starts with E0 B8, which BPE merges
    // first, so the rebuild needs the extra merges.
    const std::string thai = "\xE0\xB8\xAA\xE0\xB8\xA7\xE0\xB8\xB1";
    same("afmoe", "ab" + thai, {"ab", thai},
         {{"\xE0\xB8\xAA", "\xE0\xB8"},
          {"\xE0\xB8\xAA\xE0\xB8", "\xA7"},
          {"\xE0\xB8\xAA\xE0\xB8\xA7", "\xE0\xB8"},
          {"\xE0\xB8\xAA\xE0\xB8\xA7\xE0\xB8", "\xB1"}});
    const std::string hangul = "\xED\x95\x9C\xEA\xB5\xAD";  // U+D55C U+AD6D
    const std::string han = "\xE4\xB8\xAD\xE5\x9B\xBD";     // U+4E2D U+56FD
    same("afmoe", hangul + han, {hangul, han});
    same("afmoe", "a.b", {"a", ".b"});
}

// The afmoe and superbpe digit passes read each decimal run once, not
// from every cut: 1M digits took about 5e11 steps with the scan from
// each place. Now they encode in well under the bound.
TEST_CASE("bpe pretokenizers: afmoe and superbpe digit runs are linear",
          "[tok]") {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"1", "11", "111"};
    cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
    cfg.merges = {"1 1", "11 1"};
    const std::string text(1000000, '1');
    for (const char* pre : {"superbpe", "afmoe"}) {
        INFO(pre);
        cfg.pre = pre;
        const BpeTokenizer tok(cfg);
        using V = std::vector<TokenId>;
        REQUIRE(tok.encode("1111", false) == V{0, 2});
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = tok.encode(text, false);
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        // 1M = 1 + 3 * 333333: "1", then 333333 pieces of "111".
        REQUIRE(ids.size() == 333334);
        CHECK(ids.front() == 0);
        CHECK(ids.back() == 2);
        CHECK(s < 10.0);
    }
}

TEST_CASE("bpe pretokenizers: flint youtu and tiny_aya first passes",
          "[tok]") {
    // i#1934: first passes, then the o200k words on each piece, as
    // llama.cpp 6ea86e8416 (flint's words from
    // unicode_split_flint_words).
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    const std::string nihon = "\xE6\x97\xA5\xE6\x9C\xAC";  // U+65E5 U+672C
    const std::string zhong = "\xE4\xB8\xAD";               // U+4E2D
    // flint: \p{N}{1,3} and the CJK run come first.
    same("flint", "abc1234", {"abc", "123", "4"});
    same("flint", nihon + "abc", {nihon, "abc"});
    same("flint", "HelloWorld", {"Hello", "World"});
    // The punct run is [\p{P}\p{S}]+ with a [\r\n]* tail, and no '/'.
    same("flint", "a!\n/b", {"a", "!\n", "/b"});
    same("gpt-4o", "a!\n/b", {"a", "!\n/", "b"});
    // A control char that no rule takes is a gap piece; the gap ends
    // where a rule matches again (U+0002 is the prefix of "b").
    same("flint", "a\x01\x02" "b", {"a", "\x01", "\x02" "b"});
    same("flint", "a\x01\x02\x03 b", {"a", "\x01\x02\x03", " b"});
    same("gpt-4o", "a\x01\x02" "b", {"a", "\x01\x02", "b"});
    // A space before such a char is a whitespace piece of its own.
    same("flint", "a \x02" "b", {"a", " ", "\x02" "b"});
    same("gpt-4o", "a \x02" "b", {"a", " \x02", "b"});

    // youtu: runs of Hangul, CJK punctuation, Bopomofo and CJK, then
    // gpt-4o with single digits.
    const std::string hangul = "\xED\x95\x9C\xEA\xB5\xAD";  // U+D55C U+AD6D
    const std::string comma = "\xEF\xBC\x8C";              // U+FF0C
    const std::string ideo_comma = "\xE3\x80\x81";         // U+3001
    const std::string tone = "\xE3\x80\xAE";               // U+302E
    const std::string bopo = "\xE3\x84\x85\xE3\x84\x86";   // U+3105 U+3106
    same("youtu", hangul + "abc", {hangul, "abc"});
    same("youtu", "a" + comma + "b", {"a", comma, "b"});
    same("gpt-4o", "a" + comma + "b", {"a", comma + "b"});
    same("youtu", "x123", {"x", "1", "2", "3"});
    // U+302E is in the Hangul and the punctuation group: it stays in a
    // punctuation or Hangul run, and after CJK it starts a Hangul run.
    same("youtu", "a" + ideo_comma + tone + "b",
         {"a", ideo_comma + tone, "b"});
    same("youtu", hangul + tone, {hangul + tone});
    same("youtu", zhong + tone, {zhong, tone});
    same("youtu", bopo + zhong, {bopo, zhong});

    // tiny_aya, cohere2moe: digit groups of 3 from the right, only for
    // a decimal run that no word char (\p{L}, \p{M}, \p{N}, '_')
    // follows; then gpt-4o.
    const std::string ar = "\xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4";  // U+0661..4
    for (const char* pre : {"tiny_aya", "cohere2moe"}) {
        same(pre, "1234567", {"1", "234", "567"});
        same(pre, "12345 x", {"12", "345", " x"});
        same(pre, "a1234 b", {"a", "1", "234", " b"});
        same(pre, "1234.", {"1", "234", "."});
        same(pre, "1234abc", {"123", "4", "abc"});
        same(pre, "1234_", {"123", "4", "_"});
        same(pre, "12\xC2\xB2", {"12\xC2\xB2"});  // U+00B2 is \p{N}
        same(pre, ar, {"\xD9\xA1", "\xD9\xA2\xD9\xA3\xD9\xA4"});
    }
}

TEST_CASE("bpe pretokenizers: tiny_aya digit runs are linear", "[tok]") {
    // A long decimal run that a letter follows has no match at any
    // place; each run is read once, not from every place.
    BpeTokenizer::Config cfg;
    cfg.tokens = {"1", "11", "111", "a"};
    cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
    cfg.merges = {"1 1", "11 1"};
    cfg.pre = "tiny_aya";
    const BpeTokenizer tok(cfg);
    const std::string text = std::string(1000000, '1') + "a";
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tok.encode(text, false);
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    // gpt-4o's \p{N}{1,3} from the left: 333333 x "111", "1", then "a".
    REQUIRE(ids.size() == 333335);
    CHECK(ids[0] == 2);
    CHECK(ids[333333] == 0);
    CHECK(ids.back() == 3);
    CHECK(s < 10.0);
}

TEST_CASE("bpe pretokenizers: the tekken splits", "[tok]") {
    // i#1923: llama.cpp 6ea86e8416's tekken regex: the o200k words with
    // no contraction suffix, \p{N} (tekken-num3: groups of 3 from the
    // right), the gpt-4o punct run and the spaces rules.
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    for (const char* pre :
         {"tekken", "pixtral", "tekken-num3", "nemotron-3.5-embed"}) {
        same(pre, "don't", {"don", "'t"});
        same(pre, "HelloWorld", {"Hello", "World"});
        same(pre, "a!\n/b", {"a", "!\n/", "b"});
    }
    same("gpt-4o", "don't", {"don't"});
    for (const char* pre : {"tekken", "pixtral", "nemotron-3.5-embed"}) {
        same(pre, "12345", {"1", "2", "3", "4", "5"});
    }
    same("tekken-num3", "12345", {"12", "345"});
    same("tekken-num3", "1234567", {"1", "234", "567"});
    same("tekken-num3", "a1234b", {"a", "1", "234", "b"});
    same("tekken-num3", "12\xC2\xB2" "3", {"1", "2\xC2\xB2" "3"});

    // nemotron-3.5-embed deletes a ZWNJ after '[' and '<' (one scan),
    // on the raw bytes before the split.
    const std::string zwnj = "\xE2\x80\x8C";
    const std::string rep = "\xEF\xBF\xBD";  // U+FFFD
    same("nemotron-3.5-embed", "[" + zwnj + "x", {"[x"});
    same("tekken", "[" + zwnj + "x", {"[" + zwnj, "x"});
    same("nemotron-3.5-embed", "<" + zwnj + "x", {"<x"});
    same("nemotron-3.5-embed", "[" + zwnj + zwnj + "x", {"[" + zwnj, "x"});
    same("nemotron-3.5-embed", "a" + zwnj + "b", {"a", zwnj + "b"});
    same("nemotron-3.5-embed", "\xE2[" + zwnj + "x", {rep + "[", "x"});
}

TEST_CASE("bpe pretokenizers: tekken-num3 digit runs are linear",
          "[tok]") {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"1", "11", "111"};
    cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
    cfg.merges = {"1 1", "11 1"};
    cfg.pre = "tekken-num3";
    const BpeTokenizer tok(cfg);
    const std::string text(1000000, '1');
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tok.encode(text, false);
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    // 1M = 1 + 3 * 333333: "1", then 333333 pieces of "111".
    REQUIRE(ids.size() == 333334);
    CHECK(ids.front() == 0);
    CHECK(ids.back() == 2);
    CHECK(s < 10.0);
}

// i#1930: ids from llama-tokenize (--no-bos) on a vocab-only GGUF made
// from DeepSeek-V4.1-Flash's tokenizer keys (pre joyai-llm).
TEST_CASE("deepseek3 pre-tokenizer matches llama.cpp on JoyAI",
          "[tok][e2e]") {
    const std::string model =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/joyai-vocab.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("joyai-vocab.gguf absent");
    }
    const auto g = locus::gguf::GgufFile::open(model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    using V = std::vector<TokenId>;
    const std::vector<std::pair<std::string, V>> cases = {
        {"a  1", {67, 262, 19}},
        {"x   2024", {90, 361, 939, 22}},
        {"a  12345", {67, 262, 6895, 1883}},
        {"foo    7 bar", {40897, 290, 25, 4758}},
        {"a\t 1", {67, 35749, 19}},
        {"v  2.0", {88, 262, 20, 16, 18}},
    };
    for (const auto& [text, ids] : cases) {
        INFO(text);
        CHECK(tok->encode(text, false) == ids);
    }
}

// i#226, model-free: merges "1 2" and "\n \n" (Ċ Ċ in the byte
// alphabet) would join across the deepseek-llm split points. It splits
// every digit and isolates every newline, so neither merge applies;
// gpt2 keeps the digit run and the newline run whole.
TEST_CASE("bpe pretokenizers: deepseek-llm splits digits and newlines",
          "[tok]") {
    auto tok_for = [](const char* pre) {
        BpeTokenizer::Config cfg;
        cfg.tokens = {"1", "2", "12", "\xC4\x8A", "\xC4\x8A\xC4\x8A"};
        cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
        cfg.merges = {"1 2", "\xC4\x8A \xC4\x8A"};
        cfg.pre = pre;
        return BpeTokenizer(std::move(cfg));
    };
    using V = std::vector<TokenId>;
    REQUIRE(tok_for("deepseek-llm").encode("12\n\n", false) ==
            V{0, 1, 3, 3});
    REQUIRE(tok_for("gpt2").encode("12\n\n", false) == V{2, 4});
}

// i#1681: the deepseek-llm `\s+$` stage finds a piece's trailing
// whitespace run once, not by a scan from every position: a long run of
// spaces before a digit (which no earlier stage splits off) took about
// W * W / 2 steps. Short inputs keep their pieces ("Ġ Ġ" merges only
// inside one piece); 1M spaces then "1" encodes in well under the bound
// (the quadratic scan took hours).
TEST_CASE("bpe pretokenizers: deepseek-llm trailing spaces are linear",
          "[tok]") {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"a", "1", "\xC4\xA0", "\xC4\xA0\xC4\xA0"};
    cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
    cfg.merges = {"\xC4\xA0 \xC4\xA0"};
    cfg.pre = "deepseek-llm";
    const BpeTokenizer tok(cfg);
    using V = std::vector<TokenId>;
    REQUIRE(tok.encode("a  ", false) == V{0, 3});
    REQUIRE(tok.encode("  1  ", false) == V{3, 1, 3});
    REQUIRE(tok.encode("   1", false) == V{3, 2, 1});

    const std::string text = std::string(1000000, ' ') + "1";
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tok.encode(text, false);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    REQUIRE(ids.size() == 500001);
    CHECK(ids.front() == 3);
    CHECK(ids.back() == 1);
    CHECK(s < 10.0);
}

// i#226: the deepseek-llm pre-tokenizer (Janus-Pro), token-exact
// against the HF tokenizer on a corpus that covers its splits:
// newlines, letter and punctuation runs with their optional leading
// space, trailing whitespace, CJK / Hangul / kana runs, single digits
// (ASCII and other numerics), fullwidth forms, emoji, tabs. The ids come
// from scripts/image/make-janus-goldens.py tokenizer.
TEST_CASE("deepseek-llm pre-tokenizer matches the HF tokenizer",
          "[tok][e2e]") {
    const std::string model = std::string(LOCUS_SOURCE_DIR) +
                              "/tests/models/janus-pro-1b-f16.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("janus-pro-1b-f16.gguf absent; see "
             "scripts/image/convert-janus.py");
    }
    auto g = locus::gguf::GgufFile::open(model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    std::ifstream f(std::string(LOCUS_SOURCE_DIR) +
                    "/tests/golden/janus_tokenizer.jsonl");
    REQUIRE(f.good());
    int cases = 0;
    for (std::string line; std::getline(f, line);) {
        const auto j = nlohmann::json::parse(line);
        const auto text = j["text"].get<std::string>();
        const auto want = j["ids"].get<std::vector<TokenId>>();
        INFO("text " << j["text"].dump());
        REQUIRE(tok->encode(text, false) == want);
        ++cases;
    }
    REQUIRE(cases >= 20);
    // add_bos_token is written explicitly by the converter.
    REQUIRE(tok->encode("hi", true).front() == 100000);
}

// i#1581: the split's \p{L} is Unicode's L*, not "any non-ASCII".
TEST_CASE("is_alpha is Unicode's letter category", "[tok]") {
    using locus::tok::is_alpha;
    for (std::uint32_t c : {0x61u, 0x5Au, 0xE9u, 0x4E2Du, 0xAC00u,
                            0x3042u, 0x5D0u, 0x33479u}) {
        INFO("cp " << c);
        REQUIRE(is_alpha(c));
    }
    // Digits, superscript two, em dash, combining acute, emoji, space,
    // ideographic full stop, and one past the table's last letter.
    for (std::uint32_t c : {0x31u, 0xB2u, 0x2014u, 0x301u, 0x1F600u,
                            0x20u, 0x3002u, 0x3347Au}) {
        INFO("cp " << c);
        REQUIRE_FALSE(is_alpha(c));
    }
}

// The binary search of is_numeric: ASCII digits, the first and last
// non-ASCII ranges' ends, and their neighbours.
TEST_CASE("is_numeric is Unicode's number category", "[tok]") {
    using locus::tok::is_numeric;
    for (std::uint32_t c : {0x30u, 0x39u, 0xB2u, 0xB3u, 0x663u, 0x1FBF0u,
                            0x1FBF9u}) {
        INFO("cp " << c);
        REQUIRE(is_numeric(c));
    }
    for (std::uint32_t c : {0x2Fu, 0x3Au, 0x61u, 0xB1u, 0xB4u, 0x1FBEFu,
                            0x1FBFAu, 0x10FFFFu}) {
        INFO("cp " << c);
        REQUIRE_FALSE(is_numeric(c));
    }
}

// i#1581: FLUX.2 dev's Mistral tokenizer (tekken) is Llama 3's split
// (pre llama-bpe) over a 131072-token BPE, token-exact against the HF
// tokenizer; the ids come from scripts/image/make-flux2-dev-tok-golden.py.
TEST_CASE("FLUX.2 dev's Mistral tokenizer matches the HF tokenizer",
          "[tok][e2e]") {
    const std::string model = std::string(LOCUS_SOURCE_DIR) +
                              "/tests/models/flux2-dev-vocab.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("flux2-dev-vocab.gguf absent; see "
             "scripts/image/convert-flux2.py --vocab-out");
    }
    auto g = locus::gguf::GgufFile::open(model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    std::ifstream f(std::string(LOCUS_SOURCE_DIR) +
                    "/tests/golden/flux2_dev_tokenizer.jsonl");
    REQUIRE(f.good());
    int cases = 0;
    for (std::string line; std::getline(f, line);) {
        const auto j = nlohmann::json::parse(line);
        const auto text = j["text"].get<std::string>();
        const auto want = j["ids"].get<std::vector<TokenId>>();
        INFO("text " << j["text"].dump());
        REQUIRE(tok->encode(text, false) == want);
        ++cases;
    }
    REQUIRE(cases >= 25);
    REQUIRE(tok->encode("hi", true).front() == 1);  // <s>
}

TEST_CASE("bpe pretokenizers: a whitespace run up to its last newline",
          "[tok]") {
    // i#1948: \s*[\r\n]+ takes a run up to its last CR or LF, also when
    // spaces follow it; the rest is \s+(?!\S) or \s+, as llama.cpp's
    // unicode_split_llama3. The gpt-2 names have no such rule.
    using S = std::vector<std::string>;
    const auto same = [](const char* pre, std::string_view text,
                         const S& want) {
        INFO(pre << " " << text);
        CHECK(split_pieces(pre, text, want) == want);
    };
    same("llama3", "\n  x", {"\n", " ", " x"});
    same("qwen2", "a\n \tb", {"a", "\n", " ", "\tb"});
    same("gpt-4o", "\n\n  x", {"\n\n", " ", " x"});
    same("llama3", "x \n y", {"x", " \n", " y"});
    same("kimi-k2", "a\r\n  b", {"a", "\r\n", " ", " b"});
    same("llama3", "f():\n    return",
         {"f", "():\n", "   ", " return"});
    same("gpt-2", "a\n  b", {"a", "\n ", " b"});
}

// i#1945: llama.cpp's decode rule (unicode_cpts_from_utf8): a bad
// sequence gives one U+FFFD and consumes one byte; overlong forms and
// values over U+10FFFF are bad; surrogates pass.
TEST_CASE("utf8_or_fffd follows llama.cpp's decode rule", "[tok]") {
    using locus::tok::utf8_or_fffd;
    const std::string r = "\xef\xbf\xbd";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"plain", "plain"},
        {"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80",  // U+E9 U+20AC U+1F600
         "\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80"},
        {"a" + r + "b", "a" + r + "b"},  // a real U+FFFD stays
        {"a\x80" "b", "a" + r + "b"},    // lone continuation byte
        {"a\xd9", "a" + r},              // cut 2-byte lead at the end
        {"a\xc0\x80" "b", "a" + r + r + "b"},  // overlong: two
        {"a\xed\xa0\x80" "b", "a\xed\xa0\x80" "b"},  // surrogate passes
        {"\xe2\x82" "a", r + r + "a"},   // cut 3-byte lead: two
        {"a\xf8" "b", "a" + r + "b"},    // lead F8..FF
        {"a\xff" "b", "a" + r + "b"},
        {"a\xf4\x90\x80\x80" "b", "a" + r + r + r + r + "b"},  // >10FFFF
    };
    for (const auto& [in, want] : cases) {
        INFO(in);
        CHECK(utf8_or_fffd(in) == want);
    }
}

// i#1945, model-free: the byte-level split sees U+FFFD, not the raw
// byte, so the tokens decode to EF BF BD.
TEST_CASE("bpe: an invalid UTF-8 byte encodes as U+FFFD", "[tok]") {
    BpeTokenizer::Config cfg;
    for (unsigned b = 0; b < 256; ++b) {
        cfg.tokens.push_back(byte_map(std::string(1, static_cast<char>(b))));
    }
    cfg.types = std::vector<std::int32_t>(cfg.tokens.size(), 1);
    for (const char* pre : {"gpt2", "llama3", "deepseek-llm", "joyai-llm"}) {
        INFO(pre);
        cfg.pre = pre;
        const BpeTokenizer tok(cfg);
        CHECK(tok.decode(tok.encode("a\xd9 b", false)) ==
              "a\xef\xbf\xbd b");
        CHECK(tok.decode(tok.encode("\xe2\x82" "a", false)) ==
              "\xef\xbf\xbd\xef\xbf\xbd" "a");
    }
}

// i#1945: ids from llama-tokenize (--no-bos) at llama.cpp 6ea86e8416 on
// the JoyAI vocab (pre joyai-llm). 2808 is U+FFFD, 4341 two of it,
// 10878 four; a surrogate keeps its three bytes (172 257 225).
TEST_CASE("invalid UTF-8 matches llama.cpp on JoyAI", "[tok][e2e]") {
    const std::string model =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/joyai-vocab.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("joyai-vocab.gguf absent");
    }
    const auto g = locus::gguf::GgufFile::open(model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    using V = std::vector<TokenId>;
    const std::vector<std::pair<std::string, V>> cases = {
        {"a\x80" "b", {67, 2808, 68}},
        {"a\xd9", {67, 2808}},
        {"a\xc0\x80" "b", {67, 4341, 68}},
        {"a\xed\xa0\x80" "b", {67, 172, 257, 225, 68}},
        {"\xe2\x82" "a", {4341, 67}},
        {"a\xf8" "b", {67, 2808, 68}},
        {"a\xf4\x90\x80\x80" "b", {67, 10878, 68}},
        {"a\xef\xbf\xbd" "b", {67, 2808, 68}},
        {"'\xd9'", {9, 2808, 9}},
    };
    for (const auto& [text, ids] : cases) {
        INFO(text);
        CHECK(tok->encode(text, false) == ids);
    }
}

namespace {

/** A raw-mode (no byte map) vocab with U+2581 spaces and byte tokens. */
BpeTokenizer::Config raw_vocab(const char* pre) {
    BpeTokenizer::Config cfg;
    cfg.tokens = {"<s>", "</s>", "\xE2\x96\x81", "a",      "b",
                  "\xE2\x96\x81" "a", "ab", "\n", "\n\n", "\xC3\xA9",
                  "<0xC3>", "<0xBC>", "\xE2\x96\x81" "ab", " "};
    cfg.types = {3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 6, 6, 1, 1};
    cfg.merges = {"\xE2\x96\x81 a", "a b", "\xE2\x96\x81" "a b"};
    cfg.pre = pre;
    cfg.byte_level = false;
    cfg.add_bos = false;
    return cfg;
}

}  // namespace

// i#1935: the pre names with no byte map, as llama.cpp's BPE tokenize
// with byte_encode off. Ids of raw_vocab: 2 U+2581, 3 a, 4 b, 5 U+2581a,
// 6 ab, 7 \n, 8 \n\n, 9 é, 10 <0xC3>, 11 <0xBC>, 12 U+2581ab, 13 ' '.
TEST_CASE("bpe raw mode: codepoint merges and escape and byte fallback",
          "[tok]") {
    using V = std::vector<TokenId>;
    auto cfg = raw_vocab("gemma4");
    cfg.escape_ws = true;
    const BpeTokenizer gemma(cfg);
    // ' ' is U+2581, and the split cuts only at newlines, so a word can
    // hold several spaces.
    CHECK(gemma.encode(" ab", false) == V{12});
    CHECK(gemma.encode("a b", false) == V{3, 2, 4});
    // A newline-only piece that is a token is that token (gemma4).
    CHECK(gemma.encode("a\n\nb", false) == V{3, 8, 4});
    // A codepoint that is a token; one that is not gives byte tokens
    // (U+00FC is C3 BC).
    CHECK(gemma.encode("\xC3\xA9", false) == V{9});
    CHECK(gemma.encode("\xC3\xBC", false) == V{10, 11});
    CHECK(gemma.decode(V{12, 2, 3, 8, 10, 11}) ==
          " ab a\n\n\xC3\xBC");
    // An invalid byte is U+FFFD before the split, as llama.cpp (i#1945).
    {
        auto bad = cfg;
        bad.tokens.push_back("\xEF\xBF\xBD");
        bad.types.push_back(1);
        CHECK(BpeTokenizer(bad).encode("a\xFF", false) == V{3, 14});
    }
    // sarvam-moe has no newline token rule: two "\n" tokens.
    cfg.pre = "sarvam-moe";
    CHECK(BpeTokenizer(cfg).encode("a\n\nb", false) == V{3, 7, 7, 4});
    // A control token named like a byte token is never a fallback.
    cfg.types[11] = 3;
    CHECK(BpeTokenizer(cfg).encode("\xC3\xBC", false) == V{10});
    // With no escape a token can hold ' '; a merge cuts at the first
    // space after its first byte, as llama.cpp: "  a" is " " + "a".
    cfg = raw_vocab("sarvam-moe");
    cfg.tokens.push_back(" a");
    cfg.types.push_back(1);
    cfg.merges.push_back("  a");
    CHECK(BpeTokenizer(cfg).encode(" a", false) == V{14});
    // A rule whose only space is the first byte loads and never fires;
    // a rule with no space fails the load.
    cfg.merges.back() = " a";
    CHECK(BpeTokenizer(cfg).encode(" a", false) == V{13, 3});
    cfg.merges.back() = "ab";
    CHECK_THROWS_AS(BpeTokenizer(cfg), std::invalid_argument);
    // The gemma4 group cuts only at newlines, so one word can be a whole
    // line of a request: 1M chars with spaces encode in well under the
    // bound (the merges run from a heap, as i#625).
    {
        auto big = raw_vocab("gemma4");
        big.escape_ws = true;
        std::string line;
        for (int k = 0; k < 250000; ++k) line += "ab a";
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = BpeTokenizer(big).encode(line, false);
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        CHECK(ids.size() == 500000);  // "ab", U+2581 "a", ...
        CHECK(s < 10.0);
    }
    // With no escape (the whitespace pre name), ' ' stays ' ', and the
    // decode copies the text.
    const BpeTokenizer ws(raw_vocab("whitespace"));
    CHECK(ws.encode("ab  ab", false) == V{6, 13, 13, 6});
    CHECK(ws.decode(V{6, 13, 2}) == "ab \xE2\x96\x81");
}

TEST_CASE("bpe raw mode: metaspace prepend first and always", "[tok]") {
    using V = std::vector<TokenId>;
    auto cfg = raw_vocab("mmbert");
    cfg.escape_ws = true;
    cfg.prepend = BpeTokenizer::Prepend::kAlways;
    const BpeTokenizer mmbert(cfg);
    // Each word starts with U+2581, and each U+2581 starts a word.
    CHECK(mmbert.encode("ab ab", false) == V{12, 12});
    CHECK(mmbert.encode("a\nb", false) == V{5, 7, 2, 4});
    // "first": a U+2581 before the text only, not after a special.
    cfg = raw_vocab("sarvam-moe");
    cfg.escape_ws = true;
    cfg.prepend = BpeTokenizer::Prepend::kFirst;
    const BpeTokenizer first(cfg);
    CHECK(first.encode("ab", false) == V{12});
    CHECK(first.encode(" ab", false) == V{12});
    CHECK(first.encode("<s>ab", false) == V{0, 6});
    // Decode joins the pieces and keeps every space (llama.cpp's
    // token_to_piece, lstrip 0), so a stream that decodes one token at
    // a time gives the same text as one call.
    CHECK(first.decode(V{12, 12}) == " ab ab");
    CHECK(first.decode(V{12}) + first.decode(V{12}) ==
          first.decode(V{12, 12}));
    // An unknown-type token decodes to nothing, as llama.cpp.
    cfg.types[6] = 2;
    CHECK(BpeTokenizer(cfg).decode(V{6, 3}) == "a");
}

TEST_CASE("bpe raw mode: soprano normalizes and takes unk", "[tok]") {
    using V = std::vector<TokenId>;
    BpeTokenizer::Config cfg;
    cfg.tokens = {"<unk>", "h", "e", "l", "o", "he", "hel", "hell",
                  "hello", " ", "1", "2", "12"};
    cfg.merges = {"h e", "he l", "hel l", "hell o", "1 2"};
    cfg.pre = "soprano";
    cfg.byte_level = false;
    cfg.add_bos = false;
    cfg.unk = 0;
    const BpeTokenizer tok(cfg);
    // A whitespace run is one ' ', letters are lowercased, each digit is
    // a piece, and a symbol not in the vocab is unk (w, r, d).
    CHECK(tok.encode("HELLO \t World 12", false) ==
          V{8, 9, 0, 4, 0, 3, 0, 9, 10, 11});
    // U+0130 lowercases to "i" U+0307: two unk symbols.
    CHECK(tok.encode("\xC4\xB0", false) == V{0, 0});
    // A cut lead byte is U+FFFD (unk), not U+00C3 lowercased to U+00E3.
    auto with_a = cfg;
    with_a.tokens.push_back("\xC3\xA3");
    CHECK(BpeTokenizer(with_a).encode("o\xC3", false) == V{4, 0});
    CHECK(tok.decode(V{8, 9, 10}) == "hello 1");
}

namespace {

/**
 * A small GGUF tokenizer: ASCII letters map to themselves in the GPT-2
 * byte map, so the same tokens serve the byte-level and raw modes.
 * @param extra Optional string keys, as (key, value) pairs.
 */
locus::gguf::GgufFile small_gguf(
    const char* model, const char* pre,
    const std::vector<std::pair<std::string, std::string>>& extra = {},
    int lowercase = -1) {
    const std::vector<std::string_view> toks = {
        "a", "b", "A", "B", "ab", "AB", "c", "d", "cd", "CD"};
    const std::vector<std::string_view> merges = {"a b", "A B", "c d",
                                                  "C D"};
    GgufBuilder b;
    const std::uint64_t n = 4 + extra.size() + (lowercase >= 0 ? 1 : 0);
    b.header(0, n)
        .kv_string("tokenizer.ggml.model", model)
        .kv_string("tokenizer.ggml.pre", pre)
        .kv_str_array("tokenizer.ggml.tokens", toks)
        .kv_str_array("tokenizer.ggml.merges", merges);
    for (const auto& [k, v] : extra) {
        b.kv_string(k, v);
    }
    if (lowercase >= 0) {
        b.kv_bool("tokenizer.ggml.normalizer.lowercase", lowercase == 1);
    }
    return locus::gguf::GgufFile::parse(b.bytes());
}

}  // namespace

TEST_CASE("bpe raw mode: the whitespace model and its lowercase flag",
          "[tok]") {
    using V = std::vector<TokenId>;
    const auto enc = [](const locus::gguf::GgufFile& g) {
        return BpeTokenizer::from_gguf(g).encode("AB CD", false);
    };
    // The model drops whitespace and cuts there. Lowercase: the key
    // wins; with no key it is on, except for the pre name "whitespace".
    CHECK(enc(small_gguf("whitespace", "gpt-2")) == V{4, 8});
    CHECK(enc(small_gguf("whitespace", "whitespace")) == V{5, 9});
    CHECK(enc(small_gguf("whitespace", "whitespace", {}, 1)) == V{4, 8});
    CHECK(enc(small_gguf("whitespace", "gpt-2", {}, 0)) == V{5, 9});
    // The gpt2 model keeps the space: "AB", " ", "CD" (no " " token, so
    // the space is dropped as a missing byte-level symbol).
    CHECK(enc(small_gguf("gpt2", "gpt-2")) == V{5, 9});
}

// i#1935: ids from llama-tokenize 6ea86e8416 (--no-bos) on vocab-only
// GGUFs (convert_hf_to_gguf.py --vocab-only) of four models with raw
// BPE: granite-embedding-311m-multilingual-r2, mmBERT-base,
// jina-embeddings-v2-base-zh and Soprano-80M.
TEST_CASE("bpe raw mode matches llama.cpp on real vocabs",
          "[tok][e2e]") {
    using V = std::vector<TokenId>;
    const std::vector<std::string> texts = {
        "hello world",
        " lead",
        "trail ",
        "a  b",
        "a   b",
        "\n\n",
        "x\ny",
        "x\n\n\ny z",
        "tab\there",
        "\xC3\x80\xC3\x89 ok",
        "Hello World",
        "HELLO",
        "\xC4\xB0stanbul",
        "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
        "\xE4\xBD\xA0\xE5\xA5\xBD \xE4\xB8\x96\xE7\x95\x8C",
        "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD",
        "\xC3\xBC" "ber caf\xC3\xA9",
        "12345 678",
        "don't stop",
        "a\xE3\x80\x80" "b",
        "a\xC2\xA0" "b",
        "x\xE2\x96\x81y",
        "snake_case_name",
        "\xE0\xB8\xAA\xE0\xB8\xA7\xE0\xB8\xB1\xE0\xB8\xAA\xE0\xB8\x94"
        "\xE0\xB8\xB5",
        "  ",
        "end.\n",
    };
    const auto check = [&](const char* file, const std::vector<V>& want) {
        const std::string model =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + file;
        if (!std::filesystem::exists(model)) {
            WARN(file << " absent");
            return;
        }
        REQUIRE(want.size() == texts.size());
        const auto g = locus::gguf::GgufFile::open(model);
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        for (std::size_t i = 0; i < texts.size(); ++i) {
            INFO(file << " row " << i);
            CHECK(tok->encode(texts[i], false) == want[i]);
        }
        if (std::string_view(file).starts_with("granite")) {
            // The gemma4 type forces add_bos on.
            CHECK(tok->encode("hello", true) == V{2, 23391});
        }
    };
    check("granite-embed-311m-vocab.gguf",
          {{23391, 1902},
           {2080},
           {144938, 236743},
           {236746, 138, 236763},
           {236746, 139, 236763},
           {108},
           {236781, 107, 236762},
           {236781, 109, 236762, 904},
           {4823, 255968, 8472},
           {238974, 237642, 7546},
           {9259, 4109},
           {174886},
           {229119},
           {144626, 236900, 12811},
           {144626, 84679},
           {240493, 242713},
           {28223, 33443},
           {236770, 236778, 236800, 236812, 236810, 236743, 236825,
            236832, 236828},
           {13246, 236789, 236745, 4721},
           {236746, 465, 366, 366, 236763},
           {236746, 432, 398, 236763},
           {236781, 570},
           {37942, 236779, 4925, 236779, 1201},
           {49366},
           {138},
           {643, 236761, 107}});
    check("mmbert-base-vocab.gguf",
          {{25612, 2134},
           {2389},
           {14604, 235248},
           {476, 235248, 518},
           {476, 235248, 235248, 518},
           {109},
           {1141, 108, 597},
           {1141, 110, 597, 868},
           {6684, 226, 1828},
           {22956, 235718, 4634},
           {25957, 3855},
           {222360},
           {127160},
           {30485, 235607, 235365, 9979},
           {30485, 235607, 40642},
           {38104, 239518},
           {5149, 18688},
           {235248, 235274, 235284, 235304, 235310, 235308, 235248,
            235318, 235324, 235321},
           {1453, 235303, 235251, 4673},
           {476, 235420, 235268},
           {476, 236338, 235268},
           {1141, 597},
           {26775, 235298, 1533, 235298, 1067},
           {12515, 151622, 28890},
           {235248, 235248},
           {1580, 235265, 108}});
    check("jina-v2-base-zh-vocab.gguf",
          {{28687, 21628},
           {21760},
           {24065},
           {69, 70},
           {69, 70},
           {},
           {92, 93},
           {92, 93, 94},
           {25726, 21573},
           {164, 173, 21324},
           {28687, 21628},
           {28687},
           {45296},
           {49226, 20193, 22521},
           {49226, 22521},
           {20749, 20702},
           {57477, 35061},
           {32683, 22965, 52, 25106},
           {21522, 37, 88, 22443},
           {69, 70},
           {69, 70},
           {92, 2541, 93},
           {39683, 67, 22111, 67, 22165},
           {1343, 1340, 1350, 1343, 1322, 1354},
           {},
           {21278, 44}});
    check("soprano-80m-vocab.gguf",
          {{8077, 8070, 8045, 8004, 8053, 8076, 8139},
           {8004, 8082, 8134},
           {8050, 8178, 8039, 8042, 8004},
           {8031, 8004, 8032},
           {8031, 8004, 8032},
           {8004},
           {8054, 8004, 8055},
           {8054, 8004, 8055, 8004, 8056},
           {8050, 8148, 8004, 8160},
           {0, 0, 8004, 8098},
           {8077, 8070, 8045, 8004, 8053, 8076, 8139},
           {8077, 8070, 8045},
           {8039, 0, 8073, 8061, 8032, 8051, 8042},
           {0, 0, 0, 0, 0},
           {0, 0, 8004, 0, 0},
           {0, 0},
           {0, 8032, 8072, 8004, 8165, 8036, 0},
           {8018, 8019, 8020, 8021, 8022, 8004, 8023, 8024, 8025},
           {8130, 8010, 8050, 8004, 8049, 8071, 8046},
           {8031, 8004, 8032},
           {8031, 8004, 8032},
           {8054, 0, 8055},
           {8049, 8159, 8078, 8030, 8165, 8079, 8030, 8159, 8068},
           {0, 0, 0, 0, 0, 0},
           {8004},
           {8102, 8034, 8015, 8004}});
}

TEST_CASE("bpe raw mode: load flags from the GGUF", "[tok]") {
    using V = std::vector<TokenId>;
    // A prepend scheme key that llama.cpp does not know fails the load.
    CHECK_THROWS_AS(
        BpeTokenizer::from_gguf(small_gguf(
            "gpt2", "mmbert",
            {{"tokenizer.ggml.metaspace.prepend_scheme", "sometimes"}})),
        locus::gguf::Error);
    // The key sets the scheme: "first" puts U+2581 before the text; with
    // no U+2581 token the raw fallback finds no byte token and drops it.
    const auto first = BpeTokenizer::from_gguf(small_gguf(
        "gpt2", "whitespace",
        {{"tokenizer.ggml.metaspace.prepend_scheme", "first"}}));
    CHECK(first.encode("ab", false) == V{4});
    // The "gemma4" model forces the pre name gemma4 (raw, escaped), and
    // the gemma4 type forces add_bos on.
    const std::vector<std::string_view> toks = {
        "<bos>", "\xE2\x96\x81", "a", "\xE2\x96\x81" "a"};
    const std::vector<std::int32_t> types = {3, 1, 1, 1};
    const std::vector<std::string_view> merges = {"\xE2\x96\x81 a"};
    GgufBuilder b;
    b.header(0, 6)
        .kv_string("tokenizer.ggml.model", "gemma4")
        .kv_string("tokenizer.ggml.pre", "llama3")
        .kv_str_array("tokenizer.ggml.tokens", toks)
        .kv_i32_array("tokenizer.ggml.token_type", types)
        .kv_str_array("tokenizer.ggml.merges", merges)
        .kv_u32("tokenizer.ggml.bos_token_id", 0);
    const auto g = locus::gguf::GgufFile::parse(b.bytes());
    const auto tok = BpeTokenizer::from_gguf(g);
    CHECK(tok.encode(" a", true) == V{0, 3});
    CHECK(tok.encode(" a", false) == V{3});
    CHECK(tok.decode(V{0, 3, 1}) == " a ");
}

TEST_CASE("bpe raw mode: the gemma4 model key gets the EOG set", "[tok]") {
    using V = std::vector<TokenId>;
    // tokenizer_from_gguf builds the EOG set for the "gemma4" and
    // "whitespace" model keys too: gemma4 ends a turn at <turn|> and
    // <|tool_response>, as well as at its EOS <eos> (i#1955).
    const std::vector<std::string_view> toks = {
        "<bos>", "<eos>", "<turn|>", "<|tool_response>", "a"};
    const std::vector<std::int32_t> types = {3, 3, 3, 3, 1};
    const std::vector<std::string_view> merges = {};
    for (const std::string_view model : {"gemma4", "whitespace"}) {
        GgufBuilder b;
        b.header(0, 6)
            .kv_string("tokenizer.ggml.model", model)
            .kv_string("tokenizer.ggml.pre", "gemma4")
            .kv_str_array("tokenizer.ggml.tokens", toks)
            .kv_i32_array("tokenizer.ggml.token_type", types)
            .kv_str_array("tokenizer.ggml.merges", merges)
            .kv_u32("tokenizer.ggml.eos_token_id", 1);
        const auto g = locus::gguf::GgufFile::parse(b.bytes());
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        CHECK(tok->eog_ids() == V{1, 2, 3});
        CHECK(tok->is_eog(2));
        CHECK_FALSE(tok->is_eog(4));
    }
}
