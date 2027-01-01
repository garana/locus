#include "locus/tok/bpe_tokenizer.hpp"

#include "locus/tok/special_split.hpp"
#include "locus/tok/unicode.hpp"
#include "locus/tok/unicode_flags.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <queue>
#include <stdexcept>

namespace locus::tok {

namespace {

/**
 * GPT-2 byte<->codepoint alphabet: printable Latin-1 bytes map to
 * themselves, the rest to 256+n in ascending byte order.
 */
struct ByteAlphabet {
    std::array<std::uint32_t, 256> to_cp;
    std::unordered_map<std::uint32_t, std::uint8_t> to_byte;

    ByteAlphabet() {
        auto printable = [](int b) {
            return (b >= '!' && b <= '~') ||
                   (b >= 0xa1 && b <= 0xac) ||
                   (b >= 0xae && b <= 0xff);
        };
        std::uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            to_cp[static_cast<std::size_t>(b)] =
                printable(b) ? static_cast<std::uint32_t>(b)
                             : next++;
            to_byte[to_cp[static_cast<std::size_t>(b)]] =
                static_cast<std::uint8_t>(b);
        }
    }
};

const ByteAlphabet& alphabet() {
    static const ByteAlphabet a;
    return a;
}

// \s, \p{L} and \p{N} of the byte-level splits: llama.cpp's own table
// (cpt_flags), not Unicode 17. They differ only on codepoints added in
// Unicode 16 and 17, which the table calls undefined, and on U+1680,
// which the table counts as a space (i#1938). ASCII skips the table
// lookup; the table gives the same answer there.
bool is_ws(std::uint32_t cp) {
    if (cp < 0x80) {
        return cp == ' ' || (cp >= '\t' && cp <= '\r');
    }
    return (cpt_flags(cp) & cpt::kWhitespace) != 0;
}

bool is_letter_cpt(std::uint32_t cp) {
    if (cp < 0x80) {
        return (cp | 0x20) >= 'a' && (cp | 0x20) <= 'z';
    }
    return (cpt_flags(cp) & cpt::kLetter) != 0;
}

bool is_number_cpt(std::uint32_t cp) {
    if (cp < 0x80) {
        return cp >= '0' && cp <= '9';
    }
    return (cpt_flags(cp) & cpt::kNumber) != 0;
}

bool is_digit_ascii(std::uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

/** One pretokenized chunk: [begin, end) byte range. */
struct Chunk {
    std::size_t begin, end;
};

/** An inclusive codepoint range of a character class. */
struct CpRange {
    std::uint32_t lo, hi;
};

template <std::size_t N>
bool in_class(const std::array<CpRange, N>& cls, std::uint32_t cp) {
    for (const auto& r : cls) {
        if (cp >= r.lo && cp <= r.hi) return true;
    }
    return false;
}

// The deepseek-llm pre-tokenizer's classes, copied from the Janus-Pro
// tokenizer.json regexes (i#226).
constexpr std::array<CpRange, 87> kDsLetters = {{
    {0x41, 0x5A}, {0x61, 0x7A}, {0xB5, 0xB5}, {0xC0, 0xD6},
    {0xD8, 0xF6}, {0xF8, 0x1BA}, {0x1BC, 0x1BF}, {0x1C4, 0x293},
    {0x295, 0x2AF}, {0x370, 0x373}, {0x376, 0x376}, {0x377, 0x377},
    {0x37B, 0x37D}, {0x37F, 0x37F}, {0x386, 0x386}, {0x388, 0x38A},
    {0x38C, 0x38C}, {0x38E, 0x3A1}, {0x3A3, 0x3F5}, {0x3F7, 0x481},
    {0x48A, 0x52F}, {0x531, 0x556}, {0x10A0, 0x10C5}, {0x13A0, 0x13F5},
    {0x13F8, 0x13FD}, {0x1C90, 0x1CBA}, {0x1CBD, 0x1CBF},
    {0x1D00, 0x1D2B}, {0x1D6B, 0x1D77}, {0x1D79, 0x1D9A},
    {0x1E00, 0x1F15}, {0x1F18, 0x1F1D}, {0x1F20, 0x1F45},
    {0x1F48, 0x1F4D}, {0x1F50, 0x1F57}, {0x1F59, 0x1F59},
    {0x1F5B, 0x1F5B}, {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D},
    {0x1F80, 0x1FB4}, {0x1FB6, 0x1FBC}, {0x1FBE, 0x1FBE},
    {0x1FC2, 0x1FC4}, {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3},
    {0x1FD6, 0x1FDB}, {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4},
    {0x1FF6, 0x1FFC}, {0x2102, 0x2102}, {0x2107, 0x2107},
    {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D},
    {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128},
    {0x212A, 0x212D}, {0x212F, 0x2134}, {0x2139, 0x2139},
    {0x213C, 0x213F}, {0x2145, 0x2149}, {0x214E, 0x214E},
    {0x2183, 0x2183}, {0x2184, 0x2184}, {0x2C00, 0x2C7B},
    {0x2C7E, 0x2CE4}, {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF2},
    {0x2CF3, 0x2CF3}, {0xA640, 0xA66D}, {0xA680, 0xA69B},
    {0xA722, 0xA76F}, {0xA771, 0xA787}, {0xA78B, 0xA78E},
    {0xAB70, 0xABBF}, {0xFB00, 0xFB06}, {0xFB13, 0xFB17},
    {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0x10400, 0x1044F},
    {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10C80, 0x10CB2},
    {0x10CC0, 0x10CF2}, {0x118A0, 0x118DF}, {0x1E900, 0x1E943},
}};
constexpr std::array<CpRange, 6> kDsPunct = {{
    {0x21, 0x2F}, {0x3A, 0x7E}, {0xFF01, 0xFF0F}, {0xFF1A, 0xFF5E},
    {0x2018, 0x201F}, {0x3000, 0x3002},
}};
constexpr std::array<CpRange, 3> kDsCjk = {{
    {0x4E00, 0x9FA5}, {0x800, 0x4E00}, {0xAC00, 0xD7FF},
}};
// The kimi-k2 pre-tokenizer's Han class: llama.cpp's unicode_cpt_is_han
// ranges (Hiragana and Katakana are not in it).
constexpr std::array<CpRange, 9> kKimiHan = {{
    {0x4E00, 0x9FFF}, {0x3400, 0x4DBF}, {0x20000, 0x2A6DF},
    {0x2A700, 0x2B73F}, {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF},
    {0x2CEB0, 0x2EBEF}, {0xF900, 0xFAFF}, {0x2F800, 0x2FA1F},
}};

/**
 * The deepseek-llm pre-tokenizer (Janus-Pro / DeepSeek-LLM), as its
 * tokenizer.json defines it: a sequence of splits, each applied to
 * every piece the previous one produced, matches isolated as their own
 * pieces and the gaps between them kept:
 *   [\r\n]  |  \s?[letters]+  |  \s?[punct]+  |  \s+$  |  [cjk]+
 * then every numeric character on its own. ByteLevel follows with no
 * further split. `cps` / `offs` are the text's codepoints and byte
 * offsets (offs has one extra end entry).
 */
std::vector<Chunk> pretokenize_deepseek_llm(
    const std::vector<std::uint32_t>& cps,
    const std::vector<std::size_t>& offs) {
    struct Piece {
        std::size_t b, e;  // codepoint indices
    };
    std::vector<Piece> pieces;
    if (!cps.empty()) pieces.push_back({0, cps.size()});
    // One split stage: match(b, e, i) returns the end of a match that
    // starts at i (inside [b, e)), or i for no match there.
    auto stage = [&](auto match) {
        std::vector<Piece> next;
        for (const Piece& p : pieces) {
            std::size_t gap = p.b;
            for (std::size_t i = p.b; i < p.e;) {
                const std::size_t j = match(p.b, p.e, i);
                if (j > i) {
                    if (gap < i) next.push_back({gap, i});
                    next.push_back({i, j});
                    gap = i = j;
                } else {
                    ++i;
                }
            }
            if (gap < p.e) next.push_back({gap, p.e});
        }
        pieces.swap(next);
    };
    // `\s?[cls]+`: a whitespace char joins only when a class run follows
    // it; otherwise the run starts at i itself.
    auto ws_run = [&](const auto& cls) {
        return [&cps, &cls](std::size_t, std::size_t e, std::size_t i) {
            std::size_t k = i;
            if (is_white(cps[i]) && i + 1 < e && in_class(cls, cps[i + 1])) {
                k = i + 1;
            } else if (!in_class(cls, cps[i])) {
                return i;
            }
            while (k < e && in_class(cls, cps[k])) ++k;
            return k;
        };
    };
    stage([&](std::size_t, std::size_t, std::size_t i) {
        return cps[i] == '\r' || cps[i] == '\n' ? i + 1 : i;
    });
    stage(ws_run(kDsLetters));
    stage(ws_run(kDsPunct));
    // \s+$: [i, e) is all whitespace iff i is at or past t, the start of
    // the piece's trailing whitespace run. t is found once per piece
    // (i#1681: a scan from every i was quadratic in a run of spaces).
    std::size_t tail_b = 0, tail_e = 0, tail_t = 0;
    stage([&](std::size_t b, std::size_t e, std::size_t i) {
        if (b != tail_b || e != tail_e) {
            tail_b = b;
            tail_e = e;
            tail_t = e;
            while (tail_t > b && is_white(cps[tail_t - 1])) --tail_t;
        }
        return i >= tail_t ? e : i;
    });
    stage([&](std::size_t, std::size_t e, std::size_t i) {  // [cjk]+
        std::size_t k = i;
        while (k < e && in_class(kDsCjk, cps[k])) ++k;
        return k;
    });
    stage([&](std::size_t, std::size_t, std::size_t i) {  // digits
        return is_number_cpt(cps[i]) ? i + 1 : i;
    });
    std::vector<Chunk> out;
    out.reserve(pieces.size());
    for (const Piece& p : pieces) out.push_back({offs[p.b], offs[p.e]});
    return out;
}

// The pre names, grouped by the split rule that llama.cpp
// (llama-vocab.cpp) gives them; a group here holds only names whose
// llama.cpp regex gives the same pieces as the locus rule.
//
// qwen2 (QWEN2, STABLELM2, HUNYUAN, SOLAR_OPEN, GROK_2, BAILINGMOE):
// llama3's split with single digits. ufakzeka, seed-coder, qwen35 and
// qwen4 change it a little (i#1933; flags in pretokenize).
constexpr std::array<std::string_view, 17> kQwen2Names = {
    "qwen2",     "deepseek-r1-qwen", "kormo",      "f2llmv2",
    "megrez",    "stablelm2",        "hunyuan",    "solar-open",
    "grok-2",    "bailingmoe",       "bailingmoe2", "llada-moe",
    "domyn-edge", "ufakzeka",        "seed-coder", "qwen35",
    "qwen4"};
// refact (REFACT, STARCODER, COMMAND_R, SMOLLM, CODESHELL, EXAONE,
// MINERVA, MELLUM2): each digit first, then the gpt-2 split.
constexpr std::array<std::string_view, 8> kRefactNames = {
    "refact",    "starcoder", "command-r", "smollm",
    "codeshell", "exaone",    "minerva-7b", "mellum2"};
// gpt-4o (GPT4O, MINIMAX_M2, GRANITE_EMB_MULTI).
constexpr std::array<std::string_view, 7> kGpt4oNames = {
    "gpt-4o",     "llama4",   "kanana2",
    "talkie",     "minimax-m2", "inkling2",
    "granite-embed-multi-97m"};
// llama3 (LLAMA3, CHATGLM4, DBRX, SMAUG). kimi-k2 adds its own rules
// (i#1921); minicpm5 (MINICPM5) cuts digit runs in threes first, then
// takes the llama3 split on each piece (i#1930). bilge and k2-horizon
// change it a little (i#1933; flags in pretokenize). jais-2 (JAIS2)
// cuts space runs in blocks (i#1934).
constexpr std::array<std::string_view, 18> kLlama3Names = {
    "llama-bpe", "llama3",       "llama-v3",    "lfm2",
    "falcon3",   "falcon-h1",    "midm-2.0",    "jina-v5-nano",
    "glm4",      "glm5",         "chatglm-bpe", "dbrx",
    "smaug-bpe", "kimi-k2",      "minicpm5",    "bilge",
    "k2-horizon", "jais-2"};
// deepseek3 (DEEPSEEK3_LLM, JOYAI_LLM, HUNYUAN_DENSE, HY_V4): its own
// split, pretokenize_deepseek3 (i#1930).
constexpr std::array<std::string_view, 4> kDeepseek3Names = {
    "deepseek-v3", "joyai-llm", "hunyuan-dense", "hy_v4"};
// gpt-2 (GPT2, MPT, OLMO, JAIS, TRILLION, GRANITE_DOCLING). "default"
// (also a GGUF with no pre key) and "falcon" have their own passes in
// pretokenize (i#1932).
constexpr std::array<std::string_view, 20> kGpt2Names = {
    "gpt-2",       "gpt2",     "phi-2",
    "jina-es",     "jina-de",  "gigachat",   "jina-v2-es",
    "jina-v2-de",  "a.x-4.0",  "mellum",     "modern-bert",
    "exaone4",     "mpt",      "olmo",       "jais",
    "trillion",    "granite-docling",        "jina-v1-en",
    "jina-v2-code", "roberta-bpe"};

// The pre names for which llama.cpp sets ignore_merges: a piece that is
// a whole token in the vocab becomes that token, with no merges. Some
// of these names do not have their own split in locus yet.
constexpr std::array<std::string_view, 19> kIgnoreMergesNames = {
    "llama3",     "llama-v3",    "llama-bpe",   "falcon3",
    "falcon-h1",  "midm-2.0",    "jina-v5-nano", "lfm2",
    "minicpm5",   "glm4",        "glm5",        "tekken",
    "pixtral",    "tekken-num3", "youtu",       "qwen4",
    "inkling2",   "granite-embed-multi-97m",    "nemotron-3.5-embed"};
// The pre names for which llama.cpp adds BOS when the GGUF has no
// tokenizer.ggml.add_bos_token key.
constexpr std::array<std::string_view, 13> kAddBosNames = {
    "llama3",    "llama-v3",     "llama-bpe", "falcon3",
    "falcon-h1", "midm-2.0",     "jina-v5-nano", "lfm2",
    "tekken",    "pixtral",      "tekken-num3", "chameleon",
    "nemotron-3.5-embed"};
// The pre names for which llama.cpp has no BOS when the GGUF has no
// tokenizer.ggml.bos_token_id key.
constexpr std::array<std::string_view, 4> kNoBosNames = {
    "glm4", "glm5", "chatglm-bpe", "inkling2"};

template <std::size_t N>
bool has_name(const std::array<std::string_view, N>& names,
              std::string_view pre) {
    return std::find(names.begin(), names.end(), pre) != names.end();
}

/** A piece of a split: [b, e) codepoint indices. */
struct CpPiece {
    std::size_t b, e;
};

/**
 * One regex split stage over `pieces`, as llama.cpp's
 * unicode_regex_split runs it: inside each piece, a match becomes its
 * own piece and the text between two matches stays as a piece.
 * @param match (b, e, i) -> the end of a match that starts at i inside
 *     the piece [b, e), or i for no match there.
 */
template <typename Match>
void split_stage(std::vector<CpPiece>& pieces, Match match) {
    std::vector<CpPiece> next;
    next.reserve(pieces.size());
    for (const CpPiece& p : pieces) {
        std::size_t gap = p.b;
        for (std::size_t i = p.b; i < p.e;) {
            const std::size_t j = match(p.b, p.e, i);
            if (j > i) {
                if (gap < i) next.push_back({gap, i});
                next.push_back({i, j});
                gap = i = j;
            } else {
                ++i;
            }
        }
        if (gap < p.e) next.push_back({gap, p.e});
    }
    pieces.swap(next);
}

/** `\p{N}{1,3}`: a match of up to 3 codepoints for which num is true. */
template <typename IsNum>
auto num3_match(const std::vector<std::uint32_t>& cps, IsNum num) {
    return [&cps, num](std::size_t, std::size_t e, std::size_t i) {
        std::size_t k = i;
        while (k < e && k - i < 3 && num(cps[k])) ++k;
        return k;
    };
}

/** `[cls]+`: a match of every codepoint for which in is true. */
template <typename In>
auto run_match(const std::vector<std::uint32_t>& cps, In in) {
    return [&cps, in](std::size_t, std::size_t e, std::size_t i) {
        std::size_t k = i;
        while (k < e && in(cps[k])) ++k;
        return k;
    };
}

/** `[一-龥぀-ゟ゠-ヿ]`: CJK (to U+9FA5), Hiragana and Katakana. */
bool is_cjk_kana(std::uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x30FF);
}

/**
 * The word alternation of deepseek3 (and of spark2_5) as one split
 * stage, with llama.cpp's classes (cpt_flags):
 *   [!-/:-@[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *     | <space>?[\p{P}\p{S}]+T | W | \s+(?!\S) | \s+
 * deepseek3: T is [\r\n]* and W is \s*[\r\n]+. spark2_5: T is empty
 * and W is [\r\n] (one char).
 * @param cps the text's codepoints.
 * @param spark true for the spark2_5 form.
 * @returns the match function for split_stage.
 */
auto ds3_words(const std::vector<std::uint32_t>& cps, bool spark) {
    return [&cps, spark](std::size_t, std::size_t e, std::size_t i) {
        const auto has = [](std::uint32_t c, unsigned bits) {
            return (cpt_flags(c) & bits) != 0U;
        };
        const auto is_lm = [&](std::uint32_t c) {
            return has(c, cpt::kLetter | cpt::kAccentMark);
        };
        const auto is_ps = [&](std::uint32_t c) {
            return has(c, cpt::kPunctuation | cpt::kSymbol);
        };
        const auto is_crlf = [](std::uint32_t c) {
            return c == '\r' || c == '\n';
        };
        const auto ascii_alpha = [](std::uint32_t c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        };
        const auto ascii_punct = [](std::uint32_t c) {
            return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
                   (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
        };
        const std::uint32_t c = cps[i];
        // [!-/:-@[-`{-~][A-Za-z]+
        if (ascii_punct(c) && i + 1 < e && ascii_alpha(cps[i + 1])) {
            std::size_t k = i + 1;
            while (k < e && ascii_alpha(cps[k])) ++k;
            return k;
        }
        // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        const bool prefix = !is_crlf(c) && !has(c, cpt::kLetter) &&
                            !is_ps(c);
        std::size_t k = i;
        if (prefix && i + 1 < e && is_lm(cps[i + 1])) {
            k = i + 1;
        }
        if (is_lm(cps[k])) {
            while (k < e && is_lm(cps[k])) ++k;
            return k;
        }
        // <space>?[\p{P}\p{S}]+T
        k = i;
        if (c == ' ' && i + 1 < e && is_ps(cps[i + 1])) k = i + 1;
        if (is_ps(cps[k])) {
            while (k < e && is_ps(cps[k])) ++k;
            while (!spark && k < e && is_crlf(cps[k])) ++k;
            return k;
        }
        if (spark && is_crlf(c)) {
            return i + 1;  // W: [\r\n]
        }
        if (!is_ws(c)) {
            return i;
        }
        std::size_t w = i;
        while (w < e && is_ws(cps[w])) ++w;
        // W: \s*[\r\n]+, up to the last CR or LF of the whitespace run.
        for (std::size_t j = w; !spark && j > i; --j) {
            if (is_crlf(cps[j - 1])) return j;
        }
        // \s+(?!\S), else \s+ (one char).
        if (w == e || w - i < 2) return w;
        return w - 1;
    };
}

/**
 * The deepseek3 pre-tokenizer (llama.cpp's DEEPSEEK3_LLM, JOYAI_LLM,
 * HUNYUAN_DENSE and HY_V4): three regex splits, each on the pieces of
 * the one before:
 *   \p{N}{1,3}
 *   [一-龥぀-ゟ゠-ヿ]+
 *   [!-/:-@[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *     | <space>?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * There is no contraction rule, and a mark (\p{M}) joins a word. The
 * classes are llama.cpp's own (cpt_flags), as its regex uses them.
 */
std::vector<Chunk> pretokenize_deepseek3(
    const std::vector<std::uint32_t>& cps,
    const std::vector<std::size_t>& offs) {
    std::vector<CpPiece> pieces;
    if (!cps.empty()) pieces.push_back({0, cps.size()});
    split_stage(pieces, num3_match(cps, is_number_cpt));
    split_stage(pieces, run_match(cps, is_cjk_kana));
    split_stage(pieces, ds3_words(cps, false));
    std::vector<Chunk> out;
    out.reserve(pieces.size());
    for (const CpPiece& p : pieces) out.push_back({offs[p.b], offs[p.e]});
    return out;
}

/** `[^\s\p{L}\p{N}]`, with llama.cpp's classes. */
bool is_other(std::uint32_t c) {
    return !is_ws(c) && !is_letter_cpt(c) && !is_number_cpt(c);
}

/** `[\r\n/]`. */
bool is_crlf_slash(std::uint32_t c) {
    return c == '\r' || c == '\n' || c == '/';
}

/**
 * `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at i, with llama.cpp's case folding
 * (ASCII, and U+017F as 's').
 * @returns The match length, or 0.
 */
std::size_t contraction_i(const std::vector<std::uint32_t>& cps,
                          std::size_t i, std::size_t e) {
    if (cps[i] != '\'' || i + 1 >= e) return 0;
    const auto low = [&](std::size_t k) {
        const std::uint32_t c = cps[k];
        if (c == 0x017F) return std::uint32_t{'s'};
        return c >= 'A' && c <= 'Z' ? c + 32 : c;
    };
    const std::uint32_t c1 = low(i + 1);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (i + 2 < e) {
        const std::uint32_t c2 = low(i + 2);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

/**
 * `(?:L\p{M}*)+(?: (?:L\p{M}*)+)*` from k, where k holds an L: letters
 * with their marks, and one space joins two such runs.
 * @returns The end of the match.
 */
template <typename Letter>
std::size_t letters_end(const std::vector<std::uint32_t>& cps, std::size_t k,
                        std::size_t e, Letter letter) {
    const auto mark = [](std::uint32_t c) {
        return (cpt_flags(c) & cpt::kAccentMark) != 0;
    };
    while (true) {
        ++k;
        while (k < e && mark(cps[k])) ++k;
        if (k < e && letter(cps[k])) continue;
        if (k + 1 < e && cps[k] == ' ' && letter(cps[k + 1])) {
            ++k;
            continue;
        }
        return k;
    }
}

/**
 * `\s*[\r\n]+ | \s+(?!\S) | \s+` at i.
 * @returns The end of the match, or i when cps[i] is not a space.
 */
std::size_t space_end(const std::vector<std::uint32_t>& cps, std::size_t i,
                      std::size_t e) {
    std::size_t w = i;
    std::size_t last_nl = i;
    while (w < e && is_ws(cps[w])) {
        if (cps[w] == '\r' || cps[w] == '\n') last_nl = w + 1;
        ++w;
    }
    if (last_nl > i) return last_nl;
    if (w == e || w - i < 2) return w;
    return w - 1;
}

std::vector<Chunk> pretokenize(std::string_view text, const std::string& pre);

// i#1934: pre names that llama.cpp splits with one regex or a list of
// regex passes, each on the pieces of the one before
// (pretokenize_passes).
constexpr std::array<std::string_view, 13> kPassNames = {
    "deepseek-coder", "spark2_5",     "laguna",    "poro-chat",
    "bloom",          "gpt3-finnish", "viking",    "chameleon",
    "afmoe",          "superbpe",     "zonos3",    "exaone-moe",
    "raon"};

/** `\p{Nd}`: a decimal digit (llama.cpp's decimal bit). */
bool is_decimal(std::uint32_t c) {
    return (cpt_flags(c) & cpt::kDecimal) != 0;
}

/**
 * The script group of c for afmoe's script runs, or 0: 1 CJK (with
 * kana, halfwidth kana and Kangxi radicals), 2 Thai, 3 Lao, 4 Khmer,
 * 5 Myanmar, 6 Hangul.
 */
int afmoe_script(std::uint32_t c) {
    const auto in = [c](std::uint32_t lo, std::uint32_t hi) {
        return c >= lo && c <= hi;
    };
    if (in(0x4E00, 0x9FFF) || in(0x3400, 0x4DBF) || in(0xF900, 0xFAFF) ||
        in(0x3040, 0x30FF) || in(0xFF65, 0xFF9F) || in(0x2F00, 0x2FDF)) {
        return 1;
    }
    if (in(0x0E00, 0x0E7F)) return 2;
    if (in(0x0E80, 0x0EFF)) return 3;
    if (in(0x1780, 0x17FF)) return 4;
    if (in(0x1000, 0x109F) || in(0xAA60, 0xAA7F) || in(0xA9E0, 0xA9FF)) {
        return 5;
    }
    if (in(0xAC00, 0xD7AF) || in(0x1100, 0x11FF)) return 6;
    return 0;
}

/**
 * The pass lists of llama.cpp (llama_vocab_get_bpe_pre at 6ea86e8416)
 * for the kPassNames:
 * - deepseek-coder: [\r\n], \s?\p{L}+, \s?\p{P}+,
 *   [一-龥ࠀ-一가-퟿]+, \p{N};
 * - spark2_5: \p{N}{1,3}, [一-龥぀-ゟ゠-ヿ]+, the deepseek3 word
 *   alternation with no newline tail after punctuation and one [\r\n]
 *   (ds3_words), \p{N};
 * - laguna: a newline run with the text after it up to the next
 *   newline ((?:\r?\n)+ merged with the next piece), then qwen2;
 * - poro-chat, bloom, gpt3-finnish, viking: <space>?[^\s(|.,!?…。，、
 *   ।۔،)]+; viking then \p{N};
 * - chameleon: <sentinel:[0-9]+>, IMGIMG[A-I]{1,4}Z, [\t\n] or four or
 *   two spaces, \p{N}, one \p{P} or ASCII punct char, then gpt-2;
 * - afmoe: \p{N}+, \p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?!\p{Nd})), a run of
 *   one script (afmoe_script), then the deepseek3 word alternation;
 * - superbpe: \p{N}+, then the empty match (?=(\d{3})+(?!\d)): a cut
 *   before each group of three decimal digits that ends a digit run,
 *   so other text stays whole and a piece can span words;
 * - zonos3: \p{N}{1,3} | <space>?[^\s\p{L}\p{N}]{2,}[\r\n/]* |
 *   <space>+(?!\S), so letters and lone spaces join (words span
 *   spaces);
 * - exaone-moe: (?i:'s|'t|'re|'ve|'m|'ll|'d) |
 *   [^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+ | \p{N} |
 *   <space>?[^\s\p{L}\p{N}]+[\r\n/]? | \s*[\r\n] | \s+(?!\S) | \s+;
 * - raon: llama.cpp's unicode_split_raon: <space>?[CJK]+ |
 *   <space>?letters(<space>letters)* (letters: non-CJK \p{L} with
 *   \p{M}*) | \p{N} in groups of three from the right |
 *   <space>?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+.
 * raon and exaone-moe take NFC first (encode_literal).
 * Classes are llama.cpp's own (cpt_flags).
 */
std::vector<Chunk> pretokenize_passes(std::string_view text,
                                      const std::string& pre,
                                      const std::vector<std::uint32_t>& cps,
                                      const std::vector<std::size_t>& offs) {
    const auto is_crlf = [](std::uint32_t c) {
        return c == '\r' || c == '\n';
    };
    const auto is_punct = [](std::uint32_t c) {
        return (cpt_flags(c) & cpt::kPunctuation) != 0;
    };
    const auto one = [&cps](auto in) {
        return [&cps, in](std::size_t, std::size_t, std::size_t i) {
            return in(cps[i]) ? i + 1 : i;
        };
    };
    // `\s?[cls]+`: a whitespace char joins only when a class run
    // follows it.
    const auto ws_run = [&cps](auto in) {
        return [&cps, in](std::size_t, std::size_t e, std::size_t i) {
            std::size_t k = i;
            if (is_ws(cps[i]) && i + 1 < e && in(cps[i + 1])) {
                k = i + 1;
            } else if (!in(cps[i])) {
                return i;
            }
            while (k < e && in(cps[k])) ++k;
            return k;
        };
    };
    // Another split (by pre name) on each piece; its byte chunks map
    // back to codepoint indices through offs.
    const auto split_by = [&](std::vector<CpPiece>& pieces,
                              const char* name) {
        const auto cp_at = [&](std::size_t byte) {
            return static_cast<std::size_t>(
                std::lower_bound(offs.begin(), offs.end(), byte) -
                offs.begin());
        };
        std::vector<CpPiece> next;
        next.reserve(pieces.size());
        for (const CpPiece& p : pieces) {
            const std::size_t b = offs[p.b];
            for (const Chunk& c :
                 pretokenize(text.substr(b, offs[p.e] - b), name)) {
                next.push_back({cp_at(b + c.begin), cp_at(b + c.end)});
            }
        }
        pieces.swap(next);
    };
    std::vector<CpPiece> pieces;
    if (!cps.empty()) pieces.push_back({0, cps.size()});
    if (pre == "deepseek-coder") {
        split_stage(pieces, one(is_crlf));
        split_stage(pieces, ws_run(is_letter_cpt));
        split_stage(pieces, ws_run(is_punct));
        split_stage(pieces, run_match(cps, [](std::uint32_t c) {
                        return in_class(kDsCjk, c);
                    }));
        split_stage(pieces, one(is_number_cpt));
    } else if (pre == "spark2_5") {
        split_stage(pieces, num3_match(cps, is_number_cpt));
        split_stage(pieces, run_match(cps, is_cjk_kana));
        split_stage(pieces, ds3_words(cps, true));
        split_stage(pieces, one(is_number_cpt));
    } else if (pre == "laguna") {
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            // (?:\r?\n)+ then ([^\r\n] | \r(?!\n))*
            const auto crlf_at = [&](std::size_t k) {
                return cps[k] == '\n' ||
                       (cps[k] == '\r' && k + 1 < e && cps[k + 1] == '\n');
            };
            std::size_t k = i;
            while (k < e && crlf_at(k)) k += cps[k] == '\r' ? 2 : 1;
            if (k == i) return i;
            while (k < e && !crlf_at(k)) ++k;
            return k;
        });
        split_by(pieces, "qwen2");
    } else if (pre == "afmoe" || pre == "superbpe") {
        split_stage(pieces, run_match(cps, is_number_cpt));  // \p{N}+
        if (pre == "superbpe") {
            // An empty match cuts only before its place: at each p whose
            // decimal run has 3k codepoints (k >= 1) up to its end. Each
            // run is read once, so a long run costs linear time.
            std::vector<CpPiece> next;
            next.reserve(pieces.size());
            for (const CpPiece& p : pieces) {
                std::size_t from = p.b;
                std::size_t s = p.b;
                while (s < p.e) {
                    if (!is_decimal(cps[s])) {
                        ++s;
                        continue;
                    }
                    std::size_t t = s;
                    while (t < p.e && is_decimal(cps[t])) ++t;
                    // The first cut at or after s, with (t - k) % 3 == 0.
                    std::size_t k = s + (t - s) % 3;
                    if (k == p.b) k += 3;
                    for (; k + 3 <= t; k += 3) {
                        next.push_back({from, k});
                        from = k;
                    }
                    s = t;
                }
                next.push_back({from, p.e});
            }
            pieces.swap(next);
        } else {
            // \p{Nd}{1,3} with a multiple of 3 digits after it. The end
            // of the last decimal run read is kept, so the group starts
            // of one run cost linear time, not quadratic.
            std::size_t run_b = 0;
            std::size_t run_e = 0;
            split_stage(pieces,
                        [&](std::size_t, std::size_t e, std::size_t i) {
                            if (!is_decimal(cps[i])) return i;
                            if (i < run_b || i >= run_e) {
                                run_b = i;
                                run_e = i;
                                while (run_e < e && is_decimal(cps[run_e])) {
                                    ++run_e;
                                }
                            }
                            const std::size_t len = run_e - i;
                            return i + (len % 3 != 0 ? len % 3 : 3);
                        });
            split_stage(pieces,
                        [&cps](std::size_t, std::size_t e, std::size_t i) {
                            const int g = afmoe_script(cps[i]);
                            std::size_t k = i;
                            while (g != 0 && k < e &&
                                   afmoe_script(cps[k]) == g) {
                                ++k;
                            }
                            return k;
                        });
            split_stage(pieces, ds3_words(cps, false));
        }
    } else if (pre == "chameleon") {
        const auto lit = [&cps](std::size_t i, std::size_t e,
                                std::string_view s) {
            if (e - i < s.size()) return false;
            for (std::size_t k = 0; k < s.size(); ++k) {
                if (cps[i + k] != static_cast<std::uint32_t>(
                                      static_cast<unsigned char>(s[k]))) {
                    return false;
                }
            }
            return true;
        };
        // <sentinel:[0-9]+>
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            if (!lit(i, e, "<sentinel:")) return i;
            std::size_t k = i + 10;
            const std::size_t d = k;
            while (k < e && is_digit_ascii(cps[k])) ++k;
            return k > d && k < e && cps[k] == '>' ? k + 1 : i;
        });
        // IMGIMG[A-I]{1,4}Z
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            if (!lit(i, e, "IMGIMG")) return i;
            std::size_t k = i + 6;
            while (k < e && k - (i + 6) < 4 && cps[k] >= 'A' &&
                   cps[k] <= 'I') {
                ++k;
            }
            return k > i + 6 && k < e && cps[k] == 'Z' ? k + 1 : i;
        });
        // [\t\n] | four spaces | two spaces
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            if (cps[i] == '\t' || cps[i] == '\n') return i + 1;
            if (lit(i, e, "    ")) return i + 4;
            return lit(i, e, "  ") ? i + 2 : i;
        });
        split_stage(pieces, one(is_number_cpt));
        split_stage(pieces, one([&](std::uint32_t c) {
                        return is_punct(c) ||
                               (c >= '!' && c <= '/') ||
                               (c >= ':' && c <= '@') ||
                               (c >= '[' && c <= '`') ||
                               (c >= '{' && c <= '~');
                    }));
        split_by(pieces, "gpt-2");
    } else if (pre == "zonos3") {
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            const std::uint32_t c = cps[i];
            if (is_number_cpt(c)) {  // \p{N}{1,3}
                std::size_t k = i;
                while (k < e && k - i < 3 && is_number_cpt(cps[k])) ++k;
                return k;
            }
            // <space>?[^\s\p{L}\p{N}]{2,}[\r\n/]*
            const std::size_t s = i + (c == ' ' ? 1 : 0);
            std::size_t k = s;
            while (k < e && is_other(cps[k])) ++k;
            if (k - s >= 2) {
                while (k < e && is_crlf_slash(cps[k])) ++k;
                return k;
            }
            // <space>+(?!\S)
            k = i;
            while (k < e && cps[k] == ' ') ++k;
            if (k == i) return i;
            if (k == e || is_ws(cps[k])) return k;
            return k - i >= 2 ? k - 1 : i;
        });
    } else if (pre == "exaone-moe") {
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            const std::uint32_t c = cps[i];
            if (std::size_t len = contraction_i(cps, i, e)) return i + len;
            // [^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+
            std::size_t k = i;
            if (!is_letter_cpt(c) && !is_crlf(c) && !is_number_cpt(c) &&
                i + 1 < e && is_letter_cpt(cps[i + 1])) {
                k = i + 1;
            }
            if (is_letter_cpt(cps[k])) {
                return letters_end(cps, k, e, is_letter_cpt);
            }
            if (is_number_cpt(c)) return i + 1;  // \p{N}
            // <space>?[^\s\p{L}\p{N}]+[\r\n/]?
            k = c == ' ' && i + 1 < e && is_other(cps[i + 1]) ? i + 1 : i;
            if (is_other(cps[k])) {
                while (k < e && is_other(cps[k])) ++k;
                if (k < e && is_crlf_slash(cps[k])) ++k;
                return k;
            }
            return space_end(cps, i, e);
        });
    } else if (pre == "raon") {
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            const auto letter = [](std::uint32_t c) {
                return is_letter_cpt(c) && !is_cjk_kana(c);
            };
            const std::uint32_t c = cps[i];
            // The CJK, letter and punct alternatives take one leading
            // space.
            std::size_t p = i + (c == ' ' ? 1 : 0);
            if (p < e && is_cjk_kana(cps[p])) {
                while (p < e && is_cjk_kana(cps[p])) ++p;
                return p;
            }
            if (p < e && letter(cps[p])) {
                return letters_end(cps, p, e, letter);
            }
            if (is_number_cpt(c)) {
                // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
                std::size_t k = i;
                while (k < e && is_number_cpt(cps[k])) ++k;
                const std::size_t r = (k - i) % 3;
                return i + (r != 0 ? r : 3);
            }
            if (p < e && is_other(cps[p])) {
                while (p < e && is_other(cps[p])) ++p;
                while (p < e && is_crlf_slash(cps[p])) ++p;
                return p;
            }
            return space_end(cps, i, e);
        });
    } else {
        // poro-chat, bloom, gpt3-finnish, viking: <space>?[^\s<stop>]+
        const auto word = [](std::uint32_t c) {
            constexpr std::array<std::uint32_t, 14> kStop = {
                '(', '|', '.', ',', '!', '?', 0x2026, 0x3002, 0xFF0C,
                0x3001, 0x0964, 0x06D4, 0x060C, ')'};
            return !is_ws(c) &&
                   std::find(kStop.begin(), kStop.end(), c) == kStop.end();
        };
        split_stage(pieces, [&](std::size_t, std::size_t e, std::size_t i) {
            std::size_t k = i;
            if (cps[i] == ' ' && i + 1 < e && word(cps[i + 1])) {
                k = i + 1;
            } else if (!word(cps[i])) {
                return i;
            }
            while (k < e && word(cps[k])) ++k;
            return k;
        });
        if (pre == "viking") split_stage(pieces, one(is_number_cpt));
    }
    std::vector<Chunk> out;
    out.reserve(pieces.size());
    for (const CpPiece& p : pieces) out.push_back({offs[p.b], offs[p.e]});
    return out;
}

// i#1934: pre names that llama.cpp splits with first passes, then the
// o200k words (gpt-4o's alternation, or flint's) on each piece:
// - flint: \p{N}{1,3}, [一-龥぀-ゟ゠-ヿ]+, then the words;
// - youtu: runs of Hangul, CJK punctuation, Bopomofo or CJK
//   (youtu_in), then gpt-4o with \p{N} for \p{N}{1,3};
// - tiny_aya, cohere2moe: \d{1,3}(?=(?:\d{3})*\b) (aya_digits), then
//   gpt-4o.
constexpr std::array<std::string_view, 4> kO200kPassNames = {
    "flint", "youtu", "tiny_aya", "cohere2moe"};

// i#1923: the tekken regex (Mistral's Tekken, llama.cpp 6ea86e8416):
// the o200k words with no contraction suffix, then \p{N} (tekken-num3:
// \p{N}{1,3} in groups of 3 from the right), the gpt-4o punct run and
// the spaces rules. nemotron-3.5-embed also deletes a ZWNJ after '['
// and '<' first (encode_literal).
constexpr std::array<std::string_view, 4> kTekkenNames = {
    "tekken", "pixtral", "tekken-num3", "nemotron-3.5-embed"};

/**
 * If c is in group g of youtu's first pass (llama.cpp 6ea86e8416): 1
 * Hangul, 2 CJK punctuation, 3 Bopomofo, 4 CJK and kana. U+302E and
 * U+302F are in groups 1 and 2.
 */
bool youtu_in(int g, std::uint32_t c) {
    const auto in = [c](std::uint32_t lo, std::uint32_t hi) {
        return c >= lo && c <= hi;
    };
    switch (g) {
        case 1:
            return in(0x1100, 0x11FF) || in(0x302E, 0x302F) ||
                   in(0x3131, 0x318E) || in(0x3200, 0x321E) ||
                   in(0x3260, 0x327E) || in(0xA960, 0xA97C) ||
                   in(0xAC00, 0xD7A3) || in(0xD7B0, 0xD7C6) ||
                   in(0xD7CB, 0xD7FB) || in(0xFFA0, 0xFFBE) ||
                   in(0xFFC2, 0xFFC7) || in(0xFFCA, 0xFFCF) ||
                   in(0xFFD2, 0xFFD7) || in(0xFFDA, 0xFFDC);
        case 2:
            return c == 0xFF01 || c == 0x2026 || c == 0x201C ||
                   c == 0x201D || c == 0x2018 || c == 0x2019 ||
                   c == 0x2014 || c == 0xFF1A || c == 0xFF1B ||
                   c == 0xFF0C || in(0x3001, 0x303F) || in(0xFE30, 0xFE4F);
        case 3:
            return in(0x3105, 0x312F);
        case 4:
            return is_cjk_kana(c);
        default:
            return false;
    }
}

/**
 * The first group of youtu's alternation that holds c, or 0. A run
 * goes on while its own group holds the next char, so U+302E after
 * CJK punctuation stays in that run.
 */
int youtu_script(std::uint32_t c) {
    if (c < 0x1100) return 0;
    for (int g = 1; g <= 4; ++g) {
        if (youtu_in(g, c)) return g;
    }
    return 0;
}

/**
 * The match function of tiny_aya's \d{1,3}(?=(?:\d{3})*\b), \d being
 * \p{Nd} and \b the change between a word char (\p{L}, \p{M}, \p{N} or
 * '_') and another char, or the piece end. The char before the
 * boundary is a digit, so the lookahead holds only at the end of the
 * decimal run, and only when no word char follows the run. Then the
 * match takes len % 3 digits, or 3. Each run is read once.
 */
auto aya_digits(const std::vector<std::uint32_t>& cps) {
    return [&cps, run_b = std::size_t{0}, run_e = std::size_t{0},
            ok = false](std::size_t, std::size_t e, std::size_t i) mutable {
        const auto decimal = [](std::uint32_t c) {
            return (cpt_flags(c) & cpt::kDecimal) != 0;
        };
        if (!decimal(cps[i])) return i;
        if (i < run_b || i >= run_e) {
            run_b = run_e = i;
            while (run_e < e && decimal(cps[run_e])) ++run_e;
            const std::uint32_t next = run_e < e ? cps[run_e] : 0;
            const bool word =
                run_e < e &&
                (next == '_' ||
                 (cpt_flags(next) &
                  (cpt::kLetter | cpt::kAccentMark | cpt::kNumber)) != 0);
            ok = !word;
        }
        if (!ok) return i;
        const std::size_t len = run_e - i;
        return i + (len % 3 != 0 ? len % 3 : 3);
    };
}

void split_words(const std::string& pre,
                 const std::vector<std::uint32_t>& cps,
                 const std::vector<std::size_t>& offs, std::size_t from,
                 std::size_t to, std::vector<Chunk>& out);

/**
 * Hand-rolled equivalent of the llama3/gpt2 split regexes over
 * decoded codepoints. `cps`/`offs` hold the codepoints of the
 * text and their byte offsets (offs has one extra end entry).
 */
std::vector<Chunk> pretokenize(std::string_view text,
                               const std::string& pre) {
    std::vector<std::uint32_t> cps;
    std::vector<std::size_t> offs;
    for (std::size_t i = 0; i < text.size();) {
        offs.push_back(i);
        cps.push_back(next_cp(text, i));
    }
    offs.push_back(text.size());
    if (pre == "deepseek-llm") {
        return pretokenize_deepseek_llm(cps, offs);
    }
    if (has_name(kDeepseek3Names, pre)) {
        return pretokenize_deepseek3(cps, offs);
    }
    if (has_name(kPassNames, pre)) {
        return pretokenize_passes(text, pre, cps, offs);
    }
    if (pre == "minicpm5") {
        // \p{N}{1,3} first, then the llama3 split on each piece, so a
        // space run before a digit stays whole ("a  1": "a", "  ", "1").
        std::vector<CpPiece> pieces;
        if (!cps.empty()) pieces.push_back({0, cps.size()});
        split_stage(pieces, num3_match(cps, is_number_cpt));
        std::vector<Chunk> out;
        for (const CpPiece& p : pieces) {
            const std::size_t b = offs[p.b];
            for (const Chunk& c :
                 pretokenize(text.substr(b, offs[p.e] - b), "llama3")) {
                out.push_back({b + c.begin, b + c.end});
            }
        }
        return out;
    }
    if (pre == "default" || pre == "falcon") {
        // llama.cpp's DEFAULT (also a GGUF with no pre key) and FALCON:
        // regex passes, each on the pieces of the one before:
        // [\p{P}$+<=>^~|]+ (FALCON adds '`'), the gpt-2 split, \p{N}+
        // (DEFAULT only), then [0-9]{3}.
        const bool falcon = pre == "falcon";
        const auto punct = [falcon](std::uint32_t c) {
            if ((cpt_flags(c) & cpt::kPunctuation) != 0) {
                return true;
            }
            const std::string_view extra = falcon ? "$+<=>^~|`" : "$+<=>^~|";
            return c < 0x80 &&
                   extra.find(static_cast<char>(c)) != std::string_view::npos;
        };
        const auto run_of = [&](auto in) {
            return [&cps, in](std::size_t, std::size_t e, std::size_t i) {
                std::size_t k = i;
                while (k < e && in(cps[k])) ++k;
                return k;
            };
        };
        std::vector<CpPiece> pieces;
        if (!cps.empty()) pieces.push_back({0, cps.size()});
        split_stage(pieces, run_of(punct));
        // The gpt-2 split on each piece; its byte chunks map back to
        // codepoint indices through offs.
        const auto cp_at = [&](std::size_t byte) {
            return static_cast<std::size_t>(
                std::lower_bound(offs.begin(), offs.end(), byte) -
                offs.begin());
        };
        std::vector<CpPiece> words;
        for (const CpPiece& p : pieces) {
            const std::size_t b = offs[p.b];
            for (const Chunk& c :
                 pretokenize(text.substr(b, offs[p.e] - b), "gpt-2")) {
                words.push_back({cp_at(b + c.begin), cp_at(b + c.end)});
            }
        }
        if (!falcon) {
            split_stage(words, run_of([](std::uint32_t c) {
                            return (cpt_flags(c) & cpt::kNumber) != 0;
                        }));
        }
        split_stage(words, [&](std::size_t, std::size_t e, std::size_t i) {
            if (i + 3 > e) return i;
            for (std::size_t k = i; k < i + 3; ++k) {
                if (!is_digit_ascii(cps[k])) return i;
            }
            return i + 3;
        });
        std::vector<Chunk> out;
        out.reserve(words.size());
        for (const CpPiece& p : words) {
            out.push_back({offs[p.b], offs[p.e]});
        }
        return out;
    }
    std::vector<Chunk> out;
    if (has_name(kO200kPassNames, pre)) {
        std::vector<CpPiece> pieces;
        if (!cps.empty()) pieces.push_back({0, cps.size()});
        if (pre == "flint") {
            split_stage(pieces, num3_match(cps, is_number_cpt));
            split_stage(pieces, run_match(cps, is_cjk_kana));
        } else if (pre == "youtu") {
            split_stage(pieces, [&cps](std::size_t, std::size_t e,
                                       std::size_t i) {
                const int g = youtu_script(cps[i]);
                std::size_t k = i;
                while (g != 0 && k < e && youtu_in(g, cps[k])) ++k;
                return k;
            });
        } else {
            split_stage(pieces, aya_digits(cps));
        }
        for (const CpPiece& p : pieces) {
            split_words(pre, cps, offs, p.b, p.e, out);
        }
        return out;
    }
    split_words(pre, cps, offs, 0, cps.size(), out);
    return out;
}

/**
 * The byte-level word split of the llama3 family (llama3, qwen2,
 * gpt-4o, kimi-k2, the kTekkenNames, the gpt-2 names, refact and the
 * generic split) on
 * the codepoints [from, to); it appends its chunks to out. The
 * kO200kPassNames run it on each piece of their first passes: flint
 * (punct run [\p{P}\p{S}]+ with a [\r\n]* tail and no
 * ` ?[^\s\p{L}\p{N}]+` run, no number piece, and a char that no rule
 * takes stays in a gap piece), youtu (gpt-4o with
 * single digits), tiny_aya and cohere2moe (gpt-4o).
 */
void split_words(const std::string& pre,
                 const std::vector<std::uint32_t>& cps,
                 const std::vector<std::size_t>& offs, std::size_t from,
                 std::size_t to, std::vector<Chunk>& out) {
    const std::size_t n = to;
    // llama3 caps digit runs at 3 and allows one leading
    // non-letter before a letter run; gpt-2 style does not. qwen2
    // (Qwen2/Qwen3) is llama3's split with single digits (`\p{N}`
    // instead of `\p{N}{1,3}`).
    const bool qwen2 = has_name(kQwen2Names, pre);
    // refact (Granite 3.x): every digit is its own piece (`\p{N}` first),
    // then the gpt-2 split on the text between digits, so no space
    // joins a digit and a space run before a digit stays whole.
    const bool refact = has_name(kRefactNames, pre);
    // gpt-4o (o200k; Muse Spark) also splits words on case, as
    // llama.cpp's o200k words at 6ea86e8416 (upper U and lower L are
    // the case classes below):
    //   [^\r\n\p{L}\p{N}]?U*L+C? | [^\r\n\p{L}\p{N}]?U+L*C?
    // C is a case-insensitive contraction suffix (there is no
    // standalone one), and punctuation runs also take trailing '/'.
    // The kO200kPassNames have the same words.
    // The tekken names have them with no contraction suffix, and
    // \p{N} (tekken-num3: \p{N}{1,3} in groups of 3 from the right).
    const bool tekken = has_name(kTekkenNames, pre);
    const bool tekken3 = pre == "tekken-num3";
    const bool gpt4o = has_name(kGpt4oNames, pre) ||
                       has_name(kO200kPassNames, pre) || tekken;
    const bool flint = pre == "flint";
    const bool youtu = pre == "youtu";
    const bool llama3 = gpt4o || qwen2 || has_name(kLlama3Names, pre);
    // The gpt-2 names and refact have no `\s*[\r\n]+`. Every other name
    // keeps it, as nearly every newer regex has it.
    const bool nl_run = !refact && !has_name(kGpt2Names, pre);
    const std::size_t digit_cap =
        qwen2 || refact || youtu || (tekken && !tekken3) ? 1 : 3;
    // tekken-num3: the end of the last \p{N} run read, so each run is
    // read once.
    std::size_t num_run_e = from;
    // flint's punct run: [\p{P}\p{S}].
    const auto is_ps = [](std::uint32_t c) {
        return (cpt_flags(c) & (cpt::kPunctuation | cpt::kSymbol)) != 0;
    };
    // \p{L} and \p{N} from llama.cpp's table (i#1581: "a ²" splits as
    // "a", " ", "²").
    const auto is_letter = is_letter_cpt;
    const auto is_digit = is_number_cpt;
    // kimi-k2 (Moonlight) is the gpt-4o split with three changes, as
    // llama.cpp's unicode_split_kimi_k2 (6ea86e8416): a Han run is its
    // own piece and ends a word, Han is in neither case class, and the
    // punct run takes no trailing '/'.
    const bool kimi = pre == "kimi-k2";
    const auto is_han = [](std::uint32_t c) {
        return c >= 0x3400 && in_class(kKimiHan, c);
    };
    // i#1933, as llama.cpp's custom splitters: bilge and ufakzeka have
    // no contraction piece; seed-coder's punct run takes no newline
    // tail; qwen35 and qwen4 take a mark (\p{M}) as a letter, also in
    // the punct run's class; k2-horizon takes a mark, ZWNJ and ZWJ as
    // a letter in the letter run only.
    const bool no_contraction = pre == "bilge" || pre == "ufakzeka";
    const bool no_punct_nl = pre == "seed-coder";
    const bool qwen35 = pre == "qwen35" || pre == "qwen4";
    const bool k2h = pre == "k2-horizon";
    // jais-2: \s*[\r\n]+, then \s{N}(?!\S) for N = 512, 256, ... 4, then
    // \s{1,2}(?!\S), then \s, in place of \s+(?!\S)|\s+.
    const bool jais2 = pre == "jais-2";
    const auto is_mark = [](std::uint32_t c) {
        return (cpt_flags(c) & cpt::kAccentMark) != 0;
    };
    const auto word_letter = [&](std::uint32_t c) {
        if ((qwen35 || k2h) && is_mark(c)) {
            return true;
        }
        if (k2h && (c == 0x200C || c == 0x200D)) {
            return true;
        }
        return is_letter(c) && !(kimi && is_han(c));
    };
    // The letters that end a punct run.
    const auto punct_stop = [&](std::uint32_t c) {
        return is_letter(c) || (qwen35 && is_mark(c));
    };
    // The case classes of the o200k words, from the table's case bits:
    // upper [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] is a mark or a letter that is
    // not Ll; lower [\p{Ll}\p{Lm}\p{Lo}\p{M}] is a mark or a letter that
    // is not Lu and not Lt. An Lm or Lo letter and a mark are in both.
    const bool case_words = gpt4o || kimi;
    const auto case_flags = [&](std::size_t k) -> std::uint16_t {
        const std::uint32_t c = cps[k];
        if (c < 0x80) {
            if (c >= 'a' && c <= 'z') return cpt::kLetter | cpt::kLowercase;
            if (c >= 'A' && c <= 'Z') return cpt::kLetter | cpt::kUppercase;
            return 0;
        }
        if (kimi && is_han(c)) {
            return 0;
        }
        return cpt_flags(c);
    };
    auto is_upper = [&](std::size_t k) {
        const std::uint16_t f = case_flags(k);
        return (f & cpt::kAccentMark) != 0 ||
               ((f & cpt::kLetter) != 0 && (f & cpt::kLowercase) == 0);
    };
    auto is_lower = [&](std::size_t k) {
        const std::uint16_t f = case_flags(k);
        return (f & cpt::kAccentMark) != 0 ||
               ((f & cpt::kLetter) != 0 &&
                (f & (cpt::kUppercase | cpt::kTitlecase)) == 0);
    };
    // [^\r\n\p{L}\p{N}], the optional first char of a word.
    auto is_prefix = [&](std::size_t k) {
        const std::uint32_t c = cps[k];
        return c != '\r' && c != '\n' && !is_letter(c) && !is_digit(c);
    };
    constexpr std::size_t kNoWord = static_cast<std::size_t>(-1);
    // upper* lower+ from `at`: the upper run gives back chars until a
    // lower char can follow.
    auto upper_lower = [&](std::size_t at) -> std::size_t {
        std::size_t end = at;
        while (end < n && is_upper(end)) {
            ++end;
        }
        for (std::size_t k = end + 1; k-- > at;) {
            if (k < n && is_lower(k)) {
                while (k < n && is_lower(k)) {
                    ++k;
                }
                return k;
            }
        }
        return kNoWord;
    };
    // upper+ lower* from `at`.
    auto upper_plus = [&](std::size_t at) -> std::size_t {
        std::size_t end = at;
        while (end < n && is_upper(end)) {
            ++end;
        }
        if (end == at) {
            return kNoWord;
        }
        while (end < n && is_lower(end)) {
            ++end;
        }
        return end;
    };
    // The end of the o200k word at `at`, or kNoWord. The tries run in
    // the regex's order: the prefix is tried with and without inside
    // each of the two alternatives.
    auto case_word = [&](std::size_t at) -> std::size_t {
        const bool prefix = at + 1 < n && is_prefix(at);
        std::size_t end = prefix ? upper_lower(at + 1) : kNoWord;
        if (end == kNoWord) {
            end = upper_lower(at);
        }
        if (end == kNoWord && prefix) {
            end = upper_plus(at + 1);
        }
        if (end == kNoWord) {
            end = upper_plus(at);
        }
        return end;
    };

    std::size_t i = from;
    auto is_contraction = [&](std::size_t at) -> std::size_t {
        if (cps[at] != '\'' || at + 1 >= n) {
            return 0;
        }
        // The llama3 path (qwen2, gpt-4o and kimi-k2 too) matches
        // `(?i:'s|...)`; the gpt-2 regex (and refact, and the generic
        // split) has the plain `'s|...`, so "IT'S" is "IT", "'", "S".
        // llama.cpp folds U+017F (long s) to 's' there too.
        auto low = [&](std::size_t k) {
            std::uint32_t c = cps[k];
            if (llama3 && c == 0x017F) {
                return std::uint32_t{'s'};
            }
            return llama3 && c >= 'A' && c <= 'Z' ? c + 32 : c;
        };
        const std::uint32_t c1 = low(at + 1);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2;
        }
        if (at + 2 < n) {
            const std::uint32_t c2 = low(at + 2);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
        return 0;
    };

    while (i < n) {
        const std::size_t start = i;
        if (kimi && is_han(cps[i])) {
            while (i < n && is_han(cps[i])) {
                ++i;
            }
        } else if (std::size_t end = case_words ? case_word(i) : kNoWord;
                   end != kNoWord) {
            i = end;
            if (i < n && !tekken) {
                i += is_contraction(i);
            }
        } else if (std::size_t len =
                       gpt4o || kimi || no_contraction
                           ? 0
                           : is_contraction(i)) {
            i += len;
        } else if (word_letter(cps[i]) ||
                   // llama3: `[^\r\n\p{L}\p{N}]?\p{L}+` -- any
                   // single non-CRLF non-letter non-digit char
                   // (including a space or tab) prefixes a run.
                   (llama3 && cps[i] != '\r' && cps[i] != '\n' &&
                    !is_digit(cps[i]) && i + 1 < n &&
                    word_letter(cps[i + 1])) ||
                   (!llama3 && cps[i] == ' ' && i + 1 < n &&
                    is_letter(cps[i + 1]))) {
            ++i;  // the optional prefix char
            while (i < n && word_letter(cps[i])) {
                ++i;
            }
        } else if (is_digit(cps[i]) ||
                   (!llama3 && !refact && cps[i] == ' ' && i + 1 < n &&
                    is_digit(cps[i + 1]))) {
            if (cps[i] == ' ') {
                ++i;
            }
            if (tekken3) {
                // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): len % 3 of the
                // run, or 3.
                if (i >= num_run_e) {
                    num_run_e = i;
                    while (num_run_e < n && is_digit(cps[num_run_e])) {
                        ++num_run_e;
                    }
                }
                const std::size_t len = num_run_e - i;
                i += len % 3 != 0 ? len % 3 : 3;
                out.push_back({offs[start], offs[i]});
                continue;
            }
            std::size_t run = 0;
            while (i < n && is_digit(cps[i]) &&
                   ((!llama3 && !refact) || run < digit_cap)) {
                ++i;
                ++run;
            }
        } else if (flint && (is_ps(cps[i]) || (cps[i] == ' ' && i + 1 < n &&
                                               is_ps(cps[i + 1])))) {
            // flint: ` ?[\p{P}\p{S}]+[\r\n]*`.
            if (cps[i] == ' ') {
                ++i;
            }
            while (i < n && is_ps(cps[i])) {
                ++i;
            }
            while (i < n && (cps[i] == '\r' || cps[i] == '\n')) {
                ++i;
            }
        } else if (flint && !is_ws(cps[i])) {
            // flint: no rule takes this char (a control char, for
            // example). It and the next chars that no rule takes make
            // one gap piece, as in llama.cpp's unicode_split_flint_words.
            ++i;
            while (i < n && !is_ws(cps[i]) && !is_ps(cps[i]) &&
                   case_word(i) == kNoWord) {
                ++i;
            }
        } else if (!is_ws(cps[i]) ||
                   (!flint && cps[i] == ' ' && i + 1 < n &&
                    !is_ws(cps[i + 1]) &&
                    !punct_stop(cps[i + 1]) &&
                    !is_digit(cps[i + 1]))) {
            // ` ?[punct]+` then (llama3) trailing newlines.
            if (cps[i] == ' ') {
                ++i;
            }
            while (i < n && !is_ws(cps[i]) &&
                   !punct_stop(cps[i]) && !is_digit(cps[i])) {
                ++i;
            }
            if (llama3 && !no_punct_nl) {
                while (i < n &&
                       (cps[i] == '\r' || cps[i] == '\n' ||
                        (gpt4o && !flint && cps[i] == '/'))) {
                    ++i;
                }
            }
        } else {
            // Whitespace: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`.
            std::size_t j = i;
            while (j < n && is_ws(cps[j])) {
                ++j;
            }
            std::size_t last_nl = i;
            bool has_nl = false;
            for (std::size_t k = i; k < j; ++k) {
                if (cps[k] == '\r' || cps[k] == '\n') {
                    last_nl = k;
                    has_nl = true;
                }
            }
            // `\s*[\r\n]+` takes the run up to its last CR or LF, and
            // the rest of the run is a new piece ("\n  x": "\n", " ",
            // " x"), as llama.cpp's unicode_split_llama3 (i#1948).
            // Without it (the gpt-2 names), `\s+(?!\S)|\s+` gives a
            // newline run's last char to the next piece before a
            // non-space ("a\n\nb": "\n", "\n").
            if (jais2 && !has_nl) {
                // The largest block that a space or the end follows.
                const std::size_t r = j - i;
                std::size_t take = 1;
                for (std::size_t s = 512; s >= 1; s /= 2) {
                    if (s < r || (s == r && j == n)) {
                        take = s;
                        break;
                    }
                }
                i += take;
            } else if (has_nl && nl_run) {
                i = last_nl + 1;
            } else if (j < n && j - i > 1 && !(refact && is_digit(cps[j]))) {
                i = j - 1;  // keep one space for the next word
            } else {
                i = j;
            }
        }
        if (i == start) {
            ++i;  // safety: never stall
        }
        out.push_back({offs[start], offs[i]});
    }
}

// The pre names with no byte map (llama.cpp's byte_encode = false):
// merges run on the raw UTF-8 codepoints (i#1935).
constexpr std::array<std::string_view, 7> kRawNames = {
    "gemma4", "granite-embed-multi-311m", "sarvam-moe", "domyn-small",
    "mmbert", "soprano",                  "whitespace"};
// The raw names that write a space as U+2581 (escape_whitespaces).
constexpr std::array<std::string_view, 5> kEscapeNames = {
    "gemma4", "granite-embed-multi-311m", "sarvam-moe", "domyn-small",
    "mmbert"};
// The raw names whose newline-only piece is one token when the vocab
// has it (llama.cpp's GEMMA4 and MMBERT types).
constexpr std::array<std::string_view, 3> kNewlineTokenNames = {
    "gemma4", "granite-embed-multi-311m", "mmbert"};

/** U+2581 LOWER ONE EIGHTH BLOCK, the SPM space. */
constexpr std::string_view kMetaspace = "\xE2\x96\x81";

bool is_ws_cpt(std::uint32_t c) {
    return (cpt_flags(c) & cpt::kWhitespace) != 0;
}

/**
 * The split of a raw pre name, as llama.cpp's regex list for it; the
 * text between two matches stays a piece:
 * - soprano: a whitespace run becomes one ' ' and the rest is
 *   lowercased first; then \p{N} one by one, then
 *   \s+ | [\p{L}\p{N}_]+ | [^\p{L}\p{N}_\s]+;
 * - whitespace: \S+;
 * - the others (gemma4, mmbert, ...): [^\n]+ | \n+.
 */
std::vector<std::string> split_raw(std::string_view text,
                                   const std::string& pre) {
    std::string norm;
    if (pre == "soprano") {
        bool space = false;
        for (std::size_t i = 0; i < text.size();) {
            const std::uint32_t c = next_cp(text, i);
            if (is_ws_cpt(c)) {
                if (!space) norm += ' ';
                space = true;
                continue;
            }
            // Full lowercase expands U+0130; the rest is simple.
            if (c == 0x130) {
                norm += "i\xCC\x87";
            } else {
                append_utf8(norm, cpt_lower(c));
            }
            space = false;
        }
        text = norm;
    }
    std::vector<std::uint32_t> cps;
    std::vector<std::size_t> offs;
    for (std::size_t i = 0; i < text.size();) {
        offs.push_back(i);
        cps.push_back(next_cp(text, i));
    }
    offs.push_back(text.size());
    std::vector<CpPiece> pieces;
    if (!cps.empty()) pieces.push_back({0, cps.size()});
    // A run of codepoints with the same class.
    const auto run_of = [&cps](auto cls) {
        return [&cps, cls](std::size_t, std::size_t e, std::size_t i) {
            const auto c0 = cls(cps[i]);
            std::size_t k = i + 1;
            while (k < e && cls(cps[k]) == c0) ++k;
            return k;
        };
    };
    if (pre == "soprano") {
        split_stage(pieces, [&cps](std::size_t, std::size_t, std::size_t i) {
            return (cpt_flags(cps[i]) & cpt::kNumber) != 0 ? i + 1 : i;
        });
        split_stage(pieces, run_of([](std::uint32_t c) {
                        if (is_ws_cpt(c)) return 0;
                        const auto f = cpt_flags(c);
                        return (f & (cpt::kLetter | cpt::kNumber)) != 0 ||
                                       c == '_'
                                   ? 1
                                   : 2;
                    }));
    } else if (pre == "whitespace") {
        split_stage(pieces, [&cps](std::size_t, std::size_t e, std::size_t i) {
            std::size_t k = i;
            while (k < e && !is_ws_cpt(cps[k])) ++k;
            return k;
        });
    } else {
        split_stage(pieces,
                    run_of([](std::uint32_t c) { return c == '\n'; }));
    }
    std::vector<std::string> out;
    out.reserve(pieces.size());
    for (const CpPiece& p : pieces) {
        out.emplace_back(text.substr(offs[p.b], offs[p.e] - offs[p.b]));
    }
    return out;
}

/**
 * Metaspace prepend "always" (mmbert): a piece that is not only
 * newlines gets a leading U+2581 when it has none, and each U+2581
 * starts a new word.
 */
void metaspace_words(std::vector<std::string>& words) {
    std::vector<std::string> out;
    out.reserve(words.size());
    for (std::string& w : words) {
        if (w.find_first_not_of('\n') == std::string::npos) {
            out.push_back(std::move(w));
            continue;
        }
        if (!w.starts_with(kMetaspace)) w.insert(0, kMetaspace);
        std::size_t start = 0;
        while (start < w.size()) {
            std::size_t end = w.find(kMetaspace, start + kMetaspace.size());
            if (end == std::string::npos) end = w.size();
            out.push_back(w.substr(start, end - start));
            start = end;
        }
    }
    words.swap(out);
}

/** @returns The byte of a "<0xXX>" token text, or -1. */
int byte_token_value(std::string_view p) {
    if (p.size() != 6 || !p.starts_with("<0x") || p[5] != '>') return -1;
    int v = 0;
    for (std::size_t i = 3; i < 5; ++i) {
        const char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') {
            v |= c - '0';
        } else if (c >= 'A' && c <= 'F') {
            v |= c - 'A' + 10;
        } else if (c >= 'a' && c <= 'f') {
            v |= c - 'a' + 10;
        } else {
            return -1;
        }
    }
    return v;
}

/**
 * s with each ZWNJ (U+200C) that follows c deleted, in one scan of s
 * (llama.cpp's replace_all of c ZWNJ by c).
 */
std::string drop_after(std::string_view s, char c) {
    constexpr std::string_view kZwnj = "\xE2\x80\x8C";
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        out += s[i];
        if (s[i] == c && s.substr(i + 1, kZwnj.size()) == kZwnj) {
            i += kZwnj.size();
        }
    }
    return out;
}

}  // namespace

BpeTokenizer::BpeTokenizer(Config config)
    : cfg_(std::move(config)),
      ignore_merges_(has_name(kIgnoreMergesNames, cfg_.pre)),
      newline_token_(!cfg_.byte_level &&
                     has_name(kNewlineTokenNames, cfg_.pre)) {
    const std::size_t n = cfg_.tokens.size();
    if (n == 0) {
        throw std::invalid_argument("empty vocabulary");
    }
    if (cfg_.unk >= 0 && static_cast<std::size_t>(cfg_.unk) >= n) {
        throw std::invalid_argument("unk id out of range");
    }
    if (cfg_.types.empty()) {
        cfg_.types.resize(
            n, static_cast<std::int32_t>(TokenType::kNormal));
    }
    if (cfg_.types.size() != n) {
        throw std::invalid_argument("vocab array size mismatch");
    }
    for (TokenId id : {cfg_.bos, cfg_.eos}) {
        if (id < 0 || static_cast<std::size_t>(id) >= n) {
            throw std::invalid_argument("special id out of range");
        }
    }
    token_to_id_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        token_to_id_.emplace(cfg_.tokens[i],
                             static_cast<TokenId>(i));
        const auto t = static_cast<TokenType>(cfg_.types[i]);
        // Skip EMPTY special pieces: an empty needle makes the
        // encode split loop (text.find("", at) == at) match at the
        // current position without advancing -> infinite loop +
        // unbounded output. A hostile GGUF can declare an empty
        // kControl/kUserDefined token, so guard here.
        if ((t == TokenType::kControl ||
             t == TokenType::kUserDefined) &&
            !cfg_.tokens[i].empty()) {
            specials_.emplace_back(cfg_.tokens[i],
                                   static_cast<TokenId>(i));
        }
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) {
                  return a.first.size() > b.first.size();
              });
    merge_rank_.reserve(cfg_.merges.size());
    for (std::size_t r = 0; r < cfg_.merges.size(); ++r) {
        const std::string& m = cfg_.merges[r];
        // As llama.cpp (strchr(word + 1, ' ')): the first space after
        // the first byte, so a raw vocab's merge "  a" is " " + "a".
        // A rule whose only space is its first byte never fires (in
        // llama.cpp too), so it is skipped; one with no space throws.
        const std::size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) {
            if (!m.empty() && m[0] == ' ') continue;
            throw std::invalid_argument("malformed merge rule");
        }
        std::string key = m.substr(0, sp) + '\x01' +
                          m.substr(sp + 1);
        merge_rank_.emplace(std::move(key),
                            static_cast<std::uint32_t>(r));
    }
}

BpeTokenizer BpeTokenizer::from_gguf(const gguf::GgufFile& g) {
    // llama.cpp's BPE models: "gpt2"; "whitespace" (the whitespace
    // session, i#1935); "gemma4" (the gemma4 pre name, no default ids).
    const auto model = g.get_string("tokenizer.ggml.model");
    if (model != "gpt2" && model != "whitespace" && model != "gemma4") {
        throw gguf::Error("tokenizer model is not BPE (\"gpt2\")");
    }
    const bool gemma4_model = model == "gemma4";
    const auto* tokens = g.get_array("tokenizer.ggml.tokens");
    const auto* merges = g.get_array("tokenizer.ggml.merges");
    if (tokens == nullptr || tokens->empty()) {
        throw gguf::Error("tokenizer.ggml.tokens missing");
    }
    if (merges == nullptr) {
        throw gguf::Error("tokenizer.ggml.merges missing");
    }

    Config cfg;
    cfg.tokens.reserve(tokens->size());
    for (const auto& v : *tokens) {
        if (v.type != gguf::ValueType::kString) {
            throw gguf::Error("token entry is not a string");
        }
        cfg.tokens.push_back(v.s);
    }
    if (const auto* types =
            g.get_array("tokenizer.ggml.token_type")) {
        for (const auto& v : *types) {
            cfg.types.push_back(static_cast<std::int32_t>(v.i));
        }
    }
    cfg.merges.reserve(merges->size());
    for (const auto& v : *merges) {
        if (v.type != gguf::ValueType::kString) {
            throw gguf::Error("merge entry is not a string");
        }
        cfg.merges.push_back(v.s);
    }
    // No pre key, or an empty one: llama.cpp's DEFAULT passes, with a
    // warning, as llama.cpp gives.
    const auto pre = g.get_string("tokenizer.ggml.pre");
    cfg.pre = gemma4_model            ? "gemma4"
              : pre && !pre->empty() ? std::string(*pre)
                                     : "default";
    if (!gemma4_model && (!pre || pre->empty())) {
        std::fprintf(stderr,
                     "locus: no tokenizer.ggml.pre key: the default split, "
                     "which can differ from the model's\n");
    }
    // llama.cpp refuses a pre name it does not know; locus keeps the
    // generic split with llama3's newline rule, and says so once a load.
    if (cfg.pre != "deepseek-llm" && cfg.pre != "default" &&
        cfg.pre != "falcon" && !has_name(kGpt2Names, cfg.pre) &&
        !has_name(kLlama3Names, cfg.pre) &&
        !has_name(kQwen2Names, cfg.pre) &&
        !has_name(kRefactNames, cfg.pre) &&
        !has_name(kGpt4oNames, cfg.pre) &&
        !has_name(kDeepseek3Names, cfg.pre) &&
        !has_name(kPassNames, cfg.pre) &&
        !has_name(kO200kPassNames, cfg.pre) &&
        !has_name(kRawNames, cfg.pre) &&
        !has_name(kTekkenNames, cfg.pre)) {
        std::fprintf(stderr,
                     "locus: unknown tokenizer pre type \"%s\": it takes "
                     "the generic split, which can differ from the "
                     "model's\n",
                     cfg.pre.c_str());
    }
    // The raw names (no byte map) and their load flags, as llama.cpp
    // sets them (i#1935).
    cfg.byte_level = !has_name(kRawNames, cfg.pre);
    cfg.escape_ws = has_name(kEscapeNames, cfg.pre);
    if (cfg.pre == "mmbert") {
        cfg.prepend = Prepend::kAlways;
    }
    if (const auto scheme =
            g.get_string("tokenizer.ggml.metaspace.prepend_scheme")) {
        if (*scheme == "never") {
            cfg.prepend = Prepend::kNever;
        } else if (*scheme == "first") {
            cfg.prepend = Prepend::kFirst;
        } else if (*scheme == "always") {
            cfg.prepend = Prepend::kAlways;
        } else {
            throw gguf::Error("unknown metaspace prepend_scheme");
        }
    }
    // The whitespace model lowercases unless the pre name "whitespace"
    // says not to; the normalizer key, when present, wins.
    cfg.ws_model = model == "whitespace";
    cfg.lowercase = g.get_bool("tokenizer.ggml.normalizer.lowercase")
                        .value_or(cfg.pre != "whitespace");
    if (cfg.pre == "soprano") {
        const auto unk = g.get_uint("tokenizer.ggml.unknown_token_id");
        if (unk && *unk < cfg.tokens.size()) {
            cfg.unk = static_cast<TokenId>(*unk);
        } else {
            std::fprintf(stderr,
                         "locus: soprano with no unknown token: a missing "
                         "symbol becomes byte tokens\n");
        }
    }
    // With no id key, llama.cpp takes 11 for bos and eos (when the vocab
    // holds it; the "gemma4" model has no default), and no BOS for
    // kNoBosNames. Where llama.cpp has no BOS, locus keeps id 0 and
    // never adds it.
    const bool has11 = !gemma4_model && cfg.tokens.size() > 11;
    const auto bos_key = g.get_uint("tokenizer.ggml.bos_token_id");
    const auto eos_key = g.get_uint("tokenizer.ggml.eos_token_id");
    const bool no_bos =
        !bos_key && (has_name(kNoBosNames, cfg.pre) || !has11);
    cfg.bos = bos_key ? static_cast<TokenId>(*bos_key) : no_bos ? 0 : 11;
    cfg.eos = eos_key ? static_cast<TokenId>(*eos_key) : has11 ? 11 : 0;
    if (!eos_key) {
        std::fprintf(stderr,
                     "locus: no tokenizer.ggml.eos_token_id key: eos is "
                     "token %d, as in llama.cpp\n",
                     cfg.eos);
    }
    // When the key is absent, llama.cpp defaults add_bos by pre name
    // (kAddBosNames); the key, when present, wins.
    const bool want_bos = g.get_bool("tokenizer.ggml.add_bos_token")
                              .value_or(has_name(kAddBosNames, cfg.pre));
    cfg.add_bos = want_bos && !no_bos;
    // The gemma4 type (gemma4, granite-embed-multi-311m) always adds
    // BOS in llama.cpp.
    if ((cfg.pre == "gemma4" || cfg.pre == "granite-embed-multi-311m") &&
        !want_bos && !no_bos) {
        cfg.add_bos = true;
        std::fprintf(stderr,
                     "locus: add_bos forced on for the gemma4 pre type, "
                     "as in llama.cpp\n");
    }
    if (want_bos && !bos_key) {
        if (no_bos) {
            std::fprintf(stderr,
                         "locus: no tokenizer.ggml.bos_token_id key: no "
                         "BOS is added\n");
        } else {
            std::fprintf(stderr,
                         "locus: no tokenizer.ggml.bos_token_id key: BOS "
                         "is token %d, as in llama.cpp\n",
                         cfg.bos);
        }
    }
    return BpeTokenizer(std::move(cfg));
}

void BpeTokenizer::bpe_word(std::string_view word,
                            std::vector<TokenId>& out) const {
    // Bytes -> alphabet codepoints, one symbol per byte: (offset,
    // length) runs of `text`, linked so a merge is O(1). A merged-away
    // symbol keeps len 0.
    struct Sym {
        std::size_t off;
        std::size_t len;
        std::ptrdiff_t prev;
        std::ptrdiff_t next;
    };
    std::string text;
    std::vector<Sym> syms;
    syms.reserve(word.size());
    if (cfg_.byte_level) {
        for (char c : word) {
            const std::size_t off = text.size();
            append_utf8(text, alphabet().to_cp[static_cast<std::size_t>(
                                  static_cast<unsigned char>(c))]);
            const auto k = static_cast<std::ptrdiff_t>(syms.size());
            syms.push_back({off, text.size() - off, k - 1, k + 1});
        }
    } else {
        // Raw mode: one symbol per UTF-8 sequence, its length from the
        // lead byte and cut at the end of the word (llama.cpp's
        // unicode_len_utf8).
        text.assign(word);
        for (std::size_t i = 0; i < word.size();) {
            const auto lead = static_cast<unsigned char>(word[i]);
            std::size_t len = lead >= 0xF0   ? 4
                              : lead >= 0xE0 ? 3
                              : lead >= 0xC0 ? 2
                                             : 1;
            len = std::min(len, word.size() - i);
            const auto k = static_cast<std::ptrdiff_t>(syms.size());
            syms.push_back({i, len, k - 1, k + 1});
            i += len;
        }
    }
    if (syms.empty()) {
        return;
    }
    // ignore_merges (llama.cpp): a piece that is a whole token becomes
    // that token. A control or user-defined token is never taken here,
    // so literal text cannot become a special token.
    if (ignore_merges_) {
        const auto it = token_to_id_.find(text);
        if (it != token_to_id_.end() &&
            type_of(it->second) != TokenType::kControl &&
            type_of(it->second) != TokenType::kUserDefined) {
            out.push_back(it->second);
            return;
        }
    }
    // Raw gemma4 and mmbert: a newline-only word that is a token is that
    // token, with no merges (not a control or user-defined one).
    if (newline_token_ &&
        text.find_first_not_of('\n') == std::string::npos) {
        const auto it = token_to_id_.find(text);
        if (it != token_to_id_.end() &&
            type_of(it->second) != TokenType::kControl &&
            type_of(it->second) != TokenType::kUserDefined) {
            out.push_back(it->second);
            return;
        }
    }
    syms.back().next = -1;
    const auto piece = [&](const Sym& s) {
        return std::string_view(text).substr(s.off, s.len);
    };
    // Lowest-rank-first pair merging, leftmost first on a tie. A heap
    // of candidate pairs makes it O(n log n) (i#625 F5: the rescan
    // after every merge was O(n^2) on one long letter run). A pair is
    // stale once either symbol changed; their lengths only grow, so a
    // sum that no longer matches finds it.
    struct Pair {
        std::uint32_t rank;
        std::size_t off;  // the left symbol's
        std::ptrdiff_t left;
        std::size_t len;
    };
    const auto later = [](const Pair& a, const Pair& b) {
        return a.rank > b.rank || (a.rank == b.rank && a.off > b.off);
    };
    std::priority_queue<Pair, std::vector<Pair>, decltype(later)> heap(
        later);
    std::string key;
    const auto push = [&](std::ptrdiff_t l) {
        if (l < 0 || syms[static_cast<std::size_t>(l)].next < 0) {
            return;
        }
        const Sym& a = syms[static_cast<std::size_t>(l)];
        const Sym& b = syms[static_cast<std::size_t>(a.next)];
        key.assign(piece(a));
        key += '\x01';
        key += piece(b);
        const auto it = merge_rank_.find(key);
        if (it != merge_rank_.end()) {
            heap.push({it->second, a.off, l, a.len + b.len});
        }
    };
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
        push(static_cast<std::ptrdiff_t>(i));
    }
    while (!heap.empty()) {
        const Pair p = heap.top();
        heap.pop();
        Sym& a = syms[static_cast<std::size_t>(p.left)];
        if (a.len == 0 || a.next < 0) {
            continue;
        }
        Sym& b = syms[static_cast<std::size_t>(a.next)];
        if (a.len + b.len != p.len) {
            continue;  // stale
        }
        a.len += b.len;
        b.len = 0;
        a.next = b.next;
        if (b.next >= 0) {
            syms[static_cast<std::size_t>(b.next)].prev = p.left;
        }
        push(a.prev);
        push(p.left);
    }
    for (std::ptrdiff_t k = 0; k >= 0;
         k = syms[static_cast<std::size_t>(k)].next) {
        const std::string s(piece(syms[static_cast<std::size_t>(k)]));
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else if (!cfg_.byte_level) {
            // Raw mode: soprano takes its unk; the others take one
            // "<0xXX>" token per byte, and drop a byte with no token
            // (or with a control or user-defined one of that name).
            if (cfg_.unk >= 0) {
                out.push_back(cfg_.unk);
                continue;
            }
            static constexpr char kHex[] = "0123456789ABCDEF";
            for (char c : s) {
                const auto b = static_cast<unsigned char>(c);
                const char buf[] = {'<', '0', 'x', kHex[b >> 4],
                                    kHex[b & 15], '>'};
                const auto bt =
                    token_to_id_.find(std::string_view(buf, sizeof buf));
                if (bt != token_to_id_.end() &&
                    type_of(bt->second) != TokenType::kControl &&
                    type_of(bt->second) != TokenType::kUserDefined) {
                    out.push_back(bt->second);
                }
            }
        }
        // Single alphabet chars are always in a well-formed
        // byte-level vocab; silently skip pathological misses.
    }
}

std::vector<TokenId> BpeTokenizer::encode(std::string_view text,
                                          bool add_bos) const {
    return encode_literal(text, add_bos, {});
}

std::vector<TokenId> BpeTokenizer::encode_literal(
    std::string_view text, bool add_bos,
    std::span<const TextRange> literal, bool user_defined) const {
    std::vector<TokenId> out;
    if (add_bos && cfg_.add_bos) {
        out.push_back(cfg_.bos);
    }
    // Split on special tokens (longest first), BPE in between. A
    // control token's match that overlaps a literal range is skipped,
    // and so is a user-defined one's when user_defined is set. Linear
    // in the text per special (split_specials, i#1153).
    std::vector<SpecialText> specials;
    specials.reserve(specials_.size());
    for (const auto& [sp, id] : specials_) {
        const TokenType t = type_of(id);
        specials.push_back(
            {sp, id,
             t == TokenType::kControl ||
                 (user_defined && t == TokenType::kUserDefined)});
    }
    // raon and exaone-moe take NFC before the split, as llama.cpp does
    // from the pre name (i#1934).
    const bool nfc = cfg_.pre == "raon" || cfg_.pre == "exaone-moe";
    const bool nemotron_zwnj = cfg_.pre == "nemotron-3.5-embed";
    split_specials(
        text, specials, literal,
        [&](std::string_view raw) {
            // The segment at the start of the text takes the "first"
            // prepend; read it before raw may point at a copy.
            const bool first = raw.data() == text.data();
            // nemotron-3.5-embed deletes a ZWNJ (U+200C) after '[' and
            // after '<', in two passes on the raw bytes, as llama.cpp's
            // replace_all: one scan of the old text each, so "[" ZWNJ
            // ZWNJ keeps one ZWNJ.
            std::string fixed;
            if (nemotron_zwnj) {
                fixed = drop_after(drop_after(raw, '['), '<');
                raw = fixed;
            }
            // As llama.cpp, each invalid UTF-8 byte becomes U+FFFD
            // before the split (i#1945), in every mode, and NFC runs on
            // that text.
            const std::string text_ok = utf8_or_fffd(raw);
            std::string norm;
            std::string_view seg = text_ok;
            if (nfc) {
                std::vector<std::uint32_t> cps;
                for (std::size_t i = 0; i < text_ok.size();) {
                    cps.push_back(next_cp(text_ok, i));
                }
                for (const std::uint32_t cp : cpts_nfc(cps)) {
                    append_utf8(norm, cp);
                }
                seg = norm;
            }
            encode_segment(seg, first, out);
        },
        [&](TokenId id) { out.push_back(id); });
    return out;
}

void BpeTokenizer::encode_segment(std::string_view seg, bool first,
                                  std::vector<TokenId>& out) const {
    const auto words = [&](std::string_view t) {
        // Byte level: no metaspace word cut. llama.cpp applies a
        // prepend_scheme key "always" here too, and puts raw U+2581
        // bytes before byte-mapped words; no such GGUF is known.
        if (cfg_.byte_level) {
            for (const auto& [b, e] : pretokenize(t, cfg_.pre)) {
                bpe_word(t.substr(b, e - b), out);
            }
            return;
        }
        std::vector<std::string> ws = split_raw(t, cfg_.pre);
        if (cfg_.prepend == Prepend::kAlways) {
            metaspace_words(ws);
        }
        for (const std::string& w : ws) {
            bpe_word(w, out);
        }
    };
    if (!cfg_.escape_ws && cfg_.prepend != Prepend::kFirst &&
        !cfg_.ws_model) {
        words(seg);
        return;
    }
    // As llama.cpp's BPE tokenize, per text fragment: ' ' to U+2581,
    // then prepend "first" only on the fragment that starts the text.
    std::string t;
    t.reserve(seg.size());
    for (char c : seg) {
        if (cfg_.escape_ws && c == ' ') {
            t += kMetaspace;
        } else {
            t += c;
        }
    }
    if (cfg_.prepend == Prepend::kFirst && first &&
        !t.starts_with(kMetaspace)) {
        t.insert(0, kMetaspace);
    }
    if (!cfg_.ws_model) {
        words(t);
        return;
    }
    // The whitespace model: each whitespace codepoint is dropped and
    // ends a segment; each segment is lowercased (when set) and split.
    std::string part;
    for (std::size_t i = 0; i < t.size();) {
        const std::uint32_t c = next_cp(t, i);
        if (is_ws_cpt(c)) {
            if (!part.empty()) {
                words(part);
                part.clear();
            }
        } else {
            append_utf8(part, cfg_.lowercase ? cpt_lower(c) : c);
        }
    }
    if (!part.empty()) {
        words(part);
    }
}

std::string BpeTokenizer::decode(
    std::span<const TokenId> ids) const {
    std::string out;
    // The pieces joined, as llama.cpp's token_to_piece with lstrip 0
    // (its server's render): the server decodes one token at a time
    // while it streams, so no piece may depend on the ones before it.
    for (TokenId id : ids) {
        const std::string_view p = piece(id);
        switch (type_of(id)) {
            case TokenType::kControl:
            case TokenType::kUnused:
            case TokenType::kUnknown:  // llama.cpp: empty unless special
                continue;
            default: {
                if (!cfg_.byte_level) {
                    // Raw mode: a "<0xXX>" byte token gives its byte; a
                    // normal token gives its text, with U+2581 as ' '
                    // when spaces were escaped. (llama.cpp decodes a
                    // "whitespace" token through the byte map, which
                    // garbles CJK; locus copies the text.)
                    const int b = type_of(id) == TokenType::kByte
                                      ? byte_token_value(p)
                                      : -1;
                    if (b >= 0) {
                        out += static_cast<char>(b);
                    } else if (cfg_.escape_ws &&
                               type_of(id) != TokenType::kUserDefined) {
                        for (std::size_t i = 0; i < p.size();) {
                            const std::size_t j = p.find(kMetaspace, i);
                            out += p.substr(i, j == std::string_view::npos
                                                   ? std::string_view::npos
                                                   : j - i);
                            if (j == std::string_view::npos) break;
                            out += ' ';
                            i = j + kMetaspace.size();
                        }
                    } else {
                        out += p;
                    }
                    break;
                }
                for (std::size_t i = 0; i < p.size();) {
                    const std::uint32_t cp = next_cp(p, i);
                    auto it = alphabet().to_byte.find(cp);
                    if (it != alphabet().to_byte.end()) {
                        out += static_cast<char>(it->second);
                    }
                }
                break;
            }
        }
    }
    return out;
}

std::string_view BpeTokenizer::piece(TokenId id) const {
    if (id < 0 ||
        static_cast<std::size_t>(id) >= cfg_.tokens.size()) {
        throw std::out_of_range("token id out of range");
    }
    return cfg_.tokens[static_cast<std::size_t>(id)];
}

}  // namespace locus::tok
