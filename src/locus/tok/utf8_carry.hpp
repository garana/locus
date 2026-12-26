#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace locus::tok {

/**
 * Joins a stream of token texts into whole UTF-8 characters (i#1744).
 * One token often holds only part of a character (an SPM byte token, a
 * byte-level BPE piece that splits a CJK character or an emoji); sent
 * alone, each part would become U+FFFD. push() returns the text up to
 * the last whole character and holds an unfinished one (at most 3
 * bytes) for the next push. Bytes that cannot start or continue a
 * character pass through at once, so nothing is held behind them.
 */
class Utf8Carry {
  public:
    /**
     * @param piece The next token's bytes.
     * @returns The held bytes plus piece, up to the end of the last
     *     whole character (or the end, when the tail is not the start
     *     of a character still missing bytes).
     */
    std::string push(std::string_view piece) {
        std::string out = std::exchange(held_, std::string());
        out += piece;
        const std::size_t keep = unfinished_tail(out);
        held_.assign(out, out.size() - keep, keep);
        out.resize(out.size() - keep);
        return out;
    }

    /**
     * @returns The bytes still held (an unfinished character at the end
     *     of the stream), and holds nothing after.
     */
    std::string flush() { return std::exchange(held_, std::string()); }

    /** @returns Whether bytes are held. */
    bool empty() const { return held_.empty(); }

  private:
    /**
     * @returns The length of s's tail that starts a character and lacks
     *     its last bytes: a lead byte (C2 to F4) followed only by fewer
     *     continuation bytes (80 to BF) than it needs; else 0.
     */
    static std::size_t unfinished_tail(std::string_view s) {
        // A lead byte needs at most 3 more, so it lies in the last 3.
        const std::size_t lo = s.size() > 3 ? s.size() - 3 : 0;
        for (std::size_t i = s.size(); i > lo; --i) {
            const auto c = static_cast<unsigned char>(s[i - 1]);
            if ((c & 0xC0) == 0x80) {
                continue;  // a continuation byte: look further back
            }
            const std::size_t need = c >= 0xC2 && c <= 0xDF   ? 2
                                     : c >= 0xE0 && c <= 0xEF ? 3
                                     : c >= 0xF0 && c <= 0xF4 ? 4
                                                              : 1;
            const std::size_t have = s.size() - (i - 1);
            return have < need ? have : 0;
        }
        return 0;
    }

    std::string held_;
};

}  // namespace locus::tok
