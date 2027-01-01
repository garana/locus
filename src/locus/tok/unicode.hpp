#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace locus::tok {

/**
 * Decodes one UTF-8 codepoint at s[i] and advances i. A malformed or
 * truncated sequence yields its first byte as the codepoint.
 */
std::uint32_t next_cp(std::string_view s, std::size_t& i);

/**
 * Decodes the codepoint at s[i] and advances i, as llama.cpp's
 * `unicode_cpts_from_utf8` does: a bad lead byte, a bad or missing
 * continuation byte, an overlong form or a value over U+10FFFF
 * yields U+FFFD and consumes one byte. Surrogates decode as is.
 */
std::uint32_t next_cp_or_fffd(std::string_view s, std::size_t& i);

/**
 * @returns s with each byte that next_cp_or_fffd rejects replaced by
 *     U+FFFD (EF BF BD); s itself when it has none.
 */
std::string utf8_or_fffd(std::string_view s);

/** Appends codepoint cp to out as UTF-8 (1 to 4 bytes). */
void append_utf8(std::string& out, std::uint32_t cp);

/** @returns Whether cp has the Unicode White_Space property. */
bool is_white(std::uint32_t cp);

/**
 * @returns Whether cp is in the Unicode general category N* (Nd, Nl,
 *     No), as Python's unicodedata (Unicode 17.0) lists it.
 */
bool is_numeric(std::uint32_t cp);

/**
 * @returns Whether cp is in the Unicode general category L* (Lu, Ll,
 *     Lt, Lm, Lo; the regex class \p{L}), Unicode 17.0.
 */
bool is_alpha(std::uint32_t cp);

}  // namespace locus::tok
