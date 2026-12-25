#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace locus::sys {

/**
 * Reads an on/off environment variable (i#1715). Unset gives `dflt`;
 * empty, "0", "false", "off" and "no" (any case) give false; any other
 * value gives true. So `NAME=0` turns a feature off, as for every
 * flag that reads it through here. Read at each call (tests set and
 * unset variables mid-run); a caller that wants one value caches it.
 * @param name The variable, e.g. "LOCUS_PIN_STATIC".
 * @param dflt The value when it is unset.
 * @returns Whether the flag is on.
 */
bool env_flag(const char* name, bool dflt);

/**
 * Reads a whole decimal number from the environment. Unset, empty or a
 * value that is not all decimal digits ("1x", "-1", "0x10") gives
 * `dflt`; "012" is 12. Past 2^64 - 1 gives `dflt` too.
 * @param name The variable.
 * @param dflt The value when it is unset or not a number.
 * @returns The number.
 */
std::uint64_t env_u64(const char* name, std::uint64_t dflt);

/**
 * Reads a string from the environment.
 * @param name The variable.
 * @returns Its value (possibly empty), or nullopt when unset.
 */
std::optional<std::string> env_str(const char* name);

}  // namespace locus::sys
