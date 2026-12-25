#include "locus/sys/env.hpp"

#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace locus::sys {

namespace {

/** @returns Whether `a` equals the lower-case `b`, ignoring a's case. */
bool equals_lower(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto c = static_cast<unsigned char>(a[i]);
        if (std::tolower(c) != b[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool env_flag(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr) {
        return dflt;
    }
    const std::string_view s(v);
    return !(s.empty() || s == "0" || equals_lower(s, "false") ||
             equals_lower(s, "off") || equals_lower(s, "no"));
}

std::uint64_t env_u64(const char* name, std::uint64_t dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return dflt;
    }
    const std::string_view s(v);
    std::uint64_t out = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    if (ec != std::errc() || end != s.data() + s.size()) {
        return dflt;
    }
    return out;
}

std::optional<std::string> env_str(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) {
        return std::nullopt;
    }
    return std::string(v);
}

}  // namespace locus::sys
