#include "locus/tok/unicode_flags.hpp"

#include <algorithm>
#include <cstddef>

#include "unicode-data.h"

namespace locus::tok {

std::uint16_t cpt_flags(std::uint32_t cp) {
    if (cp >= MAX_CODEPOINTS) return cpt::kUndefined;
    // unicode_ranges_flags: {start, flags} sorted by start, the first
    // at 0 and the last a sentinel at MAX_CODEPOINTS; a range runs to
    // the next start.
    const auto it = std::upper_bound(
        unicode_ranges_flags.begin(), unicode_ranges_flags.end(), cp,
        [](std::uint32_t c, const auto& r) { return c < r.first; });
    std::uint16_t f = std::prev(it)->second;
    if (unicode_set_whitespace.count(cp) != 0) f |= cpt::kWhitespace;
    return f;
}

std::uint32_t cpt_nfd(std::uint32_t cp) {
    const auto it = std::upper_bound(
        unicode_ranges_nfd.begin(), unicode_ranges_nfd.end(), cp,
        [](std::uint32_t c, const range_nfd& r) { return c < r.first; });
    if (it == unicode_ranges_nfd.begin()) return cp;
    const auto& r = *std::prev(it);
    return r.first <= cp && cp <= r.last ? r.nfd : cp;
}

std::uint32_t cpt_lower(std::uint32_t cp) {
    const auto it = std::lower_bound(
        unicode_map_lowercase.begin(), unicode_map_lowercase.end(), cp,
        [](const auto& p, std::uint32_t c) { return p.first < c; });
    return it != unicode_map_lowercase.end() && it->first == cp
               ? it->second
               : cp;
}

namespace {

std::uint8_t combining_class(std::uint32_t cp) {
    const auto it = unicode_combining_class.find(cp);
    return it == unicode_combining_class.end() ? 0 : it->second;
}

// The full canonical decomposition of cp, appended to out; Hangul
// syllables decompose by the UAX #15 formula.
void decompose(std::uint32_t cp, std::vector<std::uint32_t>& out,
               std::vector<std::uint32_t>& pending) {
    pending.push_back(cp);
    while (!pending.empty()) {
        cp = pending.back();
        pending.pop_back();
        if (cp >= 0xAC00 && cp < 0xAC00 + 11172) {
            const std::uint32_t index = cp - 0xAC00;
            out.push_back(0x1100 + index / 588);
            out.push_back(0x1161 + (index % 588) / 28);
            if (index % 28 != 0) out.push_back(0x11A7 + index % 28);
            continue;
        }
        const auto it = unicode_decomposition.find(cp);
        if (it == unicode_decomposition.end()) {
            out.push_back(cp);
            continue;
        }
        if (it->second.second != 0) pending.push_back(it->second.second);
        pending.push_back(it->second.first);
    }
}

// The canonical composite of (first, second), or 0 for none.
std::uint32_t compose(std::uint32_t first, std::uint32_t second) {
    if (first >= 0x1100 && first < 0x1100 + 19 && second >= 0x1161 &&
        second < 0x1161 + 21) {
        return 0xAC00 + ((first - 0x1100) * 21 + second - 0x1161) * 28;
    }
    if (first >= 0xAC00 && first < 0xAC00 + 11172 &&
        (first - 0xAC00) % 28 == 0 && second > 0x11A7 &&
        second < 0x11A7 + 28) {
        return first + second - 0x11A7;
    }
    const auto it = unicode_composition.find(
        (static_cast<std::uint64_t>(first) << 32) | second);
    return it == unicode_composition.end() ? 0 : it->second;
}

}  // namespace

std::vector<std::uint32_t> cpts_nfc(const std::vector<std::uint32_t>& cps) {
    std::vector<std::uint32_t> d;
    d.reserve(cps.size());
    std::vector<std::uint32_t> pending;
    for (const std::uint32_t cp : cps) decompose(cp, d, pending);
    // Sort each run of combining marks; equal classes keep their order.
    for (std::size_t i = 0; i < d.size();) {
        if (combining_class(d[i]) == 0) ++i;
        const std::size_t begin = i;
        while (i < d.size() && combining_class(d[i]) != 0) ++i;
        std::stable_sort(d.begin() + static_cast<std::ptrdiff_t>(begin),
                         d.begin() + static_cast<std::ptrdiff_t>(i),
                         [](std::uint32_t a, std::uint32_t b) {
                             return combining_class(a) < combining_class(b);
                         });
    }
    std::vector<std::uint32_t> out;
    out.reserve(d.size());
    std::size_t starter = 0;
    std::uint8_t prev_class = 0;
    for (const std::uint32_t cp : d) {
        const std::uint8_t cls = combining_class(cp);
        const std::uint32_t composite =
            !out.empty() && (prev_class == 0 || prev_class < cls)
                ? compose(out[starter], cp)
                : 0;
        if (composite != 0) {
            out[starter] = composite;
        } else {
            if (cls == 0) starter = out.size();
            out.push_back(cp);
            prev_class = cls;
        }
    }
    return out;
}

}  // namespace locus::tok
