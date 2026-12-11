#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace locus::sys {

/** One pprof sample: a stack, root frame first, and its value. */
struct PprofSample {
    std::vector<std::string_view> frames;
    std::int64_t value = 0;
};

/**
 * Encodes samples as an uncompressed pprof profile (the protobuf in
 * google/pprof's profile.proto), which Pyroscope and `go tool pprof`
 * read (i#1395). Each distinct frame name becomes one function and one
 * location; a sample lists its locations leaf first, as pprof expects.
 * Written by hand, so no protobuf dependency.
 * @param samples The stacks and their values.
 * @param type The sample type, e.g. "gpu".
 * @param unit Its unit, e.g. "nanoseconds".
 * @param time_nanos The profile's start, Unix time in nanoseconds.
 * @param duration_nanos How long the profile covers.
 * @returns The encoded profile.
 */
std::string encode_pprof(const std::vector<PprofSample>& samples,
                         std::string_view type, std::string_view unit,
                         std::int64_t time_nanos,
                         std::int64_t duration_nanos);

}  // namespace locus::sys
