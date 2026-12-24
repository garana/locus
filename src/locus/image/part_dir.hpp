#pragma once

#include <chrono>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/gguf/gguf.hpp"

namespace locus::image {

/** One part of an image pipeline's GGUF directory (R56). */
struct PartSpec {
    /** general.architecture of the part's file. */
    std::string_view arch;
    /** A second accepted architecture, or empty. */
    std::string_view alt = {};
    /** The part's name in the missing-part error (default: the arch,
     *  or "arch or alt"). */
    std::string_view label = {};
    /** The part runs elsewhere (a remote encoder): a file of its
     *  architecture is closed and ignored. */
    bool skip = false;
};

/** The parts find_parts opened. */
struct Parts {
    /** The opened files, in path order. */
    std::vector<std::unique_ptr<gguf::GgufFile>> files;
    /** Their paths, in the same order. */
    std::vector<std::string> paths;
    /** One per spec: its file, or null for a skipped part. */
    std::vector<const gguf::GgufFile*> slot;
};

/**
 * Lists dir's *.gguf files in name order, opens each, and maps its
 * general.architecture to a spec. A file of no spec's architecture (or
 * of a skipped one) is closed.
 *
 * @param dir The directory.
 * @param specs The parts; every spec that is not skipped is required.
 * @param who The error prefix ("flux2").
 * @param hint Appended to the missing-part error (" (scripts/...)"),
 *     or empty.
 * @returns The opened parts.
 * @throws gguf::Error when dir cannot be listed, two files map to one
 *     part, or a required part is missing.
 */
Parts find_parts(const std::string& dir, std::span<const PartSpec> specs,
                 std::string_view who, std::string_view hint = {});

/** @returns Milliseconds from a to b. */
inline double ms(std::chrono::steady_clock::time_point a,
                 std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/** @returns Milliseconds since t0. */
inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return ms(t0, std::chrono::steady_clock::now());
}

/** @returns Whether c is an ASCII space (" \t\n\r\v\f"). */
inline bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
}

}  // namespace locus::image
