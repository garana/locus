#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "json.hpp"

/**
 * Request checks the server's endpoints share (i#1030): the output limit
 * of the generation endpoints and the image and video endpoints' common
 * fields, with one message per error.
 */
namespace locus::server {

/**
 * A positive integer limit of a request body, clamped to cap.
 *
 * @returns body[key], at most cap, or dflt when the body has no key.
 * @throws std::invalid_argument when the value is not a positive integer
 *     (null included).
 */
inline std::uint32_t read_count(const nlohmann::json& body, const char* key,
                                std::uint32_t cap, std::uint32_t dflt) {
    if (!body.contains(key)) return dflt;
    const auto& v = body[key];
    if (!v.is_number_unsigned() || v.get<std::uint64_t>() == 0) {
        throw std::invalid_argument(std::string(key) +
                                    " must be a positive integer");
    }
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(v.get<std::uint64_t>(), cap));
}

/** @returns body[k], or "" when absent.
 *  @throws std::invalid_argument when it is not a string. */
inline std::string body_string(const nlohmann::json& body, const char* k) {
    if (!body.contains(k)) return {};
    if (!body[k].is_string()) {
        throw std::invalid_argument(std::string(k) + " must be a string");
    }
    return body[k].get<std::string>();
}

/** @returns body[k], or nullopt when absent (an optional field, where
 *  an empty string means something else).
 *  @throws std::invalid_argument when it is not a string. */
inline std::optional<std::string> body_optional_string(
    const nlohmann::json& body, const char* k) {
    if (!body.contains(k)) return std::nullopt;
    return body_string(body, k);
}

/** @returns The body's prompt.
 *  @throws std::invalid_argument when it is missing, not a string or
 *      empty. */
inline std::string require_prompt(const nlohmann::json& body) {
    std::string p = body_string(body, "prompt");
    if (p.empty()) {
        throw std::invalid_argument("prompt must be a non-empty string");
    }
    return p;
}

/** @throws std::invalid_argument when the body asks for n images, n
 *      other than 1 (the pipelines make one). */
inline void require_one_image(const nlohmann::json& body) {
    if (body.contains("n") && (!body["n"].is_number_integer() ||
                               body["n"].get<std::int64_t>() != 1)) {
        throw std::invalid_argument("n must be 1");
    }
}

/** @throws std::invalid_argument when the body asks for a
 *      response_format other than b64_json (the one the endpoints
 *      give). */
inline void require_b64_json(const nlohmann::json& body) {
    if (body.contains("response_format") &&
        body_string(body, "response_format") != "b64_json") {
        throw std::invalid_argument("response_format must be b64_json");
    }
}

/**
 * The steps of an image body, when it sets them (i#1760). Only a JSON
 * integer passes: 20.0 and "20" are refused, as every image route did.
 *
 * @param out Takes the steps; left alone when the body sets none.
 * @throws std::invalid_argument unless steps is an integer from lo to hi.
 */
inline void read_steps(const nlohmann::json& body, std::int64_t lo,
                       std::int64_t hi, std::uint32_t& out) {
    if (!body.contains("steps")) return;
    const auto& v = body["steps"];
    if (!v.is_number_integer() || v.get<std::int64_t>() < lo ||
        v.get<std::int64_t>() > hi) {
        throw std::invalid_argument("steps must be an integer from " +
                                    std::to_string(lo) + " to " +
                                    std::to_string(hi));
    }
    out = static_cast<std::uint32_t>(v.get<std::int64_t>());
}

/**
 * The guidance_scale of an image body, when it sets one. Any JSON number
 * passes (7, 7.5); it is checked as a double, since a value past float's
 * range would make the cast undefined.
 *
 * @param out Takes the scale; left alone when the body sets none.
 * @param hi The largest scale the model takes (100, or HiDream-O1's 20).
 * @throws std::invalid_argument unless it is a finite number from 0 to hi.
 */
inline void read_guidance(const nlohmann::json& body, float& out,
                          int hi = 100) {
    if (!body.contains("guidance_scale")) return;
    const auto& v = body["guidance_scale"];
    if (!v.is_number()) {
        throw std::invalid_argument("guidance_scale must be a number");
    }
    const double g = v.get<double>();
    if (!std::isfinite(g) || g < 0.0 || g > hi) {
        throw std::invalid_argument("guidance_scale must be from 0 to " +
                                    std::to_string(hi));
    }
    out = static_cast<float>(g);
}

/** The sides an image model takes: from lo to hi, each a multiple of
 *  `multiple` (1: any). */
struct SizeRule {
    std::uint32_t lo;
    std::uint32_t hi;
    std::uint32_t multiple = 1;
};

/**
 * Refuses a size outside rule. A side that is not a multiple is refused,
 * not rounded: the routes that round (Qwen-Image) use multiple 1 and let
 * the pipeline floor it.
 *
 * @throws std::invalid_argument naming the rule.
 */
inline void check_size(std::uint32_t w, std::uint32_t h,
                       const SizeRule& rule) {
    const auto bad = [&](std::uint32_t s) {
        return s < rule.lo || s > rule.hi || s % rule.multiple != 0;
    };
    if (!bad(w) && !bad(h)) return;
    const std::string range =
        "from " + std::to_string(rule.lo) + " to " + std::to_string(rule.hi);
    throw std::invalid_argument(
        rule.multiple > 1 ? "size sides must be multiples of " +
                                std::to_string(rule.multiple) + " " + range
                          : "size sides must be " + range);
}

}  // namespace locus::server
